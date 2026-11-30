"""Общее для ноутбуков: пути, список моделей, данные, обучение, эмбеддинги.

Ноутбуки лежат в подпапках и подключают модули из корня так:
    import sys, os; sys.path.insert(0, os.path.abspath(".."))

Вариант эмбеддингов задаётся тройкой (модель, метод, формат текста):
  * метод: None - без дообучения, "simcse" - unsupervised SimCSE,
           "supsimcse" - supervised SimCSE на парах из историй пользователей;
  * формат текста: "v1" - склейка title+store+features+description (test1/hybrid/last3),
                   "v2" - явная разметка полей + платформа из categories (test2).
Файлы: models/<метод>[-<формат>]-<модель>/, embeddings/[<метод>-][<формат>-]<модель>.npy;
для v1 имена совпадают с прежними (simcse-bert-base, bert-base.npy, ...).
"""
import os

import numpy as np
import pandas as pd
import torch

from simcse_train import Encoder, encode, train

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")          # дообученные модели
EMB_DIR = os.path.join(ROOT, "embeddings")         # эмбеддинги товаров (*.npy, fp16)
META_PATH = "/run/media/mkneo/DataCachyOs/datasets/meta_Video_Games.jsonl"
DATASET = ("yufan/amazon2023-user-interactions", "last_out_Video_Games")

# Базовые модели. prefix добавляется к каждому тексту и при обучении, и при кодировании:
# e5 обучали с метками "query: "/"passage: "; у нас симметричная задача товар-товар,
# поэтому для всех текстов "query: ".
MODELS = {
    "bert-base": {"hf": "bert-base-uncased", "prefix": ""},
    "distilbert": {"hf": "distilbert-base-uncased", "prefix": ""},
    "e5-base": {"hf": "intfloat/e5-base-v2", "prefix": "query: "},
}
METHOD_LABELS = {None: "", "simcse": "SimCSE ", "supsimcse": "SupSimCSE "}


# ----------------------------------------------------------------- имена и пути

def _tag(method, text_format):
    parts = ([method] if method else []) + ([] if text_format == "v1" else [text_format])
    return "-".join(parts)


def model_dir(name, method, text_format="v1"):
    assert method, "у варианта без дообучения нет своей папки - берётся модель с HF"
    return os.path.join(MODELS_DIR, f"{_tag(method, text_format)}-{name}")


def emb_file(name, method, text_format="v1"):
    tag = _tag(method, text_format)
    return os.path.join(EMB_DIR, f"{tag}-{name}.npy" if tag else f"{name}.npy")


def variant_label(name, method, text_format="v1"):
    return METHOD_LABELS[method] + name + ("" if text_format == "v1" else f" [{text_format}]")


# ----------------------------------------------------------------- данные

# Группы внутри "Legacy Systems" ("Nintendo Systems", "Game Boy Systems", ...) - не платформы.
_SKIP_CATEGORIES = {"Video Games", "Legacy Systems"}


def split_categories(categories):
    """['Video Games', 'Legacy Systems', 'Nintendo Systems', 'Wii', 'Accessories', 'Controllers']
    -> ('Wii', 'Accessories > Controllers'). Пустой список -> ('', '')."""
    path = [c for c in (categories if isinstance(categories, list) else [])
            if c not in _SKIP_CATEGORIES]
    for i, c in enumerate(path):
        if not c.endswith(" Systems"):
            return c, " > ".join(path[i + 1:])
    return "", ""


def _join(x):
    return " ".join(x) if isinstance(x, (list, np.ndarray)) else ""


def _text_v1(df):
    return (df["title"].fillna("") + " " + df["store"].fillna("") + " "
            + df["features"].apply(_join) + " " + df["description"].apply(_join)).str.strip()


def _text_v2(df):
    """Title: … | Platform: … | Category: … | Store: … | Features: … | Description: …

    Короткие важные поля - в начале: при max_len=128 длинные тексты обрезаются с конца.
    Пустые поля пропускаются.
    """
    plat_cat = df["categories"].apply(split_categories)
    cols = {
        "Title": df["title"].fillna(""),
        "Platform": plat_cat.str[0],
        "Category": plat_cat.str[1],
        "Store": df["store"].fillna(""),
        "Features": df["features"].apply(_join),
        "Description": df["description"].apply(_join),
    }
    rows = zip(*cols.values())
    names = list(cols)
    return pd.Series([" | ".join(f"{n}: {v.strip()}" for n, v in zip(names, r) if v and v.strip())
                      for r in rows])


def load_items(text_format="v1"):
    """(item_ids, texts) каталога; порядок совпадает с порядком строк в эмбеддингах."""
    df = pd.read_json(META_PATH, lines=True)
    item_ids = df["parent_asin"].tolist()
    texts = {"v1": _text_v1, "v2": _text_v2}[text_format](df).tolist()
    return item_ids, texts


def load_splits():
    """(train_df, val_df, test_df) сплита last_out."""
    from datasets import load_dataset
    ds = load_dataset(*DATASET)
    return tuple(ds[s].to_pandas() for s in ("train", "validation", "test"))


def build_pairs(train_df, item_ids, texts, max_pairs=None, seed=0,
                user_col="user_id", item_col="parent_asin", time_col="timestamp"):
    """Пары (текст товара, текст следующего товара того же пользователя) из train.

    Берётся только train: цели validation/test (два последних товара) в пары не попадают.
    Пары одинаковых товаров и товаров не из каталога отбрасываются.
    max_pairs - случайная подвыборка (одна эпоха по всем ~530k парам - несколько часов).
    """
    text_of = dict(zip(item_ids, texts))
    df = train_df.sort_values([user_col, time_col])
    nxt_item = df[item_col].shift(-1)
    same_user = df[user_col].eq(df[user_col].shift(-1))
    pairs = [(text_of[a], text_of[b]) for a, b, s in zip(df[item_col], nxt_item, same_user)
             if s and a != b and a in text_of and b in text_of]
    pairs = [p for p in pairs if p[0] != p[1]]
    if max_pairs is not None and len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    return pairs


# ----------------------------------------------------------------- обучение и эмбеддинги

def train_variant(name, method, text_format, texts=None, pairs=None, retrain=False, **train_kwargs):
    """Дообучить модель из MODELS (unsup на texts или supervised на pairs) и сохранить.

    Если модель уже сохранена и retrain=False - обучение пропускается.
    """
    out_dir = model_dir(name, method, text_format)
    if os.path.exists(os.path.join(out_dir, "config.json")) and not retrain:
        print(f"{variant_label(name, method, text_format)}: уже обучена ({out_dir}), пропускаю")
        return out_dir
    cfg = MODELS[name]
    data = {"texts": texts} if method == "simcse" else {"pairs": pairs}
    enc, tok = train(cfg["hf"], out_dir=out_dir, prefix=cfg["prefix"], **data, **train_kwargs)
    del enc, tok
    torch.cuda.empty_cache()
    # эмбеддинги старой версии модели больше ей не соответствуют
    old = emb_file(name, method, text_format)
    if os.path.exists(old):
        os.remove(old)
    return out_dir


def get_variant_embeddings(name, method, text_format, texts, max_len=256, batch_size=64):
    """Эмбеддинги каталога: загрузка из embeddings/, иначе подсчёт и сохранение (fp16).

    texts должны быть в том же формате text_format, на котором обучалась модель.
    """
    path = emb_file(name, method, text_format)
    if os.path.exists(path):
        print("загружаю", path)
        return np.load(path)
    cfg = MODELS[name]
    src = model_dir(name, method, text_format) if method else cfg["hf"]
    if method and not os.path.exists(src):
        raise FileNotFoundError(f"нет модели {src}: сначала обучите её (test1 или test2)")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src)
    enc = Encoder(src).to("cuda" if torch.cuda.is_available() else "cpu")
    e = encode(enc, tok, texts, max_len=max_len, batch_size=batch_size, prefix=cfg["prefix"],
               desc=f"эмбеддинги {variant_label(name, method, text_format)}")
    del enc
    torch.cuda.empty_cache()
    os.makedirs(EMB_DIR, exist_ok=True)
    np.save(path, e.astype(np.float16))  # вдвое меньше места; оценка всё равно в fp16
    return e


def load_variant_embeddings(specs, texts_by_format):
    """specs - список (модель, метод, формат); texts_by_format - {"v1": texts, "v2": texts}.
    Возвращает {подпись варианта: эмбеддинги}."""
    return {variant_label(n, m, f): get_variant_embeddings(n, m, f, texts_by_format[f])
            for n, m, f in specs}


# ----------------------------------------------------------------- прежний API (test1/hybrid/last3)

def variants():
    """Варианты v1: (название, базовая модель, дообучена ли)."""
    for name in MODELS:
        yield name, name, False
        yield f"SimCSE {name}", name, True


def finetuned_dir(name):
    return model_dir(name, "simcse", "v1")


def emb_path(name, finetuned):
    return emb_file(name, "simcse" if finetuned else None, "v1")


def train_simcse(name, texts, retrain=False, **train_kwargs):
    """Unsupervised SimCSE на текстах v1 -> models/simcse-<name>."""
    return train_variant(name, "simcse", "v1", texts=texts, retrain=retrain, **train_kwargs)


def get_embeddings(name, finetuned, texts, max_len=256, batch_size=64):
    return get_variant_embeddings(name, "simcse" if finetuned else None, "v1", texts,
                                  max_len=max_len, batch_size=batch_size)


def load_all_embeddings(texts):
    """{название варианта: эмбеддинги} для всех моделей v1, без и с дообучением."""
    return {label: get_embeddings(name, ft, texts) for label, name, ft in variants()}


# ----------------------------------------------------------------- оценка

def eval_setup(item_ids):
    """Пользователи и популярность для оценки.

    validation (подбор alpha): цель - предпоследний товар, история и популярность - train;
    test (итог): цель - последний товар, история и популярность - train + validation.
    """
    from recall_eval_hybrid import build_eval_users, popularity_bias
    train_df, val_df, test_df = load_splits()
    history_df = pd.concat([train_df, val_df])
    return {
        "val_users": build_eval_users(val_df, history_df=train_df),
        "test_users": build_eval_users(test_df, history_df=history_df),
        "val_bias": popularity_bias(item_ids, train_df),
        "test_bias": popularity_bias(item_ids, history_df),
    }
