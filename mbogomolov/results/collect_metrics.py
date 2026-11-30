"""Собирает метрики recall@k из сохранённых выводов ноутбуков в results/metrics.csv.

Источники (таблицы compare(...) в выводах ячеек):
  * last3/Last3.ipynb          - модели на тексте v1: контент и гибрид, вся история и last3;
  * test2/Test2_Hybrid.ipynb   - модели test2 (текст v2) + SimCSE v1: контент и гибрид, all и last3.
Пересчёта нет: если ноутбук перезапущен с другими результатами - просто запустите скрипт снова.

Запуск из папки results/:  python collect_metrics.py
"""
import html
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOURCES = ["last3/Last3.ipynb", "test2/Test2_Hybrid.ipynb"]

LABEL_RE = re.compile(
    r"^(?P<method>SupSimCSE |SimCSE )?(?P<model>bert-base|distilbert|e5-base)"
    r"(?: \[(?P<text>v2)\])?"
    r"(?P<hybrid> \+ pop \(a=(?P<alpha>[\d.]+)\))?"
    r"(?: \[(?P<agg>all|last\d+)\])?$"
)


def html_tables(nb_path):
    """Все HTML-таблицы pandas из выводов ноутбука -> список DataFrame."""
    nb = json.load(open(nb_path))
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            h = out.get("data", {}).get("text/html")
            if not h:
                continue
            h = "".join(h)
            rows = []
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", h, re.S):
                cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                         for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)]
                rows.append(cells)
            if rows and "recall@200" in rows[0]:
                header = rows[0]
                body = [r for r in rows[1:] if len(r) == len(header)]
                df = pd.DataFrame([r[1:] for r in body], index=[r[0] for r in body],
                                  columns=header[1:])
                yield df


def parse_label(label):
    if label == "popularity":
        return dict(model="popularity", method="popularity", text="-", hybrid=True,
                    alpha=float("inf"), agg="all")
    m = LABEL_RE.match(label)
    if not m:
        raise ValueError(f"не разобрана строка: {label!r}")
    method = {"SupSimCSE ": "supsimcse", "SimCSE ": "simcse", None: "none"}[m["method"]]
    return dict(model=m["model"], method=method, text=m["text"] or "v1",
                hybrid=bool(m["hybrid"]), alpha=float(m["alpha"]) if m["alpha"] else 0.0,
                agg=m["agg"] or "all")


def collect():
    frames = []
    for src in SOURCES:
        tables = list(html_tables(os.path.join(ROOT, src)))
        if not tables:
            raise RuntimeError(f"в {src} нет таблиц с recall@200 - ноутбук не выполнен?")
        df = tables[0]   # первая таблица - итоговая (у Last3 вторая - та же, пересортированная)
        rows = []
        for label, r in df.iterrows():
            info = parse_label(label)
            rows.append({"label": label, **info, "source": src,
                         **{k: float(r[k]) for k in ("recall@10", "recall@50", "recall@100", "recall@200")},
                         "n_users": int(float(r["n_users"]))})
        frames.append(pd.DataFrame(rows))
    out = pd.concat(frames, ignore_index=True)
    # SimCSE v1 и popularity есть в обоих источниках - значения совпадают, оставляем одну копию
    key = ["model", "method", "text", "hybrid", "agg"]
    out = out.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    return out


if __name__ == "__main__":
    df = collect()
    path = os.path.join(HERE, "metrics.csv")
    df.to_csv(path, index=False)
    print(f"{len(df)} строк -> {path}")
    print(df.groupby(["text", "method", "hybrid", "agg"]).size())
