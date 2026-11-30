"""Recall@k для отбора кандидатов: контент (эмбеддинги) + гибрид с популярностью.

Протокол (leave-last-out): для каждого пользователя есть история товаров и
скрытый следующий товар (target). Запрос - среднее нормированных эмбеддингов
товаров истории; ищем top-k ближайших по косинусу среди всех товаров,
исключая уже виденные. Recall@k - доля пользователей, у которых target попал
в top-k (у каждого пользователя один target, поэтому это то же, что HitRate@k).

Гибрид: score = cos(user, item) + alpha * log(1 + популярность item).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def build_eval_users(target_df, history_df=None, user_col="user_id",
                     item_col="parent_asin", time_col="timestamp",
                     history_col="history"):
    """Список (история, target) для оценки.

    Варианты:
    * target_df + history_df (сплиты last_out без колонки history, как в
      yufan/amazon2023-user-interactions): target - товар пользователя из
      target_df (test), история - все его товары из history_df (train, или
      train+validation), отсортированные по времени;
    * в target_df есть колонка history (строка id через пробел) - она и
      используется;
    * только target_df без history: последний по времени товар пользователя -
      target, остальные - история.
    """
    if history_df is not None:
        hist = (history_df.sort_values([user_col, time_col])
                .groupby(user_col, sort=False)[item_col].agg(list))
        users = []
        for user, target in zip(target_df[user_col], target_df[item_col]):
            h = hist.get(user)
            if h:
                users.append((h, target))
        return users

    if history_col in target_df.columns:
        users = []
        for h, target in zip(target_df[history_col], target_df[item_col]):
            if isinstance(h, str):
                h = h.split()
            if h is not None and len(h) > 0:
                users.append((list(h), target))
        return users

    users = []
    df = target_df.sort_values([user_col, time_col])
    for _, items in df.groupby(user_col, sort=False)[item_col]:
        items = items.tolist()
        if len(items) >= 2:
            users.append((items[:-1], items[-1]))
    return users


def popularity_bias(item_ids, history_df, item_col="parent_asin"):
    """log(1 + число взаимодействий) для каждого товара каталога, в порядке item_ids.

    Считать только по истории (train или train+validation), чтобы целевые
    товары оценки не попадали в счётчики.
    """
    counts = history_df[item_col].value_counts()
    return np.log1p(pd.Series(item_ids).map(counts).fillna(0).to_numpy(np.float32))


def _queries(item_ids, eval_users, max_history):
    idx = {iid: i for i, iid in enumerate(item_ids)}
    queries = []
    for hist, target in eval_users:
        if target not in idx:
            continue
        h = [idx[x] for x in hist if x in idx]
        if max_history is not None:
            h = h[-max_history:]
        if h:
            queries.append((h, idx[target]))
    return queries


@torch.no_grad()
def _hits(item_emb, item_ids, eval_users, ks, alphas, item_bias, max_history,
          exclude_history, batch_size, device, desc):
    """Число попаданий в top-k для каждого alpha: score = cos(user, item) + alpha * bias."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32

    emb = torch.as_tensor(np.asarray(item_emb)).to(device=device, dtype=dtype)
    bias = None
    if item_bias is not None:
        bias = torch.as_tensor(np.asarray(item_bias), dtype=torch.float32, device=device)
    n_items, max_k = emb.size(0), max(ks)

    queries = _queries(item_ids, eval_users, max_history)
    hits = torch.zeros(len(alphas), len(ks), dtype=torch.long)
    for s in tqdm(range(0, len(queries), batch_size), desc=desc, unit="batch",
                  disable=desc is None):
        chunk = queries[s:s + batch_size]
        b = len(chunk)

        # среднее эмбеддингов истории через index_add (история разной длины)
        flat = torch.tensor([i for h, _ in chunk for i in h], device=device)
        owner = torch.tensor([r for r, (h, _) in enumerate(chunk) for _ in h], device=device)
        q = torch.zeros(b, emb.size(1), device=device, dtype=torch.float32)
        q.index_add_(0, owner, emb[flat].float())
        q = F.normalize(q, dim=-1).to(dtype)

        cos = (q @ emb.T).float()  # (b, N)
        targets = torch.tensor([t for _, t in chunk], device=device).unsqueeze(1)
        for a, alpha in enumerate(alphas):
            scores = cos if (alpha == 0 or bias is None) else cos + alpha * bias
            if exclude_history:
                scores = scores.clone() if scores is cos else scores
                scores[owner, flat] = float("-inf")
            top = scores.topk(min(max_k, n_items), dim=1).indices
            found = top == targets
            for j, k in enumerate(ks):
                hits[a, j] += found[:, :k].any(dim=1).sum().cpu()
    return hits, len(queries), len(eval_users) - len(queries)


def recall_at_k(item_emb, item_ids, eval_users, ks=(10, 50, 100, 200),
                item_bias=None, alpha=0.0, max_history=None, exclude_history=True,
                batch_size=512, device=None, desc="recall@k"):
    """
    item_emb   - (N, d) нормированные эмбеддинги товаров (numpy или tensor);
    item_ids   - список из N идентификаторов (parent_asin) в том же порядке;
    eval_users - список (список id истории, id target);
    item_bias, alpha - гибрид: score = cos + alpha * item_bias
                 (например item_bias = popularity_bias(...)); alpha=0 - чистый контент;
    max_history - брать только последние n товаров истории (None - все).
    Возвращает dict: recall@k для каждого k и число оценённых пользователей.
    """
    hits, n, skipped = _hits(item_emb, item_ids, eval_users, ks, [alpha], item_bias,
                             max_history, exclude_history, batch_size, device, desc)
    res = {f"recall@{k}": hits[0, j].item() / max(n, 1) for j, k in enumerate(ks)}
    res["n_users"] = n
    res["skipped_users"] = skipped
    return res


def sweep_alpha(item_emb, item_ids, eval_users, item_bias,
                alphas=(0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 10),
                ks=(10, 50, 100, 200), max_users=None, seed=0,
                max_history=None, batch_size=512, device=None, desc="sweep alpha"):
    """recall@k для нескольких alpha за один проход (cos считается один раз на батч).

    Подбирать alpha нужно на validation, а итог считать на test.
    max_users - случайная подвыборка пользователей для скорости.
    Большой alpha ~ чистая популярность (косинус только разбивает ничьи).
    """
    if max_users is not None and len(eval_users) > max_users:
        rng = np.random.default_rng(seed)
        eval_users = [eval_users[i] for i in rng.choice(len(eval_users), max_users, replace=False)]
    hits, n, _ = _hits(item_emb, item_ids, eval_users, ks, list(alphas), item_bias,
                       max_history, True, batch_size, device, desc)
    df = pd.DataFrame(hits.numpy() / max(n, 1), index=pd.Index(alphas, name="alpha"),
                      columns=[f"recall@{k}" for k in ks])
    df.attrs["n_users"] = n
    return df


def evaluate_hybrid(embs, item_ids, val_users, test_users, val_bias, test_bias,
                    max_history=None, alphas=(0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 10),
                    max_users=30000, ks=(10, 50, 100, 200), tag=""):
    """Для каждой модели: чистый контент и гибрид с alpha, подобранным на validation.

    embs - {название: эмбеддинги товаров}. Возвращает (results, sweeps):
    results - {строка таблицы: dict метрик на test}, sweeps - {название: таблица sweep}.
    alpha подбирается отдельно для каждой модели по recall@max(ks) на validation.
    """
    suffix = f" [{tag}]" if tag else ""
    results, sweeps = {}, {}
    for name, emb in embs.items():
        sw = sweep_alpha(emb, item_ids, val_users, val_bias, alphas=alphas, ks=ks,
                         max_users=max_users, max_history=max_history,
                         desc=f"{name}: sweep val")
        best = float(sw[f"recall@{max(ks)}"].idxmax())
        sweeps[name] = sw
        results[f"{name}{suffix}"] = recall_at_k(
            emb, item_ids, test_users, ks=ks, max_history=max_history, desc=f"{name}: test")
        results[f"{name} + pop (a={best}){suffix}"] = recall_at_k(
            emb, item_ids, test_users, ks=ks, item_bias=test_bias, alpha=best,
            max_history=max_history, desc=f"{name}+pop: test")
    return results, sweeps


def compare(results):
    """{название модели: dict из recall_at_k} -> таблица для сравнения."""
    return pd.DataFrame(results).T
