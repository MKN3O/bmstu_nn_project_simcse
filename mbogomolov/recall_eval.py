"""Recall@k для отбора кандидатов по эмбеддингам товаров.

Протокол (leave-last-out): для каждого пользователя есть история товаров и
скрытый следующий товар (target). Запрос - среднее нормированных эмбеддингов
товаров истории; ищем top-k ближайших по косинусу среди всех товаров,
исключая уже виденные. Recall@k - доля пользователей, у которых target попал
в top-k (у каждого пользователя один target, поэтому это то же, что HitRate@k).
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


@torch.no_grad()
def recall_at_k(item_emb, item_ids, eval_users, ks=(10, 50, 100, 200),
                max_history=None, exclude_history=True, batch_size=512,
                device=None, desc="recall@k"):
    """
    item_emb   - (N, d) нормированные эмбеддинги товаров (numpy или tensor);
    item_ids   - список из N идентификаторов (parent_asin) в том же порядке;
    eval_users - список (список id истории, id target);
    max_history - брать только последние n товаров истории (None - все).
    Возвращает dict: recall@k для каждого k и число оценённых пользователей.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32

    idx = {iid: i for i, iid in enumerate(item_ids)}
    emb = torch.as_tensor(np.asarray(item_emb)).to(device=device, dtype=dtype)
    n_items = emb.size(0)
    max_k = max(ks)

    # оставляем только пользователей, чей target и хотя бы часть истории есть в каталоге
    queries = []
    for hist, target in eval_users:
        if target not in idx:
            continue
        h = [idx[x] for x in hist if x in idx]
        if max_history is not None:
            h = h[-max_history:]
        if h:
            queries.append((h, idx[target]))
    skipped = len(eval_users) - len(queries)

    hits = torch.zeros(len(ks), dtype=torch.long)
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

        scores = (q @ emb.T).float()  # (b, N)
        if exclude_history:
            scores[owner, flat] = float("-inf")
        top = scores.topk(min(max_k, n_items), dim=1).indices
        targets = torch.tensor([t for _, t in chunk], device=device).unsqueeze(1)
        found = top == targets
        for j, k in enumerate(ks):
            hits[j] += found[:, :k].any(dim=1).sum().cpu()

    n = max(len(queries), 1)
    res = {f"recall@{k}": hits[j].item() / n for j, k in enumerate(ks)}
    res["n_users"] = len(queries)
    res["skipped_users"] = skipped
    return res


def compare(results):
    """{название модели: dict из recall_at_k} -> таблица для сравнения."""
    return pd.DataFrame(results).T
