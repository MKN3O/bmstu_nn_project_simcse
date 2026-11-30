"""SimCSE: дообучение BERT-энкодера контрастивной потерей (InfoNCE).

Два режима:
  * unsup  - позитив это тот же текст, прогнанный через модель второй раз
             с другой маской dropout (оригинальный unsupervised SimCSE);
  * pairs  - позитив задан явно: (anchor, positive), например два соседних
             по времени товара из истории одного пользователя.
Остальные примеры батча служат негативами (in-batch negatives).

Экономия видеопамяти (Vega 56, 8 ГБ, GPU одновременно рисует рабочий стол):
  1. жёсткий лимит памяти процесса -> при нехватке будет обычный OOM,
     а не вытеснение в GTT и сброс GPU (ring gfx timeout);
  2. gradient checkpointing -> активации не хранятся для всех 12 слоёв;
  3. fp16 autocast + GradScaler (bf16 на Vega аппаратно не поддерживается).
"""
import os

# Должно быть выставлено до первой аллокации на GPU. Если torch уже
# импортирован и GPU уже использовался, переменная не подействует -
# поэтому то же самое стоит сделать в первой ячейке ноутбука.
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF",
                      "expandable_segments:True,garbage_collection_threshold:0.7")

import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def limit_gpu_memory(fraction=0.8):
    """Ограничить долю VRAM, которую может занять процесс (8 ГБ * 0.75 = 6 ГБ).

    Остальное остаётся композитору/браузеру. При превышении PyTorch бросает
    torch.OutOfMemoryError вместо того, чтобы довести драйвер до сброса GPU.
    """
    if torch.cuda.is_available() and fraction is not None:
        torch.cuda.set_per_process_memory_fraction(fraction)


def mean_pool(last_hidden, mask):
    h = last_hidden.float()  # сумма по 128 токенам в fp16 может терять точность
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)


class Encoder(torch.nn.Module):
    def __init__(self, name, pooling="mean"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(name)
        self.pooling = pooling

    def forward(self, batch):
        h = self.bert(**batch).last_hidden_state
        emb = h[:, 0].float() if self.pooling == "cls" else mean_pool(h, batch["attention_mask"])
        return F.normalize(emb, dim=-1)  # L2-нормировка: скалярное произведение = косинус


def info_nce(a, b, tau, a_ids=None, b_ids=None):
    """a[i] и b[i] - позитивная пара, остальные b[j] - негативы для a[i].

    a_ids, b_ids (опционально) - id товаров. Если один товар встретился в батче
    несколько раз (популярные товары в парах), его копии - ложные негативы:
    для a[i] выбрасываются b[j] (j != i), совпадающие с b[i] или с самим a[i];
    симметрично для обратного направления.
    """
    logits = a @ b.T / tau
    n = a.size(0)
    labels = torch.arange(n, device=a.device)
    logits_ba = logits.T
    if a_ids is not None:
        off_diag = ~torch.eye(n, dtype=torch.bool, device=a.device)
        same_ab = (b_ids[None, :] == b_ids[:, None]) | (b_ids[None, :] == a_ids[:, None])
        same_ba = (a_ids[None, :] == a_ids[:, None]) | (a_ids[None, :] == b_ids[:, None])
        logits = logits.masked_fill(same_ab & off_diag, float("-inf"))
        logits_ba = logits_ba.masked_fill(same_ba & off_diag, float("-inf"))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits_ba, labels)) / 2


def train(
    model_name="bert-base-uncased",
    texts=None,          # список строк -> unsupervised SimCSE
    pairs=None,          # список (anchor, positive) -> обучение на парах
    out_dir="simcse-out",
    max_len=128,
    batch_size=64,
    epochs=1,
    lr=3e-5,
    tau=0.05,
    pooling="mean",
    warmup_ratio=0.05,
    seed=42,
    mem_fraction=0.8,   # доля VRAM для процесса; None - без лимита
    grad_checkpointing=True,
    ckpt_every_n_layers=1,  # 1 - все 12 слоёв; 2/3/4 - каждый n-й: быстрее, но больше памяти
    max_steps=None,      # остановиться раньше конца эпохи (None - полный проход)
    fp16=True,
    log_every=50,
    prefix="",          # добавляется к каждому тексту, например "query: " для e5
):
    assert (texts is None) != (pairs is None), "Передайте либо texts, либо pairs"
    random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = fp16 and dev.type == "cuda"

    limit_gpu_memory(mem_fraction)

    tok = AutoTokenizer.from_pretrained(model_name)
    enc = Encoder(model_name, pooling).to(dev)
    if grad_checkpointing:
        # Нереентерабельный checkpoint сохраняет состояние RNG, поэтому при
        # пересчёте прямого прохода маски dropout совпадают с исходными -
        # для unsup SimCSE это важно.
        kw = {"use_reentrant": False}
        if hasattr(enc.bert, "activation_checkpointing_enable"):   # transformers >= 5.x
            enc.bert.activation_checkpointing_enable(
                activation_checkpointing_kwargs=kw, every_n_layers=ckpt_every_n_layers)
        else:
            enc.bert.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)

    if texts is not None:
        # дубликаты в батче дают ложные негативы, поэтому убираем их
        data = list(dict.fromkeys(texts))
    else:
        data = list(pairs)

    loader = DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True,
                        collate_fn=lambda x: x)
    total = len(loader) * epochs
    if max_steps is not None:
        total = min(total, max_steps)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total * warmup_ratio), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def tokenize(strings):
        strings = [prefix + x for x in strings]
        return tok(strings, padding=True, truncation=True, max_length=max_len,
                   return_tensors="pt").to(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    enc.train()  # dropout включён - в unsup-режиме именно он создаёт позитивные пары
    step = 0
    skipped = 0  # шаги, пропущенные GradScaler из-за inf/nan в fp16-градиентах
    pbar = tqdm(total=total, desc="SimCSE train", unit="step")
    for epoch in range(epochs):
        if step >= total:
            break
        for batch in loader:
            if step >= total:
                break
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                a_ids = b_ids = None
                if texts is not None:
                    # Один проход по [x; x]: у двух копий разные маски dropout.
                    z1, z2 = enc(tokenize(batch + batch)).chunk(2)
                else:
                    n = len(batch)
                    left, right = [p[0] for p in batch], [p[1] for p in batch]
                    z = enc(tokenize(left + right))
                    z1, z2 = z[:n], z[n:]
                    # одинаковый текст = один товар -> маска ложных негативов
                    uid = {t: i for i, t in enumerate(dict.fromkeys(left + right))}
                    a_ids = torch.tensor([uid[t] for t in left], device=dev)
                    b_ids = torch.tensor([uid[t] for t in right], device=dev)

            loss = info_nce(z1.float(), z2.float(), tau, a_ids, b_ids)  # loss всегда в fp32
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # клиппинг должен видеть настоящие градиенты
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)      # пропускает шаг, если в градиентах inf/nan
            scaler.update()
            # GradScaler уменьшает масштаб, только если шаг был пропущен;
            # в этом случае не двигаем и расписание lr.
            if scaler.get_scale() < scale_before:
                skipped += 1
            else:
                sched.step()
            opt.zero_grad(set_to_none=True)

            step += 1
            pbar.update(1)
            if step % log_every == 0 or step == total:
                info = {"loss": f"{loss.item():.4f}", "lr": f"{sched.get_last_lr()[0]:.1e}"}
                if dev.type == "cuda":
                    info["peak_mem"] = f"{torch.cuda.max_memory_allocated() / 2**30:.2f}G"
                if skipped:
                    info["skipped"] = skipped
                pbar.set_postfix(info)
                pbar.write(f"epoch {epoch} step {step}/{total} "
                           + " ".join(f"{k} {v}" for k, v in info.items()))
    pbar.close()

    enc.bert.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    del opt, sched, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return enc, tok


@torch.no_grad()
def encode(enc, tok, texts, max_len=256, batch_size=64, fp16=True, desc="encode", prefix=""):
    """Нормированные эмбеддинги (numpy float32), готовые для FAISS IndexFlatIP.

    prefix - тот же, что при обучении (для e5: "query: ").
    """
    enc.eval()
    dev = next(enc.parameters()).device
    use_amp = fp16 and dev.type == "cuda"
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, unit="batch",
                  disable=desc is None):
        b = tok([prefix + x for x in texts[i:i + batch_size]], padding=True, truncation=True,
                max_length=max_len, return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out.append(enc(b).float().cpu())
    return torch.cat(out).numpy()
