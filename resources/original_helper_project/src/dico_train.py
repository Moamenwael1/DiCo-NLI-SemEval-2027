"""Fine-tuning (BERT / DeBERTa) for DiCo-NLI Track 1, with optional consistency-aware loss.

Needs torch + transformers (preinstalled on Google Colab). NOT executed in the authoring sandbox
(no torch / GPU there): treat as "prepared, not executed" until you run the notebooks.

Controlled-experiment design
----------------------------
Every run, with or without the consistency loss, uses the SAME pair-aware batches, the same model,
data split, seed and hyper-parameters. The ONLY difference between the "ce" run and a "cons" run is the
weight `lam` of the consistency term (lam = 0 means plain cross-entropy).

Loss (explained again in the notebooks)
---------------------------------------
For a batch of rows with gold labels y and logits z:
    CE      = mean over rows of  -log softmax(z)[y]                       (standard classification loss)
    CONS    = mean over reversible pairs (x, x_rev) in the batch of
              0.5 * [ KL(P_x || Rev(P_xrev)) + KL(Rev(P_xrev) || P_x) ]
    LOSS    = CE + lam * CONS
where P_x is the model's distribution over the THREE reversible labels only (the 3 logits of
EQUIVALENCE / FORWARD / BACKWARD, re-normalised with a softmax) and Rev swaps the FORWARD and BACKWARD
entries (EQUIVALENCE stays). NEGATIVE_OTHER is never mapped to anything: its logit is simply not part
of CONS, and only gold-reversible pairs are used. CE alone still pushes NEGATIVE_OTHER mass down for them.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from dico_data import (ID2LABEL, LABEL2ID, LABELS, REV_COLS, REV_PERM, build_units, derive_reference,
                       flatten, grouped_split, leakage_report, load_participant)
from dico_scoring import flat_scores, official_score, selection_value, write_predictions


# ---- configuration ----------------------------------------------------------------------------
@dataclass
class RunConfig:
    model_name: str = "bert-base-uncased"
    model_tag: str = "bert"            # folder name under outputs/
    lam: float = 0.0                   # consistency-loss weight; 0.0 = plain cross-entropy baseline
    seed: int = 42
    max_len: int = 32                  # phrases are ~3 words, 32 sub-word tokens is plenty
    epochs: int = 8
    batch_units: int = 16              # units per batch; a unit = 1 NEGATIVE_OTHER row or 2 reversed rows
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    patience: int = 3                  # stop if the selection metric did not improve for this many epochs
    selection: str = "internal_val"    # "internal_val": pick epoch on a pair-grouped slice of TRAIN (dev untouched)
                                       # "dev": pick epoch on the official dev set (dev scores then optimistic)
    selection_metric: str = "weighted_f1"   # weighted_f1 | soft_cons | hard_cons | mean3
    val_frac: float = 0.10
    val_seed: int = 13                 # fixed so every run/seed uses the same validation split
    amp: bool = True                   # mixed precision on GPU
    class_weighted: bool = False       # inverse-frequency class weights in CE (off by default)
    save_model: bool = False
    smoke_test: bool = False           # tiny/fast run to check that everything works
    out_root: str = "outputs"

    @property
    def experiment(self):
        return "ce" if self.lam == 0 else f"cons_lam{self.lam:g}"


# ---- reproducibility --------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---- data -> tensors --------------------------------------------------------------------------
def encode_df(tokenizer, df, max_len):
    """Tokenise once as a sentence PAIR: [CLS] text1 [SEP] text2 [SEP]. Truncation is applied here;
    padding is done per batch. Returns (features, n_truncated)."""
    enc = tokenizer(list(df.text1), list(df.text2), truncation=True, max_length=max_len)
    full = tokenizer(list(df.text1), list(df.text2), truncation=False)
    n_trunc = sum(len(a) > max_len for a in full["input_ids"])
    keys = list(enc.keys())
    return [{k: enc[k][i] for k in keys} for i in range(len(df))], n_trunc


class UnitDataset(Dataset):
    """Each item is one unit = a tuple of (features, label) rows."""

    def __init__(self, feats, labels, units):
        self.feats, self.labels, self.units = feats, labels, units

    def __len__(self):
        return len(self.units)

    def __getitem__(self, i):
        return [(self.feats[p], self.labels[p]) for p in self.units[i]]


def make_collate(tokenizer):
    def collate(batch_units):
        rows, pair_idx = [], []
        for unit in batch_units:
            start = len(rows)
            rows.extend(unit)
            if len(unit) == 2:                     # both directions of a reversible pair
                pair_idx.append((start, start + 1))
        batch = tokenizer.pad([r[0] for r in rows], padding=True, return_tensors="pt")
        batch["labels"] = torch.tensor([r[1] for r in rows], dtype=torch.long)
        batch["pair_idx"] = torch.tensor(pair_idx, dtype=torch.long).reshape(-1, 2)
        return batch
    return collate


MODEL_KEYS_EXCLUDED = ("labels", "pair_idx")


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def model_inputs(batch):
    return {k: v for k, v in batch.items() if k not in MODEL_KEYS_EXCLUDED}


# ---- the consistency loss ---------------------------------------------------------------------
def consistency_loss(logits, pair_idx):
    """Symmetric KL between P(x) and Rev(P(x_rev)) over the 3 reversible labels.

    logits   : (n_rows, 4) raw scores, columns in the official LABELS order.
    pair_idx : (n_pairs, 2) row positions of the two directions of each reversible pair.
    Returns a scalar (0 if the batch has no reversible pair).
    """
    if pair_idx.numel() == 0:
        return logits.sum() * 0.0
    cols = torch.tensor(REV_COLS, device=logits.device)
    perm = torch.tensor(REV_PERM, device=logits.device)
    la = F.log_softmax(logits[pair_idx[:, 0]][:, cols], dim=-1)           # log P(x)            (n_pairs, 3)
    lb = F.log_softmax(logits[pair_idx[:, 1]][:, cols], dim=-1)[:, perm]  # log Rev(P(x_rev)): swap FORWARD<->BACKWARD
    pa, pb = la.exp(), lb.exp()
    kl_ab = (pa * (la - lb)).sum(-1)
    kl_ba = (pb * (lb - la)).sum(-1)
    return (0.5 * (kl_ab + kl_ba)).mean()


# ---- evaluation helpers -----------------------------------------------------------------------
@torch.no_grad()
def predict_logits(model, loader, device, amp_ctx):
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        batch = to_device(batch, device)
        with amp_ctx():
            logits = model(**model_inputs(batch)).logits
        all_logits.append(logits.float().cpu())
        all_labels.append(batch["labels"].cpu())
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    return logits, F.cross_entropy(logits, labels).item()


def score_logits(logits, instance_ids, reference_csv, tmp_dir):
    """argmax -> label strings -> prediction CSV (official format) -> OFFICIAL scorer."""
    labels = [ID2LABEL[i] for i in logits.argmax(-1).tolist()]
    path = os.path.join(tmp_dir, "tmp_predictions.csv")
    write_predictions(instance_ids, labels, path)
    return official_score(reference_csv, path), labels


def _row_loader(tokenizer, feats, labels, rows, batch_size=128):
    ds = UnitDataset(feats, labels, [(p,) for p in rows])
    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tokenizer))


# ---- main entry point -------------------------------------------------------------------------
def run_experiment(cfg: RunConfig, data: dict, verbose=True):
    """Train one (model, experiment, seed) and write everything under
    <out_root>/<model_tag>/<experiment>/seed<seed>/ . Returns the summary dict.

    data: dict with paths: train_participant, dev_participant, dev_reference, dev_template.
    """
    t_start = time.time()
    if cfg.smoke_test:
        cfg = replace(cfg, epochs=1, out_root=cfg.out_root + "_smoke")   # copy: never mutate the caller's config
    run_dir = os.path.join(cfg.out_root, cfg.model_tag, cfg.experiment, f"seed{cfg.seed}")
    os.makedirs(run_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.amp and device.type == "cuda")
    bf16 = use_amp and torch.cuda.get_device_capability()[0] >= 8      # T4 (7.5) -> fp16, A100/L4 -> bf16
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and not bf16)
    amp_ctx = lambda: torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp)

    # data (participant files only) --------------------------------------------------------------
    train_df = load_participant(data["train_participant"])
    dev_df = load_participant(data["dev_participant"])
    template_ids = pd.read_csv(data["dev_template"], dtype=str, keep_default_na=False).instance_id.tolist()
    assert dev_df.instance_id.tolist() == template_ids, "dev rows must be in submission-template order"
    units = build_units(train_df)
    if cfg.selection == "internal_val":
        train_units, val_units = grouped_split(units, cfg.val_frac, cfg.val_seed)
        assert val_units, "validation split is empty: increase val_frac or use selection='dev'"
        assert not ({train_df.pair_id.iloc[p] for p in flatten(train_units)}
                    & {train_df.pair_id.iloc[p] for p in flatten(val_units)}), "pair_id leaked into validation"
    elif cfg.selection == "dev":
        train_units, val_units = units, []
    else:
        raise ValueError("selection must be 'internal_val' or 'dev'")
    if cfg.smoke_test:
        train_units = train_units[:96]
    val_rows = flatten(val_units)
    if val_units:
        val_ref_path = os.path.join(run_dir, "val_reference_derived_from_train.csv")
        derive_reference(train_df, val_units).to_csv(val_ref_path, index=False)

    set_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tr_feats, n_trunc_tr = encode_df(tokenizer, train_df, cfg.max_len)
    dv_feats, n_trunc_dv = encode_df(tokenizer, dev_df, cfg.max_len)
    tr_labels = [LABEL2ID[l] for l in train_df.label]
    dv_labels = [LABEL2ID[l] for l in dev_df.label]   # dev labels are used for EVALUATION only, never for gradients

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(UnitDataset(tr_feats, tr_labels, train_units), batch_size=cfg.batch_units,
                              shuffle=True, collate_fn=make_collate(tokenizer), generator=gen)
    val_loader = _row_loader(tokenizer, tr_feats, tr_labels, val_rows) if val_rows else None
    dev_loader = _row_loader(tokenizer, dv_feats, dv_labels, list(range(len(dev_df))))

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    # Newer transformers may load weights in the checkpoint's stored dtype (fp16). Master weights MUST be fp32:
    # mixed precision (autocast) handles the half-precision math, and GradScaler refuses fp16 gradients.
    model = model.float().to(device)
    assert next(model.parameters()).dtype == torch.float32
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)

    class_w = None
    if cfg.class_weighted:
        counts = np.bincount([tr_labels[p] for p in flatten(train_units)], minlength=len(LABELS)).astype(float).clip(min=1)
        class_w = torch.tensor(counts.sum() / (len(LABELS) * counts), dtype=torch.float, device=device)

    # training loop ------------------------------------------------------------------------------
    log, best, best_state, bad_epochs = [], None, None, 0
    train_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "ce": 0.0, "cons": 0.0}
        for batch in train_loader:
            batch = to_device(batch, device)
            with amp_ctx():
                logits = model(**model_inputs(batch)).logits
            logits = logits.float()                       # loss math in float32
            ce = F.cross_entropy(logits, batch["labels"], weight=class_w)
            cons = consistency_loss(logits, batch["pair_idx"])   # also logged when lam = 0 (no effect on training)
            loss = ce + cfg.lam * cons
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            sums["loss"] += loss.item(); sums["ce"] += ce.item(); sums["cons"] += cons.item()
        n = len(train_loader)
        row = {"epoch": epoch, "train_loss": sums["loss"] / n, "train_ce": sums["ce"] / n,
               "train_cons": sums["cons"] / n}

        with tempfile.TemporaryDirectory() as tmp:
            if val_loader is not None:
                lg, vloss = predict_logits(model, val_loader, device, amp_ctx)
                vs = flat_scores(score_logits(lg, train_df.instance_id.iloc[val_rows].tolist(), val_ref_path, tmp)[0])
                row.update({"val_loss": vloss, **{f"val_{k}": v for k, v in vs.items()}})
            lg, dloss = predict_logits(model, dev_loader, device, amp_ctx)
            ds = flat_scores(score_logits(lg, template_ids, data["dev_reference"], tmp)[0])
            row.update({"dev_loss": dloss, **{f"dev_{k}": v for k, v in ds.items()}})
        sel_scores = vs if cfg.selection == "internal_val" else ds
        row["selection_value"] = selection_value(sel_scores, cfg.selection_metric)
        row["elapsed_sec"] = time.time() - train_start
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(run_dir, "log.csv"), index=False)
        if verbose:
            print(f"[{cfg.model_tag}/{cfg.experiment}/seed{cfg.seed}] epoch {epoch}: "
                  f"train_loss={row['train_loss']:.4f} (ce={row['train_ce']:.4f}, cons={row['train_cons']:.4f}) "
                  + (f"val_loss={row['val_loss']:.4f} " if val_loader is not None else "")
                  + f"sel({cfg.selection},{cfg.selection_metric})={row['selection_value']:.4f}")

        if best is None or row["selection_value"] > best["selection_value"]:
            best, bad_epochs = dict(row), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                if verbose:
                    print("early stopping")
                break
    train_time = time.time() - train_start

    # final dev predictions with the best epoch --------------------------------------------------
    model.load_state_dict(best_state)
    lg, _ = predict_logits(model, dev_loader, device, amp_ctx)
    probs = torch.softmax(lg, -1).numpy()
    pred_path = os.path.join(run_dir, "dev_predictions.csv")
    labels = [ID2LABEL[i] for i in lg.argmax(-1).tolist()]
    write_predictions(template_ids, labels, pred_path)                     # official format: instance_id,label
    pd.DataFrame(probs, columns=[f"p_{l}" for l in LABELS]).assign(instance_id=template_ids) \
        .to_csv(os.path.join(run_dir, "dev_probabilities.csv"), index=False)
    report = official_score(data["dev_reference"], pred_path, output_dir=run_dir)   # writes scores.json/.txt
    final = flat_scores(report)

    if cfg.save_model:
        model.save_pretrained(os.path.join(run_dir, "model"))
        tokenizer.save_pretrained(os.path.join(run_dir, "model"))

    summary = {
        "model_tag": cfg.model_tag, "model_name": cfg.model_name, "experiment": cfg.experiment,
        "lam": cfg.lam, "seed": cfg.seed, "best_epoch": best["epoch"],
        "epochs_run": len(log), "train_time_sec": train_time, "total_time_sec": time.time() - t_start,
        "selection": cfg.selection, "selection_metric": cfg.selection_metric,
        "dev_used_for_selection": cfg.selection == "dev",
        "best_selection_value": best["selection_value"],
        "n_train_rows": len(flatten(train_units)), "n_val_rows": len(val_rows),
        "n_truncated_train": n_trunc_tr, "n_truncated_dev": n_trunc_dv,
        "dev_scores": final, "smoke_test": cfg.smoke_test,
        "config": asdict(cfg), "leakage_report": leakage_report(train_df, dev_df),
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp": ("bf16" if bf16 else "fp16") if use_amp else "off",
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    del model, optimizer, best_state
    torch.cuda.empty_cache()
    return summary
