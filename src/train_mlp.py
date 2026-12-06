"""Compact GPU-accelerated PyTorch Tabular ResNet/MLP with categorical embeddings."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from feature_engineering import FeatureTransformer
from utils import (
    compute_class_weights,
    evaluate_predictions,
    log_experiment,
    optimize_probability_multipliers,
    track_resources,
)
from validation import evaluate_shift_segments, get_kfold_splits


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabularResNet(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: list[int], emb_dims: list[int], hidden: int = 256, n_blocks: int = 3, dropout: float = 0.2):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(card, dim) for card, dim in zip(cat_cardinalities, emb_dims)])
        in_dim = n_num + sum(emb_dims)
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, 7))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.in_proj(torch.cat(parts, dim=1))
        h = self.blocks(h)
        return self.head(h)


def _encode_cats_and_scale(
    X_tr_df: pd.DataFrame,
    X_va_df: pd.DataFrame,
    cat_cols: list[str],
    X_te_df: pd.DataFrame | None = None,
):
    num_cols = [c for c in X_tr_df.columns if c not in cat_cols]
    tr_num = X_tr_df[num_cols].to_numpy(dtype=np.float32)
    va_num = X_va_df[num_cols].to_numpy(dtype=np.float32)
    mean = tr_num.mean(axis=0, keepdims=True)
    std = np.maximum(tr_num.std(axis=0, keepdims=True), 1e-6)
    tr_num = np.clip((tr_num - mean) / std, -10.0, 10.0)
    va_num = np.clip((va_num - mean) / std, -10.0, 10.0)

    te_num = None
    if X_te_df is not None:
        te_num = np.clip((X_te_df[num_cols].to_numpy(dtype=np.float32) - mean) / std, -10.0, 10.0)

    # Index 0 reserved for unseen/unknown categories
    tr_cats, va_cats, te_cats, cards = [], [], [], []
    for c in cat_cols:
        uniq = sorted(int(v) for v in X_tr_df[c].astype(np.int32).unique())
        mapping = {v: i + 1 for i, v in enumerate(uniq)}
        cards.append(len(uniq) + 1)
        tr_cats.append(np.array([mapping.get(int(v), 0) for v in X_tr_df[c].to_numpy()], dtype=np.int64))
        va_cats.append(np.array([mapping.get(int(v), 0) for v in X_va_df[c].to_numpy()], dtype=np.int64))
        if X_te_df is not None:
            te_cats.append(np.array([mapping.get(int(v), 0) for v in X_te_df[c].to_numpy()], dtype=np.int64))

    tr_cat = np.stack(tr_cats, axis=1)
    va_cat = np.stack(va_cats, axis=1)
    te_cat = np.stack(te_cats, axis=1) if X_te_df is not None else None
    return tr_num, tr_cat, va_num, va_cat, te_num, te_cat, cards


def _fit_one_fold(
    tr_num: np.ndarray,
    tr_cat: np.ndarray,
    y_tr: np.ndarray,
    va_num: np.ndarray,
    va_cat: np.ndarray,
    y_va: np.ndarray,
    cards: list[int],
    *,
    alpha: float,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden: int,
    n_blocks: int,
    dropout: float,
    seed: int,
    te_num: np.ndarray | None = None,
    te_cat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    emb_dims = [min(16, max(4, (c + 1) // 2)) for c in cards]
    model = TabularResNet(tr_num.shape[1], cards, emb_dims, hidden=hidden, n_blocks=n_blocks, dropout=dropout).to(device)

    cw = compute_class_weights(y_tr, alpha=alpha)
    weight_tensor = torch.tensor([cw[c] for c in range(7)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    tr_ds = TensorDataset(torch.from_numpy(tr_num), torch.from_numpy(tr_cat), torch.from_numpy(y_tr.astype(np.int64)))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    va_num_t = torch.from_numpy(va_num).to(device)
    va_cat_t = torch.from_numpy(va_cat).to(device)

    best_f1 = -1.0
    best_probs = None
    best_state = None
    patience = 10
    stale = 0

    for epoch in range(epochs):
        model.train()
        for xb_num, xb_cat, yb in tr_loader:
            xb_num, xb_cat, yb = xb_num.to(device), xb_cat.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb_num, xb_cat)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs_list = []
            for start in range(0, len(va_num_t), 4096):
                logits = model(va_num_t[start : start + 4096], va_cat_t[start : start + 4096])
                va_probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
            va_probs = np.vstack(va_probs_list)

        from sklearn.metrics import f1_score
        cur_f1 = float(f1_score(y_va, np.argmax(va_probs, axis=1), average="macro"))
        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_probs = va_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    te_probs = None
    if te_num is not None and te_cat is not None and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        te_num_t = torch.from_numpy(te_num)
        te_cat_t = torch.from_numpy(te_cat)
        preds_list = []
        with torch.no_grad():
            for start in range(0, len(te_num_t), 4096):
                logits = model(te_num_t[start : start + 4096].to(device), te_cat_t[start : start + 4096].to(device))
                preds_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        te_probs = np.vstack(preds_list)

    del model
    torch.cuda.empty_cache()
    return best_probs, te_probs, best_f1


def train_mlp_kfold(
    exp_id: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    adv_prob: np.ndarray,
    *,
    n_splits: int = 5,
    feature_set: str = "fe_v1",
    alpha: float = 0.25,
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 2e-3,
    hidden: int = 256,
    n_blocks: int = 3,
    dropout: float = 0.2,
    models_dir: Path,
    log_path: Path,
    seed: int = 42,
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    splits = get_kfold_splits(y, n_splits=n_splits, seed=seed)
    oof_probs = np.zeros((len(train_df), 7), dtype=np.float64)
    test_probs = np.zeros((len(test_df), 7), dtype=np.float64)

    with track_resources() as res:
        for fold, (tr_idx, va_idx) in enumerate(splits):
            ft = FeatureTransformer(feature_set=feature_set, use_group_stats=False, use_target_enc=False)
            X_tr_raw = ft.fit_transform_train(train_df.iloc[tr_idx], y[tr_idx], seed=seed + fold)
            X_va_raw = ft.transform(train_df.iloc[va_idx])
            X_te_raw = ft.transform(test_df)

            tr_num, tr_cat, va_num, va_cat, te_num, te_cat, cards = _encode_cats_and_scale(
                X_tr_raw, X_va_raw, ft.cat_cols_, X_te_raw
            )
            va_probs, te_probs, _ = _fit_one_fold(
                tr_num,
                tr_cat,
                y[tr_idx],
                va_num,
                va_cat,
                y[va_idx],
                cards,
                alpha=alpha,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                hidden=hidden,
                n_blocks=n_blocks,
                dropout=dropout,
                seed=seed + fold,
                te_num=te_num,
                te_cat=te_cat,
            )
            oof_probs[va_idx] = va_probs
            test_probs += te_probs / float(n_splits)
            gc.collect()

    oof_preds = np.argmax(oof_probs, axis=1)
    metrics = evaluate_predictions(y, oof_preds)
    shift_m = evaluate_shift_segments(y, oof_preds, adv_prob)

    nested_preds = np.zeros(len(y), dtype=np.int32)
    for fold, (tr_idx, va_idx) in enumerate(splits):
        w_fold, _ = optimize_probability_multipliers(oof_probs[tr_idx], y[tr_idx], seed=seed + fold)
        nested_preds[va_idx] = np.argmax(oof_probs[va_idx] * w_fold[None, :], axis=1)
    nested_metrics = evaluate_predictions(y, nested_preds)

    np.save(models_dir / f"{exp_id}_oof.npy", oof_probs.astype(np.float32))
    np.save(models_dir / f"{exp_id}_test.npy", test_probs.astype(np.float32))

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log_experiment(
        log_path,
        experiment_id=exp_id,
        model=f"PyTorch-TabularResNet-{torch.__version__}",
        parameters={"epochs": epochs, "batch_size": batch_size, "lr": lr, "hidden": hidden, "n_blocks": n_blocks, "dropout": dropout},
        features=feature_set,
        categorical_handling="learned embeddings + unknown idx 0",
        class_weights=f"alpha={alpha}",
        validation_method=f"{n_splits}-fold StratifiedKFold (seed={seed})",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=f"RTX4060-CUDA ({dev_name})",
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"nested_mult_f1={nested_metrics['macro_f1']}, iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}",
    )
    return {
        "exp_id": exp_id,
        "metrics": metrics,
        "nested_mult_metrics": nested_metrics,
        "shift_metrics": shift_m,
        "resources": res,
    }
