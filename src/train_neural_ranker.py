"""Model B: End-to-end FP32 Multi-Head Pairwise Transformer Ranker + Val Ensemble Fit.

Designed for GTX 1050 Ti (4 GB VRAM, Pascal sm_61):
- Strictly FP32 (no bf16, no fp16)
- Gradient checkpointing enabled
- Dynamic padding up to max_length=320
- batch_size=4 pairs (8 texts), grad_accum=8
- Hybrid loss: 0.6 * BradleyTerryPairwiseLoss + 0.4 * MultiHeadSmoothL1Loss
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    DEFAULT_COMPOSITE_WEIGHTS,
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    compute_pairwise_metrics,
    compute_spearman_metrics,
    load_json,
    map_pair_indices_to_positions,
    save_json,
)
from features import (
    FEATURE_NAMES,
    apply_standardizer,
    extract_features_matrix,
    fit_standardizer,
)


class ScriptPairDataset(Dataset):
    def __init__(
        self,
        pos_a: np.ndarray,
        pos_b: np.ndarray,
    ) -> None:
        self.pos_a = pos_a
        self.pos_b = pos_b

    def __len__(self) -> int:
        return len(self.pos_a)

    def __getitem__(self, idx: int) -> tuple[int, int]:
        return int(self.pos_a[idx]), int(self.pos_b[idx])


class LengthBucketBatchSampler:
    """Groups pairs into randomized batches of similar max sequence length to avoid padding waste."""

    def __init__(
        self,
        pair_max_lens: np.ndarray,
        batch_size: int,
        seed: int = 42,
        pool_mult: int = 64,
    ) -> None:
        self.pair_max_lens = pair_max_lens
        self.batch_size = batch_size
        self.seed = seed
        self.pool_mult = pool_mult
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        n = len(self.pair_max_lens)
        perm = rng.permutation(n)
        pool_size = self.batch_size * self.pool_mult
        batches = []
        for s in range(0, n, pool_size):
            pool = perm[s : s + pool_size]
            pool_sorted = pool[np.argsort(self.pair_max_lens[pool], kind="mergesort")]
            for b in range(0, len(pool_sorted), self.batch_size):
                chunk = pool_sorted[b : b + self.batch_size]
                if len(chunk) == self.batch_size:
                    batches.append(chunk.tolist())
        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return len(self.pair_max_lens) // self.batch_size


class NeuralMultiHeadRanker(nn.Module):
    """Transformer encoder + standardized text features -> 5-head bounded [0, 1] scores."""

    def __init__(
        self,
        model_name: str,
        num_text_features: int,
        hidden_proj: int = 256,
        dropout: float = 0.15,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        if hasattr(self.config, "use_cache"):
            self.config.use_cache = False
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.encoder.gradient_checkpointing_enable()

        enc_dim = int(self.config.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(enc_dim + num_text_features, hidden_proj),
            nn.LayerNorm(hidden_proj),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_proj, len(HEAD_NAMES)),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
        combined = torch.cat([pooled, text_features], dim=-1)
        return torch.sigmoid(self.head(combined))


@torch.no_grad()
def predict_scripts(
    model: NeuralMultiHeadRanker,
    tokenizer,
    texts: list[str],
    std_feats: np.ndarray,
    device: torch.device,
    max_length: int = 320,
    batch_size: int = 16,
) -> np.ndarray:
    """Predict (N, 5) head scores for a list of scripts in FP32."""
    model.eval()
    preds = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        feats = torch.from_numpy(std_feats[start : start + batch_size]).to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask, text_features=feats)
        preds.append(out.cpu().numpy())
    return np.vstack(preds).astype(np.float32)


def evaluate_split(
    scripts_df: pd.DataFrame,
    split_indices: np.ndarray,
    head_preds_split: np.ndarray,
    pairs_df: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate predictions computed only on `split_indices` (global row positions)."""
    pos_to_local = {int(g): i for i, g in enumerate(split_indices)}
    y_true = scripts_df.iloc[split_indices][list(TARGET_COLS)].to_numpy(dtype=np.float32)
    comp_true = (
        scripts_df.iloc[split_indices]["y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(y_true)
    )
    comp_pred = compute_composite_np(head_preds_split)
    spearman = compute_spearman_metrics(y_true, head_preds_split, comp_true, comp_pred)

    pos_a_global, pos_b_global = map_pair_indices_to_positions(scripts_df, pairs_df)
    loc_a = np.asarray([pos_to_local[int(x)] for x in pos_a_global], dtype=np.int64)
    loc_b = np.asarray([pos_to_local[int(x)] for x in pos_b_global], dtype=np.int64)
    pair_types = (
        pairs_df["pair_type"].to_numpy() if "pair_type" in pairs_df.columns else None
    )
    pw = compute_pairwise_metrics(
        comp_true[loc_a],
        comp_true[loc_b],
        comp_pred[loc_a],
        comp_pred[loc_b],
        pair_types=pair_types,
    )
    return {**pw, **spearman}


def sample_balanced_pairs(
    pairs_df: pd.DataFrame, max_pairs: int, seed: int
) -> pd.DataFrame:
    """Subsample pairs while preserving same_topic / cross_topic proportions."""
    if len(pairs_df) <= max_pairs:
        return pairs_df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if "pair_type" in pairs_df.columns:
        parts = []
        for _, grp in pairs_df.groupby("pair_type", sort=True):
            n_take = max(1, int(round(max_pairs * len(grp) / len(pairs_df))))
            n_take = min(n_take, len(grp))
            idx = rng.choice(len(grp), size=n_take, replace=False)
            parts.append(grp.iloc[idx])
        sampled = pd.concat(parts, ignore_index=True)
        if len(sampled) > max_pairs:
            sampled = sampled.sample(n=max_pairs, random_state=seed).reset_index(drop=True)
        return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    idx = rng.choice(len(pairs_df), size=max_pairs, replace=False)
    return pairs_df.iloc[idx].reset_index(drop=True)


def fit_val_ensemble(
    scripts_df: pd.DataFrame,
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    pairs_val: pd.DataFrame,
    pairs_test: pd.DataFrame,
    models_dir: Path,
    model_b_val_heads: np.ndarray,
    model_b_test_heads: np.ndarray,
) -> dict:
    """Fit ensemble blending weights on validation set only, then evaluate on val & test."""
    lgbm_dir = models_dir / "model_a_lgbm"
    mlp_dir = models_dir / "model_a_bge_mlp"

    lgbm_val_heads = np.load(lgbm_dir / "val_head_preds.npy").astype(np.float32)
    lgbm_test_heads = np.load(lgbm_dir / "test_head_preds.npy").astype(np.float32)
    lgbm_val_rk = np.load(lgbm_dir / "val_ranker_preds.npy").astype(np.float32)
    lgbm_test_rk = np.load(lgbm_dir / "test_ranker_preds.npy").astype(np.float32)

    mlp_val_heads = np.load(mlp_dir / "val_head_preds.npy").astype(np.float32)
    mlp_test_heads = np.load(mlp_dir / "test_head_preds.npy").astype(np.float32)

    # Normalize lgbm_ranker scores to [0, 1] via val min/max (or z-score -> sigmoid)
    rk_mean = float(np.mean(lgbm_val_rk))
    rk_std = float(max(1e-6, np.std(lgbm_val_rk)))
    rk_val_norm = 1.0 / (1.0 + np.exp(-np.clip((lgbm_val_rk - rk_mean) / rk_std, -8.0, 8.0)))
    rk_test_norm = 1.0 / (1.0 + np.exp(-np.clip((lgbm_test_rk - rk_mean) / rk_std, -8.0, 8.0)))

    # Per-model composite scores
    comp_val = {
        "lgbm_reg": compute_composite_np(lgbm_val_heads),
        "lgbm_ranker": rk_val_norm.astype(np.float32),
        "bge_mlp": compute_composite_np(mlp_val_heads),
        "transformer": compute_composite_np(model_b_val_heads),
    }
    comp_test = {
        "lgbm_reg": compute_composite_np(lgbm_test_heads),
        "lgbm_ranker": rk_test_norm.astype(np.float32),
        "bge_mlp": compute_composite_np(mlp_test_heads),
        "transformer": compute_composite_np(model_b_test_heads),
    }

    # Build val pairwise logistic objective on the 4 normalized composite signals
    val_map = {int(g): i for i, g in enumerate(val_indices)}
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    la_v = np.asarray([val_map[int(x)] for x in pa_v], dtype=np.int64)
    lb_v = np.asarray([val_map[int(x)] for x in pb_v], dtype=np.int64)
    y_comp_all = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    ya_v = y_comp_all[pa_v]
    yb_v = y_comp_all[pb_v]
    valid_v = ya_v != yb_v
    target_v = (ya_v[valid_v] > yb_v[valid_v]).astype(np.float64)

    names = ["lgbm_reg", "lgbm_ranker", "bge_mlp", "transformer"]
    diffs_v = np.stack(
        [comp_val[n][la_v[valid_v]] - comp_val[n][lb_v[valid_v]] for n in names],
        axis=1,
    ).astype(np.float64)

    def _loss(logits_w: np.ndarray) -> float:
        # Softmax weights >= 0 summing to 1, plus scale alpha > 0
        w_raw = np.exp(logits_w[:4] - np.max(logits_w[:4]))
        w = w_raw / np.sum(w_raw)
        alpha = np.exp(logits_w[4])
        z = np.clip(alpha * (diffs_v @ w), -20.0, 20.0)
        # Binary cross entropy + tiny L2 prior toward uniform
        bce = np.mean(np.logaddexp(0.0, z) - target_v * z)
        reg = 1e-3 * float(np.sum((w - 0.25) ** 2))
        return float(bce + reg)

    res = minimize(_loss, x0=np.array([0.0, 0.0, 0.0, 0.5, 1.5]), method="BFGS")
    w_raw = np.exp(res.x[:4] - np.max(res.x[:4]))
    w_opt = (w_raw / np.sum(w_raw)).astype(np.float64)
    model_weights = {n: round(float(v), 6) for n, v in zip(names, w_opt)}

    # Also fit 3-way head blend weights (excluding scalar lgbm_ranker) proportionally
    head_sum = model_weights["lgbm_reg"] + model_weights["bge_mlp"] + model_weights["transformer"]
    if head_sum <= 1e-8:
        head_blend = {"lgbm_reg": 0.25, "bge_mlp": 0.25, "transformer": 0.50}
    else:
        head_blend = {
            "lgbm_reg": round(model_weights["lgbm_reg"] / head_sum, 6),
            "bge_mlp": round(model_weights["bge_mlp"] / head_sum, 6),
            "transformer": round(model_weights["transformer"] / head_sum, 6),
        }

    ens_val_heads = (
        head_blend["lgbm_reg"] * lgbm_val_heads
        + head_blend["bge_mlp"] * mlp_val_heads
        + head_blend["transformer"] * model_b_val_heads
    ).astype(np.float32)
    ens_test_heads = (
        head_blend["lgbm_reg"] * lgbm_test_heads
        + head_blend["bge_mlp"] * mlp_test_heads
        + head_blend["transformer"] * model_b_test_heads
    ).astype(np.float32)

    ens_val_comp = sum(model_weights[n] * comp_val[n] for n in names).astype(np.float32)
    ens_test_comp = sum(model_weights[n] * comp_test[n] for n in names).astype(np.float32)

    def _eval_comp(indices: np.ndarray, head_p: np.ndarray, comp_p: np.ndarray, p_df: pd.DataFrame):
        idx_map = {int(g): i for i, g in enumerate(indices)}
        y_t = scripts_df.iloc[indices][list(TARGET_COLS)].to_numpy(dtype=np.float32)
        c_t = scripts_df.iloc[indices]["y_composite"].to_numpy(dtype=np.float32)
        sp = compute_spearman_metrics(y_t, head_p, c_t, comp_p)
        pa, pb = map_pair_indices_to_positions(scripts_df, p_df)
        la = np.asarray([idx_map[int(x)] for x in pa], dtype=np.int64)
        lb = np.asarray([idx_map[int(x)] for x in pb], dtype=np.int64)
        pt = p_df["pair_type"].to_numpy() if "pair_type" in p_df.columns else None
        pw = compute_pairwise_metrics(c_t[la], c_t[lb], comp_p[la], comp_p[lb], pair_types=pt)
        return {**pw, **sp}

    config = {
        "model_weights": model_weights,
        "head_blend_weights": head_blend,
        "lgbm_ranker_norm": {"mean": rk_mean, "std": rk_std},
        "default_composite_weights": DEFAULT_COMPOSITE_WEIGHTS,
        "val_metrics": _eval_comp(val_indices, ens_val_heads, ens_val_comp, pairs_val),
        "test_metrics": _eval_comp(test_indices, ens_test_heads, ens_test_comp, pairs_test),
    }
    save_json(models_dir / "ensemble_config.json", config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model B (FP32 Pairwise Transformer).")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/home/cedricjoel2/virality-s1/data/processed"),
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=Path("/home/cedricjoel2/virality-s1/models"),
    )
    parser.add_argument("--model_name", type=str, default="microsoft/deberta-v3-small")
    parser.add_argument("--max_length", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max_train_pairs", type=int, default=75000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--eval_every_opt_steps", type=int, default=200)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min_stop_opt_steps", type=int, default=600)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--smoke_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for train_neural_ranker.py")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    scripts_df = pd.read_parquet(args.data_dir / "tiktok_scripts.parquet")
    pairs_train_full = pd.read_parquet(args.data_dir / "pairs_train.parquet")
    pairs_val = pd.read_parquet(args.data_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(args.data_dir / "pairs_test.parquet")

    train_mask = (scripts_df["split"] == "train").to_numpy()
    val_mask = (scripts_df["split"] == "val").to_numpy()
    test_mask = (scripts_df["split"] == "test").to_numpy()
    val_indices = np.flatnonzero(val_mask)
    test_indices = np.flatnonzero(test_mask)

    texts = scripts_df["clean_transcript"].astype(str).tolist()
    raw_feats = extract_features_matrix(texts)
    std_path = args.models_dir / "model_a_lgbm" / "feature_standardizer.json"
    if std_path.exists():
        std_stats = load_json(std_path)
    else:
        std_stats = fit_standardizer(raw_feats[train_mask])
    std_feats = apply_standardizer(raw_feats, std_stats)

    y_targets = scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_comp = (
        scripts_df["y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(y_targets)
    )

    pairs_train = sample_balanced_pairs(pairs_train_full, args.max_train_pairs, args.seed)
    pos_a_tr, pos_b_tr = map_pair_indices_to_positions(scripts_df, pairs_train)
    train_ds = ScriptPairDataset(pos_a_tr, pos_b_tr)

    print(
        f"Training Model B ({args.model_name}) in FP32 on {torch.cuda.get_device_name(0)} | "
        f"pairs_train={len(pairs_train)} (sampled from {len(pairs_train_full)}), "
        f"batch_size={args.batch_size}x{args.grad_accum}, max_length={args.max_length}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    pretok = tokenizer(
        texts,
        padding=False,
        truncation=True,
        max_length=args.max_length,
    )["input_ids"]
    seq_lens = np.asarray([len(x) for x in pretok], dtype=np.int32)
    pair_max_lens = np.maximum(seq_lens[pos_a_tr], seq_lens[pos_b_tr])

    def _collate_pairs(batch: list[tuple[int, int]]):
        idx_a = [b[0] for b in batch]
        idx_b = [b[1] for b in batch]
        all_idx = idx_a + idx_b
        max_l = max(len(pretok[i]) for i in all_idx)
        ids = torch.full((len(all_idx), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(all_idx), max_l), dtype=torch.long)
        for row, i in enumerate(all_idx):
            toks = pretok[i]
            ids[row, : len(toks)] = torch.tensor(toks, dtype=torch.long)
            mask[row, : len(toks)] = 1
        return (
            np.asarray(idx_a, dtype=np.int64),
            np.asarray(idx_b, dtype=np.int64),
            ids,
            mask,
        )

    batch_sampler = LengthBucketBatchSampler(
        pair_max_lens, batch_size=args.batch_size, seed=args.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=_collate_pairs,
    )
    model = NeuralMultiHeadRanker(
        model_name=args.model_name,
        num_text_features=len(FEATURE_NAMES),
        hidden_proj=256,
        dropout=0.15,
        gradient_checkpointing=True,
    ).to(device=device, dtype=torch.float32)

    criterion = MultiHeadHybridLoss(
        pairwise_weight=0.6,
        reg_weight=0.4,
        head_weights=DEFAULT_COMPOSITE_WEIGHTS,
        bt_temperature=0.25,
        smooth_l1_beta=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )

    total_micro_steps = (
        args.smoke_steps if args.smoke_test else len(train_loader) * args.epochs
    )
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    warmup_steps = max(1, int(0.08 * total_opt_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    out_dir = args.models_dir / "model_b_transformer"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "feature_standardizer.json", std_stats)

    val_texts = [texts[i] for i in val_indices]
    val_feats = std_feats[val_indices]
    test_texts = [texts[i] for i in test_indices]
    test_feats = std_feats[test_indices]

    best_val_score = -1.0
    best_val_metrics: dict = {}
    no_improve_evals = 0
    stop_early = False
    opt_step = 0
    micro_step = 0
    nan_count = 0
    smoke_losses: list[float] = []
    t_start = time.time()

    optimizer.zero_grad(set_to_none=True)
    epochs_to_run = 1 if args.smoke_test else args.epochs

    for epoch in range(1, epochs_to_run + 1):
        model.train()
        running_loss = 0.0
        running_steps = 0

        for idx_a, idx_b, input_ids, attention_mask in train_loader:
            micro_step += 1
            bsz = len(idx_a)

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            batch_feats = torch.from_numpy(
                np.concatenate([std_feats[idx_a], std_feats[idx_b]], axis=0)
            ).to(device)

            preds = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                text_features=batch_feats,
            )
            pred_a, pred_b = preds[:bsz], preds[bsz:]
            ta = torch.from_numpy(y_targets[idx_a]).to(device)
            tb = torch.from_numpy(y_targets[idx_b]).to(device)
            ca = torch.from_numpy(y_comp[idx_a]).to(device)
            cb = torch.from_numpy(y_comp[idx_b]).to(device)

            loss, stats = criterion(pred_a, pred_b, ta, tb, ca, cb)
            if not torch.isfinite(loss):
                nan_count += 1
                raise RuntimeError(f"Non-finite loss detected at micro_step={micro_step}: {loss.item()}")

            (loss / args.grad_accum).backward()
            running_loss += stats["loss"]
            running_steps += 1
            smoke_losses.append(stats["loss"])

            if micro_step % args.grad_accum == 0 or (
                args.smoke_test and micro_step == args.smoke_steps
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if args.smoke_test:
                    if micro_step % 10 == 0 or micro_step == args.smoke_steps:
                        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                        print(
                            f"[SMOKE] micro_step={micro_step}/{args.smoke_steps} "
                            f"avg_loss={running_loss / running_steps:.4f} peak_vram={peak_gb:.3f} GB"
                        )
                elif opt_step % 100 == 0:
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    elapsed = time.time() - t_start
                    print(
                        f"[TRAIN] epoch={epoch}/{epochs_to_run} opt_step={opt_step}/{total_opt_steps} "
                        f"avg_loss={running_loss / max(1, running_steps):.4f} "
                        f"peak_vram={peak_gb:.3f} GB elapsed={elapsed:.1f}s"
                    )
                    running_loss = 0.0
                    running_steps = 0

                if (not args.smoke_test) and (opt_step % args.eval_every_opt_steps == 0):
                    val_heads = predict_scripts(
                        model, tokenizer, val_texts, val_feats, device, args.max_length
                    )
                    val_m = evaluate_split(scripts_df, val_indices, val_heads, pairs_val)
                    score = val_m.get("pairwise_same_topic", val_m["pairwise_overall"])
                    print(f"[VAL @ opt_step={opt_step}] {val_m}")
                    if score > best_val_score:
                        best_val_score = score
                        best_val_metrics = val_m
                        no_improve_evals = 0
                        _save_checkpoint(model, tokenizer, out_dir, args.model_name, args.max_length, val_m)
                    else:
                        no_improve_evals += 1
                        if opt_step >= args.min_stop_opt_steps and no_improve_evals >= args.patience:
                            print(f"[EARLY STOP] No val improvement for {no_improve_evals} evals at opt_step={opt_step}.")
                            stop_early = True
                    model.train()

            if stop_early or (args.smoke_test and micro_step >= args.smoke_steps):
                break

        if stop_early:
            break

        if not args.smoke_test:
            # Flush any trailing gradients at end of epoch
            if micro_step % args.grad_accum != 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            val_heads = predict_scripts(
                model, tokenizer, val_texts, val_feats, device, args.max_length
            )
            val_m = evaluate_split(scripts_df, val_indices, val_heads, pairs_val)
            score = val_m.get("pairwise_same_topic", val_m["pairwise_overall"])
            print(f"[VAL @ epoch={epoch}] {val_m}")
            if score > best_val_score:
                best_val_score = score
                best_val_metrics = val_m
                no_improve_evals = 0
                _save_checkpoint(model, tokenizer, out_dir, args.model_name, args.max_length, val_m)
            else:
                no_improve_evals += 1
                if opt_step >= args.min_stop_opt_steps and no_improve_evals >= args.patience:
                    print(f"[EARLY STOP] No val improvement for {no_improve_evals} evals at epoch={epoch}.")
                    break

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    elapsed_total = time.time() - t_start

    if args.smoke_test:
        first_10 = float(np.mean(smoke_losses[:10]))
        last_10 = float(np.mean(smoke_losses[-10:]))
        smoke_report = {
            "model_name": args.model_name,
            "smoke_steps": micro_step,
            "nan_count": nan_count,
            "peak_vram_gb": round(peak_gb, 4),
            "vram_under_3_4_gb": bool(peak_gb < 3.4),
            "first_10_avg_loss": round(first_10, 4),
            "last_10_avg_loss": round(last_10, 4),
            "elapsed_sec": round(elapsed_total, 2),
        }
        save_json(out_dir / "smoke_test.json", smoke_report)
        print(f"=== SMOKE TEST COMPLETE ===\n{smoke_report}")
        if peak_gb >= 3.4:
            raise RuntimeError(f"Peak VRAM {peak_gb:.3f} GB exceeded 3.4 GB limit!")
        return

    # Load best checkpoint and evaluate on val & test + fit ensemble
    best_ckpt = torch.load(out_dir / "head_and_meta.pt", map_location=device, weights_only=True)
    best_model = NeuralMultiHeadRanker(
        model_name=str(out_dir / "encoder"),
        num_text_features=len(FEATURE_NAMES),
        hidden_proj=256,
        dropout=0.15,
        gradient_checkpointing=False,
    ).to(device=device, dtype=torch.float32)
    best_model.head.load_state_dict(best_ckpt["head_state_dict"])

    val_heads = predict_scripts(
        best_model, tokenizer, val_texts, val_feats, device, args.max_length
    )
    test_heads = predict_scripts(
        best_model, tokenizer, test_texts, test_feats, device, args.max_length
    )
    val_m = evaluate_split(scripts_df, val_indices, val_heads, pairs_val)
    test_m = evaluate_split(scripts_df, test_indices, test_heads, pairs_test)

    np.save(out_dir / "val_head_preds.npy", val_heads)
    np.save(out_dir / "test_head_preds.npy", test_heads)
    save_json(
        out_dir / "metrics.json",
        {
            "model_name": args.model_name,
            "peak_vram_gb": round(peak_gb, 4),
            "elapsed_sec": round(elapsed_total, 2),
            "val": val_m,
            "test": test_m,
        },
    )
    print(f"=== Model B Val === {val_m}")
    print(f"=== Model B Test === {test_m}")

    if (args.models_dir / "model_a_lgbm" / "val_head_preds.npy").exists() and (
        args.models_dir / "model_a_bge_mlp" / "val_head_preds.npy"
    ).exists():
        ens_cfg = fit_val_ensemble(
            scripts_df,
            val_indices,
            test_indices,
            pairs_val,
            pairs_test,
            args.models_dir,
            val_heads,
            test_heads,
        )
        print(f"=== Ensemble Val === {ens_cfg['val_metrics']}")
        print(f"=== Ensemble Test === {ens_cfg['test_metrics']}")


def _save_checkpoint(
    model: NeuralMultiHeadRanker,
    tokenizer,
    out_dir: Path,
    base_model_name: str,
    max_length: int,
    val_metrics: dict,
) -> None:
    enc_dir = out_dir / "encoder"
    enc_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(enc_dir)
    tokenizer.save_pretrained(enc_dir)
    torch.save(
        {
            "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
            "base_model_name": base_model_name,
            "max_length": max_length,
            "num_text_features": len(FEATURE_NAMES),
            "hidden_proj": 256,
            "head_names": list(HEAD_NAMES),
            "val_metrics": val_metrics,
        },
        out_dir / "head_and_meta.pt",
    )


if __name__ == "__main__":
    main()
