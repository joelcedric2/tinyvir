#!/usr/bin/env python3
"""Step 4: Phase-2 Multimodal Ablations (Rows 9, 10, 11 / TinyVir-MM-Fast) & Standalone Diagnostics.

Strict Zero-Leakage Protocol:
  - Split 1 (Creator-Disjoint): Fit ALL imputers, StandardScalers, TruncatedSVDs,
    5-head LightGBM regressors, LambdaRankers, Pairwise Bradley-Terry Fusion MLPs,
    convex ensemble weights, and Platt temperatures STRICTLY on `split == 'train'` / `'val'`
    of `tiktok_scripts.parquet`. Evaluate on `pairs_test` (20K, 434 creators),
    `pairs_within_creator_test` (2,249 pairs, 61 creators — BOTH pair-weighted & creator-macro),
    and `frontier_300_pairs` (300, 262 creators).
  - Split 2 (Temporal Forward): NEVER evaluate Split-1 models on `pairs_temporal_test`!
    Train a completely separate pipeline strictly on `temporal_scripts[temporal_split == 'train']`
    (tuned/blended on `temporal_split == 'val'`) and evaluate on `pairs_temporal_test`
    (20K, 611 creators from 2025-08-04 onward).
  - Baseline Anchor: Uses exact Phase-1 `TinyVir-Sc-v1.0.0` calibrated script ensemble
    predictions (`tiktok_all_preds.npz['ens_heads'/'ens_comp']` and
    `temporal_all_preds.npz['ens_heads'/'ens_comp']`) as the script tower.

Saves:
  - `<dell_root>/models/tinyvir_mm_fast/` (checkpoint, preprocessors, config, neural param count)
  - `<dell_root>/models/eval_cache/phase2_ablations_preds.npz`
  - `<dell_root>/experiments_out/phase2_ablations_summary.json`
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    DEFAULT_COMPOSITE_WEIGHTS,
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    load_json,
    map_pair_indices_to_positions,
    save_json,
)
from eval_confounder_and_calibration import (
    compute_brier_and_ece,
    fit_platt_scaler,
    fit_temperature_scaler,
    safe_kendall,
    safe_spearman,
    sigmoid,
)
from features import apply_standardizer, extract_features_matrix, fit_standardizer
from train_baseline_lgbm import BGEPairwiseMLP, evaluate_predictions, train_lgbm_models


class MultimodalFusionMLP(nn.Module):
    """Modular tower-fusion 5-head pairwise ranker over [script, audio/editing, visual]."""

    def __init__(
        self,
        script_dim: int,
        ae_dim: int = 0,
        vis_dim: int = 0,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.script_dim = script_dim
        self.ae_dim = ae_dim
        self.vis_dim = vis_dim

        tower_out = 0
        self.script_tower = None
        if script_dim > 0:
            self.script_tower = nn.Sequential(
                nn.Linear(script_dim, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            tower_out += 160

        self.ae_tower = None
        if ae_dim > 0:
            self.ae_tower = nn.Sequential(
                nn.Linear(ae_dim, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            tower_out += 96

        self.vis_tower = None
        if vis_dim > 0:
            self.vis_tower = nn.Sequential(
                nn.Linear(vis_dim, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            tower_out += 160

        assert tower_out > 0, "At least one modality tower must have dim > 0"
        self.fusion = nn.Sequential(
            nn.Linear(tower_out, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, len(HEAD_NAMES)),
        )

    def forward(
        self,
        x_script: torch.Tensor | None = None,
        x_ae: torch.Tensor | None = None,
        x_vis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = []
        if self.script_tower is not None:
            assert x_script is not None
            parts.append(self.script_tower(x_script))
        if self.ae_tower is not None:
            assert x_ae is not None
            parts.append(self.ae_tower(x_ae))
        if self.vis_tower is not None:
            assert x_vis is not None
            parts.append(self.vis_tower(x_vis))
        h = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return torch.sigmoid(self.fusion(h))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def fit_tabular_preprocessor(
    x_raw: np.ndarray, train_mask: np.ndarray, clip_z: float = 10.0
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit median imputer + StandardScaler strictly on train_mask, transform all rows."""
    x_clean = np.where(np.isfinite(x_raw), x_raw, np.nan).astype(np.float64)
    imp = SimpleImputer(strategy="median")
    x_tr_imp = imp.fit_transform(x_clean[train_mask])
    x_all_imp = imp.transform(x_clean)

    scaler = StandardScaler()
    scaler.fit(x_tr_imp)
    x_std = scaler.transform(x_all_imp).astype(np.float32)
    x_std = np.clip(np.nan_to_num(x_std, nan=0.0, posinf=clip_z, neginf=-clip_z), -clip_z, clip_z)
    return x_std, {"imputer": imp, "scaler": scaler, "clip_z": clip_z}


def fit_visual_svd(
    mean_emb: np.ndarray,
    hook_emb: np.ndarray,
    vdyn_raw: np.ndarray,
    train_mask: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit 64-dim SVD on mean_emb, 32-dim SVD on hook_emb, and StandardScaler on vdyn strictly on train_mask."""
    svd_mean = TruncatedSVD(n_components=64, random_state=seed)
    svd_mean.fit(mean_emb[train_mask])
    z_mean = svd_mean.transform(mean_emb).astype(np.float32)

    svd_hook = TruncatedSVD(n_components=32, random_state=seed + 1)
    svd_hook.fit(hook_emb[train_mask])
    z_hook = svd_hook.transform(hook_emb).astype(np.float32)

    z_vdyn, vdyn_prep = fit_tabular_preprocessor(vdyn_raw, train_mask)
    x_vis_lgbm = np.hstack([z_mean, z_hook, z_vdyn]).astype(np.float32)
    x_vis_neural = np.hstack([mean_emb, hook_emb, z_vdyn]).astype(np.float32)
    return x_vis_lgbm, x_vis_neural, {
        "svd_mean": svd_mean,
        "svd_hook": svd_hook,
        "vdyn_prep": vdyn_prep,
    }


def train_fusion_mlp(
    x_script: np.ndarray | None,
    x_ae: np.ndarray | None,
    x_vis: np.ndarray | None,
    scripts_df: pd.DataFrame,
    val_mask: np.ndarray,
    pairs_train: pd.DataFrame,
    pairs_val: pd.DataFrame,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 8e-4,
    weight_decay: float = 2e-2,
    dropout: float = 0.25,
    seed: int = 42,
    tag: str = "MM-MLP",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], int]:
    """Train MultimodalFusionMLP with MultiHeadHybridLoss strictly on pairs_train, checkpoint best val."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_targets_all = scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_comp_all = (
        scripts_df["y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(y_targets_all)
    )

    pos_a_tr, pos_b_tr = map_pair_indices_to_positions(scripts_df, pairs_train)
    train_ds = TensorDataset(torch.from_numpy(pos_a_tr), torch.from_numpy(pos_b_tr))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    t_script = torch.from_numpy(x_script).to(device) if x_script is not None else None
    t_ae = torch.from_numpy(x_ae).to(device) if x_ae is not None else None
    t_vis = torch.from_numpy(x_vis).to(device) if x_vis is not None else None
    t_y = torch.from_numpy(y_targets_all).to(device)
    t_c = torch.from_numpy(y_comp_all).to(device)

    model = MultimodalFusionMLP(
        script_dim=0 if x_script is None else x_script.shape[1],
        ae_dim=0 if x_ae is None else x_ae.shape[1],
        vis_dim=0 if x_vis is None else x_vis.shape[1],
        hidden_dim=256,
        dropout=dropout,
    ).to(device)
    n_params = count_parameters(model)

    criterion = MultiHeadHybridLoss(
        pairwise_weight=0.6,
        reg_weight=0.4,
        head_weights=DEFAULT_COMPOSITE_WEIGHTS,
        bt_temperature=0.25,
        smooth_l1_beta=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    n_rows = len(scripts_df)

    def _predict_all() -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, n_rows, 1024):
                e = min(n_rows, s + 1024)
                xs = t_script[s:e] if t_script is not None else None
                xa = t_ae[s:e] if t_ae is not None else None
                xv = t_vis[s:e] if t_vis is not None else None
                out.append(model(xs, xa, xv).cpu().numpy())
        hp = np.vstack(out).astype(np.float32)
        return hp, compute_composite_np(hp)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        nb = 0
        for ia, ib in train_loader:
            ia = ia.to(device)
            ib = ib.to(device)
            optimizer.zero_grad(set_to_none=True)
            pa = model(
                t_script[ia] if t_script is not None else None,
                t_ae[ia] if t_ae is not None else None,
                t_vis[ia] if t_vis is not None else None,
            )
            pb = model(
                t_script[ib] if t_script is not None else None,
                t_ae[ib] if t_ae is not None else None,
                t_vis[ib] if t_vis is not None else None,
            )
            loss, _ = criterion(pa, pb, t_y[ia], t_y[ib], t_c[ia], t_c[ib])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            nb += 1
        scheduler.step()

        hp, cp = _predict_all()
        vm = evaluate_predictions(tag, scripts_df, val_mask, hp, cp, pairs_val)
        score = vm.get("pairwise_same_topic", vm["pairwise_overall"]) * 0.5 + vm["pairwise_overall"] * 0.5
        if ep in (1, 4, 8, 12, epochs) or score > best_score:
            print(
                f"  [{tag}] ep={ep:02d}/{epochs} loss={tot_loss/max(1,nb):.4f} "
                f"val_all={vm['pairwise_overall']:.4f} val_same={vm.get('pairwise_same_topic', 0.0):.4f} "
                f"rho={vm['spearman_composite']:.4f}",
                flush=True,
            )
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    best_hp, best_cp = _predict_all()
    ckpt = {
        "state_dict": best_state,
        "script_dim": 0 if x_script is None else int(x_script.shape[1]),
        "ae_dim": 0 if x_ae is None else int(x_ae.shape[1]),
        "vis_dim": 0 if x_vis is None else int(x_vis.shape[1]),
        "hidden_dim": 256,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "n_params": n_params,
    }
    return best_hp, best_cp, ckpt, n_params


def fit_convex_ensemble_on_val(
    component_comps: list[np.ndarray],
    component_names: list[str],
    scripts_df: pd.DataFrame,
    pairs_val: pd.DataFrame,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float]]:
    """Fit non-negative simplex convex weights + temperature / Platt scaler strictly on pairs_val."""
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    pa_v, pb_v = pa_v[vv], pb_v[vv]
    labels = (y_comp[pa_v] > y_comp[pb_v]).astype(np.float64)

    K = len(component_comps)
    diffs = np.stack([c[pa_v] - c[pb_v] for c in component_comps], axis=1).astype(np.float64)

    # Optimize softmax logits u (K) + log temperature s
    def _loss(params: np.ndarray) -> float:
        u = params[:K]
        u = u - np.max(u)
        w = np.exp(u)
        w = w / np.sum(w)
        a = math.exp(float(np.clip(params[K], -4.0, 5.0)))
        z = np.clip(a * (diffs @ w), -25.0, 25.0)
        bce = np.mean(np.logaddexp(0.0, z) - labels * z)
        return float(bce + l2_reg * np.sum(w * w))

    best_res = None
    inits = [
        np.zeros(K + 1, dtype=np.float64),
        np.array([1.5] + [0.0] * (K - 1) + [1.8], dtype=np.float64),
        np.array([0.8] + [0.3] * (K - 1) + [1.5], dtype=np.float64),
    ]
    for x0 in inits:
        res = minimize(_loss, x0=x0, method="BFGS")
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    u = best_res.x[:K]
    u = u - np.max(u)
    weights = np.exp(u)
    weights = weights / np.sum(weights)

    ens_comp = np.zeros_like(component_comps[0], dtype=np.float32)
    for w_i, c_i in zip(weights, component_comps):
        ens_comp += float(w_i) * c_i.astype(np.float32)

    val_diffs = ens_comp[pa_v] - ens_comp[pb_v]
    temp_a = fit_temperature_scaler(val_diffs, labels)
    platt_a, platt_b = fit_platt_scaler(val_diffs, labels)
    return ens_comp, weights, temp_a, (platt_a, platt_b)


def eval_split1_comprehensive(
    name: str,
    description: str,
    scripts_df: pd.DataFrame,
    test_mask: np.ndarray,
    pairs_val: pd.DataFrame,
    pairs_test: pd.DataFrame,
    pairs_wc: pd.DataFrame,
    frontier_df: pd.DataFrame,
    comp_main: np.ndarray,
    temporal_df: pd.DataFrame,
    pairs_t_test: pd.DataFrame,
    comp_temp: np.ndarray,
    delta_base_prev: float,
    bge_lgbm_acc: float = 0.68125,
) -> dict[str, Any]:
    """Evaluate Split-1 (test, within-creator pair & macro, frontier 300) + Split-2 (temporal)."""
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)

    # Val temperature calibration
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    temp_a = fit_temperature_scaler(
        comp_main[pa_v[vv]] - comp_main[pb_v[vv]],
        (y_comp[pa_v[vv]] > y_comp[pb_v[vv]]).astype(np.float64),
    )

    # Split 1 Test (20K)
    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    vt = y_comp[pa_t] != y_comp[pb_t]
    diffs_t = comp_main[pa_t[vt]] - comp_main[pb_t[vt]]
    lbls_t = (y_comp[pa_t[vt]] > y_comp[pb_t[vt]]).astype(np.float64)
    corr_t = (diffs_t > 0) == (lbls_t > 0.5)
    pt_t = pairs_test["pair_type"].to_numpy().astype(str)[vt]
    probs_t = sigmoid(temp_a * diffs_t)
    brier_t, ece_t, _ = compute_brier_and_ece(probs_t, lbls_t)

    # Within-creator (2,249 pairs across 61 unseen creators)
    pa_w, pb_w = map_pair_indices_to_positions(scripts_df, pairs_wc)
    vw = y_comp[pa_w] != y_comp[pb_w]
    pa_w, pb_w = pa_w[vw], pb_w[vw]
    corr_w = (comp_main[pa_w] > comp_main[pb_w]) == (y_comp[pa_w] > y_comp[pb_w])
    wc_creators = scripts_df.iloc[pa_w]["creator_group"].astype(str).to_numpy()
    uniq_wc = sorted(set(wc_creators.tolist()))
    wc_macro = float(np.mean([np.mean(corr_w[wc_creators == c]) for c in uniq_wc]))

    # Frontier 300
    f_pa = frontier_df["pos_a"].to_numpy(dtype=np.int64)
    f_pb = frontier_df["pos_b"].to_numpy(dtype=np.int64)
    f_lbl = frontier_df["label_composite"].to_numpy(dtype=np.float64)
    f_diffs = comp_main[f_pa] - comp_main[f_pb]
    f_probs = sigmoid(temp_a * f_diffs)
    f_corr = (f_diffs > 0) == (f_lbl > 0.5)
    f_brier, f_ece, _ = compute_brier_and_ece(f_probs, f_lbl)

    # Split 2 Temporal (zero leakage)
    yt_comp = temporal_df["y_composite"].to_numpy(dtype=np.float32)
    pat, pbt = map_pair_indices_to_positions(temporal_df, pairs_t_test)
    vtt = yt_comp[pat] != yt_comp[pbt]
    corr_tt = (comp_temp[pat[vtt]] > comp_temp[pbt[vtt]]) == (yt_comp[pat[vtt]] > yt_comp[pbt[vtt]])

    pw_overall = float(np.mean(corr_t))
    return {
        "ablation_id": name,
        "description": description,
        "status": "MEASURED",
        "pairwise_acc_overall": round(pw_overall, 6),
        "pairwise_acc_same_topic": round(float(np.mean(corr_t[pt_t == "same_topic"])), 6),
        "pairwise_acc_cross_topic": round(float(np.mean(corr_t[pt_t == "cross_topic"])), 6),
        "pairwise_acc_temporal": round(float(np.mean(corr_tt)), 6),
        "pairwise_acc_within_creator": round(float(np.mean(corr_w)), 6),
        "pairwise_acc_within_creator_macro": round(wc_macro, 6),
        "frontier_300_acc": round(float(np.mean(f_corr)), 6),
        "frontier_300_brier": round(float(f_brier), 6),
        "frontier_300_ece": round(float(f_ece), 6),
        "spearman_composite": round(safe_spearman(y_comp[test_mask], comp_main[test_mask]), 6),
        "kendall_composite": round(safe_kendall(y_comp[test_mask], comp_main[test_mask]), 6),
        "brier_score": round(float(brier_t), 6),
        "ece_10bin": round(float(ece_t), 6),
        "delta_vs_prev": round(pw_overall - delta_base_prev, 6),
        "delta_vs_bge_lgbm": round(pw_overall - bge_lgbm_acc, 6),
        "temp_scale_a": round(float(temp_a), 6),
    }


def run_pipeline_for_split(
    split_tag: str,
    scripts_df: pd.DataFrame,
    split_col: str,
    bge_emb: np.ndarray,
    text_raw_feats: np.ndarray,
    audio_raw: np.ndarray,
    edit_raw: np.ndarray,
    mean_emb: np.ndarray,
    hook_emb: np.ndarray,
    vdyn_raw: np.ndarray,
    pairs_train: pd.DataFrame,
    pairs_val: pd.DataFrame,
    script_anchor_comp: np.ndarray,
    models_out: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train standalone modalities + Rows 9, 10, 11 for one split (Split 1 or Split 2) with zero leakage."""
    train_mask = (scripts_df[split_col] == "train").to_numpy()
    val_mask = (scripts_df[split_col] == "val").to_numpy()

    # Verify creator/split disjointness
    assert not np.any(train_mask & val_mask)
    if "creator_group" in scripts_df.columns and split_tag == "split1":
        tr_c = set(scripts_df.loc[train_mask, "creator_group"].astype(str))
        va_c = set(scripts_df.loc[val_mask, "creator_group"].astype(str))
        assert tr_c.isdisjoint(va_c), "Creator leakage detected in Split 1!"

    # Fit text & multimodal preprocessors STRICTLY on train_mask
    txt_std_stats = fit_standardizer(text_raw_feats[train_mask])
    x_txt = apply_standardizer(text_raw_feats, txt_std_stats).astype(np.float32)
    x_script_neural = np.hstack([bge_emb, x_txt]).astype(np.float32)

    x_audio, audio_prep = fit_tabular_preprocessor(audio_raw, train_mask)
    x_edit, edit_prep = fit_tabular_preprocessor(edit_raw, train_mask)
    x_vis_lgbm, x_vis_neural, vis_prep = fit_visual_svd(mean_emb, hook_emb, vdyn_raw, train_mask, seed=seed)

    results: dict[str, Any] = {
        "preprocessors": {
            "txt_std_stats": txt_std_stats,
            "audio_prep": audio_prep,
            "edit_prep": edit_prep,
            "vis_prep": vis_prep,
        },
        "preds": {},
        "weights": {},
        "param_counts": {},
        "checkpoints": {},
    }

    def _fit_modality_tower(
        key: str,
        x_tab: np.ndarray,
        x_scr: np.ndarray | None,
        x_ae: np.ndarray | None,
        x_vis: np.ndarray | None,
        include_script_anchor: bool,
        save_lgbm_dir: Path,
    ) -> tuple[np.ndarray, dict[str, Any], int]:
        print(f"\n[{split_tag}] === Training {key} ===", flush=True)
        lgbm_h, lgbm_c, rk_raw = train_lgbm_models(
            x_tab, scripts_df, train_mask, val_mask, pairs_train, pairs_val, save_lgbm_dir, seed=seed
        )
        rk_val = rk_raw[val_mask]
        rk_norm = sigmoid((rk_raw - np.mean(rk_val)) / max(1e-6, float(np.std(rk_val)))).astype(np.float32)

        mlp_h, mlp_c, mlp_ckpt, n_params = train_fusion_mlp(
            x_scr, x_ae, x_vis, scripts_df, val_mask, pairs_train, pairs_val,
            epochs=16, batch_size=256, lr=8e-4, dropout=0.25, seed=seed, tag=f"{split_tag}-{key}"
        )

        # Also train a pure-new-modality MLP when script is present, so non-script towers don't collapse behind BGE
        pure_mm_c = None
        pure_mm_ckpt = None
        pure_n_params = 0
        if include_script_anchor and (x_ae is not None or x_vis is not None):
            _, pure_mm_c, pure_mm_ckpt, pure_n_params = train_fusion_mlp(
                None, x_ae, x_vis, scripts_df, val_mask, pairs_train, pairs_val,
                epochs=16, batch_size=256, lr=8e-4, dropout=0.25, seed=seed + 100, tag=f"{split_tag}-{key}-pureMM"
            )

        comps = []
        names = []
        if include_script_anchor:
            comps.append(script_anchor_comp.astype(np.float32))
            names.append("tinyvir_sc_v1_0_0")
        comps.extend([lgbm_c, rk_norm, mlp_c])
        names.extend([f"{key}_lgbm_reg", f"{key}_lgbm_rank", f"{key}_fusion_mlp"])
        if pure_mm_c is not None:
            comps.append(pure_mm_c)
            names.append(f"{key}_pure_mm_mlp")

        ens_c, w, temp_a, platt = fit_convex_ensemble_on_val(comps, names, scripts_df, pairs_val)
        w_dict = {n: round(float(wi), 6) for n, wi in zip(names, w)}
        print(f"  [{split_tag}] {key} val weights={w_dict} temp={temp_a:.4f}", flush=True)

        results["preds"][key] = ens_c
        results["preds"][f"{key}_lgbm"] = lgbm_c
        results["preds"][f"{key}_mlp"] = mlp_c
        if pure_mm_c is not None:
            results["preds"][f"{key}_pure_mm_mlp"] = pure_mm_c
        results["weights"][key] = {
            "weights": w_dict,
            "temp_a": float(temp_a),
            "platt": [float(platt[0]), float(platt[1])],
        }
        results["param_counts"][key] = n_params + pure_n_params
        results["checkpoints"][key] = {"fusion_mlp": mlp_ckpt, "pure_mm_mlp": pure_mm_ckpt}
        return ens_c, mlp_ckpt, n_params + pure_n_params

    # 1. Standalone Modality Diagnostics (ZERO script features)
    _fit_modality_tower(
        "diag_audio_only",
        x_audio,
        None,
        x_audio,
        None,
        include_script_anchor=False,
        save_lgbm_dir=models_out / split_tag / "diag_audio_only" / "lgbm",
    )
    _fit_modality_tower(
        "diag_editing_motion_only",
        x_edit,
        None,
        x_edit,
        None,
        include_script_anchor=False,
        save_lgbm_dir=models_out / split_tag / "diag_editing_only" / "lgbm",
    )
    _fit_modality_tower(
        "diag_visual_siglip2_only",
        x_vis_lgbm,
        None,
        None,
        x_vis_neural,
        include_script_anchor=False,
        save_lgbm_dir=models_out / split_tag / "diag_visual_only" / "lgbm",
    )

    # 2. Cumulative Rows 9, 10, 11 (anchored on exact Phase-1 TinyVir-Sc-v1.0.0)
    # Row 9: Script + Audio
    x_tab_9 = np.hstack([bge_emb, x_txt, x_audio]).astype(np.float32)
    _fit_modality_tower(
        "row9_plus_audio",
        x_tab_9,
        x_script_neural,
        x_audio,
        None,
        include_script_anchor=True,
        save_lgbm_dir=models_out / split_tag / "row9_plus_audio" / "lgbm",
    )

    # Row 10: Script + Audio + Editing/Motion
    x_ae_10 = np.hstack([x_audio, x_edit]).astype(np.float32)
    x_tab_10 = np.hstack([bge_emb, x_txt, x_ae_10]).astype(np.float32)
    _fit_modality_tower(
        "row10_plus_editing",
        x_tab_10,
        x_script_neural,
        x_ae_10,
        None,
        include_script_anchor=True,
        save_lgbm_dir=models_out / split_tag / "row10_plus_editing" / "lgbm",
    )

    # Row 11: Script + Audio + Editing/Motion + Visual SigLIP2 (TinyVir-MM-Fast)
    x_tab_11 = np.hstack([bge_emb, x_txt, x_ae_10, x_vis_lgbm]).astype(np.float32)
    _fit_modality_tower(
        "row11_tinyvir_mm_fast",
        x_tab_11,
        x_script_neural,
        x_ae_10,
        x_vis_neural,
        include_script_anchor=True,
        save_lgbm_dir=models_out / split_tag / "row11_tinyvir_mm_fast" / "lgbm",
    )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Phase 2 multimodal ablations (Rows 9-11).")
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/tinyvir"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    proc_dir = args.dell_root / "data" / "processed"
    mm_dir = args.dell_root / "data" / "multimodal"
    cache_dir = args.dell_root / "models" / "eval_cache"
    exp_dir = args.dell_root / "experiments_out"
    mm_fast_dir = args.dell_root / "models" / "tinyvir_mm_fast"
    mm_fast_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Load Split 1
    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    bge_emb = np.load(proc_dir / "bge_small_embeddings.npy").astype(np.float32)
    pairs_train = pd.read_parquet(proc_dir / "pairs_train.parquet")
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(proc_dir / "pairs_within_creator_test.parquet")
    frontier_df = pd.read_csv(exp_dir / "frontier_300_pairs.csv")

    # Load Split 2 (Temporal)
    temporal_df = pd.read_parquet(proc_dir / "temporal_scripts.parquet")
    pairs_t_tr = pd.read_parquet(proc_dir / "pairs_temporal_train.parquet")
    pairs_t_va = pd.read_parquet(proc_dir / "pairs_temporal_val.parquet")
    pairs_t_te = pd.read_parquet(proc_dir / "pairs_temporal_test.parquet")

    # Load Multimodal Features (all 6,412 rows aligned by row_idx & video_id)
    audio_df = pd.read_parquet(mm_dir / "audio_features.parquet")
    edit_df = pd.read_parquet(mm_dir / "editing_motion_features.parquet")
    sig_npz = np.load(mm_dir / "siglip2_embeddings.npz")

    assert (audio_df["video_id"].astype(str) == scripts_df["video_id"].astype(str)).all()
    assert (edit_df["video_id"].astype(str) == scripts_df["video_id"].astype(str)).all()
    assert (sig_npz["video_id"].astype(str) == scripts_df["video_id"].astype(str)).all()

    audio_cols = [c for c in audio_df.columns if c not in ("row_idx", "video_id")]
    edit_cols = [c for c in edit_df.columns if c not in ("row_idx", "video_id", "valid_visual")]
    audio_raw = audio_df[audio_cols].to_numpy(dtype=np.float32)
    edit_raw = edit_df[edit_cols].to_numpy(dtype=np.float32)
    mean_emb = sig_npz["mean_emb"].astype(np.float32)
    hook_emb = sig_npz["hook_emb"].astype(np.float32)
    vdyn_raw = sig_npz["visual_dynamics"].astype(np.float32)

    text_raw_feats = extract_features_matrix(scripts_df["clean_transcript"].astype(str).tolist())

    # Exact Phase-1 TinyVir-Sc-v1.0.0 anchors
    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")
    cached_temp = np.load(cache_dir / "temporal_all_preds.npz")
    sc_v1_main = cached_main["ens_comp"].astype(np.float32)
    sc_v1_temp = cached_temp["ens_comp"].astype(np.float32)

    # Run Split 1
    res_s1 = run_pipeline_for_split(
        split_tag="split1",
        scripts_df=scripts_df,
        split_col="split",
        bge_emb=bge_emb,
        text_raw_feats=text_raw_feats,
        audio_raw=audio_raw,
        edit_raw=edit_raw,
        mean_emb=mean_emb,
        hook_emb=hook_emb,
        vdyn_raw=vdyn_raw,
        pairs_train=pairs_train,
        pairs_val=pairs_val,
        script_anchor_comp=sc_v1_main,
        models_out=mm_fast_dir,
        seed=args.seed,
    )

    # Run Split 2 (Temporal — strictly slice by temporal_df['row_idx'])
    t_idx = temporal_df["row_idx"].to_numpy(dtype=np.int64)
    assert (scripts_df.iloc[t_idx]["video_id"].astype(str).to_numpy() == temporal_df["video_id"].astype(str).to_numpy()).all()
    res_s2 = run_pipeline_for_split(
        split_tag="split2_temporal",
        scripts_df=temporal_df,
        split_col="temporal_split",
        bge_emb=bge_emb[t_idx],
        text_raw_feats=text_raw_feats[t_idx],
        audio_raw=audio_raw[t_idx],
        edit_raw=edit_raw[t_idx],
        mean_emb=mean_emb[t_idx],
        hook_emb=hook_emb[t_idx],
        vdyn_raw=vdyn_raw[t_idx],
        pairs_train=pairs_t_tr,
        pairs_val=pairs_t_va,
        script_anchor_comp=sc_v1_temp,
        models_out=mm_fast_dir,
        seed=args.seed + 1000,
    )

    # Evaluate all models cleanly
    test_mask = (scripts_df["split"] == "test").to_numpy()
    sc_v1_acc = 0.70315

    standalone_specs = [
        ("diag_audio_only", "Standalone Audio Pacing & Prosody (27 features, zero text/visual)"),
        ("diag_editing_motion_only", "Standalone Editing, Cuts & Optical Flow (28 features, zero text/audio)"),
        ("diag_visual_siglip2_only", "Standalone SigLIP2 Keyframe Visual Embeddings (768x2 + 6 dynamics, zero text/audio)"),
    ]
    standalone_rows = []
    for key, desc in standalone_specs:
        row = eval_split1_comprehensive(
            key, desc, scripts_df, test_mask, pairs_val, pairs_test, pairs_wc, frontier_df,
            res_s1["preds"][key], temporal_df, pairs_t_te, res_s2["preds"][key],
            delta_base_prev=0.50, bge_lgbm_acc=0.68125,
        )
        row["neural_params_new"] = res_s1["param_counts"][key]
        standalone_rows.append(row)

    # Cumulative Rows 9, 10, 11
    row7_acc = sc_v1_acc
    row9 = eval_split1_comprehensive(
        "9_phase2_plus_audio_pacing",
        "TinyVir-Sc-v1.0.0 + Audio Pacing & Prosody (27 vocal/RMS/pause/WPM features)",
        scripts_df, test_mask, pairs_val, pairs_test, pairs_wc, frontier_df,
        res_s1["preds"]["row9_plus_audio"], temporal_df, pairs_t_te, res_s2["preds"]["row9_plus_audio"],
        delta_base_prev=row7_acc, bge_lgbm_acc=0.68125,
    )
    row9["neural_params_new"] = res_s1["param_counts"]["row9_plus_audio"]

    row10 = eval_split1_comprehensive(
        "10_phase2_plus_editing_motion",
        "Row 9 + Editing, Scene Cuts, Optical Flow & Face Framing (28 features)",
        scripts_df, test_mask, pairs_val, pairs_test, pairs_wc, frontier_df,
        res_s1["preds"]["row10_plus_editing"], temporal_df, pairs_t_te, res_s2["preds"]["row10_plus_editing"],
        delta_base_prev=row9["pairwise_acc_overall"], bge_lgbm_acc=0.68125,
    )
    row10["neural_params_new"] = res_s1["param_counts"]["row10_plus_editing"]

    row11 = eval_split1_comprehensive(
        "11_phase2_plus_visual_embeddings",
        "TinyVir-MM-Fast: Row 10 + SigLIP2-base-patch16-224 keyframe embeddings (mean+hook+dynamics)",
        scripts_df, test_mask, pairs_val, pairs_test, pairs_wc, frontier_df,
        res_s1["preds"]["row11_tinyvir_mm_fast"], temporal_df, pairs_t_te, res_s2["preds"]["row11_tinyvir_mm_fast"],
        delta_base_prev=row10["pairwise_acc_overall"], bge_lgbm_acc=0.68125,
    )
    row11["neural_params_new"] = res_s1["param_counts"]["row11_tinyvir_mm_fast"]

    # Record TinyVir-MM-Fast exact parameter counts
    # Frozen feature extractors used during end-to-end video inference:
    # BGE-small-en-v1.5 (33.36M) + DistilRoBERTa-base (82.12M) + SigLIP2-base-patch16-224 vision encoder (~92.9M)
    mm_fast_head_params = int(res_s1["param_counts"]["row11_tinyvir_mm_fast"])
    # Save checkpoints for TinyVir-MM-Fast (Row 11)
    joblib.dump(res_s1["preprocessors"], mm_fast_dir / "split1_preprocessors.joblib")
    joblib.dump(res_s2["preprocessors"], mm_fast_dir / "split2_preprocessors.joblib")
    torch.save(res_s1["checkpoints"]["row11_tinyvir_mm_fast"], mm_fast_dir / "tinyvir_mm_fast_split1_mlps.pt")
    torch.save(res_s2["checkpoints"]["row11_tinyvir_mm_fast"], mm_fast_dir / "tinyvir_mm_fast_split2_mlps.pt")

    # Save all cached predictions for Step 5 & Step 6
    np.savez_compressed(
        cache_dir / "phase2_ablations_preds.npz",
        s1_audio_only=res_s1["preds"]["diag_audio_only"],
        s1_editing_only=res_s1["preds"]["diag_editing_motion_only"],
        s1_visual_only=res_s1["preds"]["diag_visual_siglip2_only"],
        s1_row9=res_s1["preds"]["row9_plus_audio"],
        s1_row10=res_s1["preds"]["row10_plus_editing"],
        s1_row11_mm_fast=res_s1["preds"]["row11_tinyvir_mm_fast"],
        s1_row11_lgbm=res_s1["preds"]["row11_tinyvir_mm_fast_lgbm"],
        s1_row11_mlp=res_s1["preds"]["row11_tinyvir_mm_fast_mlp"],
        s1_row11_pure_mm_mlp=res_s1["preds"]["row11_tinyvir_mm_fast_pure_mm_mlp"],
        s2_audio_only=res_s2["preds"]["diag_audio_only"],
        s2_editing_only=res_s2["preds"]["diag_editing_motion_only"],
        s2_visual_only=res_s2["preds"]["diag_visual_siglip2_only"],
        s2_row9=res_s2["preds"]["row9_plus_audio"],
        s2_row10=res_s2["preds"]["row10_plus_editing"],
        s2_row11_mm_fast=res_s2["preds"]["row11_tinyvir_mm_fast"],
    )

    summary = {
        "audio_cols": audio_cols,
        "edit_cols": edit_cols,
        "standalone_diagnostics": standalone_rows,
        "cumulative_rows": [row9, row10, row11],
        "split1_weights": res_s1["weights"],
        "split2_weights": res_s2["weights"],
        "tinyvir_mm_fast_params": {
            "fusion_plus_pure_mm_mlp_params": mm_fast_head_params,
            "fusion_mlp_params": int(res_s1["checkpoints"]["row11_tinyvir_mm_fast"]["fusion_mlp"]["n_params"]),
            "pure_mm_mlp_params": int(res_s1["checkpoints"]["row11_tinyvir_mm_fast"]["pure_mm_mlp"]["n_params"]),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(mm_fast_dir / "ensemble_config.json", summary)
    save_json(exp_dir / "phase2_ablations_summary.json", summary)

    print("\n=== STEP 4 COMPLETE ===", flush=True)
    for r in standalone_rows + [row9, row10, row11]:
        print(
            f"  {r['ablation_id']:32s} | s1_all={r['pairwise_acc_overall']:.4f} "
            f"same={r['pairwise_acc_same_topic']:.4f} wc={r['pairwise_acc_within_creator']:.4f} "
            f"(macro={r['pairwise_acc_within_creator_macro']:.4f}) f300={r['frontier_300_acc']:.4f} "
            f"temp={r['pairwise_acc_temporal']:.4f} brier={r['brier_score']:.4f} ece={r['ece_10bin']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
