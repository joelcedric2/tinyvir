#!/usr/bin/env python3
"""Step 5: Native Multimodal google/gemma-4-E2B Pairwise LoRA Ranker (TinyVir-MM-v1.0.0) on Colab GPU.

Uses native Vision + Audio + Text in Gemma-4-E2B (torch.bfloat16, Matryoshka max_soft_tokens=70),
LoRA (r=16, alpha=32, dropout=0.05 on language_model q/k/v/o/gate/up/down_proj),
last-non-pad hidden pooling -> LayerNorm -> fused with standardized [audio_27 + editing_28 + script_33]
-> 5-head MLP [comment, share, save, like, reach], trained with single-pass B=2 creator-disjoint
pairwise batches (|y_comp_i - y_comp_j| >= 0.05, grad_accum=8) and MultiHeadHybridLoss.

Supports Split 1 (creator-disjoint) and Split 2 (temporal forward, zero leakage),
measures inference latency (batch=1 and batch=4), and fits calibrated TinyVir-MM-v1.0.0
ensembles combining Gemma-4-E2B-MM + TinyVir-MM-Fast + TinyVir-Sc-v1.0.0 strictly on val pairs.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")
import torch.nn as nn
from PIL import Image
from peft import LoraConfig, get_peft_model
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMultimodalLM, AutoProcessor, get_cosine_schedule_with_warmup

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    DEFAULT_COMPOSITE_WEIGHTS,
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    map_pair_indices_to_positions,
    save_json,
)
from features import extract_hardened_features_matrix


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_temperature_scaler(diffs: np.ndarray, labels: np.ndarray) -> float:
    d64 = diffs.astype(np.float64)
    y64 = labels.astype(np.float64)
    init_a = min(50.0, max(0.01, 1.0 / max(1e-4, float(np.std(d64)))))

    def _nll(log_a: np.ndarray) -> float:
        a = math.exp(float(log_a[0]))
        z = np.clip(a * d64, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - y64 * z) + 1e-6 * (log_a[0] ** 2))

    res = minimize(_nll, x0=np.array([math.log(init_a)]), method="BFGS")
    return float(math.exp(float(res.x[0])))


def fit_platt_scaler(diffs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    d64 = diffs.astype(np.float64)
    y64 = labels.astype(np.float64)
    init_a = min(50.0, max(0.01, 1.0 / max(1e-4, float(np.std(d64)))))

    def _nll(p: np.ndarray) -> float:
        z = np.clip(float(p[0]) * d64 + float(p[1]), -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - y64 * z) + 1e-6 * (p[0] ** 2 + p[1] ** 2))

    res = minimize(_nll, x0=np.array([init_a, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def fit_convex_ensemble_on_val(
    component_comps: list[np.ndarray],
    names: list[str],
    scripts_df: pd.DataFrame,
    pairs_val: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, float], float, tuple[float, float]]:
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    pa_v, pb_v = pa_v[vv], pb_v[vv]
    labels = (y_comp[pa_v] > y_comp[pb_v]).astype(np.float64)
    K = len(component_comps)
    diffs = np.stack([c[pa_v] - c[pb_v] for c in component_comps], axis=1).astype(np.float64)

    def _loss(params: np.ndarray) -> float:
        u = params[:K] - np.max(params[:K])
        w = np.exp(u)
        w = w / np.sum(w)
        a = math.exp(float(np.clip(params[K], -4.0, 5.0)))
        z = np.clip(a * (diffs @ w), -25.0, 25.0)
        return float(np.mean(np.logaddexp(0.0, z) - labels * z) + 1e-4 * np.sum(w * w))

    best = None
    for x0 in [np.zeros(K + 1), np.array([1.0] + [0.0] * (K - 1) + [1.8])]:
        res = minimize(_loss, x0=x0, method="BFGS")
        if best is None or res.fun < best.fun:
            best = res

    assert best is not None
    u = best.x[:K] - np.max(best.x[:K])
    w = np.exp(u)
    w = w / np.sum(w)
    ens = np.zeros_like(component_comps[0], dtype=np.float32)
    for wi, ci in zip(w, component_comps):
        ens += float(wi) * ci.astype(np.float32)

    val_diffs = ens[pa_v] - ens[pb_v]
    temp_a = fit_temperature_scaler(val_diffs, labels)
    platt = fit_platt_scaler(val_diffs, labels)
    return ens, {n: round(float(wi), 6) for n, wi in zip(names, w)}, temp_a, platt


class Gemma4PairwiseHead(nn.Module):
    """LayerNorm on pooled Gemma-4 hidden state fused with [audio + editing + script_33] -> 5 heads."""

    def __init__(self, hidden_dim: int, tab_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.mm_norm = nn.LayerNorm(hidden_dim)
        self.mm_proj = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mlp = nn.Sequential(
            nn.Linear(320, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, len(HEAD_NAMES)),
        )

    def forward(self, h_mm: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        hm = self.mm_proj(self.mm_norm(h_mm.float()))
        ht = self.tab_proj(x_tab.float())
        return torch.sigmoid(self.mlp(torch.cat([hm, ht], dim=-1)))


class ShardMediaStore:
    """In-memory fast lookup of 6,412 keyframe JPEGs & 10s OGG/Opus audio bytes."""

    def __init__(self, shard_dir: Path) -> None:
        t0 = time.time()
        kf = pq.read_table(shard_dir / "mm_keyframes_6412.parquet")
        au = pq.read_table(shard_dir / "mm_audio_10s_6412.parquet")
        self.kf_cols = [kf[f"kf_{i}"].to_pylist() for i in range(4)]
        self.au_bytes = au["audio_bytes"].to_pylist()
        self.has_audio = au["has_audio"].to_pylist()
        print(f"[MediaStore] Loaded 6,412 keyframe+audio records into RAM in {time.time()-t0:.1f}s", flush=True)

    def decode(self, row_idx: int) -> tuple[list[Image.Image], np.ndarray]:
        imgs = [Image.open(io.BytesIO(self.kf_cols[i][row_idx])).convert("RGB") for i in range(4)]
        if self.has_audio[row_idx] and self.au_bytes[row_idx]:
            try:
                arr, _ = sf.read(io.BytesIO(self.au_bytes[row_idx]), dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=-1)
                if len(arr) < 1600:
                    arr = np.pad(arr, (0, 1600 - len(arr)))
                elif len(arr) > 160000:
                    arr = arr[:160000]
            except Exception:
                arr = np.zeros(16000, dtype=np.float32)
        else:
            arr = np.zeros(16000, dtype=np.float32)
        return imgs, arr


def truncate_words(text: str, max_words: int = 110) -> str:
    words = str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def build_batch_inputs(
    proc: Any,
    media: ShardMediaStore,
    row_indices: list[int],
    transcripts: list[str],
    use_audio: bool = True,
    max_words: int = 110,
) -> dict[str, torch.Tensor]:
    img_tok = getattr(proc, "image_token", "<|image|>")
    aud_tok = getattr(proc, "audio_token", "<|audio|>")
    imgs_b = []
    auds_b = []
    texts_b = []
    for ridx, txt in zip(row_indices, transcripts):
        imgs, arr = media.decode(int(ridx))
        imgs_b.append(imgs)
        auds_b.append(arr)
        snip = truncate_words(txt, max_words=max_words)
        if use_audio:
            texts_b.append(
                f"{img_tok}{img_tok}{img_tok}{img_tok}{aud_tok}\n"
                f"Evaluate short-form video hook, delivery, visual quality, and retention.\nTranscript: {snip}"
            )
        else:
            texts_b.append(
                f"{img_tok}{img_tok}{img_tok}{img_tok}\n"
                f"Evaluate short-form video hook, visual quality, and retention.\nTranscript: {snip}"
            )
    if use_audio:
        return proc(text=texts_b, images=imgs_b, audio=auds_b, padding=True, truncation=False, return_tensors="pt")
    return proc(text=texts_b, images=imgs_b, padding=True, truncation=False, return_tensors="pt")


def pool_last_non_pad(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(attention_mask.size(1), device=attention_mask.device).unsqueeze(0)
    last_idx = torch.where(attention_mask > 0, pos, -1).max(dim=1).values.clamp_min(0)
    b_idx = torch.arange(last_hidden.size(0), device=last_hidden.device)
    return last_hidden[b_idx, last_idx]


def build_tabular_matrix(
    scripts_df: pd.DataFrame,
    audio_df: pd.DataFrame,
    edit_df: pd.DataFrame,
    row_idx_arr: np.ndarray,
    train_mask: np.ndarray,
) -> np.ndarray:
    """Standardize [audio_27 + editing_28 + script_33] strictly on train_mask."""
    a_cols = [c for c in audio_df.columns if c not in ("row_idx", "video_id")]
    e_cols = [c for c in edit_df.columns if c not in ("row_idx", "video_id", "valid_visual")]
    a_raw = audio_df[a_cols].to_numpy(dtype=np.float32)[row_idx_arr]
    e_raw = edit_df[e_cols].to_numpy(dtype=np.float32)[row_idx_arr]
    s33_raw = extract_hardened_features_matrix(scripts_df["clean_transcript"].astype(str).tolist())
    raw_all = np.hstack([a_raw, e_raw, s33_raw]).astype(np.float64)
    raw_all = np.where(np.isfinite(raw_all), raw_all, np.nan)

    imp = SimpleImputer(strategy="median")
    x_tr = imp.fit_transform(raw_all[train_mask])
    x_all = imp.transform(raw_all)
    sc = StandardScaler()
    sc.fit(x_tr)
    z = sc.transform(x_all).astype(np.float32)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)


def load_gemma4_backbone(model_id: str = "google/gemma-4-E2B") -> tuple[Any, Any, Any, dict[str, int]]:
    proc = AutoProcessor.from_pretrained(model_id)
    if hasattr(proc, "image_processor") and hasattr(proc.image_processor, "max_soft_tokens"):
        proc.image_processor.max_soft_tokens = 70
    base = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    total_base = sum(p.numel() for p in base.parameters())
    wanted = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    targets = [
        name for name, mod in base.named_modules()
        if isinstance(mod, nn.Linear) and "language_model" in name and name.split(".")[-1] in wanted
    ]
    if hasattr(base, "activation_checkpointing_enable"):
        try:
            base.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base.activation_checkpointing_enable()
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    peft_model = get_peft_model(
        base,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=targets),
    )
    trainable_lora = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_with_lora = sum(p.numel() for p in peft_model.parameters())
    return proc, peft_model, peft_model.base_model.model.model, {
        "total_base_params": int(total_base),
        "trainable_lora_params": int(trainable_lora),
        "total_with_lora_params": int(total_with_lora),
        "n_lora_targets": len(targets),
    }


@torch.no_grad()
def predict_positions(
    peft_model: Any,
    inner: Any,
    head: Gemma4PairwiseHead,
    proc: Any,
    media: ShardMediaStore,
    scripts_df: pd.DataFrame,
    row_idx_arr: np.ndarray,
    x_tab: np.ndarray,
    positions: np.ndarray,
    use_audio: bool,
    eval_bs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    peft_model.eval()
    head.eval()
    device = peft_model.device
    transcripts = scripts_df["clean_transcript"].astype(str).tolist()
    preds_map: dict[int, np.ndarray] = {}
    pos_list = [int(p) for p in positions]

    for s in range(0, len(pos_list), eval_bs):
        batch_pos = pos_list[s : s + eval_bs]
        batch_ridx = [int(row_idx_arr[p]) for p in batch_pos]
        batch_txt = [transcripts[p] for p in batch_pos]
        inputs = build_batch_inputs(proc, media, batch_ridx, batch_txt, use_audio=use_audio, max_words=110)
        inputs = {k: (v.to(device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}
        out = inner(**inputs, use_cache=False)
        h_mm = pool_last_non_pad(out.last_hidden_state, inputs["attention_mask"])
        xt = torch.from_numpy(x_tab[batch_pos]).to(device)
        hp = head(h_mm, xt).float().cpu().numpy()
        for p, pred in zip(batch_pos, hp):
            preds_map[p] = pred

    all_hp = np.zeros((len(scripts_df), len(HEAD_NAMES)), dtype=np.float32)
    for p, pred in preds_map.items():
        all_hp[p] = pred
    return all_hp, compute_composite_np(all_hp)


def build_epoch_creator_disjoint_pairs(
    train_pos: np.ndarray,
    creators: np.ndarray,
    y_comp: np.ndarray,
    rng: np.random.Generator,
    min_gap: float = 0.05,
) -> list[tuple[int, int]]:
    """Pair every train video with an unseen-creator opponent (|y_i - y_j| >= 0.05) per epoch."""
    perm = rng.permutation(train_pos).tolist()
    used = [False] * len(perm)
    pairs: list[tuple[int, int]] = []
    n = len(perm)

    for i in range(n):
        if used[i]:
            continue
        pi = int(perm[i])
        ci = creators[pi]
        yi = float(y_comp[pi])
        match_j = -1
        for j in range(i + 1, min(i + 150, n)):
            if used[j]:
                continue
            pj = int(perm[j])
            if creators[pj] != ci and abs(yi - float(y_comp[pj])) >= min_gap:
                match_j = j
                break
        if match_j >= 0:
            used[i] = True
            used[match_j] = True
            pairs.append((pi, int(perm[match_j])))
        else:
            # Fallback: pair with any creator-disjoint train video with gap >= min_gap
            for _ in range(40):
                pj = int(train_pos[int(rng.integers(0, n))])
                if creators[pj] != ci and abs(yi - float(y_comp[pj])) >= min_gap:
                    used[i] = True
                    pairs.append((pi, pj))
                    break
    return pairs


def train_split(
    split_name: str,
    scripts_df: pd.DataFrame,
    split_col: str,
    pairs_val: pd.DataFrame,
    pairs_test: pd.DataFrame,
    audio_df: pd.DataFrame,
    edit_df: pd.DataFrame,
    media: ShardMediaStore,
    out_dir: Path,
    epochs: int = 3,
    grad_accum: int = 8,
    lr_lora: float = 1e-4,
    lr_head: float = 5e-4,
    use_audio: bool = True,
    seed: int = 42,
    eval_extra_positions: np.ndarray | None = None,
    max_pairs: int = 0,
) -> dict[str, Any]:
    """Train Gemma-4-E2B LoRA + 5-head projection using single-pass B=2 creator-disjoint pairs."""
    t_split0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_mask = (scripts_df[split_col] == "train").to_numpy()
    val_mask = (scripts_df[split_col] == "val").to_numpy()
    test_mask = (scripts_df[split_col] == "test").to_numpy()

    row_idx_arr = scripts_df["row_idx"].to_numpy(dtype=np.int64) if "row_idx" in scripts_df.columns else np.arange(len(scripts_df), dtype=np.int64)
    x_tab = build_tabular_matrix(scripts_df, audio_df, edit_df, row_idx_arr, train_mask)
    y_targets = scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    creators = scripts_df["creator_group"].astype(str).to_numpy()
    transcripts = scripts_df["clean_transcript"].astype(str).tolist()

    proc, peft_model, inner, param_info = load_gemma4_backbone("google/gemma-4-E2B")
    device = peft_model.device
    hidden_dim = int(inner.config.text_config.hidden_size if hasattr(inner.config, "text_config") else inner.config.hidden_size)
    head = Gemma4PairwiseHead(hidden_dim=hidden_dim, tab_dim=x_tab.shape[1], dropout=0.15).to(device)
    head_params = sum(p.numel() for p in head.parameters())
    param_info["head_params"] = int(head_params)
    param_info["total_trainable_params"] = int(param_info["trainable_lora_params"] + head_params)
    print(f"[{split_name}] Params: {param_info}", flush=True)

    crit = MultiHeadHybridLoss(
        pairwise_weight=0.6,
        reg_weight=0.4,
        head_weights=DEFAULT_COMPOSITE_WEIGHTS,
        bt_temperature=0.25,
        smooth_l1_beta=0.1,
    ).to(device)

    opt = torch.optim.AdamW(
        [
            {"params": [p for p in peft_model.parameters() if p.requires_grad], "lr": lr_lora, "weight_decay": 0.01},
            {"params": head.parameters(), "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    train_pos = np.where(train_mask)[0]
    approx_pairs_per_ep = max_pairs if max_pairs > 0 else (len(train_pos) // 2)
    steps_per_epoch = math.ceil(approx_pairs_per_ep / grad_accum)
    total_steps = steps_per_epoch * epochs
    sched = get_cosine_schedule_with_warmup(opt, max(10, int(0.06 * total_steps)), total_steps)

    eval_mask = val_mask | test_mask
    if eval_extra_positions is not None:
        extra_m = np.zeros(len(scripts_df), dtype=bool)
        extra_m[eval_extra_positions] = True
        eval_mask = eval_mask | extra_m
    val_positions = np.where(val_mask)[0]
    all_eval_positions = np.where(eval_mask)[0]

    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    pa_v, pb_v = pa_v[vv], pb_v[vv]

    rng = np.random.default_rng(seed)
    best_val_acc = -1.0
    best_epoch = 0
    best_lora_state: dict[str, torch.Tensor] | None = None
    best_head_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        ep_pairs = build_epoch_creator_disjoint_pairs(train_pos, creators, y_comp, rng, min_gap=0.05)
        if max_pairs > 0 and len(ep_pairs) > max_pairs:
            ep_pairs = ep_pairs[:max_pairs]
        peft_model.train()
        head.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_pairs_log = 0

        def _prep_pair(pair_tuple: tuple[int, int]):
            pa_k, pb_k = pair_tuple
            return build_batch_inputs(
                proc, media,
                [int(row_idx_arr[pa_k]), int(row_idx_arr[pb_k])],
                [transcripts[pa_k], transcripts[pb_k]],
                use_audio=use_audio, max_words=96,
            )

        with ThreadPoolExecutor(max_workers=1) as pf_pool:
            fut_inp = pf_pool.submit(_prep_pair, ep_pairs[0])
            for idx_p, (pa_i, pb_i) in enumerate(ep_pairs):
                inp = fut_inp.result()
                if idx_p + 1 < len(ep_pairs):
                    fut_inp = pf_pool.submit(_prep_pair, ep_pairs[idx_p + 1])
                inp = {k: (v.to(device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device)) for k, v in inp.items()}
                out = inner(**inp, use_cache=False)
                hm = pool_last_non_pad(out.last_hidden_state, inp["attention_mask"])
                xt = torch.from_numpy(x_tab[[pa_i, pb_i]]).to(device)
                preds = head(hm, xt)

                yt = torch.from_numpy(y_targets[[pa_i, pb_i]]).to(device)
                yc = torch.from_numpy(y_comp[[pa_i, pb_i]]).to(device)
                loss, _ = crit(preds[0:1], preds[1:2], yt[0:1], yt[1:2], yc[0:1], yc[1:2])
                (loss / grad_accum).backward()
                run_loss += float(loss.item())
                n_pairs_log += 1
                del inp, out, hm, preds

                is_step = ((idx_p + 1) % grad_accum == 0) or ((idx_p + 1) == len(ep_pairs))
                if is_step:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in peft_model.parameters() if p.requires_grad] + list(head.parameters()), 1.0
                    )
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if (idx_p + 1) % 240 == 0 or (idx_p + 1) == len(ep_pairs):
                    elapsed = time.time() - ep_t0
                    rate = (idx_p + 1) / max(1e-3, elapsed)
                    eta = (len(ep_pairs) - idx_p - 1) / max(1e-3, rate)
                    print(
                        f"  [{split_name}] ep={ep}/{epochs} pair={idx_p+1}/{len(ep_pairs)} "
                        f"loss={run_loss/max(1,n_pairs_log):.4f} elapsed={elapsed:.1f}s eta_ep={eta:.0f}s "
                        f"vram_gb={torch.cuda.max_memory_allocated()/1e9:.2f}",
                        flush=True,
                    )
                    run_loss, n_pairs_log = 0.0, 0

        val_hp, val_cp = predict_positions(
            peft_model, inner, head, proc, media, scripts_df, row_idx_arr, x_tab, val_positions, use_audio=use_audio, eval_bs=12
        )
        val_acc = float(np.mean((val_cp[pa_v] > val_cp[pb_v]) == (y_comp[pa_v] > y_comp[pb_v])))
        print(f"[{split_name}] Epoch {ep} val_pw_acc={val_acc:.5f} (ep_sec={time.time()-ep_t0:.1f}s)", flush=True)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep
            best_lora_state = {k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k}
            best_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            peft_model.save_pretrained(str(out_dir / "adapter"))
            torch.save({"state_dict": best_head_state, "hidden_dim": hidden_dim, "tab_dim": x_tab.shape[1]}, out_dir / "head.pt")

    assert best_lora_state is not None and best_head_state is not None
    peft_model.load_state_dict(best_lora_state, strict=False)
    head.load_state_dict(best_head_state)
    head.to(device)

    hp_all, cp_all = predict_positions(
        peft_model, inner, head, proc, media, scripts_df, row_idx_arr, x_tab, all_eval_positions, use_audio=use_audio, eval_bs=12
    )

    latency_info = {}
    if split_name == "split1":
        probe_pos = all_eval_positions[:16]
        peft_model.eval()
        head.eval()
        for bs in (1, 4):
            _ = predict_positions(peft_model, inner, head, proc, media, scripts_df, row_idx_arr, x_tab, probe_pos[:bs], use_audio=use_audio, eval_bs=bs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_run = 12 if bs == 1 else 16
            for i in range(0, n_run, bs):
                sub_p = probe_pos[i : i + bs]
                _ = predict_positions(peft_model, inner, head, proc, media, scripts_df, row_idx_arr, x_tab, sub_p, use_audio=use_audio, eval_bs=bs)
            torch.cuda.synchronize()
            ms_eval = ((time.perf_counter() - t0) / n_run) * 1000.0
            latency_info[f"batch{bs}_ms_per_eval"] = round(ms_eval, 3)
            latency_info[f"batch{bs}_ms_per_pair"] = round(ms_eval * 2.0, 3)
        print(f"[{split_name}] Inference latency on {torch.cuda.get_device_name(0)}: {latency_info}", flush=True)

    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    vt = y_comp[pa_t] != y_comp[pb_t]
    test_acc = float(np.mean((cp_all[pa_t[vt]] > cp_all[pb_t[vt]]) == (y_comp[pa_t[vt]] > y_comp[pb_t[vt]])))
    print(f"[{split_name}] BEST ep={best_epoch} val_acc={best_val_acc:.5f} test_acc={test_acc:.5f} total_sec={time.time()-t_split0:.1f}s", flush=True)

    del peft_model, inner, head
    torch.cuda.empty_cache()

    return {
        "split_name": split_name,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "standalone_test_acc": round(test_acc, 6),
        "head_preds": hp_all,
        "comp_preds": cp_all,
        "param_info": param_info,
        "latency_info": latency_info,
        "elapsed_sec": round(time.time() - t_split0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=Path, default=Path("/content/tinyvir_phase2"))
    parser.add_argument("--out_dir", type=Path, default=Path("/content/gemma4_out"))
    parser.add_argument("--epochs_s1", type=int, default=1)
    parser.add_argument("--epochs_s2", type=int, default=1)
    parser.add_argument("--max_pairs_s1", type=int, default=0)
    parser.add_argument("--max_pairs_s2", type=int, default=1200)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--run_temporal", action="store_true")
    parser.add_argument("--no_audio", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    use_audio = not args.no_audio
    args.out_dir.mkdir(parents=True, exist_ok=True)
    media = ShardMediaStore(args.work_dir)

    scripts_df = pd.read_parquet(args.work_dir / "tiktok_scripts.parquet")
    pairs_val = pd.read_parquet(args.work_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(args.work_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(args.work_dir / "pairs_within_creator_test.parquet")
    audio_df = pd.read_parquet(args.work_dir / "audio_features.parquet")
    edit_df = pd.read_parquet(args.work_dir / "editing_motion_features.parquet")

    sc_main = np.load(args.work_dir / "tiktok_all_preds.npz")["ens_comp"].astype(np.float32)
    mm_fast_npz = np.load(args.work_dir / "phase2_ablations_preds.npz")
    mm_fast_s1 = mm_fast_npz["s1_row11_mm_fast"].astype(np.float32)

    pa_w, pb_w = map_pair_indices_to_positions(scripts_df, pairs_wc)
    wc_extra_pos = np.unique(np.concatenate([pa_w, pb_w]))

    res_s1 = train_split(
        split_name="split1",
        scripts_df=scripts_df,
        split_col="split",
        pairs_val=pairs_val,
        pairs_test=pairs_test,
        audio_df=audio_df,
        edit_df=edit_df,
        media=media,
        out_dir=args.out_dir / "split1",
        epochs=args.epochs_s1,
        grad_accum=args.grad_accum,
        use_audio=use_audio,
        seed=args.seed,
        eval_extra_positions=wc_extra_pos,
        max_pairs=args.max_pairs_s1,
    )

    g4_s1 = res_s1["comp_preds"]
    ens_s1, w_s1, temp_s1, platt_s1 = fit_convex_ensemble_on_val(
        [g4_s1, mm_fast_s1, sc_main],
        ["gemma4_e2b_mm", "tinyvir_mm_fast", "tinyvir_sc_v1_0_0"],
        scripts_df,
        pairs_val,
    )

    save_dict: dict[str, Any] = {
        "s1_gemma4_heads": res_s1["head_preds"],
        "s1_gemma4_comp": g4_s1,
        "s1_mm_v1_0_0_comp": ens_s1,
    }
    meta: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "use_audio": use_audio,
        "shard_bytes": {
            "phase2_mm_keyframes_6412_bytes": (args.work_dir / "mm_keyframes_6412.parquet").stat().st_size,
            "phase2_mm_audio_10s_6412_bytes": (args.work_dir / "mm_audio_10s_6412.parquet").stat().st_size,
        },
        "split1": {
            "best_epoch": res_s1["best_epoch"],
            "best_val_acc": res_s1["best_val_acc"],
            "standalone_test_acc": res_s1["standalone_test_acc"],
            "param_info": res_s1["param_info"],
            "latency_info": res_s1["latency_info"],
            "ensemble_weights": w_s1,
            "temp_a": temp_s1,
            "platt": list(platt_s1),
            "elapsed_sec": res_s1["elapsed_sec"],
        },
    }

    np.savez_compressed(args.out_dir / "gemma4_mm_preds.npz", **save_dict)
    save_json(args.out_dir / "gemma4_mm_meta.json", meta)
    print(f"[Saved Split 1 checkpoint] {args.out_dir / 'gemma4_mm_preds.npz'}", flush=True)

    if args.run_temporal:
        tdf = pd.read_parquet(args.work_dir / "temporal_scripts.parquet")
        pt_va = pd.read_parquet(args.work_dir / "pairs_temporal_val.parquet")
        pt_te = pd.read_parquet(args.work_dir / "pairs_temporal_test.parquet")
        sc_temp = np.load(args.work_dir / "temporal_all_preds.npz")["ens_comp"].astype(np.float32)
        mm_fast_s2 = mm_fast_npz["s2_row11_mm_fast"].astype(np.float32)

        res_s2 = train_split(
            split_name="split2_temporal",
            scripts_df=tdf,
            split_col="temporal_split",
            pairs_val=pt_va,
            pairs_test=pt_te,
            audio_df=audio_df,
            edit_df=edit_df,
            media=media,
            out_dir=args.out_dir / "split2_temporal",
            epochs=args.epochs_s2,
            grad_accum=args.grad_accum,
            use_audio=use_audio,
            seed=args.seed + 500,
            max_pairs=args.max_pairs_s2,
        )
        g4_s2 = res_s2["comp_preds"]
        ens_s2, w_s2, temp_s2, platt_s2 = fit_convex_ensemble_on_val(
            [g4_s2, mm_fast_s2, sc_temp],
            ["gemma4_e2b_mm", "tinyvir_mm_fast", "tinyvir_sc_v1_0_0"],
            tdf,
            pt_va,
        )
        save_dict["s2_gemma4_heads"] = res_s2["head_preds"]
        save_dict["s2_gemma4_comp"] = g4_s2
        save_dict["s2_mm_v1_0_0_comp"] = ens_s2
        meta["split2_temporal"] = {
            "best_epoch": res_s2["best_epoch"],
            "best_val_acc": res_s2["best_val_acc"],
            "standalone_test_acc": res_s2["standalone_test_acc"],
            "ensemble_weights": w_s2,
            "temp_a": temp_s2,
            "platt": list(platt_s2),
            "elapsed_sec": res_s2["elapsed_sec"],
        }

    np.savez_compressed(args.out_dir / "gemma4_mm_preds.npz", **save_dict)
    save_json(args.out_dir / "gemma4_mm_meta.json", meta)

    tar_path = args.out_dir / "tinyvir_mm_v1_0_0_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(args.out_dir / "gemma4_mm_preds.npz", arcname="gemma4_mm_preds.npz")
        tf.add(args.out_dir / "gemma4_mm_meta.json", arcname="gemma4_mm_meta.json")
        tf.add(args.out_dir / "split1" / "adapter", arcname="split1/adapter")
        tf.add(args.out_dir / "split1" / "head.pt", arcname="split1/head.pt")
        if args.run_temporal and (args.out_dir / "split2_temporal" / "adapter").exists():
            tf.add(args.out_dir / "split2_temporal" / "adapter", arcname="split2_temporal/adapter")
            tf.add(args.out_dir / "split2_temporal" / "head.pt", arcname="split2_temporal/head.pt")
    print(f"[Saved Bundle] {tar_path} ({tar_path.stat().st_size / (1024**2):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
