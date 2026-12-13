#!/usr/bin/env python3
"""Train TinyVir-Sc-v1.1.0 Model B (distilroberta-base) on Colab GPU (L4/T4/A100) with AMP BF16/FP16.

Expects uploaded files in /content/:
  - lingbow_scripts.parquet
  - pairs_train.parquet
  - pairs_val.parquet
  - feature_standardizer.json
  - common.py, features.py, train_neural_ranker.py
Saves /content/model_b_transformer.tar.gz containing model.pt (FP32 CPU state_dict) + tokenizer/.
"""

from __future__ import annotations

import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

CONTENT = Path("/content")
sys.path.insert(0, str(CONTENT))

from common import MultiHeadHybridLoss, TARGET_COLS, compute_composite_np, load_json
from features import apply_standardizer, extract_hardened_features_matrix
from train_neural_ranker import LengthBucketBatchSampler, NeuralMultiHeadRanker, predict_scripts


def _vid_pair_pos(df: pd.DataFrame, pairs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vmap = {str(v): i for i, v in enumerate(df["video_id"].astype(str).tolist())}
    pa = np.array([vmap[str(v)] for v in pairs_df["video_id_a"].tolist()], dtype=np.int64)
    pb = np.array([vmap[str(v)] for v in pairs_df["video_id_b"].tolist()], dtype=np.int64)
    return pa, pb


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[Colab] Device: {device} | name: {gpu_name}")
    # T4 (sm_75) has native FP16 Tensor Cores (emulated BF16 is slow); L4/A100/H100 use BF16 natively
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and ("T4" not in gpu_name)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"[Colab] AMP dtype: {amp_dtype} | GradScaler: {use_scaler}", flush=True)

    df = pd.read_parquet(CONTENT / "lingbow_scripts.parquet")
    pairs_tr = pd.read_parquet(CONTENT / "pairs_train.parquet")
    pairs_va = pd.read_parquet(CONTENT / "pairs_val.parquet")
    std_stats = load_json(CONTENT / "feature_standardizer.json")

    canon_texts = df["canon_transcript"].astype(str).tolist()
    raw_f = extract_hardened_features_matrix(canon_texts)
    std_f = apply_standardizer(raw_f, std_stats).astype(np.float32)

    pa_tr, pb_tr = _vid_pair_pos(df, pairs_tr)
    pa_va, pb_va = _vid_pair_pos(df, pairs_va)
    y_all = df[list(TARGET_COLS)].to_numpy(dtype=np.float32).copy()
    y_comp = df["y_composite"].to_numpy(dtype=np.float32).copy()
    Y_t = torch.from_numpy(y_all).to(device)
    YC_t = torch.from_numpy(y_comp).to(device)

    model_name = "distilroberta-base"
    max_len = 256
    tok = AutoTokenizer.from_pretrained(model_name)
    print(f"[Colab] Tokenizing {len(canon_texts)} lengths...")
    enc_lens = np.array([len(tok(t, truncation=True, max_length=max_len)["input_ids"]) for t in canon_texts], dtype=np.int32)

    # Train on 80,000 balanced pairs at B=64 (1,250 steps, ~8-10 min on T4 Tensor Cores!)
    rng_sub = np.random.default_rng(42)
    n_pairs = min(80000, len(pa_tr))
    sel = rng_sub.choice(len(pa_tr), size=n_pairs, replace=False)
    pa_tr_s, pb_tr_s = pa_tr[sel], pb_tr[sel]
    pair_max_lens = np.maximum(enc_lens[pa_tr_s], enc_lens[pb_tr_s])
    batch_size = 64
    sampler = LengthBucketBatchSampler(pair_max_lens, batch_size=batch_size, seed=42)

    model = NeuralMultiHeadRanker(
        model_name=model_name,
        num_text_features=std_f.shape[1],
        hidden_proj=256,
        dropout=0.15,
        gradient_checkpointing=False,
    ).to(device)

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 3e-5, "weight_decay": 0.01},
            {"params": model.head.parameters(), "lr": 3e-4, "weight_decay": 0.01},
        ]
    )
    total_steps = len(sampler)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    crit = MultiHeadHybridLoss()

    print(f"[Colab] Training {model_name} on {n_pairs} pairs ({total_steps} steps @ B={batch_size})...")
    model.train()
    running = 0.0
    n_b = 0
    for step_i, batch_idxs in enumerate(sampler):
        ia = pa_tr_s[batch_idxs]
        ib = pb_tr_s[batch_idxs]
        ea = tok([canon_texts[k] for k in ia], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        eb = tok([canon_texts[k] for k in ib], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        fa = torch.from_numpy(std_f[ia]).to(device)
        fb = torch.from_numpy(std_f[ib]).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out_a = model(ea["input_ids"].to(device), ea["attention_mask"].to(device), fa)
            out_b = model(eb["input_ids"].to(device), eb["attention_mask"].to(device), fb)
            loss, _ = crit(out_a.float(), out_b.float(), Y_t[ia], Y_t[ib], YC_t[ia], YC_t[ib])
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        running += float(loss.item())
        n_b += 1
        if (step_i + 1) % 250 == 0 or (step_i + 1) == total_steps:
            print(f"  step {step_i+1}/{total_steps} | loss={running/max(1,n_b):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)
            running, n_b = 0.0, 0
            torch.save({"step": step_i + 1, "state_dict": {k: v.float().cpu() for k, v in model.state_dict().items()}}, CONTENT / "ckpt_latest.pt")

    # Quick val check
    va_mask = (df["split"] == "val").to_numpy()
    va_idx = np.where(va_mask)[0]
    va_texts = [canon_texts[i] for i in va_idx]
    va_preds_h = predict_scripts(model, tok, va_texts, std_f[va_idx], device, max_length=max_len, batch_size=128)
    va_preds_c = compute_composite_np(va_preds_h)
    idx_to_va = {int(g): l for l, g in enumerate(va_idx)}
    vap_a = np.array([idx_to_va[int(x)] for x in pa_va], dtype=np.int64)
    vap_b = np.array([idx_to_va[int(x)] for x in pb_va], dtype=np.int64)
    val_acc = float(np.mean((va_preds_c[vap_a] > va_preds_c[vap_b]) == (y_comp[pa_va] > y_comp[pb_va])))
    print(f"[Colab Done] val_pw_acc={val_acc:.4f} | total_sec={time.time()-t0:.1f}s")

    out_dir = CONTENT / "model_b_transformer"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.float().cpu() for k, v in model.state_dict().items()},
            "model_name": model_name,
            "num_text_features": int(std_f.shape[1]),
            "hidden_proj": 256,
            "dropout": 0.15,
            "max_length": max_len,
            "val_pw_acc": round(val_acc, 6),
        },
        out_dir / "model.pt",
    )
    tok.save_pretrained(str(out_dir / "tokenizer"))

    tar_path = CONTENT / "model_b_transformer.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname="model_b_transformer")
    print(f"[Saved] {tar_path} ({tar_path.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
