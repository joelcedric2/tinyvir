#!/usr/bin/env python3
"""TinyVir-MM-Fast — Multimodal Short-Form Video A/B Grader CLI.

Scores and A/B-ranks 2+ local `.mp4` videos using audio pacing, editing/motion
dynamics, SigLIP2 keyframes, and spoken script features (`TinyVir-MM-Fast`, 209.5M).
Outputs per-head virality scores (comment, share, save, like, reach) and
actionable audio/editing pacing diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor, AutoTokenizer

_ROOT_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from common import DEFAULT_COMPOSITE_WEIGHTS, HEAD_NAMES, compute_composite_np, load_json
from extract_multimodal_features import (
    encode_siglip2_batch,
    extract_audio_for_video,
    extract_visual_for_video,
)
from features import apply_standardizer, extract_features_matrix
from train_baseline_lgbm import BGEPairwiseMLP
from train_neural_ranker import NeuralMultiHeadRanker
from train_phase2_ablations import MultimodalFusionMLP

# Val-fit Ranker normalization constants from Split-1 Row-11 training
_ROW11_RANKER_MEAN = 0.019432033801916326
_ROW11_RANKER_STD = 0.14891639294610617
_ROW11_TEMP_A = 11.886105007525893


def _ensure_ffmpeg_in_path() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        ff_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ff_dir = str(Path(ff_exe).parent)
        # imageio-ffmpeg binary may be named ffmpeg-linux-x86_64-*. Create a symlink named ffmpeg if needed.
        target_link = Path(ff_dir) / "ffmpeg"
        if Path(ff_exe).name != "ffmpeg" and not target_link.exists():
            try:
                os.symlink(ff_exe, target_link)
            except OSError:
                pass
        os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")
        return shutil.which("ffmpeg") or ff_exe
    except Exception:
        return None


def parse_weights(spec: str | None) -> dict[str, float]:
    weights = dict(DEFAULT_COMPOSITE_WEIGHTS)
    if not spec:
        return weights
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid weight spec '{part}'. Expected key=val.")
        k, v = part.split("=", 1)
        k = k.strip().lower()
        if k not in weights:
            raise ValueError(f"Unknown head '{k}'. Valid heads: {list(HEAD_NAMES)}")
        weights[k] = float(v)
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Sum of weights must be > 0")
    return {k: v / total for k, v in weights.items()}


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _apply_tabular_prep(x_raw: np.ndarray, prep: dict[str, Any]) -> np.ndarray:
    x_clean = np.where(np.isfinite(x_raw), x_raw, np.nan).astype(np.float64)
    x_imp = prep["imputer"].transform(x_clean)
    x_std = prep["scaler"].transform(x_imp).astype(np.float32)
    cz = float(prep.get("clip_z", 10.0))
    return np.clip(np.nan_to_num(x_std, nan=0.0, posinf=cz, neginf=-cz), -cz, cz)


def load_video_items(
    video_args: list[str],
    transcripts: list[str] | None = None,
    transcripts_json: Path | None = None,
    auto_transcribe: bool = False,
    hf_cache: Path | None = None,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    paths: list[Path] = []
    for raw in video_args:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.mp4")))
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Video path not found: {p}")

    if not paths:
        raise SystemExit("No .mp4 video files found.")

    json_map: dict[str, str] = {}
    json_list: list[str] = []
    if transcripts_json is not None:
        raw_j = json.loads(transcripts_json.read_text(encoding="utf-8"))
        if isinstance(raw_j, dict):
            json_map = {str(k): str(v) for k, v in raw_j.items()}
        elif isinstance(raw_j, list):
            json_list = [str(x) for x in raw_j]

    asr_pipe = None
    if auto_transcribe:
        from transformers import pipeline

        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-tiny.en",
            device=0 if device == "cuda" else -1,
            model_kwargs={"cache_dir": str(hf_cache)} if hf_cache else {},
        )

    items: list[dict[str, Any]] = []
    for idx, vp in enumerate(paths):
        txt = ""
        src = "none"
        if transcripts and idx < len(transcripts):
            cand = Path(transcripts[idx])
            if cand.exists() and cand.is_file():
                txt = cand.read_text(encoding="utf-8").strip()
                src = "file"
            else:
                txt = transcripts[idx].strip()
                src = "cli"
        elif vp.name in json_map or vp.stem in json_map:
            txt = json_map.get(vp.name, json_map.get(vp.stem, "")).strip()
            src = "json"
        elif idx < len(json_list):
            txt = json_list[idx].strip()
            src = "json"
        elif vp.with_suffix(".txt").exists():
            txt = vp.with_suffix(".txt").read_text(encoding="utf-8").strip()
            src = "sidecar_txt"
        elif asr_pipe is not None:
            import subprocess
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
                proc = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-i", str(vp), "-vn", "-ac", "1", "-ar", "16000", "-y", tmp_wav.name],
                    capture_output=True,
                )
                if proc.returncode == 0 and os.path.getsize(tmp_wav.name) > 1600:
                    out = asr_pipe(tmp_wav.name)
                    txt = str(out.get("text", "")).strip()
                    src = "whisper_tiny"

        items.append({"id": vp.stem, "path": str(vp.resolve()), "text": " ".join(txt.split()), "transcript_source": src})
    return items


def _score_phase1_script_tower(
    texts: list[str],
    bge_emb: np.ndarray,
    raw_txt_feats: np.ndarray,
    models_dir: Path,
    weights: dict[str, float],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run TinyVir-Sc-v1.0.0 script tower for Phase-2 anchor scores."""
    lgbm_dir = models_dir / "model_a_lgbm"
    mlp_dir = models_dir / "model_a_bge_mlp"
    trans_dir = models_dir / "model_b_transformer"
    ens_cfg = load_json(models_dir / "ensemble_config.json")

    std_lgbm = load_json(lgbm_dir / "feature_standardizer.json")
    x_lgbm = np.hstack([bge_emb, apply_standardizer(raw_txt_feats, std_lgbm)]).astype(np.float32)

    lgbm_heads = np.zeros((len(texts), len(HEAD_NAMES)), dtype=np.float32)
    for j, h in enumerate(HEAD_NAMES):
        booster = lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt"))
        lgbm_heads[:, j] = np.clip(booster.predict(x_lgbm), 0.0, 1.0)

    rk_raw = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt")).predict(x_lgbm).astype(np.float32)
    rk_st = ens_cfg.get("lgbm_ranker_norm", {"mean": 0.0, "std": 1.0})
    rk_norm = _sigmoid((rk_raw - float(rk_st["mean"])) / max(1e-6, float(rk_st["std"]))).astype(np.float32)

    std_mlp = load_json(mlp_dir / "feature_standardizer.json")
    x_mlp = np.hstack([bge_emb, apply_standardizer(raw_txt_feats, std_mlp)]).astype(np.float32)
    mlp_ckpt = torch.load(mlp_dir / "model.pt", map_location=device, weights_only=True)
    mlp = BGEPairwiseMLP(in_dim=mlp_ckpt["in_dim"], hidden_dim=mlp_ckpt["hidden_dim"], dropout=mlp_ckpt["dropout"]).to(device)
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()
    with torch.no_grad():
        mlp_heads = mlp(torch.from_numpy(x_mlp).to(device)).cpu().numpy()

    std_tr = load_json(trans_dir / "feature_standardizer.json")
    tr_f = apply_standardizer(raw_txt_feats, std_tr).astype(np.float32)
    tr_ckpt = torch.load(trans_dir / "head_and_meta.pt", map_location=device, weights_only=True)
    enc_dir = trans_dir / "encoder"
    tok = AutoTokenizer.from_pretrained(str(enc_dir))
    tr_model = NeuralMultiHeadRanker(
        model_name=str(enc_dir),
        num_text_features=tr_ckpt["num_text_features"],
        hidden_proj=tr_ckpt["hidden_proj"],
        dropout=0.0,
        gradient_checkpointing=False,
    ).to(device=device, dtype=torch.float32)
    tr_model.head.load_state_dict(tr_ckpt["head_state_dict"])
    tr_model.eval()
    tr_list = []
    max_len = int(tr_ckpt.get("max_length", 320))
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            enc = tok(texts[start : start + 16], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = tr_model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                text_features=torch.from_numpy(tr_f[start : start + 16]).to(device),
            )
            tr_list.append(out.cpu().numpy())
    tr_heads = np.vstack(tr_list).astype(np.float32)

    hb = ens_cfg["head_blend_weights"]
    sc_heads = (
        float(hb["lgbm_reg"]) * lgbm_heads
        + float(hb["bge_mlp"]) * mlp_heads
        + float(hb["transformer"]) * tr_heads
    ).astype(np.float32)

    mw = ens_cfg["model_weights"]
    sc_comp = (
        float(mw["lgbm_reg"]) * compute_composite_np(lgbm_heads, weights=weights)
        + float(mw["lgbm_ranker"]) * rk_norm
        + float(mw["bge_mlp"]) * compute_composite_np(mlp_heads, weights=weights)
        + float(mw["transformer"]) * compute_composite_np(tr_heads, weights=weights)
    ).astype(np.float32)
    return sc_heads, sc_comp


def score_videos(
    items: list[dict[str, Any]],
    models_dir: Path,
    hf_cache: Path,
    weights: dict[str, float],
    device: torch.device,
) -> dict[str, Any]:
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if device.type == "cuda":
        torch.backends.cudnn.enabled = False

    mm_fast_dir = models_dir / "tinyvir_mm_fast"
    if not mm_fast_dir.exists():
        raise FileNotFoundError(
            f"TinyVir-MM-Fast checkpoints not found at {mm_fast_dir}. "
            "Train or place Phase-2 checkpoints under ./models/tinyvir_mm_fast/."
        )

    cfg = load_json(mm_fast_dir / "ensemble_config.json")
    prep = joblib.load(mm_fast_dir / "split1_preprocessors.joblib")
    mlps_ckpt = torch.load(mm_fast_dir / "tinyvir_mm_fast_split1_mlps.pt", map_location=device, weights_only=True)
    audio_cols: list[str] = cfg["audio_cols"]
    edit_cols: list[str] = cfg["edit_cols"]

    # 1. Extract audio + editing/motion + 8 keyframes per video
    if _ensure_ffmpeg_in_path() is None:
        print(
            "[warn] ffmpeg not found in PATH (and imageio-ffmpeg unavailable); audio features will default to 0.",
            file=sys.stderr,
        )
    audio_rows, edit_rows, sig_items = [], [], []
    for idx, it in enumerate(items):
        wc = len(it["text"].split())
        af, _ = extract_audio_for_video(it["path"], row_idx=idx, video_id=idx, word_count=wc)
        ef, sig_imgs, _ = extract_visual_for_video(it["path"], row_idx=idx, video_id=idx)
        if sig_imgs is None or len(sig_imgs) != 8:
            from PIL import Image

            sig_imgs = [Image.new("RGB", (224, 224), color=(0, 0, 0)) for _ in range(8)]
        audio_rows.append(af)
        edit_rows.append(ef)
        sig_items.append((idx, sig_imgs))

    audio_raw = np.array([[float(r.get(c, 0.0)) for c in audio_cols] for r in audio_rows], dtype=np.float32)
    edit_raw = np.array([[float(r.get(c, 0.0)) for c in edit_cols] for r in edit_rows], dtype=np.float32)

    # 2. Encode SigLIP2 keyframes
    sig_proc = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224", cache_dir=str(hf_cache), use_fast=False)
    sig_model = AutoModel.from_pretrained("google/siglip2-base-patch16-224", cache_dir=str(hf_cache)).to(device)
    sig_model.eval()
    sig_map = encode_siglip2_batch(sig_items, sig_proc, sig_model, str(device))

    mean_emb = np.vstack([sig_map[i][0].astype(np.float32) for i in range(len(items))])
    hook_emb = np.vstack([sig_map[i][1].astype(np.float32) for i in range(len(items))])
    vdyn_raw = np.vstack([sig_map[i][2].astype(np.float32) for i in range(len(items))])

    # 3. Script tower (BGE + 37 text features + Phase-1 TinyVir-Sc-v1.0.0)
    texts = [it["text"] for it in items]
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(hf_cache))
    bge_emb = bge.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    raw_txt_feats = extract_features_matrix(texts)
    sc_heads, sc_comp = _score_phase1_script_tower(texts, bge_emb, raw_txt_feats, models_dir, weights, device)

    # 4. Assemble Phase-2 multimodal tensors using train-fit preprocessors
    x_txt = apply_standardizer(raw_txt_feats, prep["txt_std_stats"]).astype(np.float32)
    x_script_n = np.hstack([bge_emb, x_txt]).astype(np.float32)
    x_audio = _apply_tabular_prep(audio_raw, prep["audio_prep"])
    x_edit = _apply_tabular_prep(edit_raw, prep["edit_prep"])
    x_ae = np.hstack([x_audio, x_edit]).astype(np.float32)

    vp = prep["vis_prep"]
    z_vdyn = _apply_tabular_prep(vdyn_raw, vp["vdyn_prep"])
    x_vis_l = np.hstack([vp["svd_mean"].transform(mean_emb), vp["svd_hook"].transform(hook_emb), z_vdyn]).astype(np.float32)
    x_vis_n = np.hstack([mean_emb, hook_emb, z_vdyn]).astype(np.float32)
    x_tab = np.hstack([bge_emb, x_txt, x_ae, x_vis_l]).astype(np.float32)

    # 5. Predict Row 11 (TinyVir-MM-Fast) towers
    lgbm_dir = mm_fast_dir / "split1" / "row11_tinyvir_mm_fast" / "lgbm"
    mm_lgbm_heads = np.zeros((len(items), len(HEAD_NAMES)), dtype=np.float32)
    for j, h in enumerate(HEAD_NAMES):
        mm_lgbm_heads[:, j] = np.clip(lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt")).predict(x_tab), 0.0, 1.0)
    rk_raw = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt")).predict(x_tab).astype(np.float32)
    rk_norm = _sigmoid((rk_raw - _ROW11_RANKER_MEAN) / _ROW11_RANKER_STD).astype(np.float32)

    f_ck = mlps_ckpt["fusion_mlp"]
    fusion_mlp = MultimodalFusionMLP(
        script_dim=f_ck["script_dim"], ae_dim=f_ck["ae_dim"], vis_dim=f_ck["vis_dim"],
        hidden_dim=f_ck["hidden_dim"], dropout=f_ck["dropout"],
    ).to(device)
    fusion_mlp.load_state_dict(f_ck["state_dict"])
    fusion_mlp.eval()

    p_ck = mlps_ckpt["pure_mm_mlp"]
    pure_mlp = MultimodalFusionMLP(
        script_dim=0, ae_dim=p_ck["ae_dim"], vis_dim=p_ck["vis_dim"],
        hidden_dim=p_ck["hidden_dim"], dropout=p_ck["dropout"],
    ).to(device)
    pure_mlp.load_state_dict(p_ck["state_dict"])
    pure_mlp.eval()

    with torch.no_grad():
        fus_heads = fusion_mlp(
            torch.from_numpy(x_script_n).to(device),
            torch.from_numpy(x_ae).to(device),
            torch.from_numpy(x_vis_n).to(device),
        ).cpu().numpy()
        pur_heads = pure_mlp(None, torch.from_numpy(x_ae).to(device), torch.from_numpy(x_vis_n).to(device)).cpu().numpy()

    w_cfg = cfg["split1_weights"]["row11_tinyvir_mm_fast"]["weights"]
    w_sc = float(w_cfg["tinyvir_sc_v1_0_0"])
    w_lgb = float(w_cfg["row11_tinyvir_mm_fast_lgbm_reg"])
    w_rk = float(w_cfg["row11_tinyvir_mm_fast_lgbm_rank"])
    w_fus = float(w_cfg["row11_tinyvir_mm_fast_fusion_mlp"])
    w_pur = float(w_cfg["row11_tinyvir_mm_fast_pure_mm_mlp"])

    head_denom = max(1e-6, w_sc + w_lgb + w_fus + w_pur)
    blended_heads = (w_sc * sc_heads + w_lgb * mm_lgbm_heads + w_fus * fus_heads + w_pur * pur_heads) / head_denom

    final_comp = (
        w_sc * sc_comp
        + w_lgb * compute_composite_np(mm_lgbm_heads, weights=weights)
        + w_rk * rk_norm
        + w_fus * compute_composite_np(fus_heads, weights=weights)
        + w_pur * compute_composite_np(pur_heads, weights=weights)
    ).astype(np.float32)

    results = []
    for i, it in enumerate(items):
        af, ef = audio_rows[i], edit_rows[i]
        head_dict = {h: round(float(blended_heads[i, j]), 4) for j, h in enumerate(HEAD_NAMES)}
        results.append({
            "id": it["id"],
            "path": it["path"],
            "transcript_source": it["transcript_source"],
            "word_count": len(it["text"].split()),
            "composite": round(float(final_comp[i]), 4),
            "heads": head_dict,
            "diagnostics": {
                "duration_sec": round(float(ef["video_dur_sec"]), 1),
                "has_audio": bool(af["has_audio"] > 0.5),
                "true_wpm": round(float(af["true_wpm"]), 1),
                "hook_to_body_rms_ratio": round(float(af["hook_to_body_rms_ratio"]), 2),
                "silence_ratio": round(float(af["silence_ratio"]), 3),
                "tempo_bpm": round(float(af["tempo_bpm"]), 1),
                "cuts_per_sec": round(float(ef["cuts_per_sec"]), 2),
                "hook_3s_cut_count": int(ef["hook_3s_cut_count"]),
                "median_shot_len_sec": round(float(ef["median_shot_len_sec"]), 2),
                "motion_mean": round(float(ef["motion_mean"]), 2),
                "hook_to_body_motion_ratio": round(float(ef["hook_to_body_motion_ratio"]), 2),
                "face_in_hook_3s": bool(ef["face_in_hook_3s"] > 0.5),
                "face_present_ratio": round(float(ef["face_present_ratio"]), 2),
                "visual_consec_sim": round(float(vdyn_raw[i, 0]), 3),
            },
        })

    results.sort(key=lambda r: r["composite"], reverse=True)
    top_comp = results[0]["composite"]
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank
        r["win_prob_vs_top"] = round(float(_sigmoid(_ROW11_TEMP_A * (r["composite"] - top_comp))), 4)

    return {
        "model": "TinyVir-MM-Fast (209.5M)",
        "device": str(device),
        "composite_weights": {k: round(v, 4) for k, v in weights.items()},
        "n_videos": len(results),
        "rankings": results,
    }


def format_table(payload: dict[str, Any]) -> str:
    lines = [
        f"TinyVir-MM-Fast Multimodal A/B Grader | device={payload['device']} | weights={payload['composite_weights']}",
        "-" * 116,
        f"{'Rank':>4}  {'Video ID':<22}  {'Dur(s)':>6}  {'Comp':>6}  {'Comm':>6}  {'Share':>6}  {'Save':>6}  {'Like':>6}  {'Reach':>6}  {'Cuts/s':>6}  {'HookCuts':>8}  {'Motion':>6}  {'FaceHook':>8}",
        "-" * 116,
    ]
    for r in payload["rankings"]:
        h = r["heads"]
        d = r["diagnostics"]
        lines.append(
            f"{r['rank']:>4}  {r['id'][:22]:<22}  {d['duration_sec']:>6.1f}  {r['composite']:>6.4f}  "
            f"{h['comment']:>6.4f}  {h['share']:>6.4f}  {h['save']:>6.4f}  {h['like']:>6.4f}  {h['reach']:>6.4f}  "
            f"{d['cuts_per_sec']:>6.2f}  {d['hook_3s_cut_count']:>8d}  {d['motion_mean']:>6.2f}  {str(d['face_in_hook_3s']):>8}"
        )
    lines.append("-" * 116)
    lines.append("Audio & Pacing Diagnostics:")
    for r in payload["rankings"]:
        d = r["diagnostics"]
        lines.append(
            f"  #{r['rank']} {r['id']}: audio={d['has_audio']}, wpm={d['true_wpm']}, "
            f"hook/body_rms={d['hook_to_body_rms_ratio']}, silence={d['silence_ratio']:.1%}, "
            f"bpm={d['tempo_bpm']}, shot_med={d['median_shot_len_sec']}s, "
            f"hook/body_motion={d['hook_to_body_motion_ratio']}, face_ratio={d['face_present_ratio']:.0%}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyVir-MM-Fast: Score and A/B-rank 2+ local .mp4 videos.")
    parser.add_argument("--videos", nargs="+", required=True, help="Paths to 2+ .mp4 files (or a directory of .mp4s).")
    parser.add_argument("--transcripts", nargs="+", default=None, help="Optional spoken transcripts (strings or .txt paths) matching --videos.")
    parser.add_argument("--transcripts_json", type=Path, default=None, help="Optional JSON mapping filename/stem -> transcript.")
    parser.add_argument("--auto_transcribe", action="store_true", help="Transcribe audio with whisper-tiny.en when no transcript is given.")
    parser.add_argument("--weights", type=str, default=None, help="Custom head weights, e.g. share=0.5,comment=0.3,save=0.2")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Inference device.")
    parser.add_argument("--models_dir", type=Path, default=None, help="Model checkpoints directory (defaults to ./models).")
    parser.add_argument("--hf_cache", type=Path, default=None, help="Hugging Face cache directory (defaults to ./.hf_cache).")
    parser.add_argument("--out_json", type=Path, default=None, help="Optional path to save structured JSON output.")
    parser.add_argument("--json_only", action="store_true", help="Print only JSON output.")
    args = parser.parse_args()

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)
    models_dir = args.models_dir if args.models_dir is not None else (_ROOT_DIR / "models")
    hf_cache = args.hf_cache if args.hf_cache is not None else (_ROOT_DIR / ".hf_cache")

    weights = parse_weights(args.weights)
    items = load_video_items(
        video_args=args.videos,
        transcripts=args.transcripts,
        transcripts_json=args.transcripts_json,
        auto_transcribe=args.auto_transcribe,
        hf_cache=hf_cache,
        device=dev_str,
    )
    payload = score_videos(items=items, models_dir=models_dir, hf_cache=hf_cache, weights=weights, device=device)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.json_only:
        print(json.dumps(payload, indent=2))
    else:
        print(format_table(payload))


if __name__ == "__main__":
    main()
