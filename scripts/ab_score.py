#!/usr/bin/env python3
"""TinyVir-Sc-v1.0.0 — A/B Viral Script Grader CLI (System-1 Phase-1 Multi-Head Ensemble).

Scores and ranks 2-100 unposted draft scripts strictly from spoken text.
Run directly on Dell with /home/cedricjoel2/tinyvir/.venv/bin/python,
or from Mac using `--remote dell`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = _ROOT_DIR / "src"

HEAD_NAMES: tuple[str, ...] = ("comment", "share", "save", "like", "reach")
DEFAULT_COMPOSITE_WEIGHTS: dict[str, float] = {
    "comment": 0.35,
    "share": 0.25,
    "save": 0.15,
    "reach": 0.15,
    "like": 0.10,
}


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


def load_input_scripts(args: argparse.Namespace) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []

    if args.stdin:
        raw = sys.stdin.read().strip()
        if raw.startswith("[") or raw.startswith("{"):
            data = json.loads(raw)
            if isinstance(data, dict) and "scripts" in data:
                data = data["scripts"]
            if isinstance(data, list):
                for idx, entry in enumerate(data):
                    if isinstance(entry, str):
                        items.append({"id": f"script_{idx + 1}", "text": entry})
                    elif isinstance(entry, dict):
                        sid = str(entry.get("id") or entry.get("name") or f"script_{idx + 1}")
                        txt = str(entry.get("text") or entry.get("script") or entry.get("clean_transcript") or "")
                        items.append({"id": sid, "text": txt})
        else:
            for idx, block in enumerate([b.strip() for b in raw.split("\n---\n") if b.strip()]):
                items.append({"id": f"script_{idx + 1}", "text": block})

    if args.scripts_json:
        data = json.loads(Path(args.scripts_json).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "scripts" in data:
            data = data["scripts"]
        for idx, entry in enumerate(data):
            if isinstance(entry, str):
                items.append({"id": f"script_{idx + 1}", "text": entry})
            elif isinstance(entry, dict):
                sid = str(entry.get("id") or entry.get("name") or f"script_{idx + 1}")
                txt = str(entry.get("text") or entry.get("script") or entry.get("clean_transcript") or "")
                items.append({"id": sid, "text": txt})

    if args.files:
        for fp in args.files:
            p = Path(fp)
            if p.is_dir():
                for child in sorted(p.glob("*.txt")):
                    items.append({"id": child.stem, "text": child.read_text(encoding="utf-8").strip()})
            else:
                items.append({"id": p.stem, "text": p.read_text(encoding="utf-8").strip()})

    if args.texts:
        for idx, txt in enumerate(args.texts):
            items.append({"id": f"draft_{idx + 1}", "text": txt})

    if not items:
        raise SystemExit("No scripts provided. Use --texts, --files, --scripts_json, or --stdin.")
    return items


def _clean_text(t: str) -> str:
    return " ".join(t.split())


def score_locally(
    items: list[dict[str, str]],
    models_dir: Path,
    model_choice: str,
    weights: dict[str, float],
    hf_cache: Path,
    hardened: bool = False,
) -> dict[str, Any]:
    os.environ.setdefault("HF_HOME", str(hf_cache))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))

    import lightgbm as lgb
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    from common import compute_composite_np, load_json
    from features import (
        HARDENED_FEATURE_NAMES,
        apply_standardizer,
        canonicalize_script_text,
        extract_features_matrix,
        extract_hardened_features_matrix,
        extract_script_features,
    )
    from train_baseline_lgbm import BGEPairwiseMLP
    from train_neural_ranker import NeuralMultiHeadRanker

    texts = [_clean_text(it["text"]) for it in items]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if hardened:
        hard_dir = models_dir / "hardened_v2"
        if not hard_dir.exists():
            raise FileNotFoundError(f"Hardened checkpoint directory not found: {hard_dir}")
        canon_texts = [canonicalize_script_text(t) for t in texts]
        std_stats = load_json(hard_dir / "feature_standardizer_33.json")
        hard_feats = extract_hardened_features_matrix(texts)
        std_feats = apply_standardizer(hard_feats, std_stats)

        pareto_cfg_path = hard_dir / "pareto_ensemble_config.json"
        use_pareto = pareto_cfg_path.exists() and model_choice == "ensemble"

        bge = SentenceTransformer(
            "BAAI/bge-small-en-v1.5",
            device=str(device),
            cache_folder=str(hf_cache),
        )
        bge_emb = bge.encode(
            canon_texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        x_canon = np.hstack([bge_emb, std_feats]).astype(np.float32)

        def _sigmoid(arr: np.ndarray) -> np.ndarray:
            return (1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))).astype(np.float32)

        def _score_fix_b() -> tuple[dict[str, np.ndarray], np.ndarray]:
            ens_cfg_b = load_json(hard_dir / "hardened_ensemble_config.json")
            pm: dict[str, np.ndarray] = {}
            if model_choice in ("ensemble", "lgbm") and (hard_dir / "lgbm" / "lgbm_head_comment.txt").exists():
                preds = np.zeros((len(canon_texts), len(HEAD_NAMES)), dtype=np.float32)
                for i, h in enumerate(HEAD_NAMES):
                    booster = lgb.Booster(model_file=str(hard_dir / "lgbm" / f"lgbm_head_{h}.txt"))
                    preds[:, i] = np.clip(booster.predict(x_canon), 0.0, 1.0)
                pm["lgbm_reg"] = preds
            if model_choice in ("ensemble", "bge_mlp") and (hard_dir / "bge_mlp.pt").exists():
                mlp = BGEPairwiseMLP(in_dim=x_canon.shape[1], hidden_dim=256, dropout=0.2).to(device)
                mlp.load_state_dict(torch.load(hard_dir / "bge_mlp.pt", map_location=device, weights_only=True))
                mlp.eval()
                with torch.no_grad():
                    pm["bge_mlp"] = mlp(torch.from_numpy(x_canon).to(device)).cpu().numpy()
            tr_dir = hard_dir / "transformer"
            if model_choice in ("ensemble", "transformer") and (tr_dir / "head_and_meta.pt").exists():
                ckpt = torch.load(tr_dir / "head_and_meta.pt", map_location=device, weights_only=True)
                enc_dir = tr_dir / "encoder"
                tok = AutoTokenizer.from_pretrained(str(enc_dir))
                model = NeuralMultiHeadRanker(
                    model_name=str(enc_dir),
                    num_text_features=int(ckpt.get("num_text_features", len(HARDENED_FEATURE_NAMES))),
                    hidden_proj=int(ckpt.get("hidden_proj", 256)),
                    dropout=0.0,
                    gradient_checkpointing=False,
                ).to(device=device, dtype=torch.float32)
                model.head.load_state_dict(ckpt["head_state_dict"])
                model.eval()
                out_list = []
                max_len = int(ckpt.get("max_length", 320))
                with torch.no_grad():
                    for start in range(0, len(canon_texts), 16):
                        enc = tok(canon_texts[start : start + 16], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                        out = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device), text_features=torch.from_numpy(std_feats[start : start + 16]).to(device))
                        out_list.append(out.cpu().numpy())
                pm["transformer"] = np.vstack(out_list).astype(np.float32)
            hb = ens_cfg_b.get("weights", {"lgbm_reg": 0.5, "bge_mlp": 0.1, "transformer": 0.4})
            avail = {k: float(hb.get(k, 1.0)) for k in pm}
            w_sum = sum(avail.values()) or 1.0
            uw = {k: v / w_sum for k, v in avail.items()}
            blended_h = sum(uw[k] * pm[k] for k in pm)
            return pm, blended_h

        pm_b, heads_b = _score_fix_b()
        comp_b = compute_composite_np(heads_b, weights=weights)

        if use_pareto:
            from features import FEATURE_NAMES, SHOUTING_FEATURES
            pcfg = load_json(pareto_cfg_path)
            fix_a_dir = hard_dir / "fix_a"
            lgb_a = np.zeros((len(canon_texts), len(HEAD_NAMES)), dtype=np.float32)
            for i, h in enumerate(HEAD_NAMES):
                lgb_a[:, i] = np.clip(lgb.Booster(model_file=str(fix_a_dir / "lgbm" / f"lgbm_head_{h}.txt")).predict(x_canon), 0.0, 1.0)
            rk_raw_a = lgb.Booster(model_file=str(fix_a_dir / "lgbm" / "lgbm_lambdarank.txt")).predict(x_canon).astype(np.float32)
            rk_st = pcfg["fix_a_ranker_norm"]
            rk_norm_a = _sigmoid((rk_raw_a - float(rk_st["mean"])) / max(1e-6, float(rk_st["std"])))
            mlp_a = BGEPairwiseMLP(in_dim=x_canon.shape[1], hidden_dim=256, dropout=0.2).to(device)
            mlp_a.load_state_dict(torch.load(fix_a_dir / "mlp.pt", map_location=device, weights_only=True))
            mlp_a.eval()
            with torch.no_grad():
                mlp_a_h = mlp_a(torch.from_numpy(x_canon).to(device)).cpu().numpy()

            trans_orig_dir = models_dir / "model_b_transformer"
            ckpt_o = torch.load(trans_orig_dir / "head_and_meta.pt", map_location=device, weights_only=True)
            std_37 = apply_standardizer(extract_features_matrix(canon_texts), load_json(trans_orig_dir / "feature_standardizer.json"))
            for s in SHOUTING_FEATURES:
                std_37[:, FEATURE_NAMES.index(s)] = 0.0
            tok_o = AutoTokenizer.from_pretrained(str(trans_orig_dir / "encoder"))
            mod_o = NeuralMultiHeadRanker(model_name=str(trans_orig_dir / "encoder"), num_text_features=ckpt_o["num_text_features"], hidden_proj=ckpt_o["hidden_proj"], dropout=0.0, gradient_checkpointing=False).to(device=device, dtype=torch.float32)
            mod_o.head.load_state_dict(ckpt_o["head_state_dict"])
            mod_o.eval()
            tr_o_list = []
            with torch.no_grad():
                for start in range(0, len(canon_texts), 16):
                    enc = tok_o(canon_texts[start : start + 16], padding=True, truncation=True, max_length=int(ckpt_o.get("max_length", 320)), return_tensors="pt")
                    tr_o_list.append(mod_o(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device), text_features=torch.from_numpy(std_37[start : start + 16]).to(device)).cpu().numpy())
            tr_a_h = np.vstack(tr_o_list).astype(np.float32)

            wa = pcfg["fix_a_weights"]
            comp_a = (
                float(wa["lgbm_reg"]) * compute_composite_np(lgb_a, weights=weights)
                + float(wa["lgbm_ranker"]) * rk_norm_a
                + float(wa["bge_mlp"]) * compute_composite_np(mlp_a_h, weights=weights)
                + float(wa["transformer"]) * compute_composite_np(tr_a_h, weights=weights)
            ).astype(np.float32)
            alpha_a = float(pcfg["alpha_fix_a"])
            alpha_b = float(pcfg["alpha_fix_b"])
            final_comp = (alpha_a * comp_a + alpha_b * comp_b).astype(np.float32)

            wa_h_sum = float(wa["lgbm_reg"]) + float(wa["bge_mlp"]) + float(wa["transformer"])
            heads_a = (float(wa["lgbm_reg"]) * lgb_a + float(wa["bge_mlp"]) * mlp_a_h + float(wa["transformer"]) * tr_a_h) / max(1e-6, wa_h_sum)
            blended_heads = (alpha_a * heads_a + alpha_b * heads_b).astype(np.float32)
            mode_label = "pareto_hardened_v2"
            models_loaded = ["fix_a_4model", "fix_b_adversarial"]
            used_weights = {"fix_a": alpha_a, "fix_b": alpha_b}
        else:
            final_comp = comp_b
            blended_heads = heads_b
            mode_label = f"{model_choice}_hardened_v2"
            models_loaded = sorted(pm_b.keys())
            used_weights = {k: 1.0 for k in models_loaded}

        results = []
        for i, item in enumerate(items):
            feats = extract_script_features(canon_texts[i])
            head_dict = {h: round(float(blended_heads[i, j]), 4) for j, h in enumerate(HEAD_NAMES)}
            results.append({
                "id": item["id"],
                "word_count": int(feats["word_count"]),
                "est_duration_sec": round(float(feats["est_duration_sec"]), 1),
                "hook_word_count": int(feats["hook_word_count"]),
                "composite": round(float(final_comp[i]), 4),
                "heads": head_dict,
                "hook_preview": canon_texts[i][:90] + ("..." if len(canon_texts[i]) > 90 else ""),
            })
        results.sort(key=lambda r: r["composite"], reverse=True)
        for rank, r in enumerate(results, start=1):
            r["rank"] = rank
        return {
            "model_mode": mode_label,
            "models_loaded": models_loaded,
            "head_blend_weights": used_weights,
            "composite_weights": {k: round(v, 4) for k, v in weights.items()},
            "n_scripts": len(results),
            "rankings": results,
        }

    raw_feats = extract_features_matrix(texts)

    ens_cfg_path = models_dir / "ensemble_config.json"
    ens_cfg = load_json(ens_cfg_path) if ens_cfg_path.exists() else {}

    per_model_heads: dict[str, np.ndarray] = {}
    ranker_norm_score: np.ndarray | None = None

    lgbm_dir = models_dir / "model_a_lgbm"
    mlp_dir = models_dir / "model_a_bge_mlp"
    trans_dir = models_dir / "model_b_transformer"

    need_bge = model_choice in ("ensemble", "lgbm", "bge_mlp") and (
        lgbm_dir.exists() or mlp_dir.exists()
    )
    bge_emb = None
    if need_bge:
        bge = SentenceTransformer(
            "BAAI/bge-small-en-v1.5",
            device=str(device),
            cache_folder=str(hf_cache),
        )
        bge_emb = bge.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

    if model_choice in ("ensemble", "lgbm") and (lgbm_dir / "lgbm_head_comment.txt").exists():
        std_stats = load_json(lgbm_dir / "feature_standardizer.json")
        x_lgbm = np.hstack([bge_emb, apply_standardizer(raw_feats, std_stats)]).astype(np.float32)
        preds = np.zeros((len(texts), len(HEAD_NAMES)), dtype=np.float32)
        for i, h in enumerate(HEAD_NAMES):
            booster = lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt"))
            preds[:, i] = np.clip(booster.predict(x_lgbm), 0.0, 1.0)
        per_model_heads["lgbm_reg"] = preds

        rk_path = lgbm_dir / "lgbm_lambdarank.txt"
        if rk_path.exists():
            rk_booster = lgb.Booster(model_file=str(rk_path))
            rk_raw = rk_booster.predict(x_lgbm).astype(np.float32)
            rk_norm_stats = ens_cfg.get("lgbm_ranker_norm", {"mean": 0.0, "std": 1.0})
            z = np.clip(
                (rk_raw - float(rk_norm_stats["mean"])) / max(1e-6, float(rk_norm_stats["std"])),
                -8.0,
                8.0,
            )
            ranker_norm_score = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)

    if model_choice in ("ensemble", "bge_mlp") and (mlp_dir / "model.pt").exists():
        std_stats = load_json(mlp_dir / "feature_standardizer.json")
        x_mlp = np.hstack([bge_emb, apply_standardizer(raw_feats, std_stats)]).astype(np.float32)
        ckpt = torch.load(mlp_dir / "model.pt", map_location=device, weights_only=True)
        mlp = BGEPairwiseMLP(
            in_dim=ckpt["in_dim"],
            hidden_dim=ckpt["hidden_dim"],
            dropout=ckpt["dropout"],
        ).to(device)
        mlp.load_state_dict(ckpt["state_dict"])
        mlp.eval()
        with torch.no_grad():
            per_model_heads["bge_mlp"] = mlp(torch.from_numpy(x_mlp).to(device)).cpu().numpy()

    if model_choice in ("ensemble", "transformer") and (trans_dir / "head_and_meta.pt").exists():
        std_stats = load_json(trans_dir / "feature_standardizer.json")
        std_f = apply_standardizer(raw_feats, std_stats)
        ckpt = torch.load(trans_dir / "head_and_meta.pt", map_location=device, weights_only=True)
        enc_dir = trans_dir / "encoder"
        tok = AutoTokenizer.from_pretrained(str(enc_dir))
        model = NeuralMultiHeadRanker(
            model_name=str(enc_dir),
            num_text_features=ckpt["num_text_features"],
            hidden_proj=ckpt["hidden_proj"],
            dropout=0.0,
            gradient_checkpointing=False,
        ).to(device=device, dtype=torch.float32)
        model.head.load_state_dict(ckpt["head_state_dict"])
        model.eval()
        out_list = []
        max_len = int(ckpt.get("max_length", 320))
        with torch.no_grad():
            for start in range(0, len(texts), 16):
                enc = tok(
                    texts[start : start + 16],
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                out = model(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                    text_features=torch.from_numpy(std_f[start : start + 16]).to(device),
                )
                out_list.append(out.cpu().numpy())
        per_model_heads["transformer"] = np.vstack(out_list).astype(np.float32)

    if not per_model_heads:
        raise FileNotFoundError(f"No trained checkpoints found in {models_dir}")

    # Blend 5 heads across available models
    if len(per_model_heads) == 1:
        only_name = next(iter(per_model_heads))
        blended_heads = per_model_heads[only_name]
        used_weights = {only_name: 1.0}
    else:
        hb = ens_cfg.get(
            "head_blend_weights",
            {"lgbm_reg": 0.25, "bge_mlp": 0.25, "transformer": 0.50},
        )
        avail = {k: float(hb.get(k, 1.0)) for k in per_model_heads}
        w_sum = sum(avail.values()) or 1.0
        used_weights = {k: v / w_sum for k, v in avail.items()}
        blended_heads = sum(used_weights[k] * per_model_heads[k] for k in per_model_heads)

    comp_heads = compute_composite_np(blended_heads, weights=weights)

    # Check if default weights + ensemble mode -> include calibrated lgbm_ranker signal if available
    using_default_weights = all(
        abs(weights[h] - DEFAULT_COMPOSITE_WEIGHTS[h]) < 1e-6 for h in HEAD_NAMES
    )
    if (
        model_choice == "ensemble"
        and using_default_weights
        and ranker_norm_score is not None
        and "model_weights" in ens_cfg
    ):
        mw = ens_cfg["model_weights"]
        rk_w = float(mw.get("lgbm_ranker", 0.0))
        final_comp = (1.0 - rk_w) * comp_heads + rk_w * ranker_norm_score
    else:
        final_comp = comp_heads

    results = []
    for i, item in enumerate(items):
        feats = extract_script_features(texts[i])
        head_dict = {h: round(float(blended_heads[i, j]), 4) for j, h in enumerate(HEAD_NAMES)}
        row = {
            "id": item["id"],
            "word_count": int(feats["word_count"]),
            "est_duration_sec": round(float(feats["est_duration_sec"]), 1),
            "hook_word_count": int(feats["hook_word_count"]),
            "composite": round(float(final_comp[i]), 4),
            "heads": head_dict,
            "hook_preview": texts[i][:90] + ("..." if len(texts[i]) > 90 else ""),
        }
        if ranker_norm_score is not None:
            row["lgbm_ranker_norm"] = round(float(ranker_norm_score[i]), 4)
        results.append(row)

    results.sort(key=lambda r: r["composite"], reverse=True)
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    return {
        "model_mode": model_choice,
        "models_loaded": sorted(per_model_heads.keys()),
        "head_blend_weights": {k: round(v, 4) for k, v in used_weights.items()},
        "composite_weights": {k: round(v, 4) for k, v in weights.items()},
        "n_scripts": len(results),
        "rankings": results,
    }


def format_table(payload: dict[str, Any]) -> str:
    lines = [
        f"System-1 Viral Script A/B Grader | models={','.join(payload['models_loaded'])} | "
        f"weights={payload['composite_weights']}",
        "-" * 108,
        f"{'Rank':>4}  {'ID':<20}  {'Words':>5}  {'EstSec':>6}  {'Comp':>6}  "
        f"{'Comm':>6}  {'Share':>6}  {'Save':>6}  {'Like':>6}  {'Reach':>6}  Hook",
        "-" * 108,
    ]
    for r in payload["rankings"]:
        h = r["heads"]
        lines.append(
            f"{r['rank']:>4}  {r['id'][:20]:<20}  {r['word_count']:>5}  {r['est_duration_sec']:>6.1f}  "
            f"{r['composite']:>6.4f}  {h['comment']:>6.4f}  {h['share']:>6.4f}  "
            f"{h['save']:>6.4f}  {h['like']:>6.4f}  {h['reach']:>6.4f}  {r['hook_preview'][:32]}"
        )
    lines.append("-" * 108)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyVir-Sc-v1.0.0: Score and A/B-rank draft video scripts.")
    parser.add_argument("--texts", nargs="+", help="Draft scripts passed directly as arguments.")
    parser.add_argument("--files", nargs="+", help="Paths to .txt script files or directories.")
    parser.add_argument("--scripts_json", type=str, help="JSON file of scripts.")
    parser.add_argument("--stdin", action="store_true", help="Read JSON or --- separated scripts from stdin.")
    parser.add_argument("--weights", type=str, default=None, help="e.g. comment=0.35,share=0.25,save=0.15,reach=0.15,like=0.10")
    parser.add_argument("--model", type=str, default="ensemble", choices=["ensemble", "transformer", "bge_mlp", "lgbm"])
    parser.add_argument("--hardened", action="store_true", help="Use Goodhart-hardened v2 models (canonicalized text + 33 features).")
    parser.add_argument("--models_dir", type=Path, default=None, help="Directory with model checkpoints (defaults to ./models).")
    parser.add_argument("--hf_cache", type=Path, default=None, help="Hugging Face cache directory (defaults to ./.hf_cache).")
    parser.add_argument("--remote", type=str, default=None, help="Optional SSH host (e.g. 'dell') to score remotely.")
    parser.add_argument("--out_json", type=Path, default=None, help="Save structured JSON output to path.")
    parser.add_argument("--json_only", action="store_true", help="Print only structured JSON to stdout.")
    args = parser.parse_args()

    weights = parse_weights(args.weights)
    items = load_input_scripts(args)

    if args.remote:
        remote_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            args.remote,
            "/home/cedricjoel2/tinyvir/.venv/bin/python",
            "/home/cedricjoel2/tinyvir/scripts/ab_score.py",
            "--stdin",
            "--json_only",
            "--model",
            args.model,
        ]
        if args.models_dir is not None:
            remote_cmd.extend(["--models_dir", str(args.models_dir)])
        if args.hf_cache is not None:
            remote_cmd.extend(["--hf_cache", str(args.hf_cache)])
        if args.weights:
            remote_cmd.extend(["--weights", args.weights])
        if args.hardened:
            remote_cmd.append("--hardened")
        proc = subprocess.run(
            remote_cmd,
            input=json.dumps(items),
            text=True,
            capture_output=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
    else:
        models_dir = args.models_dir if args.models_dir is not None else (_ROOT_DIR / "models")
        hf_cache = args.hf_cache if args.hf_cache is not None else (_ROOT_DIR / ".hf_cache")
        payload = score_locally(
            items=items,
            models_dir=models_dir,
            model_choice=args.model,
            weights=weights,
            hf_cache=hf_cache,
            hardened=args.hardened,
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.json_only:
        print(json.dumps(payload, indent=2))
    else:
        print(format_table(payload))
        print("\nJSON Summary:")
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
