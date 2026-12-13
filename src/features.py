"""Deterministic, strictly text-only structural features for short-form video scripts.

No metadata (creator, hashtags, description, duration_ms, timestamps) is ever used.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_RE = re.compile(
    r"(?:\$?\d+(?:[.,]\d+)?%?"
    r"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"hundred|thousand|million|billion|percent)\b)",
    re.IGNORECASE,
)

_SECOND_PERSON = frozenset(
    {"you", "your", "yours", "you're", "you've", "you'll", "you'd", "yourself"}
)
_FIRST_PERSON = frozenset(
    {"i", "me", "my", "mine", "i'm", "i've", "i'll", "i'd", "we", "us", "our", "we're"}
)
_CONTRAST_WORDS = frozenset(
    {
        "but",
        "however",
        "actually",
        "instead",
        "except",
        "yet",
        "though",
        "although",
        "despite",
        "truth",
        "wrong",
        "lie",
        "myth",
        "catch",
        "plot",
    }
)
_CURIOSITY_WORDS = frozenset(
    {
        "why",
        "how",
        "what",
        "secret",
        "secrets",
        "hidden",
        "nobody",
        "never",
        "stop",
        "mistake",
        "mistakes",
        "weird",
        "crazy",
        "insane",
        "reason",
        "proof",
        "science",
        "weirdly",
        "shocking",
        "literally",
        "wait",
        "imagine",
        "remember",
    }
)
_CTA_WORDS = frozenset(
    {
        "comment",
        "comments",
        "share",
        "save",
        "send",
        "follow",
        "subscribe",
        "drop",
        "tell",
        "agree",
        "disagree",
        "think",
    }
)

FEATURE_NAMES: tuple[str, ...] = (
    "word_count",
    "log1p_word_count",
    "char_count",
    "est_duration_sec",
    "in_est_30_120s",
    "sentence_count",
    "avg_sentence_len",
    "sentence_len_std",
    "sentence_len_cv",
    "min_sentence_len",
    "max_sentence_len",
    "short_sentence_ratio",
    "long_sentence_ratio",
    "hook_word_count",
    "hook_char_count",
    "hook_punchiness",
    "hook_is_short",
    "hook_has_question",
    "hook_has_number",
    "hook_second_person",
    "hook_curiosity_or_contrast",
    "question_count",
    "question_density",
    "exclamation_count",
    "exclamation_density",
    "pause_density",
    "uppercase_char_ratio",
    "all_caps_word_ratio",
    "number_count",
    "number_density",
    "second_person_density",
    "first_person_density",
    "contrast_word_density",
    "curiosity_word_density",
    "cta_word_density",
    "type_token_ratio",
    "avg_word_len",
)

SHOUTING_FEATURES: tuple[str, ...] = (
    "uppercase_char_ratio",
    "all_caps_word_ratio",
    "exclamation_count",
    "exclamation_density",
)

HARDENED_FEATURE_NAMES: tuple[str, ...] = tuple(
    f for f in FEATURE_NAMES if f not in SHOUTING_FEATURES
)

_ACRONYM_ALLOWLIST = frozenset(
    {"AI", "US", "UK", "EU", "TV", "FBI", "CIA", "NASA", "NBA", "NFL", "CEO", "DIY", "POV", "FPS", "GDP", "IQ"}
)
_ALL_CAPS_RUN_RE = re.compile(r"(?:\b[A-Z]{2,}\b(?:\s+[A-Z0-9%]{1,12}\b){1,})")


def canonicalize_script_text(text: str) -> str:
    """Neutralize ALL-CAPS shouting and repeated exclamation/question marks.

    Preserves short standalone acronyms (AI, US, NASA, etc.) while downcasing
    shouting spans (2+ consecutive uppercase words, or >=3-letter ALL-CAPS words
    when overall uppercase density > 0.25) and normalizing `!!`/`??`/`!`.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    clean = " ".join(text.split())
    if not clean:
        return ""

    # Normalize repeated/shouting punctuation
    clean = re.sub(r"!+", ".", clean)
    clean = re.sub(r"\?{2,}", "?", clean)
    clean = re.sub(r"\.{2,}", ".", clean)
    clean = re.sub(r"\s+([.?!,])", r"\1", clean)

    # Lowercase multi-word ALL-CAPS runs (keeping first char capitalized if sentence start)
    def _downcase_run(m: re.Match[str]) -> str:
        toks = m.group(0).split()
        out = []
        for idx, tok in enumerate(toks):
            if tok in _ACRONYM_ALLOWLIST and len(toks) <= 2:
                out.append(tok)
            elif idx == 0:
                out.append(tok.capitalize())
            else:
                out.append(tok.lower())
        return " ".join(out)

    clean = _ALL_CAPS_RUN_RE.sub(_downcase_run, clean)

    alpha_chars = [c for c in clean if c.isalpha()]
    upper_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) if alpha_chars else 0.0
    )
    if upper_ratio > 0.25:
        tokens = clean.split()
        norm_tokens = []
        for idx, tok in enumerate(tokens):
            stripped = tok.strip(".,?!:;\"'()[]")
            if stripped.isalpha() and len(stripped) >= 3 and stripped.isupper() and stripped not in _ACRONYM_ALLOWLIST:
                rep = tok.capitalize() if idx == 0 else tok.lower()
                norm_tokens.append(rep)
            else:
                norm_tokens.append(tok)
        clean = " ".join(norm_tokens)

    return " ".join(clean.split())


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    return parts if parts else [stripped]


def extract_script_features(text: str) -> dict[str, float]:
    """Compute deterministic text-only structural features for a single script."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    clean = " ".join(text.split())
    words = _WORD_RE.findall(clean)
    word_count = len(words)
    char_count = len(clean)
    est_duration_sec = word_count / 2.6

    sentences = _split_sentences(clean)
    sentence_lengths = [len(_WORD_RE.findall(s)) for s in sentences]
    sentence_lengths = [n for n in sentence_lengths if n > 0]
    if not sentence_lengths and word_count > 0:
        sentence_lengths = [word_count]

    sentence_count = len(sentence_lengths)
    if sentence_count > 0:
        avg_sent_len = float(sum(sentence_lengths)) / sentence_count
        var = sum((x - avg_sent_len) ** 2 for x in sentence_lengths) / sentence_count
        sent_len_std = math.sqrt(var)
        sent_len_cv = sent_len_std / max(1e-6, avg_sent_len)
        min_sent_len = float(min(sentence_lengths))
        max_sent_len = float(max(sentence_lengths))
        short_sent_ratio = sum(1 for x in sentence_lengths if x <= 7) / sentence_count
        long_sent_ratio = sum(1 for x in sentence_lengths if x >= 20) / sentence_count
    else:
        avg_sent_len = 0.0
        sent_len_std = 0.0
        sent_len_cv = 0.0
        min_sent_len = 0.0
        max_sent_len = 0.0
        short_sent_ratio = 0.0
        long_sent_ratio = 0.0

    # Hook features from first sentence (or first 18 words if unpunctuated)
    first_sent = sentences[0] if sentences else clean
    hook_words = _WORD_RE.findall(first_sent)
    if len(hook_words) > 35 and len(sentences) == 1:
        # Unpunctuated ASR transcript: treat first 15 words as effective hook window
        hook_window_words = words[:15]
        hook_window_text = " ".join(hook_window_words)
    else:
        hook_window_words = hook_words
        hook_window_text = first_sent

    hook_word_count = float(len(hook_words))
    hook_char_count = float(len(first_sent))
    hook_punchiness = 1.0 / max(1.0, hook_word_count)
    hook_is_short = float(0 < hook_word_count <= 12)
    hook_has_question = float("?" in hook_window_text)
    hook_has_number = float(bool(_NUMBER_RE.search(hook_window_text)))
    hook_lower = [w.lower() for w in hook_window_words]
    hook_second_person = float(any(w in _SECOND_PERSON for w in hook_lower))
    hook_curiosity_or_contrast = float(
        any(w in _CURIOSITY_WORDS or w in _CONTRAST_WORDS for w in hook_lower)
    )

    denom_100 = max(1.0, word_count / 100.0)
    question_count = float(clean.count("?"))
    exclamation_count = float(clean.count("!"))
    pause_count = float(sum(clean.count(ch) for ch in (",", ".", ";", ":", "—", "-")))

    alpha_chars = [c for c in clean if c.isalpha()]
    uppercase_char_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if alpha_chars
        else 0.0
    )
    all_caps_words = sum(1 for w in words if len(w) >= 2 and w.isalpha() and w.isupper())
    all_caps_word_ratio = all_caps_words / max(1, word_count)

    number_count = float(len(_NUMBER_RE.findall(clean)))
    lower_words = [w.lower() for w in words]

    second_person_cnt = sum(1 for w in lower_words if w in _SECOND_PERSON)
    first_person_cnt = sum(1 for w in lower_words if w in _FIRST_PERSON)
    contrast_cnt = sum(1 for w in lower_words if w in _CONTRAST_WORDS)
    curiosity_cnt = sum(1 for w in lower_words if w in _CURIOSITY_WORDS)
    cta_cnt = sum(1 for w in lower_words if w in _CTA_WORDS)

    type_token_ratio = len(set(lower_words)) / max(1, word_count)
    avg_word_len = (
        sum(len(w) for w in words) / word_count if word_count > 0 else 0.0
    )

    return {
        "word_count": float(word_count),
        "log1p_word_count": math.log1p(word_count),
        "char_count": float(char_count),
        "est_duration_sec": float(est_duration_sec),
        "in_est_30_120s": float(30.0 <= est_duration_sec <= 120.0),
        "sentence_count": float(sentence_count),
        "avg_sentence_len": float(avg_sent_len),
        "sentence_len_std": float(sent_len_std),
        "sentence_len_cv": float(sent_len_cv),
        "min_sentence_len": float(min_sent_len),
        "max_sentence_len": float(max_sent_len),
        "short_sentence_ratio": float(short_sent_ratio),
        "long_sentence_ratio": float(long_sent_ratio),
        "hook_word_count": hook_word_count,
        "hook_char_count": hook_char_count,
        "hook_punchiness": float(hook_punchiness),
        "hook_is_short": hook_is_short,
        "hook_has_question": hook_has_question,
        "hook_has_number": hook_has_number,
        "hook_second_person": hook_second_person,
        "hook_curiosity_or_contrast": hook_curiosity_or_contrast,
        "question_count": question_count,
        "question_density": float(question_count / denom_100),
        "exclamation_count": exclamation_count,
        "exclamation_density": float(exclamation_count / denom_100),
        "pause_density": float(pause_count / denom_100),
        "uppercase_char_ratio": float(uppercase_char_ratio),
        "all_caps_word_ratio": float(all_caps_word_ratio),
        "number_count": number_count,
        "number_density": float(number_count / denom_100),
        "second_person_density": float(second_person_cnt / denom_100),
        "first_person_density": float(first_person_cnt / denom_100),
        "contrast_word_density": float(contrast_cnt / denom_100),
        "curiosity_word_density": float(curiosity_cnt / denom_100),
        "cta_word_density": float(cta_cnt / denom_100),
        "type_token_ratio": float(type_token_ratio),
        "avg_word_len": float(avg_word_len),
    }


def extract_features_matrix(texts: Sequence[str] | Iterable[str]) -> np.ndarray:
    """Extract a (N, len(FEATURE_NAMES)) float32 matrix for a sequence of scripts."""
    rows = []
    for t in texts:
        feats = extract_script_features(t)
        rows.append([feats[k] for k in FEATURE_NAMES])
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def extract_hardened_script_features(text: str) -> dict[str, float]:
    """Canonicalize shouting/punctuation and return 33-feature dict without SHOUTING_FEATURES."""
    feats = extract_script_features(canonicalize_script_text(text))
    return {k: feats[k] for k in HARDENED_FEATURE_NAMES}


def extract_hardened_features_matrix(texts: Sequence[str] | Iterable[str]) -> np.ndarray:
    """Extract a (N, len(HARDENED_FEATURE_NAMES)) float32 matrix with shouting stripped."""
    rows = []
    for t in texts:
        feats = extract_hardened_script_features(t)
        rows.append([feats[k] for k in HARDENED_FEATURE_NAMES])
    if not rows:
        return np.zeros((0, len(HARDENED_FEATURE_NAMES)), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def fit_standardizer(
    x_train: np.ndarray,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> dict[str, list[float]]:
    """Compute column-wise mean and safe std on training features only."""
    mean = np.mean(x_train, axis=0, dtype=np.float64)
    std = np.std(x_train, axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "feature_names": list(feature_names),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }


def apply_standardizer(x: np.ndarray, stats: dict[str, list[float]]) -> np.ndarray:
    """Standardize features using pre-fit training mean and std."""
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)
