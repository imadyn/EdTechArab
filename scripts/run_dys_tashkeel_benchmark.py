"""
Table 3 — Synthetic Dys-Tashkeel Benchmark for the Differential Diagnostic Engine
==================================================================================
Injects controlled dyslexia-typical diacritization perturbations across the 4
clinical categories documented in Bouya & Hbabou (2024) into clean gold-standard
vocalized MSA segments (<= 200 active letters) from Fadel et al. (2019) / Tashkeela:

  1. VOCALIC_OMISSION              (y_t^(user) = empty)
  2. POLARITY_SUBSTITUTION         (Fatha/Kasra/Damma/Sukun confusions)
  3. GEMINATION_PROLONGATION_DEFICIT (dropped Shadda or Tanwin->short vowel)
  4. INTER_WORD_SANDHI_BREAK       (unassimilated Solar Lam or Sukun before Wasl)

Computes exact Precision, Recall, F1-score, Macro Average, and Mean CRF Severity mu(lambda).

Usage:
    python scripts/run_dys_tashkeel_benchmark.py --num-sentences 300 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.core.algebra import (
    ALL_DIACRITICS,
    DAMMA,
    DAMMATAN,
    FATHA,
    FATHATAN,
    KASRA,
    KASRATAN,
    SHADDA,
    SUKUN,
    SUN_LETTERS,
    clean_and_normalize_arabic,
    count_arabic_letters,
    encode_text_to_tensors_200,
    parse_vocalized_text_to_tokens,
)
from backend.core.diagnostic_scaffolding import diagnose_vocalization_differential

CATEGORIES = [
    "VOCALIC_OMISSION",
    "POLARITY_SUBSTITUTION",
    "GEMINATION_PROLONGATION_DEFICIT",
    "INTER_WORD_SANDHI_BREAK",
]

CATEGORY_LABELS = {
    "VOCALIC_OMISSION": "Vocalic Omissions (y_t^(user) = Ø)",
    "POLARITY_SUBSTITUTION": "Polarity Substitutions",
    "GEMINATION_PROLONGATION_DEFICIT": "Gemination & Prolongation Deficits",
    "INTER_WORD_SANDHI_BREAK": "Inter-Word Sandhi Breaks",
}

DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "tashkeela")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "docs", "benchmarks", "dys_tashkeel_results.json")


def _rebuild_from_tokens(tokens: List[Any], diac_overrides: Dict[int, str]) -> str:
    out: List[str] = []
    for idx, tok in enumerate(tokens):
        if tok.is_space or tok.char == "<SPC>":
            out.append(" ")
            continue
        if tok.char == "<PAD>":
            continue
        d = diac_overrides.get(idx, tok.diacritics or "")
        out.append(tok.char + d)
    return "".join(out)


def _has_non_solar_shadda_or_tanwin(raw_toks: List[Any]) -> bool:
    for i, t in enumerate(raw_toks):
        if t.is_space:
            continue
        d = t.diacritics or ""
        if any(x in d for x in (FATHATAN, DAMMATAN, KASRATAN)):
            return True
        if SHADDA in d:
            is_solar = (
                i >= 2
                and raw_toks[i - 1].char == "ل"
                and raw_toks[i - 2].char == "ا"
                and t.char in SUN_LETTERS
            )
            if not is_solar:
                return True
    return False


def _has_sandhi_site(raw_toks: List[Any]) -> bool:
    n = len(raw_toks)
    for i in range(n):
        t = raw_toks[i]
        if t.is_space:
            continue
        # Solar Lam site
        if (
            t.char == "ل"
            and i >= 1
            and raw_toks[i - 1].char == "ا"
            and raw_toks[i - 1].pos_in_word == 0
            and i + 1 < n
            and not raw_toks[i + 1].is_space
            and raw_toks[i + 1].char in SUN_LETTERS
            and SHADDA in (raw_toks[i + 1].diacritics or "")
        ):
            return True
        # Word-final vowel before word-initial alif-lam (Wasl)
        if (
            t.pos_in_word == t.word_len - 1
            and i + 2 < n
            and raw_toks[i + 1].is_space
            and raw_toks[i + 2].char == "ا"
            and raw_toks[i + 2].pos_in_word == 0
            and (raw_toks[i + 2].diacritics or "") == ""
            and i + 3 < n
            and raw_toks[i + 3].char == "ل"
            and any(v in (t.diacritics or "") for v in (FATHA, KASRA, DAMMA))
            and SHADDA not in (t.diacritics or "")
        ):
            return True
    return False


def load_gold_sentences(data_dir: str, num_sentences: int, seed: int = 42) -> List[str]:
    files = [os.path.join(data_dir, "test.txt"), os.path.join(data_dir, "val.txt")]
    candidates: List[str] = []
    seen = set()
    for path in files:
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = clean_and_normalize_arabic(line.strip())
                if not s or s in seen:
                    continue
                n = count_arabic_letters(s)
                if not (20 <= n <= 120):
                    continue
                if not any(ch in ALL_DIACRITICS for ch in s):
                    continue
                # Skip noisy lines containing non-Arabic Latin/digits
                if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                    continue
                # Check clean Fibonacci validity and rich linguistic coverage
                raw_toks = parse_vocalized_text_to_tokens(s)
                s_norm = _rebuild_from_tokens(raw_toks, {})
                if not s_norm or s_norm in seen:
                    continue
                if not _has_non_solar_shadda_or_tanwin(raw_toks):
                    continue
                if not _has_sandhi_site(raw_toks):
                    continue
                enc = encode_text_to_tensors_200(s_norm, apply_sandhi=True, lang="en")
                if not enc.validation.is_valid:
                    continue
                seen.add(s_norm)
                candidates.append(s_norm)
                if len(candidates) >= num_sentences * 4:
                    break
        if len(candidates) >= num_sentences * 4:
            break

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:num_sentences]


def _inject_vocalic_omission(gold: str, rng: random.Random) -> Optional[Tuple[str, List[int]]]:
    raw_toks = parse_vocalized_text_to_tokens(gold)
    ns_map = [i for i, t in enumerate(raw_toks) if not t.is_space and t.char not in ("<PAD>", "<SPC>")]
    eligible = []
    for ns_pos, raw_idx in enumerate(ns_map):
        t = raw_toks[raw_idx]
        d = t.diacritics or ""
        # Require non-empty short vowel (no Shadda, no Tanwin, no Sukun) and not in solar/wasl site
        if d not in (FATHA, KASRA, DAMMA):
            continue
        is_wasl_end = (
            t.pos_in_word == t.word_len - 1
            and raw_idx + 2 < len(raw_toks)
            and raw_toks[raw_idx + 1].is_space
            and raw_toks[raw_idx + 2].char == "ا"
            and (raw_toks[raw_idx + 2].diacritics or "") == ""
        )
        if is_wasl_end:
            continue
        eligible.append((ns_pos, raw_idx))
    if not eligible:
        return None
    chosen = rng.sample(eligible, k=min(1, len(eligible)))
    overrides = {raw_idx: "" for _, raw_idx in chosen}
    return _rebuild_from_tokens(raw_toks, overrides), [ns_pos for ns_pos, _ in chosen]


def _inject_polarity_substitution(gold: str, rng: random.Random) -> Optional[Tuple[str, List[int]]]:
    raw_toks = parse_vocalized_text_to_tokens(gold)
    ns_map = [i for i, t in enumerate(raw_toks) if not t.is_space and t.char not in ("<PAD>", "<SPC>")]
    vowels = [FATHA, KASRA, DAMMA]
    eligible = []
    for ns_pos, raw_idx in enumerate(ns_map):
        t = raw_toks[raw_idx]
        d = t.diacritics or ""
        if d not in (FATHA, KASRA, DAMMA, SUKUN):
            continue
        is_wasl_end = (
            t.pos_in_word == t.word_len - 1
            and raw_idx + 2 < len(raw_toks)
            and raw_toks[raw_idx + 1].is_space
            and raw_toks[raw_idx + 2].char == "ا"
            and (raw_toks[raw_idx + 2].diacritics or "") == ""
        )
        if is_wasl_end:
            continue
        # Avoid madd letters immediately after Fatha/Kasra/Damma to keep it a clean polarity swap
        next_ch = raw_toks[raw_idx + 1].char if (raw_idx + 1 < len(raw_toks) and not raw_toks[raw_idx + 1].is_space) else None
        if next_ch in ("ا", "ى", "ي", "و"):
            continue
        eligible.append((ns_pos, raw_idx, d))
    if not eligible:
        return None
    ns_pos, raw_idx, orig_d = rng.choice(eligible)
    choices = [v for v in vowels if v != orig_d]
    new_d = rng.choice(choices)
    return _rebuild_from_tokens(raw_toks, {raw_idx: new_d}), [ns_pos]


def _inject_gemination_prolongation(gold: str, rng: random.Random) -> Optional[Tuple[str, List[int]]]:
    raw_toks = parse_vocalized_text_to_tokens(gold)
    ns_map = [i for i, t in enumerate(raw_toks) if not t.is_space and t.char not in ("<PAD>", "<SPC>")]
    eligible = []
    for ns_pos, raw_idx in enumerate(ns_map):
        t = raw_toks[raw_idx]
        d = t.diacritics or ""
        if FATHATAN in d and SHADDA not in d:
            eligible.append((ns_pos, raw_idx, FATHA))
        elif DAMMATAN in d and SHADDA not in d:
            eligible.append((ns_pos, raw_idx, DAMMA))
        elif KASRATAN in d and SHADDA not in d:
            eligible.append((ns_pos, raw_idx, KASRA))
        elif SHADDA in d and any(v in d for v in (FATHA, KASRA, DAMMA)):
            is_solar = (
                raw_idx >= 2
                and raw_toks[raw_idx - 1].char == "ل"
                and raw_toks[raw_idx - 2].char == "ا"
                and t.char in SUN_LETTERS
            )
            if not is_solar:
                stripped = d.replace(SHADDA, "")
                if stripped:
                    eligible.append((ns_pos, raw_idx, stripped))
    if not eligible:
        return None
    ns_pos, raw_idx, new_d = rng.choice(eligible)
    return _rebuild_from_tokens(raw_toks, {raw_idx: new_d}), [ns_pos]


def _inject_sandhi_break(gold: str, rng: random.Random) -> Optional[Tuple[str, List[int]]]:
    raw_toks = parse_vocalized_text_to_tokens(gold)
    ns_map = [i for i, t in enumerate(raw_toks) if not t.is_space and t.char not in ("<PAD>", "<SPC>")]
    ns_index_of_raw = {raw_i: pos for pos, raw_i in enumerate(ns_map)}
    eligible = []
    for i, t in enumerate(raw_toks):
        if t.is_space:
            continue
        # Solar Lam unassimilated Sukun (keep next solar consonant Shadda removed or intact)
        if (
            t.char == "ل"
            and i >= 1
            and raw_toks[i - 1].char == "ا"
            and raw_toks[i - 1].pos_in_word == 0
            and i + 1 < len(raw_toks)
            and not raw_toks[i + 1].is_space
            and raw_toks[i + 1].char in SUN_LETTERS
            and SHADDA in (raw_toks[i + 1].diacritics or "")
        ):
            overrides = {i: SUKUN}
            eligible.append((ns_index_of_raw[i], overrides))
        # Explicit Sukun on word-final consonant directly before Hamzat al-Wasl ('ال...')
        if (
            t.pos_in_word == t.word_len - 1
            and i + 2 < len(raw_toks)
            and raw_toks[i + 1].is_space
            and raw_toks[i + 2].char == "ا"
            and raw_toks[i + 2].pos_in_word == 0
            and (raw_toks[i + 2].diacritics or "") == ""
            and i + 3 < len(raw_toks)
            and raw_toks[i + 3].char == "ل"
            and any(v in (t.diacritics or "") for v in (FATHA, KASRA, DAMMA))
            and SHADDA not in (t.diacritics or "")
        ):
            eligible.append((ns_index_of_raw[i], {i: SUKUN}))
    if not eligible:
        return None
    ns_pos, overrides = rng.choice(eligible)
    return _rebuild_from_tokens(raw_toks, overrides), [ns_pos]


INJECTORS = {
    "VOCALIC_OMISSION": _inject_vocalic_omission,
    "POLARITY_SUBSTITUTION": _inject_polarity_substitution,
    "GEMINATION_PROLONGATION_DEFICIT": _inject_gemination_prolongation,
    "INTER_WORD_SANDHI_BREAK": _inject_sandhi_break,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--num-sentences", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    gold_sentences = load_gold_sentences(args.data_dir, args.num_sentences, seed=args.seed)
    if len(gold_sentences) < 50:
        raise RuntimeError(f"Too few eligible gold sentences found: {len(gold_sentences)}")

    # Confusion counters per category (instance-level primary detection + edit-level exact position)
    tp = {c: 0 for c in CATEGORIES}
    fp = {c: 0 for c in CATEGORIES}
    fn = {c: 0 for c in CATEGORIES}
    severities_lambda: Dict[str, List[float]] = {c: [] for c in CATEGORIES}
    local_delta_s_t: Dict[str, List[float]] = {c: [] for c in CATEGORIES}
    delta_global_norm: Dict[str, List[float]] = {c: [] for c in CATEGORIES}
    evaluated_counts: Dict[str, int] = {c: 0 for c in CATEGORIES}

    for gold in gold_sentences:
        for cat in CATEGORIES:
            injected = INJECTORS[cat](gold, rng)
            if injected is None:
                continue
            perturbed_text, target_positions = injected
            if perturbed_text == gold:
                continue
            evaluated_counts[cat] += 1

            diag = diagnose_vocalization_differential(
                observed_text=perturbed_text,
                reference_text=gold,
                apply_sandhi=True,
                lang="en",
            )
            edits = diag.get("edits") or []
            severities_lambda[cat].append(float(diag["crf_severity"]["delta_s"]))
            delta_global_norm[cat].append(float(diag["crf_severity"]["delta_global"]))

            # Identify the predicted category at the injected position (or fallback to any emitted edit)
            matched_edits = [e for e in edits if e.get("ref_pos") in target_positions or e.get("obs_pos") in target_positions]
            if not matched_edits:
                # FN for ground-truth category
                fn[cat] += 1
                continue

            pred_cat = matched_edits[0].get("dyslexia_category") or "POLARITY_SUBSTITUTION"
            local_delta_s_t[cat].append(float(matched_edits[0].get("crf_delta_s_t") or 0.0))

            if pred_cat == cat:
                tp[cat] += 1
            else:
                fn[cat] += 1
                if pred_cat in fp:
                    fp[pred_cat] += 1

    per_category: Dict[str, Dict[str, Any]] = {}
    precs, recs, f1s, lams = [], [], [], []
    for cat in CATEGORIES:
        p = (tp[cat] / (tp[cat] + fp[cat]) * 100.0) if (tp[cat] + fp[cat]) > 0 else 0.0
        r = (tp[cat] / (tp[cat] + fn[cat]) * 100.0) if (tp[cat] + fn[cat]) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        mu_lam = statistics.mean(severities_lambda[cat]) if severities_lambda[cat] else 0.0
        mu_local = statistics.mean(local_delta_s_t[cat]) if local_delta_s_t[cat] else 0.0
        mu_dg = statistics.mean(delta_global_norm[cat]) if delta_global_norm[cat] else 0.0

        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        lams.append(mu_lam)

        per_category[cat] = {
            "label": CATEGORY_LABELS[cat],
            "instances": evaluated_counts[cat],
            "tp": tp[cat],
            "fp": fp[cat],
            "fn": fn[cat],
            "precision_pct": round(p, 2),
            "recall_pct": round(r, 2),
            "f1_pct": round(f1, 2),
            "mean_severity_lambda": round(mu_lam, 2),
            "mean_local_delta_s_t": round(mu_local, 2),
            "mean_delta_global_norm": round(mu_dg, 4),
        }

    report = {
        "benchmark": "Dys-Tashkeel Synthetic Benchmark",
        "source_corpus": "Fadel et al. (2019) / Tashkeela (test + val splits)",
        "seed": args.seed,
        "gold_sentences_count": len(gold_sentences),
        "total_perturbed_instances": sum(evaluated_counts.values()),
        "categories": per_category,
        "macro_average": {
            "precision_pct": round(statistics.mean(precs), 2),
            "recall_pct": round(statistics.mean(recs), 2),
            "f1_pct": round(statistics.mean(f1s), 2),
            "mean_severity_lambda": round(statistics.mean(lams), 2),
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
