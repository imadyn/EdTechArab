"""
Moteur d'Entraînement Manuel PyTorch Temps Réel (100% CPU) — FiboTri-Tachkil Lab
================================================================================
Permet de lancer, suivre et arrêter manuellement un véritable entraînement PyTorch
(Fine-Tuning ou From Scratch) depuis l'interface **4. Entraînement Neuro-Symbolique**
à partir de trois sources de données :
  1. `mysql_metarab`   : Corpus réels stockés dans MySQL (`training_samples` + `bayt_scansion_logs`)
  2. `tashkeela_local` : Segments valides de Fibonacci extraits de `data/tashkeela/{train,val}.txt`
  3. `custom_upload`   : Fichier `.txt` importé ou texte vocalisé collé (option d'ingestion MySQL)

Respecte intégralement les Axes A & B (Pre-LN, `pack_padded_sequence`, curriculum 2 phases,
Warmup + Cosine LR, label smoothing 0.05, thread-safety, arrêt propre, Viterbi-CRF A_Ω final).
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import random
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from backend.core.algebra import (
    ALL_DIACRITICS,
    MAX_LETTERS,
    clean_and_normalize_arabic,
    count_arabic_letters,
    encode_text_to_tensors_200,
    segment_text_max_200,
)
from backend.core.model_torch import (
    CHECKPOINT_FILENAMES,
    CHECKPOINTS_DIR,
    ENDS_WITH_ZERO_STATES,
    STARTS_WITH_ZERO_STATES,
    TORCH_AVAILABLE,
    viterbi_forward_backward_crf,
)
from backend.db.repository import (
    get_connection,
    ingest_corpus_text,
    list_bayt_scansion_logs,
    list_samples,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    from backend.core.model_torch import (
        FiboTriCompositeLoss,
        FiboTriNet200,
        FiboTriTransformer200,
    )

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "cache")
TASHKEELA_DIR = os.path.join(PROJECT_ROOT, "data", "tashkeela")
HF_ARBML_DIR = os.path.join(PROJECT_ROOT, "data", "hf_arabic_text_diacritization")
STUDIO_RESULTS_JSON = os.path.join(PROJECT_ROOT, "docs", "benchmarks", "studio_checkpoints_results.json")

_TRANSFORMER_PROFILES: Dict[int, Dict[str, Any]] = {
    4: {"d_model": 192, "dim_feedforward": 512, "nhead": 6, "norm_first": True},
    6: {"d_model": 256, "dim_feedforward": 1024, "nhead": 8, "norm_first": True},
    12: {"d_model": 256, "dim_feedforward": 1024, "nhead": 8, "norm_first": True},
}


def _encode_sentence(text: str) -> Optional[Dict[str, Any]]:
    cleaned = clean_and_normalize_arabic((text or "").strip())
    if not cleaned:
        return None
    if count_arabic_letters(cleaned) < 2:
        return None
    enc = encode_text_to_tensors_200(cleaned, apply_sandhi=True, lang="en")
    toks = enc.tokens[:MAX_LETTERS]
    L = len(toks)
    if L < 2:
        return None
    return {
        "text": cleaned,
        "char_ids": [int(enc.char_ids_200[i]) for i in range(L)],
        "phon_feats": [enc.phon_feats_200[i] for i in range(L)],
        "y_bin": [0 if toks[i].is_space else int(toks[i].y_bin) for i in range(L)],
        "y_tri": [0 if toks[i].is_space else int(toks[i].y_tri) for i in range(L)],
        "is_space": [bool(toks[i].is_space) for i in range(L)],
        "word_ids": [int(toks[i].word_index) for i in range(L)],
        "length": L,
    }


def _split_train_val(samples: List[Dict[str, Any]], seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not samples:
        return [], []
    if len(samples) == 1:
        return list(samples), list(samples)
    items = list(samples)
    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(round(0.15 * len(items))))
    if n_val >= len(items):
        n_val = 1
    val_s = items[:n_val]
    train_s = items[n_val:]
    return train_s, val_s


def _load_excluded_test_texts(max_chunk_letters: int = 140) -> set:
    """Collecte les lignes et segments de test.txt pour garantir zéro fuite dans train."""
    excluded = set()
    test_path = os.path.join(TASHKEELA_DIR, "test.txt")
    if not os.path.isfile(test_path):
        return excluded
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            s = clean_and_normalize_arabic(line.strip())
            if not s:
                continue
            excluded.add(s)
            if count_arabic_letters(s) > max_chunk_letters:
                for ch in segment_text_max_200(s, max_letters=max_chunk_letters):
                    c = clean_and_normalize_arabic(ch.strip())
                    if c:
                        excluded.add(c)
    return excluded


def _scan_tashkeela_file(
    file_path: str,
    max_take: int,
    exclude: Optional[set] = None,
    split_long_lines: bool = True,
    max_chunk_letters: int = 140,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set(exclude) if exclude else set()
    if not os.path.isfile(file_path):
        return out

    def _try_add(seg: str) -> bool:
        if not seg or seg in seen:
            return False
        if not any(ch in ALL_DIACRITICS for ch in seg):
            return False
        if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in seg):
            return False
        cn = count_arabic_letters(seg)
        if not (10 <= cn <= max_chunk_letters):
            return False
        enc = encode_text_to_tensors_200(seg, apply_sandhi=True, lang="en")
        if not enc.validation.is_valid or len(enc.tokens) > MAX_LETTERS:
            return False
        seen.add(seg)
        sample = _encode_sentence(seg)
        if sample is not None:
            out.append(sample)
            return True
        return False

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            s = clean_and_normalize_arabic(line.strip())
            if not s or not any(ch in ALL_DIACRITICS for ch in s):
                continue
            if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                continue
            n = count_arabic_letters(s)
            if 10 <= n <= max_chunk_letters:
                _try_add(s)
            elif split_long_lines and n > max_chunk_letters:
                for chunk in segment_text_max_200(s, max_letters=max_chunk_letters):
                    _try_add(clean_and_normalize_arabic(chunk.strip()))
                    if len(out) >= max_take:
                        break
            if len(out) >= max_take:
                break
    return out


def _save_chunk_cache(cache_path: str, train_s: List[Dict[str, Any]], val_s: List[Dict[str, Any]]) -> None:
    if not TORCH_AVAILABLE or len(train_s) < 2000:
        return
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        torch.save({"train": train_s, "val": val_s}, cache_path)
    except OSError:
        pass


def load_training_samples_by_source(
    data_source: str = "mysql_metarab",
    dataset_id: int = 0,
    include_metarab_prosody: bool = True,
    max_segments: int = 1000,
    custom_text: str = "",
    ingest_to_mysql: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Charge et encode les segments d'entraînement et de validation selon la source choisie.
    Retourne `(train_samples, val_samples, source_summary)`.
    """
    src = (data_source or "mysql_metarab").strip().lower()
    if src == "tashkeela_local":
        max_seg = max(20, min(50000, int(max_segments or 1000)))
        val_target = max(10, min(2500, int(round(max_seg * 0.1))))
        cache_path = os.path.join(CACHE_DIR, f"tashkeela_local_chunked_n{max_seg}_v{val_target}_s{seed}.pt")
        if TORCH_AVAILABLE and os.path.isfile(cache_path):
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            train_s = list(payload["train"])
            val_s = list(payload["val"])
            return train_s, val_s, {
                "data_source": "tashkeela_local",
                "split_long_lines": True,
                "cache_hit": True,
                "cache_file": os.path.basename(cache_path),
                "train_segments": len(train_s),
                "val_segments": len(val_s),
            }
        train_path = os.path.join(TASHKEELA_DIR, "train.txt")
        val_path = os.path.join(TASHKEELA_DIR, "val.txt")
        test_excl = _load_excluded_test_texts()
        val_s = _scan_tashkeela_file(val_path, max_take=val_target, exclude=test_excl, split_long_lines=True)
        excl = set(test_excl) | {s["text"] for s in val_s}
        train_s = _scan_tashkeela_file(train_path, max_take=max_seg, exclude=excl, split_long_lines=True)
        if not val_s and len(train_s) >= 2:
            train_s, val_s = _split_train_val(train_s, seed=seed)
        _save_chunk_cache(cache_path, train_s, val_s)
        return train_s, val_s, {
            "data_source": "tashkeela_local",
            "split_long_lines": True,
            "cache_hit": False,
            "cache_file": os.path.basename(cache_path) if (TORCH_AVAILABLE and len(train_s) >= 2000) else None,
            "train_segments": len(train_s),
            "val_segments": len(val_s),
        }

    if src == "hf_arbml":
        max_seg = max(20, min(50000, int(max_segments or 1000)))
        val_target = max(10, min(2500, int(round(max_seg * 0.1))))
        cache_path = os.path.join(CACHE_DIR, f"hf_arbml_chunked_n{max_seg}_v{val_target}_s{seed}.pt")
        if TORCH_AVAILABLE and os.path.isfile(cache_path):
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            train_s = list(payload["train"])
            val_s = list(payload["val"])
            return train_s, val_s, {
                "data_source": "hf_arbml",
                "dataset_id": "arbml/arabic_text_diacritization",
                "split_long_lines": True,
                "cache_hit": True,
                "cache_file": os.path.basename(cache_path),
                "train_segments": len(train_s),
                "val_segments": len(val_s),
            }
        train_path = os.path.join(HF_ARBML_DIR, "train.txt")
        val_path = os.path.join(HF_ARBML_DIR, "val.txt")
        if os.path.isfile(train_path):
            test_excl = _load_excluded_test_texts()
            val_s = _scan_tashkeela_file(val_path, max_take=val_target, exclude=test_excl, split_long_lines=True)
            excl = set(test_excl) | {s["text"] for s in val_s}
            train_s = _scan_tashkeela_file(train_path, max_take=max_seg, exclude=excl, split_long_lines=True)
            if not val_s and len(train_s) >= 2:
                train_s, val_s = _split_train_val(train_s, seed=seed)
            _save_chunk_cache(cache_path, train_s, val_s)
            return train_s, val_s, {
                "data_source": "hf_arbml",
                "dataset_id": "arbml/arabic_text_diacritization",
                "split_long_lines": True,
                "cache_hit": False,
                "cache_file": os.path.basename(cache_path) if (TORCH_AVAILABLE and len(train_s) >= 2000) else None,
                "train_segments": len(train_s),
                "val_segments": len(val_s),
            }
        # Fallback: load directly from Hugging Face `datasets` if installed
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Dataset HF non exporté localement et paquet 'datasets' absent. "
                "Exécutez : python scripts/download_hf_dataset.py"
            ) from exc
        ds = load_dataset("arbml/arabic_text_diacritization")
        def _encode_hf_split(split_obj, max_take: int, exclude: Optional[set] = None) -> List[Dict[str, Any]]:
            col = "diaritized" if "diaritized" in split_obj.column_names else "text"
            out_s: List[Dict[str, Any]] = []
            seen_s = set(exclude) if exclude else set()
            for row in split_obj:
                raw = (row.get(col) or "").strip()
                s = clean_and_normalize_arabic(raw)
                if not s or not any(ch in ALL_DIACRITICS for ch in s):
                    continue
                if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                    continue
                n_let = count_arabic_letters(s)
                cands = [s] if (10 <= n_let <= 140) else (segment_text_max_200(s, max_letters=140) if n_let > 140 else [])
                for cand in cands:
                    cand = clean_and_normalize_arabic(cand.strip())
                    if not cand or cand in seen_s:
                        continue
                    cn = count_arabic_letters(cand)
                    if not (10 <= cn <= 140):
                        continue
                    enc = encode_text_to_tensors_200(cand, apply_sandhi=True, lang="en")
                    if not enc.validation.is_valid or len(enc.tokens) > MAX_LETTERS:
                        continue
                    seen_s.add(cand)
                    smp = _encode_sentence(cand)
                    if smp is not None:
                        out_s.append(smp)
                    if len(out_s) >= max_take:
                        break
                if len(out_s) >= max_take:
                    break
            return out_s
        test_excl = _load_excluded_test_texts()
        val_s = _encode_hf_split(ds["validation"], max_take=val_target, exclude=test_excl) if "validation" in ds else []
        excl = set(test_excl) | {s["text"] for s in val_s}
        train_s = _encode_hf_split(ds["train"], max_take=max_seg, exclude=excl)
        if not val_s and len(train_s) >= 2:
            train_s, val_s = _split_train_val(train_s, seed=seed)
        _save_chunk_cache(cache_path, train_s, val_s)
        return train_s, val_s, {
            "data_source": "hf_arbml",
            "dataset_id": "arbml/arabic_text_diacritization",
            "split_long_lines": True,
            "loaded_via": "huggingface_datasets_direct",
            "train_segments": len(train_s),
            "val_segments": len(val_s),
        }

    if src == "custom_upload":
        raw_lines = [ln.strip() for ln in str(custom_text or "").replace("\r\n", "\n").split("\n") if ln.strip()]
        seen = set()
        encoded: List[Dict[str, Any]] = []
        ingested_count = 0
        for ln in raw_lines[: max(1, min(10000, int(max_segments or 5000)))]:
            cleaned = clean_and_normalize_arabic(ln)
            if not cleaned:
                continue
            n_ln = count_arabic_letters(cleaned)
            if n_ln < 2:
                continue
            chunks = [cleaned] if n_ln <= 140 else segment_text_max_200(cleaned, max_letters=140)
            for ch in chunks:
                ch_c = clean_and_normalize_arabic(ch.strip())
                if not ch_c or ch_c in seen or count_arabic_letters(ch_c) < 2:
                    continue
                seen.add(ch_c)
                sample = _encode_sentence(ch_c)
                if sample is not None:
                    encoded.append(sample)
        if ingest_to_mysql and encoded:
            joined = "\n".join(s["text"] for s in encoded[:500])
            res_ing = ingest_corpus_text(
                dataset_name="Custom-Lab-Upload (FiboTri-Tachkil Lab)",
                source_type="MSA",
                raw_corpus_text=joined,
                max_letters=MAX_LETTERS,
                apply_sandhi_rules=True,
                auto_vocalize=True,
                enforce_fibo_crf=True,
            )
            ingested_count = int(res_ing.get("segments_ingested") or 0)
        train_s, val_s = _split_train_val(encoded, seed=seed)
        return train_s, val_s, {
            "data_source": "custom_upload",
            "lines_received": len(raw_lines),
            "encoded_segments": len(encoded),
            "ingested_to_mysql": ingested_count,
            "train_segments": len(train_s),
            "val_segments": len(val_s),
        }

    # Default: mysql_metarab
    ds_arg = int(dataset_id) if dataset_id and int(dataset_id) > 0 else None
    db_samples = list_samples(dataset_id=ds_arg, limit=max(500, min(5000, int(max_segments or 2000))))
    seen_texts = set()
    encoded = []
    for row in db_samples:
        txt = (row.get("vocalized_reference_text") or row.get("vocalized_text") or "").strip()
        if not txt or txt in seen_texts:
            continue
        seen_texts.add(txt)
        smp = _encode_sentence(txt)
        if smp is not None:
            encoded.append(smp)

    bayt_hemistichs = 0
    if include_metarab_prosody:
        logs = list_bayt_scansion_logs(limit=200)
        for lg in logs:
            for pair in (("sadr_vocalized", "sadr_raw"), ("ajuz_vocalized", "ajuz_raw")):
                txt = (lg.get(pair[0]) or lg.get(pair[1]) or "").strip()
                if txt and txt not in seen_texts:
                    seen_texts.add(txt)
                    smp = _encode_sentence(txt)
                    if smp is not None:
                        encoded.append(smp)
                        bayt_hemistichs += 1

    train_s, val_s = _split_train_val(encoded, seed=seed)
    return train_s, val_s, {
        "data_source": "mysql_metarab",
        "dataset_id": dataset_id,
        "db_samples_loaded": len(db_samples),
        "bayt_hemistichs_loaded": bayt_hemistichs,
        "train_segments": len(train_s),
        "val_segments": len(val_s),
    }


def _collate(batch: List[Dict[str, Any]], device: Any):
    max_len = max(s["length"] for s in batch)
    bsz = len(batch)
    c = torch.zeros((bsz, max_len), dtype=torch.long)
    p = torch.zeros((bsz, max_len, 8), dtype=torch.float32)
    yb = torch.zeros((bsz, max_len), dtype=torch.long)
    yt = torch.zeros((bsz, max_len), dtype=torch.long)
    lengths = torch.zeros((bsz,), dtype=torch.long)
    for i, s in enumerate(batch):
        L = s["length"]
        c[i, :L] = torch.tensor(s["char_ids"], dtype=torch.long)
        p[i, :L, :] = torch.tensor(s["phon_feats"], dtype=torch.float32)
        yb[i, :L] = torch.tensor(s["y_bin"], dtype=torch.long)
        yt[i, :L] = torch.tensor(s["y_tri"], dtype=torch.long)
        lengths[i] = L
    return c.to(device), p.to(device), yb.to(device), yt.to(device), lengths.to(device)


def _forward_model(arch_id: str, model: Any, c_t: Any, p_t: Any, lengths_t: Any):
    if arch_id == "FiboTriNet200":
        return model(c_t, p_t, lengths=lengths_t)
    return model(c_t, p_t)


def _count_pvr(preds: List[int]) -> Tuple[int, int]:
    state = "q0"
    violations = 0
    active = 0
    for y in preds:
        if y in (0, 14):
            continue
        active += 1
        if state in ("q0", "q2") and y in STARTS_WITH_ZERO_STATES:
            violations += 1
        state = "q2" if y in ENDS_WITH_ZERO_STATES else "q1"
    return violations, max(active, 1)


def _evaluate_fast(arch_id: str, model: Any, val_samples: List[Dict[str, Any]], device: Any) -> Dict[str, float]:
    model.eval()
    der_err = 0
    der_wo_err = 0
    tot_tok = 0
    tot_wo_tok = 0
    wer_err = 0
    tot_words = 0
    viols = 0
    act_pvr = 0

    with torch.no_grad():
        for i in range(0, len(val_samples), 32):
            batch = val_samples[i : i + 32]
            c_t, p_t, _, _, lengths_t = _collate(batch, device)
            _, logits_tri = _forward_model(arch_id, model, c_t, p_t, lengths_t)
            logits_tri[:, :, 0] = -1e4
            preds_batch = logits_tri.argmax(dim=-1).cpu().tolist()
            for bi, s in enumerate(batch):
                active_preds: List[int] = []
                active_golds: List[int] = []
                active_wids: List[int] = []
                word_err: Dict[int, bool] = {}
                for t in range(s["length"]):
                    if s["is_space"][t]:
                        continue
                    yp = int(preds_batch[bi][t])
                    yt = int(s["y_tri"][t])
                    wid = int(s["word_ids"][t])
                    active_preds.append(yp)
                    active_golds.append(yt)
                    active_wids.append(wid)
                    word_err.setdefault(wid, False)
                    tot_tok += 1
                    if yp != yt:
                        der_err += 1
                        word_err[wid] = True
                for idx_p, (yp, yt, wid) in enumerate(zip(active_preds, active_golds, active_wids)):
                    is_last = (idx_p == len(active_wids) - 1) or (active_wids[idx_p + 1] != wid)
                    if not is_last:
                        tot_wo_tok += 1
                        if yp != yt:
                            der_wo_err += 1
                tot_words += len(word_err)
                wer_err += sum(1 for v in word_err.values() if v)
                v_cnt, a_cnt = _count_pvr(active_preds)
                viols += v_cnt
                act_pvr += a_cnt

    return {
        "val_der_with_case": round((der_err / max(tot_tok, 1)) * 100.0, 2),
        "val_der_without_case": round((der_wo_err / max(tot_wo_tok, 1)) * 100.0, 2),
        "val_wer_with_case": round((wer_err / max(tot_words, 1)) * 100.0, 2),
        "val_pvr_violations": round((viols / max(act_pvr, 1)) * 100.0, 2),
        "raw_violations": int(viols),
    }


_UNSEEN_TEST_200_CACHE: Optional[List[Dict[str, Any]]] = None


def _load_unseen_test_200() -> List[Dict[str, Any]]:
    """Charge et met en cache les 200 segments inédits Fibonacci-valides de `data/tashkeela/test.txt`."""
    global _UNSEEN_TEST_200_CACHE
    if _UNSEEN_TEST_200_CACHE is not None:
        return _UNSEEN_TEST_200_CACHE
    test_path = os.path.join(TASHKEELA_DIR, "test.txt")
    if not os.path.isfile(test_path):
        _UNSEEN_TEST_200_CACHE = []
        return _UNSEEN_TEST_200_CACHE
    out: List[Dict[str, Any]] = []
    seen = set()
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            s = clean_and_normalize_arabic(line.strip())
            if not s or s in seen:
                continue
            n = count_arabic_letters(s)
            if not (15 <= n <= 120):
                continue
            if not any(ch in ALL_DIACRITICS for ch in s):
                continue
            if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                continue
            enc = encode_text_to_tensors_200(s, apply_sandhi=True, lang="en")
            if not enc.validation.is_valid:
                continue
            smp = _encode_sentence(s)
            if smp is None:
                continue
            seen.add(s)
            out.append(smp)
            if len(out) >= 200:
                break
    _UNSEEN_TEST_200_CACHE = out
    return _UNSEEN_TEST_200_CACHE


def _evaluate_with_crf(
    arch_id: str,
    model: Any,
    val_samples: List[Dict[str, Any]],
    device: Any,
    use_learned_transitions: bool = False,
) -> Dict[str, float]:
    model.eval()
    learned_trans = (
        model.crf.transitions.detach().cpu().tolist()
        if (use_learned_transitions and hasattr(model, "crf"))
        else None
    )
    der_err = 0
    der_wo_err = 0
    tot_tok = 0
    tot_wo_tok = 0
    wer_err = 0
    wer_wo_err = 0
    tot_words = 0
    viols = 0
    act_pvr = 0
    t_eval_start = time.perf_counter()

    with torch.no_grad():
        for i in range(0, len(val_samples), 16):
            batch = val_samples[i : i + 16]
            c_t, p_t, _, _, lengths_t = _collate(batch, device)
            _, logits_tri = _forward_model(arch_id, model, c_t, p_t, lengths_t)
            logits_np = logits_tri.cpu().tolist()
            for bi, s in enumerate(batch):
                active_indices = [t for t in range(s["length"]) if not s["is_space"][t]]
                if not active_indices:
                    continue
                em = [[-1e4 if k == 0 else logits_np[bi][t][k] for k in range(15)] for t in active_indices]
                fb = viterbi_forward_backward_crf(
                    em,
                    transitions=learned_trans,
                    word_initial_mask=[1 if idx == 0 else 0 for idx in range(len(active_indices))],
                    use_fibo_mask=True,
                )
                preds = [int(x) for x in fb["best_tags"]]
                word_err: Dict[int, bool] = {}
                word_wo_err: Dict[int, bool] = {}
                for pos, t in enumerate(active_indices):
                    yt = int(s["y_tri"][t])
                    yp = preds[pos]
                    wid = int(s["word_ids"][t])
                    word_err.setdefault(wid, False)
                    word_wo_err.setdefault(wid, False)
                    tot_tok += 1
                    if yp != yt:
                        der_err += 1
                        word_err[wid] = True
                    next_wid = int(s["word_ids"][active_indices[pos + 1]]) if pos + 1 < len(active_indices) else None
                    if next_wid == wid:
                        tot_wo_tok += 1
                        if yp != yt:
                            der_wo_err += 1
                            word_wo_err[wid] = True
                tot_words += len(word_err)
                wer_err += sum(1 for v in word_err.values() if v)
                wer_wo_err += sum(1 for v in word_wo_err.values() if v)
                v_cnt, a_cnt = _count_pvr(preds)
                viols += v_cnt
                act_pvr += a_cnt

    elapsed_ms = (time.perf_counter() - t_eval_start) * 1000.0
    lat_ms = elapsed_ms / max(len(val_samples), 1)
    return {
        "val_der_with_case": round((der_err / max(tot_tok, 1)) * 100.0, 2),
        "val_der_without_case": round((der_wo_err / max(tot_wo_tok, 1)) * 100.0, 2),
        "val_wer_with_case": round((wer_err / max(tot_words, 1)) * 100.0, 2),
        "val_wer_without_case": round((wer_wo_err / max(tot_words, 1)) * 100.0, 2),
        "val_pvr_violations": round((viols / max(act_pvr, 1)) * 100.0, 2),
        "raw_violations": int(viols),
        "latency_ms_per_seg": round(lat_ms, 1),
    }


def _persist_run_to_db(
    run_id: str,
    model_label: str,
    dataset_id: int,
    batch_size: int,
    lr: float,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
    best_der: float,
    best_wer: float,
    final_pvr: float,
    status_str: str,
    metrics_list: List[Dict[str, Any]],
) -> None:
    try:
        conn = get_connection()
        cur = conn.cursor()
        persisted_ds = dataset_id if dataset_id and dataset_id > 0 else 1
        completed_ts = datetime.datetime.utcnow().isoformat()
        cur.execute(
            """
            INSERT INTO training_runs (
                run_id, model_name, dataset_id, batch_size, learning_rate,
                loss_alpha_tripolar, loss_beta_binary, loss_gamma_pi_consistency,
                loss_delta_fibo_automaton, best_der, best_wer, pvr_rate, status, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                model_label[:188],
                persisted_ds,
                int(batch_size),
                float(lr),
                float(alpha),
                float(beta),
                float(gamma),
                float(delta),
                float(best_der),
                float(best_wer),
                float(final_pvr),
                status_str,
                completed_ts,
            ),
        )
        for m in metrics_list:
            cur.execute(
                """
                INSERT INTO epoch_metrics (
                    run_id, epoch_num, train_loss, val_loss, loss_pi,
                    val_der_with_case, val_der_without_case, val_wer_with_case,
                    val_pvr_violations, baseline_der_with_case, baseline_pvr_violations
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(m["epoch_num"]),
                    float(m["train_loss"]),
                    float(m.get("val_loss", m["train_loss"])),
                    float(m["loss_pi"]),
                    float(m["val_der_with_case"]),
                    float(m["val_der_without_case"]),
                    float(m["val_wer_with_case"]),
                    float(m["val_pvr_violations"]),
                    float(m.get("baseline_der_with_case", m["val_der_with_case"])),
                    float(m.get("baseline_pvr_violations", 3.4)),
                ),
            )
        conn.commit()
        conn.close()
    except Exception:
        pass


class LivePyTorchTrainer:
    """Gestionnaire singleton thread-safe d'entraînement PyTorch manuel sur CPU."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {
            "job_id": None,
            "run_id": None,
            "status": "IDLE",
            "architecture": None,
            "data_source": None,
            "current_epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "train_segments": 0,
            "val_segments": 0,
            "best_der": None,
            "best_wer": None,
            "final_pvr": None,
            "elapsed_sec": 0.0,
            "epoch_metrics": [],
            "logs": [],
            "saved_checkpoint": None,
            "source_summary": None,
            "resume_used": False,
            "error": None,
        }

    def _log(self, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            logs = list(self._state.get("logs") or [])
            logs.append(line)
            if len(logs) > 60:
                logs = logs[-60:]
            self._state["logs"] = logs

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def request_stop(self) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            st = self._state.get("status")
            if st not in ("PREPARING", "RUNNING"):
                return 200, {"message": "Aucun entraînement actif.", "state": copy.deepcopy(self._state)}
            self._stop_event.set()
            self._state["logs"] = (list(self._state.get("logs") or []) + [
                f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Arrêt propre demandé — fin du batch en cours..."
            ])[-60:]
            return 200, {"message": "Arrêt propre demandé.", "job_id": self._state.get("job_id")}

    def start_training_job(self, config: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not TORCH_AVAILABLE:
            return 503, {"error": "PyTorch n'est pas installé sur ce serveur."}

        with self._lock:
            if self._state.get("status") in ("PREPARING", "RUNNING"):
                return 409, {
                    "error": "Un entraînement PyTorch est déjà en cours.",
                    "job_id": self._state.get("job_id"),
                }
            job_id = f"ptjob-{uuid.uuid4().hex[:8]}"
            run_id = f"pt-{uuid.uuid4().hex[:8]}"
            epochs = max(1, min(30, int(config.get("epochs", 3))))
            arch_raw = str(config.get("architecture") or "FiboTriNet200").strip()
            arch_id = "FiboTriNet200" if arch_raw == "FiboTriNet200" else "FiboTriTransformer200"
            data_source = str(config.get("data_source") or "mysql_metarab").strip().lower()

            self._stop_event.clear()
            self._state = {
                "job_id": job_id,
                "run_id": run_id,
                "status": "PREPARING",
                "architecture": arch_id,
                "data_source": data_source,
                "current_epoch": 0,
                "total_epochs": epochs,
                "progress_pct": 0.0,
                "train_segments": 0,
                "val_segments": 0,
                "best_der": None,
                "best_wer": None,
                "final_pvr": None,
                "elapsed_sec": 0.0,
                "epoch_metrics": [],
                "logs": [f"[{datetime.datetime.now().strftime('%H:%M:%S')}] Initialisation job {job_id} ({arch_id}, source={data_source}, {epochs} ép.)..."],
                "saved_checkpoint": None,
                "source_summary": None,
                "resume_used": False,
                "error": None,
            }

            cfg = dict(config)
            cfg["job_id"] = job_id
            cfg["run_id"] = run_id
            cfg["architecture"] = arch_id
            cfg["data_source"] = data_source
            cfg["epochs"] = epochs

            self._thread = threading.Thread(target=self._run_worker, args=(cfg,), daemon=True)
            self._thread.start()
            return 202, copy.deepcopy(self._state)

    def _run_worker(self, cfg: Dict[str, Any]) -> None:
        t_start = time.perf_counter()
        arch_id = cfg["architecture"]
        run_id = cfg["run_id"]
        epochs = int(cfg["epochs"])
        batch_size = max(1, min(64, int(cfg.get("batch_size", 16))))
        lr = max(1e-5, min(2e-2, float(cfg.get("learning_rate", 1e-3))))
        alpha = float(cfg.get("alpha", 1.0))
        beta = float(cfg.get("beta", 0.3))
        gamma_target = float(cfg.get("gamma", 0.3))
        delta_target = float(cfg.get("delta", 0.5))
        label_smoothing = float(cfg.get("label_smoothing", 0.05))
        use_crf_nll = bool(cfg.get("use_crf_nll", False))
        lr_crf = max(1e-5, min(5e-2, float(cfg.get("lr_crf", 5e-3))))
        resume_from_ckpt = bool(cfg.get("resume_from_checkpoint", True))
        save_checkpoint = bool(cfg.get("save_checkpoint", True))
        data_source = cfg["data_source"]
        dataset_id = int(cfg.get("dataset_id", 0) or 0)
        include_metarab_prosody = bool(cfg.get("include_metarab_prosody", True))
        max_segments = int(cfg.get("max_segments", 1000) or 1000)
        custom_text = str(cfg.get("custom_text") or "")
        ingest_to_mysql = bool(cfg.get("ingest_to_mysql", False))
        seed = int(cfg.get("seed", 42) or 42)

        try:
            torch.set_num_threads(min(2, os.cpu_count() or 2))
            torch.manual_seed(seed)
            rng = random.Random(seed)
            device = torch.device("cpu")

            train_s, val_s, src_summary = load_training_samples_by_source(
                data_source=data_source,
                dataset_id=dataset_id,
                include_metarab_prosody=include_metarab_prosody,
                max_segments=max_segments,
                custom_text=custom_text,
                ingest_to_mysql=ingest_to_mysql,
                seed=seed,
            )
            if not train_s or not val_s:
                raise RuntimeError("Aucun segment arabe valide trouvé dans la source sélectionnée.")

            self._log(
                f"Données chargées ({data_source}): train={len(train_s)}, val={len(val_s)}"
                + (f", ingérés MySQL={src_summary.get('ingested_to_mysql')}" if src_summary.get("ingested_to_mysql") else "")
            )

            # Build model architecture
            if arch_id == "FiboTriTransformer200":
                n_layers = int(cfg.get("transformer_layers", 4) or 4)
                prof = _TRANSFORMER_PROFILES.get(n_layers, _TRANSFORMER_PROFILES[4])
                raw_k = str(cfg.get("cnn_kernels") or "3,5")
                kernels = tuple(int(x.strip()) for x in raw_k.split(",") if x.strip().isdigit()) or (3, 5)
                init_kwargs: Dict[str, Any] = {
                    "cnn_kernels": kernels,
                    "d_model": prof["d_model"],
                    "dim_feedforward": prof["dim_feedforward"],
                    "num_transformer_layers": n_layers,
                    "nhead": prof["nhead"],
                    "norm_first": True,
                }
                model: Any = FiboTriTransformer200(**init_kwargs).to(device)
            else:
                init_kwargs = {}
                model = FiboTriNet200().to(device)

            # Optional Fine-Tuning from active checkpoint
            ckpt_name = CHECKPOINT_FILENAMES[arch_id]
            ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_name)
            resume_used = False
            ckpt_crf_trained = False
            if resume_from_ckpt and os.path.isfile(ckpt_path):
                try:
                    existing_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    ex_kw = existing_ckpt.get("init_kwargs") or {}
                    norm_ex = {k: (list(v) if isinstance(v, tuple) else v) for k, v in ex_kw.items()}
                    norm_cur = {k: (list(v) if isinstance(v, tuple) else v) for k, v in init_kwargs.items()}
                    if existing_ckpt.get("architecture") == arch_id and norm_ex == norm_cur:
                        model.load_state_dict(existing_ckpt["state_dict"])
                        ckpt_crf_trained = bool(existing_ckpt.get("crf_nll_trained", False))
                        if use_crf_nll and not ckpt_crf_trained and hasattr(model, "crf"):
                            with torch.no_grad():
                                model.crf.transitions.zero_()
                        model.to(device)
                        resume_used = True
                        self._log(f"Fine-tuning initialisé depuis {ckpt_name} (val_DER préc.={existing_ckpt.get('val_der_pct')}%, crf_nll={ckpt_crf_trained})")
                    else:
                        self._log("Checkpoint existant d'une architecture différente — démarrage from scratch.")
                except Exception as exc:
                    self._log(f"Reprise checkpoint ignorée ({exc}) — démarrage from scratch.")

            effective_crf_nll = bool(use_crf_nll or ckpt_crf_trained)

            params_count = sum(p.numel() for p in model.parameters())
            criterion = FiboTriCompositeLoss(
                alpha=alpha,
                beta=beta,
                gamma=0.0,
                delta=0.0,
                label_smoothing=label_smoothing,
            ).to(device)
            if use_crf_nll and hasattr(model, "crf"):
                crf_params = list(model.crf.parameters())
                crf_ids = {id(p) for p in crf_params}
                backbone_params = [p for p in model.parameters() if id(p) not in crf_ids]
                optimizer = torch.optim.AdamW(
                    [
                        {"params": backbone_params, "lr": lr, "weight_decay": 1e-2},
                        {"params": crf_params, "lr": lr_crf, "weight_decay": 1e-4},
                    ]
                )
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            steps_per_epoch = math.ceil(len(train_s) / batch_size)
            total_steps = max(1, steps_per_epoch * epochs)
            warmup_steps = max(1, int(round(total_steps * 0.10)))

            def _lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                prog = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

            with self._lock:
                self._state["status"] = "RUNNING"
                self._state["train_segments"] = len(train_s)
                self._state["val_segments"] = len(val_s)
                self._state["parameters"] = int(params_count)
                self._state["source_summary"] = src_summary
                self._state["resume_used"] = resume_used

            best_der = 999.0
            best_wer = 999.0
            best_epoch = 0
            best_state_dict = copy.deepcopy(model.cpu().state_dict())
            model.to(device)
            metrics_list: List[Dict[str, Any]] = []
            warmup_loss_ep = 0 if resume_used else min(2, max(0, epochs - 1))

            for ep in range(1, epochs + 1):
                if self._stop_event.is_set():
                    break
                ep_t0 = time.perf_counter()

                if ep <= warmup_loss_ep:
                    g_cur, d_cur = 0.0, 0.0
                else:
                    denom = max(1, epochs - warmup_loss_ep)
                    prog = min(1.0, (ep - warmup_loss_ep) / denom)
                    g_cur = round(gamma_target * prog, 4)
                    d_cur = round(delta_target * prog, 4)
                criterion.alpha = alpha
                criterion.beta = beta
                criterion.gamma = g_cur
                criterion.delta = d_cur

                model.train()
                items = list(train_s)
                items.sort(key=lambda x: x["length"] + rng.randint(-2, 2))
                batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
                rng.shuffle(batches)

                ep_loss = 0.0
                ep_pi = 0.0
                batches_done = 0
                for batch in batches:
                    if self._stop_event.is_set():
                        break
                    c_t, p_t, yb_t, yt_t, lengths_t = _collate(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    logits_bin, logits_tri = _forward_model(arch_id, model, c_t, p_t, lengths_t)
                    if use_crf_nll and hasattr(model, "crf"):
                        l_crf = model.crf.negative_log_likelihood(logits_tri, yt_t, mask=(yt_t != 0), use_fibo_mask=True)
                        criterion.alpha = 0.0
                        criterion.delta = 0.0
                        loss_dict = criterion(logits_bin, logits_tri, yb_t, yt_t)
                        loss_dict["loss_total"] = alpha * l_crf + loss_dict["loss_total"]
                        criterion.alpha = alpha
                        criterion.delta = d_cur
                    else:
                        loss_dict = criterion(logits_bin, logits_tri, yb_t, yt_t)
                    loss_dict["loss_total"].backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    ep_loss += float(loss_dict["loss_total"].item())
                    ep_pi += float(loss_dict["loss_pi_consistency"].item())
                    batches_done += 1

                    # Update fine-grained progress
                    frac = ((ep - 1) + (batches_done / max(len(batches), 1))) / max(epochs, 1)
                    with self._lock:
                        self._state["progress_pct"] = round(min(99.0, frac * 100.0), 1)
                        self._state["elapsed_sec"] = round(time.perf_counter() - t_start, 1)

                if batches_done == 0:
                    break

                val_fast = _evaluate_fast(arch_id, model, val_s, device)
                avg_loss = round(ep_loss / batches_done, 4)
                avg_pi = round(ep_pi / batches_done, 4)
                ep_sec = round(time.perf_counter() - ep_t0, 1)

                metric_row = {
                    "epoch_num": ep,
                    "train_loss": avg_loss,
                    "val_loss": avg_loss,
                    "loss_pi": avg_pi,
                    "val_der_with_case": val_fast["val_der_with_case"],
                    "val_der_without_case": val_fast["val_der_without_case"],
                    "val_wer_with_case": val_fast["val_wer_with_case"],
                    "val_pvr_violations": val_fast["val_pvr_violations"],
                    "baseline_der_with_case": val_fast["val_der_with_case"],
                    "baseline_pvr_violations": max(val_fast["val_pvr_violations"], 0.0),
                    "epoch_sec": ep_sec,
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
                }
                metrics_list.append(metric_row)

                tag = ""
                if val_fast["val_der_with_case"] <= best_der:
                    best_der = val_fast["val_der_with_case"]
                    best_wer = val_fast["val_wer_with_case"]
                    best_epoch = ep
                    best_state_dict = copy.deepcopy(model.cpu().state_dict())
                    model.to(device)
                    tag = " *BEST*"

                self._log(
                    f"Ep {ep}/{epochs} | loss={avg_loss:.4f} | π={avg_pi:.4f} | "
                    f"DER={val_fast['val_der_with_case']:.2f}% | WER={val_fast['val_wer_with_case']:.2f}% | "
                    f"PVR={val_fast['val_pvr_violations']:.2f}% | {ep_sec:.1f}s{tag}"
                )
                with self._lock:
                    self._state["current_epoch"] = ep
                    self._state["best_der"] = best_der
                    self._state["best_wer"] = best_wer
                    self._state["epoch_metrics"] = copy.deepcopy(metrics_list)
                    self._state["elapsed_sec"] = round(time.perf_counter() - t_start, 1)

            # Final Viterbi-CRF A_Ω evaluation on best checkpoint
            model.load_state_dict(best_state_dict)
            model.to(device)
            crf_metrics = _evaluate_with_crf(arch_id, model, val_s, device, use_learned_transitions=effective_crf_nll)
            final_der = crf_metrics["val_der_with_case"]
            final_wer = crf_metrics["val_wer_with_case"]
            final_pvr = crf_metrics["val_pvr_violations"]
            total_sec = round(time.perf_counter() - t_start, 1)
            final_status = "STOPPED" if self._stop_event.is_set() else "COMPLETED"

            saved_path: Optional[str] = None
            if save_checkpoint:
                os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
                trained_at = datetime.datetime.utcnow().isoformat() + "Z"
                ckpt_payload = {
                    "architecture": arch_id,
                    "init_kwargs": init_kwargs,
                    "state_dict": best_state_dict,
                    "parameters": int(params_count),
                    "train_segments": len(train_s),
                    "val_segments": len(val_s),
                    "epochs": int(best_epoch or len(metrics_list)),
                    "val_der_pct": final_der,
                    "val_wer_pct": final_wer,
                    "val_pvr_pct": final_pvr,
                    "crf_nll_trained": effective_crf_nll,
                    "train_sec": total_sec,
                    "trained_at": trained_at,
                }
                torch.save(ckpt_payload, ckpt_path)
                saved_path = ckpt_name

                test_metrics: Optional[Dict[str, float]] = None
                try:
                    test_200 = _load_unseen_test_200()
                    if test_200:
                        self._log(f"Évaluation automatique sur {len(test_200)} segments inédits test.txt...")
                        test_metrics = _evaluate_with_crf(
                            arch_id,
                            model,
                            test_200,
                            device,
                            use_learned_transitions=effective_crf_nll,
                        )
                        self._log(
                            f"test.txt ({len(test_200)} segs) | DER={test_metrics['val_der_with_case']:.2f}% "
                            f"({test_metrics['val_der_without_case']:.2f}% s. I'rāb) | "
                            f"WER={test_metrics['val_wer_with_case']:.2f}% "
                            f"({test_metrics['val_wer_without_case']:.2f}% s. I'rāb) | "
                            f"PVR={test_metrics['val_pvr_violations']:.2f}% | "
                            f"{test_metrics['latency_ms_per_seg']:.1f} ms/seg"
                        )
                except Exception as eval_exc:
                    self._log(f"Avertissement éval test.txt ignorée: {eval_exc}")

                try:
                    existing_j: Dict[str, Any] = {}
                    if os.path.isfile(STUDIO_RESULTS_JSON):
                        with open(STUDIO_RESULTS_JSON, "r", encoding="utf-8") as rf:
                            existing_j = json.load(rf)
                    m_map = dict(existing_j.get("models") or {})
                    m_entry = dict(m_map.get(arch_id) or {})
                    m_entry.update({
                        "architecture": arch_id,
                        "checkpoint_file": ckpt_name,
                        "parameters": int(params_count),
                        "init_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in init_kwargs.items()},
                        "train_segments": len(train_s),
                        "val_segments": len(val_s),
                        "epochs": int(best_epoch or len(metrics_list)),
                        "val_der_pct": final_der,
                        "val_wer_pct": final_wer,
                        "val_pvr_pct": final_pvr,
                        "crf_nll_trained": effective_crf_nll,
                        "train_sec": total_sec,
                        "trained_at": trained_at,
                    })
                    if test_metrics is not None:
                        m_entry.update({
                            "test_der_with_case_pct": test_metrics["val_der_with_case"],
                            "test_der_without_case_pct": test_metrics["val_der_without_case"],
                            "test_wer_with_case_pct": test_metrics["val_wer_with_case"],
                            "test_wer_without_case_pct": test_metrics["val_wer_without_case"],
                            "test_pvr_pct": test_metrics["val_pvr_violations"],
                            "test_latency_ms_per_seg": test_metrics["latency_ms_per_seg"],
                        })
                        existing_j.setdefault("test_evaluation_protocol", {})["evaluated_at"] = trained_at
                    m_map[arch_id] = m_entry
                    existing_j["models"] = m_map
                    os.makedirs(os.path.dirname(STUDIO_RESULTS_JSON), exist_ok=True)
                    with open(STUDIO_RESULTS_JSON, "w", encoding="utf-8") as wf:
                        json.dump(existing_j, wf, indent=2, ensure_ascii=False)
                except OSError:
                    pass

                label = f"{arch_id} PyTorch Live ({data_source}, {len(train_s)} segs, {epochs} ep.)"
                _persist_run_to_db(
                    run_id=run_id,
                    model_label=label,
                    dataset_id=dataset_id,
                    batch_size=batch_size,
                    lr=lr,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma_target,
                    delta=delta_target,
                    best_der=final_der,
                    best_wer=final_wer,
                    final_pvr=final_pvr,
                    status_str=final_status,
                    metrics_list=metrics_list,
                )

            self._log(
                f"{final_status} | CRF val_DER={final_der:.2f}% | CRF val_WER={final_wer:.2f}% | "
                f"CRF val_PVR={final_pvr:.2f}% | {total_sec:.1f}s"
                + (f" | checkpoint={saved_path}" if saved_path else " | checkpoint non sauvegardé (mode test)")
            )
            with self._lock:
                self._state["status"] = final_status
                self._state["progress_pct"] = 100.0 if final_status == "COMPLETED" else self._state.get("progress_pct", 0.0)
                self._state["best_der"] = final_der
                self._state["best_wer"] = final_wer
                self._state["final_pvr"] = final_pvr
                self._state["saved_checkpoint"] = saved_path
                self._state["elapsed_sec"] = total_sec
        except Exception as exc:
            self._log(f"ERREUR: {exc}")
            with self._lock:
                self._state["status"] = "FAILED"
                self._state["error"] = str(exc)
                self._state["elapsed_sec"] = round(time.perf_counter() - t_start, 1)


_TRAINER = LivePyTorchTrainer()


def start_pytorch_training_job(config: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    return _TRAINER.start_training_job(config)


def get_pytorch_training_status() -> Dict[str, Any]:
    return _TRAINER.get_status()


def stop_pytorch_training_job() -> Tuple[int, Dict[str, Any]]:
    return _TRAINER.request_stop()
