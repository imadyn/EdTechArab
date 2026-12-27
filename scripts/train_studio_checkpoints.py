"""
Train & Export Optimized CPU/GPU PyTorch Checkpoints for FiboTri-Tachkil Studio
================================================================================
Implements Axes A & B for fast, stable **100% CPU training** (and scales to GPU):
  - Axis A (Convergence):
      * Pre-LN (`norm_first=True`) in `FiboTriTransformer200` (fixes Post-LN divergence)
      * CPU-friendly 4-layer Conformer profile by default (`d_model=192, d_ff=512, nhead=6`)
      * Linear Warmup (10%) + Cosine Annealing LR schedule (`AdamW`, `weight_decay=1e-2`)
      * 2-phase composite loss curriculum (CE lexical warm-up -> ramp γ, δ)
      * Label smoothing (`0.05`) + masked `l_pi` / `l_fibo` on active tokens only
      * Clean train/val split from `train.txt` and `val.txt` (zero leakage)
  - Axis B (CPU Throughput & Reliability):
      * Physical-core threading (`--threads 2`, `interop=1`) to avoid OpenMP contention
      * Disk-cached pre-encoded dataset (`data/cache/tashkeela_studio_*.pt`)
      * `pack_padded_sequence` in `FiboTriNet200` + tight length bucketing
      * Fast argmax validation per epoch; full Viterbi-CRF A_Ω evaluation on best checkpoint
      * Automatic best-checkpoint saving, early stopping (`--patience`), and `--resume`

Usage:
    python scripts/train_studio_checkpoints.py --models transformer --num-segments 5000 --val-segments 500 --epochs 6
    python scripts/train_studio_checkpoints.py --models net --num-segments 5000 --val-segments 500 --epochs 8
    python scripts/train_studio_checkpoints.py --models net --num-segments 15000 --val-segments 1000 --epochs 12 --resume
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.core.algebra import (
    ALL_DIACRITICS,
    MAX_LETTERS,
    clean_and_normalize_arabic,
    count_arabic_letters,
    encode_text_to_tensors_200,
    segment_text_max_200,
)
from backend.core.model_torch import (
    ENDS_WITH_ZERO_STATES,
    FiboTriCompositeLoss,
    FiboTriNet200,
    FiboTriTransformer200,
    STARTS_WITH_ZERO_STATES,
    viterbi_forward_backward_crf,
)

CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "data", "checkpoints")
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "cache")
STUDIO_RESULTS_JSON = os.path.join(PROJECT_ROOT, "docs", "benchmarks", "studio_checkpoints_results.json")
DEFAULT_TRAIN_FILE = os.path.join(PROJECT_ROOT, "data", "tashkeela", "train.txt")
DEFAULT_VAL_FILE = os.path.join(PROJECT_ROOT, "data", "tashkeela", "val.txt")

# Canonical pedagogical & Metarab sentences oversampled in train split for crisp studio demos
CANONICAL_DEMO_SENTENCES: List[str] = [
    "كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَكْتَبَةِ",
    "كَتَبَ الطَّالِبُ الدَّرْسَ",
    "قَرَأْتُ الْكِتَابَ فِي الْمَسْجِدِ",
    "قَرَأْتُ الْكِتَابَ فِي الْمَكْتَبَةِ",
    "قَرَأْتُ الْكِتَابَ",
    "أُغَنِّي الشِّعْرَ فِي الْمَكْتَبَةِ",
    "أُغَنِّي الشِّعْرَ",
    "هِيَ الَّتِي أَلْهَمَتْنِي",
    "الضَّالِّ وَالْعَامَّ حَارٌّ",
    "الْعِلْمُ نُورٌ يَهْدِي الْعُقُولَ إِلَى مَعْرِفَةِ الْحَقِيقَةِ",
    "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
    "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
    "الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي",
    "وَالسَّيْفُ وَالرُّمْحُ وَالْقِرْطَاسُ وَالْقَلَمُ",
    "إِذَا الشَّعْبُ يَوْمًا أَرَادَ الْحَيَاةَ",
    "فَلَا بُدَّ أَنْ يَسْتَجِيبَ الْقَدَرْ",
    "مُعَلِّمٌ جَمِيلٌ يَكْتُبُ الشِّعْرَ",
    "يَعْتَمِدُ النِّظَامُ الذَّكِيُّ عَلَى تَحْلِيلِ الْبِنْيَةِ الْإِيقَاعِيَّةِ وَالْمَنْطِقِ الثُّلَاثِيِّ الْأَقْطَابِ",
    "قَرَأَ الطَّالِبُ الْكِتَابَ الْجَدِيدَ",
    "فَهِمَ الطَّالِبُ الدَّرْسَ",
    "الْعِلْمُ مِنَ النُّورِ",
    "مِنَ الْمَسْجِدِ إِلَى الْمَدْرَسَةِ",
]


def _encode_sentence(text: str) -> Dict[str, Any]:
    enc = encode_text_to_tensors_200(text, apply_sandhi=True, lang="en")
    toks = enc.tokens[:MAX_LETTERS]
    L = len(toks)
    return {
        "char_ids": [int(enc.char_ids_200[i]) for i in range(L)],
        "phon_feats": [enc.phon_feats_200[i] for i in range(L)],
        "y_bin": [0 if toks[i].is_space else int(toks[i].y_bin) for i in range(L)],
        "y_tri": [0 if toks[i].is_space else int(toks[i].y_tri) for i in range(L)],
        "is_space": [bool(toks[i].is_space) for i in range(L)],
        "word_ids": [int(toks[i].word_index) for i in range(L)],
        "length": L,
    }


def _scan_valid_lines(
    file_path: str,
    max_take: int,
    exclude: Optional[set] = None,
    split_long_lines: bool = True,
    max_chunk_letters: int = 140,
) -> List[str]:
    candidates: List[str] = []
    seen = set(exclude) if exclude else set()
    if not os.path.isfile(file_path):
        return candidates

    def _try_add(seg: str) -> None:
        if not seg or seg in seen:
            return
        if not any(ch in ALL_DIACRITICS for ch in seg):
            return
        if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in seg):
            return
        cn = count_arabic_letters(seg)
        if not (15 <= cn <= max_chunk_letters):
            return
        enc = encode_text_to_tensors_200(seg, apply_sandhi=True, lang="en")
        if not enc.validation.is_valid or len(enc.tokens) > MAX_LETTERS:
            return
        seen.add(seg)
        candidates.append(seg)

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            s = clean_and_normalize_arabic(line.strip())
            if not s or not any(ch in ALL_DIACRITICS for ch in s):
                continue
            if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                continue
            n = count_arabic_letters(s)
            if 15 <= n <= max_chunk_letters:
                _try_add(s)
            elif split_long_lines and n > max_chunk_letters:
                for chunk in segment_text_max_200(s, max_letters=max_chunk_letters):
                    _try_add(clean_and_normalize_arabic(chunk.strip()))
                    if len(candidates) >= max_take:
                        break
            if len(candidates) >= max_take:
                break
    return candidates


def load_studio_dataset(
    train_file: str,
    val_file: str,
    num_segments: int,
    val_segments: int,
    seed: int = 42,
    use_cache: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"tashkeela_studio_n{num_segments}_v{val_segments}_s{seed}.pt")
    if use_cache and os.path.isfile(cache_path):
        t0 = time.perf_counter()
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(
            f"[Cache HIT] Loaded {len(payload['train'])} train / {len(payload['val'])} val "
            f"from {cache_path} in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return payload["train"], payload["val"]

    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Validation split strictly from val.txt when available (zero leakage)
    val_pool = _scan_valid_lines(val_file, max_take=max(val_segments * 2, val_segments))
    rng.shuffle(val_pool)
    val_texts = val_pool[:val_segments]
    val_set = set(val_texts)

    train_pool = _scan_valid_lines(train_file, max_take=num_segments * 2, exclude=val_set)
    rng.shuffle(train_pool)
    train_texts = train_pool[:num_segments]

    # Fallback if val.txt is missing/smaller than requested
    if len(val_texts) < min(val_segments, 50) and len(train_texts) > 200:
        need = max(50, val_segments - len(val_texts))
        val_texts.extend(train_texts[:need])
        train_texts = train_texts[need:]

    # Oversample canonical demo sentences in train split for crisp interactive studio UX
    for _ in range(4):
        train_texts.extend(CANONICAL_DEMO_SENTENCES)

    train_samples = [s for t in train_texts if (s := _encode_sentence(t))["length"] >= 3]
    val_samples = [s for t in val_texts if (s := _encode_sentence(t))["length"] >= 3]

    if use_cache:
        torch.save({"train": train_samples, "val": val_samples, "seed": seed}, cache_path)
        print(
            f"[Cache SAVED] {cache_path} ({os.path.getsize(cache_path) / (1024**2):.1f} MB) "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return train_samples, val_samples


def _collate(
    batch: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


def _forward_model(
    arch_id: str,
    model: nn.Module,
    c_t: torch.Tensor,
    p_t: torch.Tensor,
    lengths_t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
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


def evaluate_fast(
    arch_id: str,
    model: nn.Module,
    val_samples: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    """Fast vectorized argmax evaluation for intermediate CPU epochs."""
    model.eval()
    der_err = 0
    tot_tok = 0
    wer_err = 0
    tot_words = 0
    viols = 0
    act_pvr = 0

    with torch.no_grad():
        for i in range(0, len(val_samples), 64):
            batch = val_samples[i : i + 64]
            c_t, p_t, _, _, lengths_t = _collate(batch, device)
            _, logits_tri = _forward_model(arch_id, model, c_t, p_t, lengths_t)
            logits_tri[:, :, 0] = -1e4
            preds_batch = logits_tri.argmax(dim=-1).cpu().tolist()
            for bi, s in enumerate(batch):
                active_preds: List[int] = []
                word_err: Dict[int, bool] = {}
                for t in range(s["length"]):
                    if s["is_space"][t]:
                        continue
                    yp = int(preds_batch[bi][t])
                    yt = int(s["y_tri"][t])
                    wid = int(s["word_ids"][t])
                    active_preds.append(yp)
                    word_err.setdefault(wid, False)
                    tot_tok += 1
                    if yp != yt:
                        der_err += 1
                        word_err[wid] = True
                tot_words += len(word_err)
                wer_err += sum(1 for v in word_err.values() if v)
                v_cnt, a_cnt = _count_pvr(active_preds)
                viols += v_cnt
                act_pvr += a_cnt

    return {
        "val_der_pct": round((der_err / max(tot_tok, 1)) * 100.0, 2),
        "val_wer_pct": round((wer_err / max(tot_words, 1)) * 100.0, 2),
        "val_pvr_pct": round((viols / max(act_pvr, 1)) * 100.0, 2),
        "val_violations": int(viols),
    }


def evaluate_with_crf(
    arch_id: str,
    model: nn.Module,
    val_samples: List[Dict[str, Any]],
    device: torch.device,
    use_learned_transitions: bool = False,
) -> Dict[str, float]:
    """Full Viterbi-CRF A_Ω evaluation on the best checkpoint (optional learned transitions)."""
    model.eval()
    learned_trans = (
        model.crf.transitions.detach().cpu().tolist()
        if (use_learned_transitions and hasattr(model, "crf"))
        else None
    )
    der_err = 0
    tot_tok = 0
    wer_err = 0
    tot_words = 0
    viols = 0
    act_pvr = 0

    with torch.no_grad():
        for i in range(0, len(val_samples), 32):
            batch = val_samples[i : i + 32]
            c_t, p_t, _, _, lengths_t = _collate(batch, device)
            _, logits_tri = _forward_model(arch_id, model, c_t, p_t, lengths_t)
            logits_np = logits_tri.cpu().tolist()
            for bi, s in enumerate(batch):
                active_indices = [t for t in range(s["length"]) if not s["is_space"][t]]
                em = [
                    [-1e4 if k == 0 else logits_np[bi][t][k] for k in range(15)]
                    for t in active_indices
                ]
                fb = viterbi_forward_backward_crf(
                    em,
                    transitions=learned_trans,
                    word_initial_mask=[1 if idx == 0 else 0 for idx in range(len(active_indices))],
                    use_fibo_mask=True,
                )
                preds = [int(x) for x in fb["best_tags"]]
                word_err: Dict[int, bool] = {}
                for pos, t in enumerate(active_indices):
                    yt = int(s["y_tri"][t])
                    yp = preds[pos]
                    wid = int(s["word_ids"][t])
                    word_err.setdefault(wid, False)
                    tot_tok += 1
                    if yp != yt:
                        der_err += 1
                        word_err[wid] = True
                tot_words += len(word_err)
                wer_err += sum(1 for v in word_err.values() if v)
                v_cnt, a_cnt = _count_pvr(preds)
                viols += v_cnt
                act_pvr += a_cnt

    return {
        "val_der_pct": round((der_err / max(tot_tok, 1)) * 100.0, 2),
        "val_wer_pct": round((wer_err / max(tot_words, 1)) * 100.0, 2),
        "val_pvr_pct": round((viols / max(act_pvr, 1)) * 100.0, 2),
        "val_violations": int(viols),
    }


def _curriculum_weights(ep: int, total_epochs: int, warmup_loss_epochs: int) -> Tuple[float, float, float, float]:
    """2-phase loss curriculum: lexical CE warm-up -> ramp π-KL & Fibonacci anti-00 penalties."""
    alpha = 1.0
    beta = 0.3
    if ep <= warmup_loss_epochs:
        return alpha, beta, 0.0, 0.0
    ramp_denom = max(1, total_epochs - warmup_loss_epochs)
    prog = min(1.0, (ep - warmup_loss_epochs) / ramp_denom)
    gamma = round(0.3 * prog, 4)
    delta = round(0.5 * prog, 4)
    return alpha, beta, gamma, delta


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.10,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _save_studio_checkpoint(
    out_path: str,
    arch_id: str,
    init_kwargs: Dict[str, Any],
    state_dict: Dict[str, Any],
    params: int,
    train_count: int,
    val_count: int,
    epochs_done: int,
    val_metrics: Dict[str, float],
    train_sec: float,
    history: List[Dict[str, Any]],
    crf_nll_trained: bool = False,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ckpt = {
        "architecture": arch_id,
        "init_kwargs": init_kwargs,
        "state_dict": state_dict,
        "parameters": int(params),
        "train_segments": int(train_count),
        "val_segments": int(val_count),
        "epochs": int(epochs_done),
        "val_der_pct": val_metrics["val_der_pct"],
        "val_wer_pct": val_metrics["val_wer_pct"],
        "val_pvr_pct": val_metrics["val_pvr_pct"],
        "crf_nll_trained": bool(crf_nll_trained),
        "train_sec": round(train_sec, 1),
        "history": history,
        "trained_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
    torch.save(ckpt, out_path)
    try:
        os.makedirs(os.path.dirname(STUDIO_RESULTS_JSON), exist_ok=True)
        existing: Dict[str, Any] = {}
        if os.path.isfile(STUDIO_RESULTS_JSON):
            with open(STUDIO_RESULTS_JSON, "r", encoding="utf-8") as rf:
                existing = json.load(rf)
        models_map = dict(existing.get("models") or {})
        merged_entry = dict(models_map.get(arch_id) or {})
        merged_entry.update({
            "architecture": arch_id,
            "checkpoint_file": os.path.basename(out_path),
            "parameters": int(params),
            "init_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in init_kwargs.items()},
            "train_segments": int(train_count),
            "val_segments": int(val_count),
            "epochs": int(epochs_done),
            "val_der_pct": val_metrics["val_der_pct"],
            "val_wer_pct": val_metrics["val_wer_pct"],
            "val_pvr_pct": val_metrics["val_pvr_pct"],
            "crf_nll_trained": bool(crf_nll_trained),
            "train_sec": round(train_sec, 1),
            "trained_at": ckpt["trained_at"],
        })
        models_map[arch_id] = merged_entry
        existing["models"] = models_map
        existing.setdefault(
            "protocol",
            "FiboTri-Tachkil Studio CPU Training (Axes A & B — Pre-LN, packed BiLSTM, 2-phase curriculum, Warmup+Cosine LR, label smoothing 0.05)",
        )
        with open(STUDIO_RESULTS_JSON, "w", encoding="utf-8") as wf:
            json.dump(existing, wf, indent=2, ensure_ascii=False)
    except OSError:
        pass


def train_and_save(
    arch_id: str,
    model: nn.Module,
    init_kwargs: Dict[str, Any],
    filename: str,
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    warmup_loss_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    resume: bool = False,
    use_crf_nll: bool = False,
    lr_crf: float = 5e-3,
    init_from_checkpoint: Optional[str] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())

    # Optional weight initialization from an existing checkpoint (e.g. CRF-NLL fine-tuning)
    if init_from_checkpoint and os.path.isfile(init_from_checkpoint):
        ex_ckpt = torch.load(init_from_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ex_ckpt["state_dict"])
        if use_crf_nll and not ex_ckpt.get("crf_nll_trained", False) and hasattr(model, "crf"):
            with torch.no_grad():
                model.crf.transitions.zero_()
        model = model.to(device)
        print(
            f"  [INIT CKPT] Loaded {init_from_checkpoint} "
            f"(prev_val_DER={ex_ckpt.get('val_der_pct')}%, prev_crf_nll={bool(ex_ckpt.get('crf_nll_trained', False))})",
            flush=True,
        )

    criterion = FiboTriCompositeLoss(
        alpha=1.0,
        beta=0.3,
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
                {"params": backbone_params, "lr": lr, "weight_decay": weight_decay},
                {"params": crf_params, "lr": lr_crf, "weight_decay": 1e-4},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = math.ceil(len(train_samples) / max(batch_size, 1))
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps=total_steps)

    out_path = os.path.join(CHECKPOINTS_DIR, filename)
    resume_path = out_path + ".resume.pt"

    start_epoch = 1
    best_der = 999.0
    best_state_dict = copy.deepcopy(model.cpu().state_dict())
    model.to(device)
    best_epoch = 0
    bad_epochs = 0
    history: List[Dict[str, Any]] = []
    elapsed_prev = 0.0

    if resume and os.path.isfile(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("architecture") == arch_id and st.get("init_kwargs") == init_kwargs:
            model.load_state_dict(st["model_state_dict"])
            model.to(device)
            optimizer.load_state_dict(st["optimizer_state_dict"])
            scheduler.load_state_dict(st["scheduler_state_dict"])
            start_epoch = int(st["epoch"]) + 1
            best_der = float(st["best_der"])
            best_epoch = int(st["best_epoch"])
            best_state_dict = st["best_state_dict"]
            bad_epochs = int(st["bad_epochs"])
            history = list(st.get("history") or [])
            elapsed_prev = float(st.get("elapsed_sec") or 0.0)
            print(
                f"  [RESUME] {arch_id} from epoch {start_epoch}/{epochs} "
                f"(best_fast_DER={best_der:.2f}% at ep {best_epoch})",
                flush=True,
            )

    print(
        f"\n=== Training {arch_id} ({params:,} params | epochs={epochs} | train={len(train_samples)} | "
        f"val={len(val_samples)} | bs={batch_size} | lr={lr} | crf_nll={use_crf_nll} | lr_crf={lr_crf} | "
        f"ls={label_smoothing} | init={init_kwargs}) ===",
        flush=True,
    )

    t_all = time.perf_counter()
    for ep in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        alpha, beta, gamma, delta = _curriculum_weights(ep, epochs, warmup_loss_epochs)
        if use_crf_nll:
            # A_Ω hard mask is already enforced inside CRF-NLL log_Z
            delta = 0.0
        criterion.alpha = alpha
        criterion.beta = beta
        criterion.gamma = gamma
        criterion.delta = delta

        model.train()
        items = list(train_samples)
        # Tight length bucketing minimizes padding FLOPs on CPU
        items.sort(key=lambda x: x["length"] + rng.randint(-2, 2))
        batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
        rng.shuffle(batches)

        ep_loss = 0.0
        for batch in batches:
            c_t, p_t, yb_t, yt_t, lengths_t = _collate(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits_bin, logits_tri = _forward_model(arch_id, model, c_t, p_t, lengths_t)
            if use_crf_nll and hasattr(model, "crf"):
                l_crf = model.crf.negative_log_likelihood(
                    logits_tri,
                    yt_t,
                    mask=(yt_t != 0),
                    use_fibo_mask=True,
                )
                criterion.alpha = 0.0
                aux = criterion(logits_bin, logits_tri, yb_t, yt_t)
                loss = alpha * l_crf + aux["loss_total"]
                criterion.alpha = alpha
            else:
                loss = criterion(logits_bin, logits_tri, yb_t, yt_t)["loss_total"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        val_fast = evaluate_fast(arch_id, model, val_samples, device)
        ep_sec = time.perf_counter() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        avg_loss = ep_loss / max(len(batches), 1)
        history.append({
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "lr": round(cur_lr, 6),
            "loss_weights": [alpha, beta, gamma, delta],
            "val_fast_der_pct": val_fast["val_der_pct"],
            "val_fast_wer_pct": val_fast["val_wer_pct"],
            "val_fast_pvr_pct": val_fast["val_pvr_pct"],
            "epoch_sec": round(ep_sec, 1),
        })

        improved = ""
        if val_fast["val_der_pct"] < best_der:
            best_der = val_fast["val_der_pct"]
            best_epoch = ep
            best_state_dict = copy.deepcopy(model.cpu().state_dict())
            model.to(device)
            bad_epochs = 0
            improved = " *BEST*"
            _save_studio_checkpoint(
                out_path=out_path,
                arch_id=arch_id,
                init_kwargs=init_kwargs,
                state_dict=best_state_dict,
                params=params,
                train_count=len(train_samples),
                val_count=len(val_samples),
                epochs_done=ep,
                val_metrics=val_fast,
                train_sec=elapsed_prev + (time.perf_counter() - t_all),
                history=history,
                crf_nll_trained=use_crf_nll,
            )
        else:
            bad_epochs += 1

        print(
            f"  [{arch_id}] Ep {ep}/{epochs} | loss={avg_loss:.4f} | lr={cur_lr:.2e} | "
            f"w=({alpha:.1f},{beta:.1f},{gamma:.2f},{delta:.2f}) | "
            f"fast_DER={val_fast['val_der_pct']:.2f}% fast_WER={val_fast['val_wer_pct']:.2f}% "
            f"fast_PVR={val_fast['val_pvr_pct']:.2f}% | {ep_sec:.1f}s{improved}",
            flush=True,
        )

        # Save incremental resume state every epoch
        torch.save(
            {
                "architecture": arch_id,
                "init_kwargs": init_kwargs,
                "epoch": ep,
                "best_der": best_der,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "model_state_dict": model.cpu().state_dict(),
                "best_state_dict": best_state_dict,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "elapsed_sec": elapsed_prev + (time.perf_counter() - t_all),
            },
            resume_path,
        )
        model.to(device)

        if patience > 0 and bad_epochs >= patience:
            print(f"  [EARLY STOP] No fast_DER improvement for {patience} epochs (best at ep {best_epoch}).", flush=True)
            break

    # Final Viterbi-CRF A_Ω evaluation on the best state
    model.load_state_dict(best_state_dict)
    model.to(device)
    t_crf = time.perf_counter()
    val_crf = evaluate_with_crf(arch_id, model, val_samples, device, use_learned_transitions=use_crf_nll)
    total_sec = elapsed_prev + (time.perf_counter() - t_all)

    _save_studio_checkpoint(
        out_path=out_path,
        arch_id=arch_id,
        init_kwargs=init_kwargs,
        state_dict=best_state_dict,
        params=params,
        train_count=len(train_samples),
        val_count=len(val_samples),
        epochs_done=best_epoch or epochs,
        val_metrics=val_crf,
        train_sec=total_sec,
        history=history,
        crf_nll_trained=use_crf_nll,
    )
    print(
        f"  SAVED {out_path} ({os.path.getsize(out_path) / (1024**2):.1f} MB) | "
        f"best_ep={best_epoch} | CRF val_DER={val_crf['val_der_pct']:.2f}% | "
        f"CRF val_WER={val_crf['val_wer_pct']:.2f}% | CRF val_PVR={val_crf['val_pvr_pct']:.2f}% | "
        f"crf_eval={time.perf_counter() - t_crf:.1f}s | total={total_sec:.1f}s",
        flush=True,
    )
    return val_crf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--val-file", default=DEFAULT_VAL_FILE)
    parser.add_argument("--models", choices=("both", "transformer", "net"), default="both")
    parser.add_argument("--num-segments", type=int, default=5000)
    parser.add_argument("--val-segments", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-transformer", type=float, default=1e-3)
    parser.add_argument("--lr-net", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--warmup-loss-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 2))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-crf-nll", action="store_true")
    parser.add_argument("--lr-crf", type=float, default=5e-3)
    parser.add_argument("--init-from-checkpoint", default=None)

    # CPU-friendly 4-layer Pre-LN Transformer profile
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--transformer-d-model", type=int, default=192)
    parser.add_argument("--transformer-dff", type=int, default=512)
    parser.add_argument("--transformer-nhead", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    train_s, val_s = load_studio_dataset(
        train_file=args.train_file,
        val_file=args.val_file,
        num_segments=args.num_segments,
        val_segments=args.val_segments,
        seed=args.seed,
        use_cache=not args.no_cache,
    )
    print(
        f"Loaded studio dataset: train={len(train_s)}, val={len(val_s)}, "
        f"device={device}, threads={torch.get_num_threads()}",
        flush=True,
    )

    if args.models in ("both", "transformer"):
        trans_kwargs = {
            "cnn_kernels": (3, 5),
            "d_model": int(args.transformer_d_model),
            "dim_feedforward": int(args.transformer_dff),
            "num_transformer_layers": int(args.transformer_layers),
            "nhead": int(args.transformer_nhead),
            "norm_first": True,
        }
        torch.manual_seed(args.seed)
        trans_model = FiboTriTransformer200(**trans_kwargs)
        train_and_save(
            arch_id="FiboTriTransformer200",
            model=trans_model,
            init_kwargs=trans_kwargs,
            filename="fibotritransformer200_poc.pt",
            train_samples=train_s,
            val_samples=val_s,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr_transformer,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            warmup_loss_epochs=args.warmup_loss_epochs,
            patience=args.patience,
            seed=args.seed,
            device=device,
            resume=args.resume,
            use_crf_nll=args.use_crf_nll,
            lr_crf=args.lr_crf,
            init_from_checkpoint=args.init_from_checkpoint,
        )

    if args.models in ("both", "net"):
        net_kwargs: Dict[str, Any] = {}
        torch.manual_seed(args.seed)
        net_model = FiboTriNet200(**net_kwargs)
        train_and_save(
            arch_id="FiboTriNet200",
            model=net_model,
            init_kwargs=net_kwargs,
            filename="fibotrinet200_poc.pt",
            train_samples=train_s,
            val_samples=val_s,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr_net,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            warmup_loss_epochs=args.warmup_loss_epochs,
            patience=args.patience,
            seed=args.seed,
            device=device,
            resume=args.resume,
            use_crf_nll=args.use_crf_nll,
            lr_crf=args.lr_crf,
            init_from_checkpoint=args.init_from_checkpoint,
        )


if __name__ == "__main__":
    main()
