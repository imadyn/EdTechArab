"""
Table 2 — Real PyTorch PoC Ablation Study for FiboTriNet200 (4.33M parameters)
===============================================================================
Trains and evaluates the actual `FiboTriNet200` architecture from `backend/core/model_torch.py`
on a curated, Fibonacci-valid subset of Fadel et al. (2019) / Tashkeela MSA segments (L <= 200),
split 80/10/10 into train / validation / test.

Compares 3 configurations under identical initialization seed and splits:
  1. Unconstrained Softmax (L_CE only: alpha=1.0, beta=0.0, gamma=0.0, delta=0.0)
  2. Soft-Constrained (+ L_Fibo + D_KL: alpha=1.0, beta=0.4, gamma=0.3, delta=0.5)
  3. Full FiboTri-Tachkil (Soft-Constrained model + Viterbi-CRF hard mask A_Omega)

Usage:
    python scripts/train_poc_ablation.py --num-segments 5000 --epochs 5 --batch-size 32
    # Scale on Colab/Kaggle T4 GPU:
    python scripts/train_poc_ablation.py --num-segments 10000 --epochs 12 --batch-size 64 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.core.algebra import (
    ALL_DIACRITICS,
    clean_and_normalize_arabic,
    count_arabic_letters,
    encode_text_to_tensors_200,
)
from backend.core.model_torch import (
    ENDS_WITH_ZERO_STATES,
    FiboTriCompositeLoss,
    FiboTriNet200,
    STARTS_WITH_ZERO_STATES,
    viterbi_forward_backward_crf,
)

DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "tashkeela")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "docs", "benchmarks", "poc_ablation_results.json")


@dataclass
class SampleTensor:
    char_ids: List[int]
    phon_feats: List[List[float]]
    y_bin: List[int]
    y_tri: List[int]
    word_ids: List[int]
    word_init: List[int]
    length: int


def load_curated_samples(
    data_dir: str,
    num_segments: int,
    seed: int = 42,
    min_letters: int = 15,
    max_letters: int = 140,
) -> Tuple[List[SampleTensor], List[SampleTensor], List[SampleTensor]]:
    """
    Loads clean vocalized MSA segments from Tashkeela splits, keeping valid Fibonacci
    sequences (PVR = 0.00%) bounded within [min_letters, max_letters] active letters.
    """
    def _scan_file(path: str, max_take: int) -> List[SampleTensor]:
        out: List[SampleTensor] = []
        seen = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = clean_and_normalize_arabic(line.strip())
                if not s or s in seen:
                    continue
                if not any(ch in ALL_DIACRITICS for ch in s):
                    continue
                if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                    continue
                n = count_arabic_letters(s)
                if not (min_letters <= n <= max_letters):
                    continue
                enc = encode_text_to_tensors_200(s, apply_sandhi=True, lang="en")
                if not enc.validation.is_valid:
                    continue
                char_ids: List[int] = []
                phon_feats: List[List[float]] = []
                y_bin: List[int] = []
                y_tri: List[int] = []
                word_ids: List[int] = []
                word_init: List[int] = []
                for idx, tok in enumerate(enc.tokens):
                    if tok.is_space or tok.char in ("<PAD>", "<SPC>"):
                        continue
                    char_ids.append(int(enc.char_ids_200[idx]))
                    phon_feats.append(enc.phon_feats_200[idx])
                    y_bin.append(int(tok.y_bin))
                    y_tri.append(int(tok.y_tri))
                    word_ids.append(int(tok.word_index))
                    word_init.append(1 if tok.pos_in_word == 0 else 0)
                if not (min_letters <= len(char_ids) <= max_letters):
                    continue
                seen.add(s)
                out.append(SampleTensor(
                    char_ids=char_ids,
                    phon_feats=phon_feats,
                    y_bin=y_bin,
                    y_tri=y_tri,
                    word_ids=word_ids,
                    word_init=word_init,
                    length=len(char_ids),
                ))
                if len(out) >= max_take:
                    break
        return out

    pool = _scan_file(os.path.join(data_dir, "train.txt"), max_take=num_segments * 2)
    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:num_segments]
    if len(selected) < num_segments:
        raise RuntimeError(f"Only curated {len(selected)} valid segments (requested {num_segments}).")

    n_train = int(round(0.8 * len(selected)))
    n_val = int(round(0.1 * len(selected)))
    return selected[:n_train], selected[n_train : n_train + n_val], selected[n_train + n_val :]


def make_batches(samples: List[SampleTensor], batch_size: int, shuffle: bool, rng: random.Random) -> List[List[SampleTensor]]:
    items = list(samples)
    if shuffle:
        # Length-bucketed shuffle for speed while keeping stochastic batches
        items.sort(key=lambda x: x.length + rng.randint(-6, 6))
        batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
        rng.shuffle(batches)
        return batches
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def collate_batch(batch: List[SampleTensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[SampleTensor]]:
    max_len = max(s.length for s in batch)
    bsz = len(batch)
    char_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    phon_feats = torch.zeros((bsz, max_len, 8), dtype=torch.float32)
    y_bin = torch.zeros((bsz, max_len), dtype=torch.long)
    y_tri = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(batch):
        L = s.length
        char_ids[i, :L] = torch.tensor(s.char_ids, dtype=torch.long)
        phon_feats[i, :L, :] = torch.tensor(s.phon_feats, dtype=torch.float32)
        y_bin[i, :L] = torch.tensor(s.y_bin, dtype=torch.long)
        y_tri[i, :L] = torch.tensor(s.y_tri, dtype=torch.long)
    return char_ids.to(device), phon_feats.to(device), y_bin.to(device), y_tri.to(device), batch


def count_pvr_violations(pred_y: List[int], word_init: List[int]) -> Tuple[int, int]:
    """
    Counts Fibonacci automaton '00' violations across active non-phi letters,
    returning (violations, active_transitions).
    """
    state = "q0"
    violations = 0
    active = 0
    for idx, y in enumerate(pred_y):
        if y in (0, 14):
            continue
        active += 1
        if state == "q0":
            if y in STARTS_WITH_ZERO_STATES:
                violations += 1
        elif state == "q2":
            if y in STARTS_WITH_ZERO_STATES:
                violations += 1
        state = "q2" if y in ENDS_WITH_ZERO_STATES else "q1"
    return violations, max(active, 1)


def evaluate_model(
    model: FiboTriNet200,
    samples: List[SampleTensor],
    device: torch.device,
    use_viterbi_crf: bool = False,
    latency_samples: int = 100,
) -> Dict[str, Any]:
    model.eval()
    total_active_tokens = 0
    der_errors = 0
    der_no_phi_tokens = 0
    der_no_phi_errors = 0
    total_words = 0
    wer_errors = 0
    total_violations = 0
    total_active_for_pvr = 0

    # Batch inference for metrics
    with torch.no_grad():
        for i in range(0, len(samples), 32):
            batch = samples[i : i + 32]
            c_t, p_t, _, _, raw_batch = collate_batch(batch, device)
            _, logits_tri = model(c_t, p_t)
            logits_np = logits_tri.cpu().tolist()

            for b_idx, s in enumerate(raw_batch):
                L = s.length
                em = []
                for t in range(L):
                    row = list(logits_np[b_idx][t])
                    row[0] = -1e4  # Never emit PAD class 0 on active Arabic letters
                    em.append(row)

                if use_viterbi_crf:
                    seq_init_mask = [1 if t == 0 else 0 for t in range(L)]
                    fb = viterbi_forward_backward_crf(
                        em,
                        word_initial_mask=seq_init_mask,
                        use_fibo_mask=True,
                    )
                    preds = [int(p) for p in fb["best_tags"]]
                else:
                    preds = [max(range(1, 15), key=lambda k: em[t][k]) for t in range(L)]

                word_err_map: Dict[int, bool] = {}
                for t in range(L):
                    yt = s.y_tri[t]
                    yp = preds[t]
                    wid = s.word_ids[t]
                    if wid not in word_err_map:
                        word_err_map[wid] = False
                    total_active_tokens += 1
                    if yp != yt:
                        der_errors += 1
                        word_err_map[wid] = True
                    if yt != 14:
                        der_no_phi_tokens += 1
                        if yp != yt:
                            der_no_phi_errors += 1

                total_words += len(word_err_map)
                wer_errors += sum(1 for v in word_err_map.values() if v)

                viols, act = count_pvr_violations(preds, s.word_init)
                total_violations += viols
                total_active_for_pvr += act

        # Measure per-segment CPU/device latency (batch_size=1) on first `latency_samples` segments
        latencies: List[float] = []
        lat_subset = samples[: min(latency_samples, len(samples))]
        # Warmup 5
        for s in lat_subset[:5]:
            c_t, p_t, _, _, _ = collate_batch([s], device)
            _, lt = model(c_t, p_t)
            if use_viterbi_crf:
                seq_init_mask = [1 if t == 0 else 0 for t in range(s.length)]
                em = [[-1e4 if k == 0 else v for k, v in enumerate(row)] for row in lt[0].cpu().tolist()]
                viterbi_forward_backward_crf(em, word_initial_mask=seq_init_mask, use_fibo_mask=True)

        for s in lat_subset:
            t0 = time.perf_counter()
            c_t, p_t, _, _, _ = collate_batch([s], device)
            _, lt = model(c_t, p_t)
            if use_viterbi_crf:
                seq_init_mask = [1 if t == 0 else 0 for t in range(s.length)]
                em = [[-1e4 if k == 0 else v for k, v in enumerate(row)] for row in lt[0].cpu().tolist()]
                viterbi_forward_backward_crf(em, word_initial_mask=seq_init_mask, use_fibo_mask=True)
            else:
                _ = torch.argmax(lt[0, :, 1:], dim=-1) + 1
            latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "der_pct": round((der_errors / max(total_active_tokens, 1)) * 100.0, 2),
        "der_excl_phi_pct": round((der_no_phi_errors / max(der_no_phi_tokens, 1)) * 100.0, 2),
        "wer_pct": round((wer_errors / max(total_words, 1)) * 100.0, 2),
        "pvr_pct": round((total_violations / max(total_active_for_pvr, 1)) * 100.0, 2),
        "pvr_violations": total_violations,
        "test_tokens": total_active_tokens,
        "test_words": total_words,
        "latency_ms_per_seg": round(statistics.mean(latencies), 2),
    }


def train_configuration(
    name: str,
    train_samples: List[SampleTensor],
    val_samples: List[SampleTensor],
    epochs: int,
    batch_size: int,
    lr: float,
    loss_weights: Tuple[float, float, float, float],
    seed: int,
    device: torch.device,
) -> Tuple[FiboTriNet200, List[Dict[str, float]], float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = FiboTriNet200().to(device)
    alpha, beta, gamma, delta = loss_weights
    criterion = FiboTriCompositeLoss(alpha=alpha, beta=beta, gamma=gamma, delta=delta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        batches = make_batches(train_samples, batch_size=batch_size, shuffle=True, rng=rng)
        ep_loss = 0.0
        for batch in batches:
            c_t, p_t, yb_t, yt_t, _ = collate_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits_bin, logits_tri = model(c_t, p_t)
            if beta == 0.0 and gamma == 0.0 and delta == 0.0:
                loss = F.cross_entropy(logits_tri.view(-1, 15), yt_t.view(-1), ignore_index=0)
            else:
                loss = criterion(logits_bin, logits_tri, yb_t, yt_t)["loss_total"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())

        avg_loss = ep_loss / max(len(batches), 1)
        val_m = evaluate_model(model, val_samples, device=device, use_viterbi_crf=False, latency_samples=10)
        ep_sec = time.perf_counter() - ep_t0
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_der_pct": val_m["der_pct"],
            "val_wer_pct": val_m["wer_pct"],
            "val_pvr_pct": val_m["pvr_pct"],
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(rec)
        print(f"[{name}] Epoch {ep}/{epochs} | loss={rec['train_loss']:.4f} | val_DER={rec['val_der_pct']:.2f}% | val_WER={rec['val_wer_pct']:.2f}% | val_PVR={rec['val_pvr_pct']:.2f}% | {rec['epoch_sec']:.1f}s", flush=True)

    return model, history, round(time.perf_counter() - t_start, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--num-segments", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 2))
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"Loading {args.num_segments} curated Tashkeela segments (device={device})...", flush=True)
    train_s, val_s, test_s = load_curated_samples(args.data_dir, args.num_segments, seed=args.seed)
    print(f"Split: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}", flush=True)

    tmp_model = FiboTriNet200()
    param_count = sum(p.numel() for p in tmp_model.parameters())
    print(f"FiboTriNet200 parameters: {param_count:,}", flush=True)
    del tmp_model

    # 1. Unconstrained Softmax (L_CE only)
    model_ce, hist_ce, sec_ce = train_configuration(
        name="Unconstrained_CE",
        train_samples=train_s,
        val_samples=val_s,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_weights=(1.0, 0.0, 0.0, 0.0),
        seed=args.seed,
        device=device,
    )
    res_ce = evaluate_model(model_ce, test_s, device=device, use_viterbi_crf=False)

    # 2. Soft-Constrained (+ L_Fibo + D_KL + L_bin)
    model_soft, hist_soft, sec_soft = train_configuration(
        name="Soft_Constrained",
        train_samples=train_s,
        val_samples=val_s,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_weights=(1.0, 0.4, 0.3, 0.5),
        seed=args.seed,
        device=device,
    )
    res_soft = evaluate_model(model_soft, test_s, device=device, use_viterbi_crf=False)

    # 3. Full FiboTri-Tachkil (+ Viterbi-CRF A_Omega hard mask)
    res_full = evaluate_model(model_soft, test_s, device=device, use_viterbi_crf=True)

    report = {
        "architecture": "FiboTriNet200",
        "parameters": param_count,
        "device": str(device),
        "torch_version": torch.__version__,
        "corpus": "Fadel et al. (2019) / Tashkeela (curated valid Fibonacci segments, L <= 140)",
        "total_segments": len(train_s) + len(val_s) + len(test_s),
        "split": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed},
        "configurations": {
            "unconstrained_softmax_ce": {
                "label": "Unconstrained Softmax (L_CE)",
                "train_sec": sec_ce,
                "history": hist_ce,
                "test": res_ce,
            },
            "soft_constrained": {
                "label": "Soft-Constrained (+ L_Fibo + D_KL)",
                "train_sec": sec_soft,
                "history": hist_soft,
                "test": res_soft,
            },
            "full_fibotri_viterbi_crf": {
                "label": "Full FiboTri-Tachkil (+ Viterbi-CRF A_Ω)",
                "test": res_full,
            },
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== FINAL TABLE 2 SUMMARY ===", flush=True)
    for k, cfg in report["configurations"].items():
        t = cfg["test"]
        print(f"{cfg['label']:45s} | DER={t['der_pct']:5.2f}% | WER={t['wer_pct']:5.2f}% | PVR={t['pvr_pct']:5.2f}% | Lat={t['latency_ms_per_seg']:6.2f} ms/seg", flush=True)


if __name__ == "__main__":
    main()
