"""
Couche Moteur Neuro-Symbolique & Deep Learning — « FiboTriNet200 » (Multilingue FR/EN/AR)
=========================================================================================
Implémente l'architecture complète spécifiée à la Section 4 du Document de Conception
et à la Section 5 de la Synthèse Scientifique :
- Architecture PyTorch `FiboTriNet200` (N_max = 200 lettres)
- Décodeur `FibonacciConstrainedCRF` (Masque de transition A_Ω 15x15)
- Fonction de Perte Composite `FiboTriCompositeLoss` (α, β, γ, δ)
- Décodeur Viterbi-Fibonacci Neuro-Symbolique universel avec sortie multilingue (FR / EN / AR).
"""

from __future__ import annotations
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.core.algebra import (
    ALL_DIACRITICS,
    ARABIC_LETTER_SET,
    LONG_VOWEL_LETTERS,
    MAX_LETTERS,
    MOON_LETTERS,
    SHADDA,
    SUN_LETTERS,
    TRIPOLAR_SPECS,
    LetterToken,
    apply_contextual_transduction_rules,
    encode_text_to_tensors_200,
    pi_project_tripolar_to_binary,
    reconstruct_vocalized_text,
    restore_unambiguous_hamzas,
    validate_with_fibonacci_automaton,
)
from backend.core.i18n import normalize_lang

TORCH_IMPORT_ERROR: Optional[str] = None
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception as exc:
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


ENDS_WITH_ZERO_STATES = [1, 5, 6, 7, 11, 12, 13]
STARTS_WITH_ZERO_STATES = [1, 8, 9, 10, 11, 12, 13]
VALID_WORD_INITIAL_STATES = {2, 3, 4, 5, 6, 7, 14}


def build_pi_projection_matrix_list() -> List[List[float]]:
    P = [[0.0 for _ in range(7)] for _ in range(15)]
    P[0][0] = 1.0
    P[1][1] = 1.0
    for u in (2, 3, 4):
        P[u][2] = 1.0
    for u in (5, 6, 7):
        P[u][3] = 1.0
    for u in (8, 9, 10):
        P[u][4] = 1.0
    for u in (11, 12, 13):
        P[u][5] = 1.0
    P[14][6] = 1.0
    return P


def build_fibonacci_automaton_mask_list(penalty: float = -10000.0) -> List[List[float]]:
    mask = [[0.0 for _ in range(15)] for _ in range(15)]
    for u in ENDS_WITH_ZERO_STATES:
        for v in STARTS_WITH_ZERO_STATES:
            mask[u][v] = penalty
    return mask


_ENDS_WITH_ZERO_SET = set(ENDS_WITH_ZERO_STATES)
_STARTS_WITH_ZERO_SET = set(STARTS_WITH_ZERO_STATES)


def _build_expanded_16_transitions(
    transitions_15: Optional[List[List[float]]] = None,
    use_fibo_mask: bool = True,
    penalty: float = -10000.0,
) -> List[List[float]]:
    """
    Construit la matrice de transition 16×16 dédoublant l'état muet `14 (φ)` en
    `14 (φ_q1, après bit 1)` et `15 (φ_q2, après bit 0)` afin de propager la contrainte
    anti-'00' exactement à travers toute suite de lettres muettes φ.
    """
    base = [[0.0 for _ in range(15)] for _ in range(15)]
    if transitions_15 is not None:
        for u in range(15):
            for v in range(15):
                base[u][v] = float(transitions_15[u][v])

    trans_16 = [[0.0 for _ in range(16)] for _ in range(16)]
    for u in range(15):
        for v in range(15):
            val = base[u][v]
            if use_fibo_mask and u in _ENDS_WITH_ZERO_SET and v in _STARTS_WITH_ZERO_SET:
                val += penalty
            trans_16[u][v] = val

    # Transitions vers φ_q1 (14) et φ_q2 (15) depuis u in 0..14
    for u in range(15):
        b_u_14 = base[u][14]
        if use_fibo_mask:
            if u in _ENDS_WITH_ZERO_SET:
                trans_16[u][14] = b_u_14 + penalty
                trans_16[u][15] = b_u_14
            else:
                trans_16[u][14] = b_u_14
                trans_16[u][15] = b_u_14 + penalty
        else:
            trans_16[u][14] = b_u_14
            trans_16[u][15] = b_u_14

    # Transitions depuis φ_q2 (15) vers v in 0..14
    for v in range(15):
        val_15_v = base[14][v]
        if use_fibo_mask and v in _STARTS_WITH_ZERO_SET:
            val_15_v += penalty
        trans_16[15][v] = val_15_v

    # Transitions entre φ_q2 (15) et φ_q1 (14) / φ_q2 (15)
    b_14_14 = base[14][14]
    if use_fibo_mask:
        trans_16[15][14] = b_14_14 + penalty
        trans_16[15][15] = b_14_14
    else:
        trans_16[15][14] = b_14_14
        trans_16[15][15] = b_14_14

    return trans_16


def _build_effective_emissions_16(
    emissions: List[List[float]],
    word_initial_mask: Optional[List[int]] = None,
    use_fibo_mask: bool = True,
    penalty: float = -10000.0,
) -> List[List[float]]:
    emit_16: List[List[float]] = []
    for t, row_e in enumerate(emissions):
        row = [float(row_e[c]) for c in range(15)] + [float(row_e[14])]
        if use_fibo_mask:
            is_word_init = (t == 0) or bool(word_initial_mask is not None and word_initial_mask[t])
            if is_word_init:
                for c in STARTS_WITH_ZERO_STATES:
                    row[c] += penalty
            if t == 0:
                row[15] += penalty
        emit_16.append(row)
    return emit_16


def score_sequence_crf(
    emissions: List[List[float]],
    tags: List[int],
    transitions: Optional[List[List[float]]] = None,
    word_initial_mask: Optional[List[int]] = None,
    use_fibo_mask: bool = True,
    penalty: float = -10000.0,
) -> float:
    """
    Calcule le score exact S(X, Y) d'une séquence d'états tripolaires `tags` dans le
    treillis Fibonacci-CRF à 16 états (gérant la transparence φ_q1 / φ_q2).
    """
    L = len(tags)
    if L == 0 or not emissions:
        return 0.0

    trans_16 = _build_expanded_16_transitions(transitions, use_fibo_mask=use_fibo_mask, penalty=penalty)
    emit_16 = _build_effective_emissions_16(
        emissions, word_initial_mask=word_initial_mask, use_fibo_mask=use_fibo_mask, penalty=penalty
    )

    prev_state = int(tags[0])
    total = emit_16[0][prev_state]
    for t in range(1, L):
        raw_tag = int(tags[t])
        if raw_tag == 14:
            curr_state = 15 if (prev_state in _ENDS_WITH_ZERO_SET or prev_state == 15) else 14
        else:
            curr_state = raw_tag
        total += trans_16[prev_state][curr_state] + emit_16[t][curr_state]
        prev_state = curr_state

    return float(total)


def viterbi_forward_backward_crf(
    emissions: List[List[float]],
    transitions: Optional[List[List[float]]] = None,
    word_initial_mask: Optional[List[int]] = None,
    use_fibo_mask: bool = True,
    penalty: float = -10000.0,
) -> Dict[str, Any]:
    """
    Exécute les passes Viterbi Forward (α) et Backward (β) sur le treillis étendu 16 états
    pour calculer le chemin optimal Y*, son score S* et le meilleur score positionnel α_t(v)+β_t(v).
    """
    L = len(emissions)
    if L == 0:
        return {"best_tags": [], "s_star": 0.0, "position_best_scores": []}

    trans_16 = _build_expanded_16_transitions(transitions, use_fibo_mask=use_fibo_mask, penalty=penalty)
    emit_16 = _build_effective_emissions_16(
        emissions, word_initial_mask=word_initial_mask, use_fibo_mask=use_fibo_mask, penalty=penalty
    )

    alpha: List[List[float]] = [[0.0] * 16 for _ in range(L)]
    backpointers: List[List[int]] = [[0] * 16 for _ in range(L)]

    alpha[0] = list(emit_16[0])
    for t in range(1, L):
        prev_a = alpha[t - 1]
        emit_t = emit_16[t]
        for v in range(16):
            best_val = prev_a[0] + trans_16[0][v]
            best_u = 0
            for u in range(1, 16):
                cand = prev_a[u] + trans_16[u][v]
                if cand > best_val:
                    best_val = cand
                    best_u = u
            alpha[t][v] = best_val + emit_t[v]
            backpointers[t][v] = best_u

    best_last = 0
    s_star = alpha[L - 1][0]
    for v in range(1, 16):
        if alpha[L - 1][v] > s_star:
            s_star = alpha[L - 1][v]
            best_last = v

    best_states = [0] * L
    best_states[L - 1] = best_last
    curr = best_last
    for t in range(L - 1, 0, -1):
        curr = backpointers[t][curr]
        best_states[t - 1] = curr
    best_tags = [14 if st == 15 else st for st in best_states]

    beta: List[List[float]] = [[0.0] * 16 for _ in range(L)]
    for t in range(L - 2, -1, -1):
        next_b = beta[t + 1]
        emit_next = emit_16[t + 1]
        for u in range(16):
            best_val = trans_16[u][0] + emit_next[0] + next_b[0]
            for v in range(1, 16):
                cand = trans_16[u][v] + emit_next[v] + next_b[v]
                if cand > best_val:
                    best_val = cand
            beta[t][u] = best_val

    pos_best_15: List[List[float]] = []
    for t in range(L):
        row_15 = [alpha[t][c] + beta[t][c] for c in range(15)]
        row_15[14] = max(alpha[t][14] + beta[t][14], alpha[t][15] + beta[t][15])
        pos_best_15.append(row_15)

    return {
        "best_tags": best_tags,
        "s_star": float(s_star),
        "position_best_scores": pos_best_15,
    }


def build_analytical_crf_emissions(
    ref_y_tri: List[int],
    is_word_final_flags: Optional[List[bool]] = None,
) -> List[List[float]]:
    """
    Construit une matrice de scores d'émission calibrée (L, 15) ancrée sur `ref_y_tri` et
    la hiérarchie modale/rythmique Ω (pour quantifier ΔS et δ même sans poids PyTorch chargés).
    """
    emissions: List[List[float]] = []
    for t, ref_cls in enumerate(ref_y_tri):
        ref_bin = pi_project_tripolar_to_binary(ref_cls)
        ref_spec = TRIPOLAR_SPECS.get(ref_cls, TRIPOLAR_SPECS[0])
        is_final = bool(is_word_final_flags is not None and t < len(is_word_final_flags) and is_word_final_flags[t])
        same_bin_score = 4.6 if is_final else 4.0

        row = [0.0] * 15
        for cand in range(15):
            if cand == ref_cls:
                row[cand] = 6.0
            elif ref_cls not in (0, 14) and cand not in (0, 14):
                if pi_project_tripolar_to_binary(cand) == ref_bin:
                    row[cand] = same_bin_score
                else:
                    cand_spec = TRIPOLAR_SPECS.get(cand, TRIPOLAR_SPECS[0])
                    if (
                        cand_spec.geminated == ref_spec.geminated
                        and cand_spec.extension == ref_spec.extension
                    ):
                        row[cand] = 2.0
                    elif cand_spec.geminated == ref_spec.geminated or cand_spec.extension == ref_spec.extension:
                        row[cand] = 1.5
        emissions.append(row)
    return emissions


def compute_crf_severity_index(
    emissions: List[List[float]],
    obs_tags: List[int],
    transitions: Optional[List[List[float]]] = None,
    word_initial_mask: Optional[List[int]] = None,
    tau: float = 4.0,
    use_fibo_mask: bool = True,
    penalty: float = -10000.0,
) -> Dict[str, Any]:
    """
    Calcule l'écart de score dans le treillis CRF ΔS = S(X, Y*) - S(X, Y_obs),
    les marges locales Δs_t et l'indice quantitatif de sévérité normalisé δ in [0, 1].
    """
    L = len(obs_tags)
    if L == 0 or not emissions:
        return {
            "s_star": 0.0,
            "s_obs": 0.0,
            "delta_s": 0.0,
            "delta_s_mean": 0.0,
            "delta_global": 0.0,
            "tau": float(tau),
            "hard_penalty_triggered": False,
            "severity_band": "MASTERY",
            "best_tags": [],
            "local_margins_delta_s": [],
            "local_severity_delta": [],
        }

    tau_safe = max(1e-6, float(tau))
    fb = viterbi_forward_backward_crf(
        emissions,
        transitions=transitions,
        word_initial_mask=word_initial_mask,
        use_fibo_mask=use_fibo_mask,
        penalty=penalty,
    )
    s_star = float(fb["s_star"])
    s_obs = score_sequence_crf(
        emissions,
        obs_tags,
        transitions=transitions,
        word_initial_mask=word_initial_mask,
        use_fibo_mask=use_fibo_mask,
        penalty=penalty,
    )
    delta_s = max(0.0, s_star - s_obs)
    delta_s_mean = delta_s / L

    exponent_global = delta_s / (tau_safe * L)
    delta_global = 1.0 if exponent_global > 500.0 else (1.0 - math.exp(-exponent_global))

    local_margins: List[float] = []
    local_deltas: List[float] = []
    pos_scores = fb["position_best_scores"]
    for t in range(L):
        tag_t = int(obs_tags[t])
        s_t = float(pos_scores[t][tag_t])
        ds_t = max(0.0, s_star - s_t)
        exp_t = ds_t / tau_safe
        d_t = 1.0 if exp_t > 500.0 else (1.0 - math.exp(-exp_t))
        local_margins.append(round(ds_t, 4))
        local_deltas.append(round(d_t, 4))

    delta_global_r = round(delta_global, 4)
    hard_penalty_triggered = delta_s >= (abs(penalty) * 0.5)

    if delta_s <= 1e-6:
        severity_band = "MASTERY"
    elif hard_penalty_triggered or delta_global_r >= 0.99:
        severity_band = "CRITICAL_00"
    elif delta_global_r <= 0.25:
        severity_band = "LOW"
    elif delta_global_r <= 0.70:
        severity_band = "MODERATE"
    else:
        severity_band = "HIGH"

    return {
        "s_star": round(s_star, 4),
        "s_obs": round(s_obs, 4),
        "delta_s": round(delta_s, 4),
        "delta_s_mean": round(delta_s_mean, 4),
        "delta_global": delta_global_r,
        "tau": float(tau_safe),
        "hard_penalty_triggered": hard_penalty_triggered,
        "severity_band": severity_band,
        "best_tags": fb["best_tags"],
        "local_margins_delta_s": local_margins,
        "local_severity_delta": local_deltas,
    }


if TORCH_AVAILABLE:
    class FibonacciConstrainedCRF(nn.Module):
        def __init__(self, num_tags: int = 15):
            super().__init__()
            self.num_tags = num_tags
            self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.05)
            fibo_mask = torch.tensor(build_fibonacci_automaton_mask_list(-1e4), dtype=torch.float32)
            self.register_buffer("fibo_mask", fibo_mask)

        def effective_transitions(self, use_fibo_mask: bool = True) -> torch.Tensor:
            if use_fibo_mask:
                return self.transitions + self.fibo_mask
            return self.transitions

        def score_sequence(
            self,
            emissions: torch.Tensor,
            tags: torch.Tensor,
            word_initial_mask: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
            use_fibo_mask: bool = True,
        ) -> torch.Tensor:
            B, L, C = emissions.shape
            trans = self.effective_transitions(use_fibo_mask=use_fibo_mask)
            active_mask = mask.float() if mask is not None else torch.ones((B, L), dtype=emissions.dtype, device=emissions.device)

            init_penalty = torch.zeros(C, dtype=emissions.dtype, device=emissions.device)
            if use_fibo_mask:
                for forbidden_init in STARTS_WITH_ZERO_STATES:
                    init_penalty[forbidden_init] = -1e4

            emit_0 = emissions[:, 0, :] + init_penalty.unsqueeze(0)
            score = emit_0.gather(1, tags[:, 0].unsqueeze(-1)).squeeze(-1) * active_mask[:, 0]

            for t in range(1, L):
                emit_t = emissions[:, t, :]
                if use_fibo_mask and word_initial_mask is not None:
                    emit_t = emit_t + word_initial_mask[:, t].unsqueeze(-1) * init_penalty.unsqueeze(0)
                step_emit = emit_t.gather(1, tags[:, t].unsqueeze(-1)).squeeze(-1)
                step_trans = trans[tags[:, t - 1], tags[:, t]] * active_mask[:, t - 1]
                score = score + (step_emit + step_trans) * active_mask[:, t]

            return score

        def viterbi_forward_backward_margins(
            self,
            emissions: torch.Tensor,
            word_initial_mask: Optional[torch.Tensor] = None,
            use_fibo_mask: bool = True,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B, L, C = emissions.shape
            trans = self.effective_transitions(use_fibo_mask=use_fibo_mask)
            backpointers = torch.zeros(B, L, C, dtype=torch.long, device=emissions.device)

            init_penalty = torch.zeros(1, C, dtype=emissions.dtype, device=emissions.device)
            if use_fibo_mask:
                for forbidden_init in STARTS_WITH_ZERO_STATES:
                    init_penalty[0, forbidden_init] = -1e4

            eff_emissions = [emissions[:, 0, :] + init_penalty]
            for t in range(1, L):
                emit_t = emissions[:, t, :]
                if use_fibo_mask and word_initial_mask is not None:
                    emit_t = emit_t + word_initial_mask[:, t].unsqueeze(-1) * init_penalty
                eff_emissions.append(emit_t)

            alpha_steps = [eff_emissions[0]]
            trellis = eff_emissions[0]
            for t in range(1, L):
                scores = trellis.unsqueeze(2) + trans.unsqueeze(0) + eff_emissions[t].unsqueeze(1)
                best_scores, best_prev = torch.max(scores, dim=1)
                trellis = best_scores
                backpointers[:, t, :] = best_prev
                alpha_steps.append(trellis)
            alpha = torch.stack(alpha_steps, dim=1)

            beta = torch.zeros_like(emissions)
            for t in range(L - 2, -1, -1):
                b_scores = trans.unsqueeze(0) + (eff_emissions[t + 1] + beta[:, t + 1, :]).unsqueeze(1)
                beta[:, t, :] = torch.max(b_scores, dim=2).values

            pos_best = alpha + beta
            s_star, best_last = torch.max(trellis, dim=-1)

            best_paths = torch.zeros(B, L, dtype=torch.long, device=emissions.device)
            best_paths[:, L - 1] = best_last
            for t in range(L - 1, 0, -1):
                best_last = backpointers[torch.arange(B, device=emissions.device), t, best_last]
                best_paths[:, t - 1] = best_last

            return best_paths, s_star, pos_best

        def compute_severity_index(
            self,
            emissions: torch.Tensor,
            obs_tags: torch.Tensor,
            word_initial_mask: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
            tau: float = 4.0,
            use_fibo_mask: bool = True,
        ) -> Dict[str, torch.Tensor]:
            B, L, _ = emissions.shape
            best_paths, s_star, pos_best = self.viterbi_forward_backward_margins(
                emissions, word_initial_mask=word_initial_mask, use_fibo_mask=use_fibo_mask
            )
            s_obs = self.score_sequence(
                emissions, obs_tags, word_initial_mask=word_initial_mask, mask=mask, use_fibo_mask=use_fibo_mask
            )
            delta_s = (s_star - s_obs).clamp(min=0.0)
            if mask is not None:
                active_len = mask.sum(dim=1).float().clamp(min=1.0)
            else:
                active_len = torch.full((B,), float(max(L, 1)), dtype=emissions.dtype, device=emissions.device)

            tau_safe = max(1e-6, float(tau))
            delta_global = 1.0 - torch.exp(-delta_s / (tau_safe * active_len))

            s_obs_at_t = pos_best.gather(2, obs_tags.unsqueeze(-1)).squeeze(-1)
            delta_s_t = (s_star.unsqueeze(1) - s_obs_at_t).clamp(min=0.0)
            delta_t = 1.0 - torch.exp(-delta_s_t / tau_safe)

            return {
                "s_star": s_star,
                "s_obs": s_obs,
                "delta_s": delta_s,
                "delta_global": delta_global,
                "delta_s_t": delta_s_t,
                "delta_t": delta_t,
                "best_paths": best_paths,
            }

        def negative_log_likelihood(
            self,
            emissions: torch.Tensor,
            tags: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            use_fibo_mask: bool = True,
        ) -> torch.Tensor:
            """
            Calcule la perte exacte CRF Negative Log-Likelihood (log Z(X) - S(X, Y_gold))
            sur les positions actives compactées (hors `<PAD>` / `<SPC>`), en intégrant le
            masque dur A_Ω (-10^4 sur les 49 transitions interdites) pour entraîner directement
            `self.transitions` et le backbone neuronal.
            """
            B, L, C = emissions.shape
            device = emissions.device
            dtype = emissions.dtype
            active_mask = (tags != 0) if mask is None else mask.bool()

            # Compacter les tokens actifs par séquence pour aligner exactement avec l'inférence
            compact_lens = active_mask.sum(dim=1)
            valid_seqs = compact_lens > 0
            if not valid_seqs.any():
                return torch.zeros((), dtype=dtype, device=device, requires_grad=True)

            max_a = int(compact_lens.max().item())
            comp_em = torch.zeros((B, max_a, C), dtype=dtype, device=device)
            comp_tags = torch.zeros((B, max_a), dtype=torch.long, device=device)
            comp_mask = torch.zeros((B, max_a), dtype=torch.bool, device=device)
            for b in range(B):
                idx = active_mask[b].nonzero(as_tuple=False).squeeze(-1)
                n_b = int(idx.numel())
                if n_b > 0:
                    comp_em[b, :n_b] = emissions[b, idx]
                    comp_tags[b, :n_b] = tags[b, idx]
                    comp_mask[b, :n_b] = True

            # Interdire PAD=0 sur toutes les positions actives
            pad_col_mask = torch.zeros((1, 1, C), dtype=dtype, device=device)
            pad_col_mask[0, 0, 0] = -1e4
            comp_em = comp_em + pad_col_mask

            # Pénalité initiale q0 : interdit de démarrer par une classe commençant par '0'
            init_penalty = torch.zeros(C, dtype=dtype, device=device)
            init_penalty[0] = -1e4
            if use_fibo_mask:
                for forbidden_init in STARTS_WITH_ZERO_STATES:
                    init_penalty[forbidden_init] = -1e4

            # Matrice de transition effective 15x15 (PAD row/col = -1e4)
            trans = self.effective_transitions(use_fibo_mask=use_fibo_mask).to(dtype=dtype, device=device)
            pad_trans = torch.zeros((C, C), dtype=dtype, device=device)
            pad_trans[0, :] = -1e4
            pad_trans[:, 0] = -1e4
            trans = trans + pad_trans

            # 1. Forward Log-Sum-Exp : log Z(X)
            alpha = comp_em[:, 0, :] + init_penalty.unsqueeze(0)  # (B, C)
            for t in range(1, max_a):
                emit_t = comp_em[:, t, :]  # (B, C)
                step_scores = alpha.unsqueeze(2) + trans.unsqueeze(0) + emit_t.unsqueeze(1)  # (B, C, C)
                next_alpha = torch.logsumexp(step_scores, dim=1)  # (B, C)
                m_t = comp_mask[:, t].unsqueeze(1)
                alpha = torch.where(m_t, next_alpha, alpha)
            log_z = torch.logsumexp(alpha, dim=1)  # (B,)

            # 2. Score exact de la séquence de référence S(X, Y_gold)
            emit_0 = comp_em[:, 0, :] + init_penalty.unsqueeze(0)
            gold_score = emit_0.gather(1, comp_tags[:, 0].unsqueeze(-1)).squeeze(-1) * comp_mask[:, 0].to(dtype)
            for t in range(1, max_a):
                m_t = comp_mask[:, t].to(dtype)
                step_emit = comp_em[:, t, :].gather(1, comp_tags[:, t].unsqueeze(-1)).squeeze(-1)
                step_trans = trans[comp_tags[:, t - 1], comp_tags[:, t]]
                gold_score = gold_score + (step_emit + step_trans) * m_t

            # Exclure les séquences non vides qui subiraient une pénalité dure (ex. φ transparent)
            usable = valid_seqs & (gold_score > -5000.0) & torch.isfinite(log_z) & torch.isfinite(gold_score)
            if not usable.any():
                return torch.zeros((), dtype=dtype, device=device, requires_grad=True)

            nll_per_seq = (log_z[usable] - gold_score[usable]).clamp(min=0.0)
            total_toks = compact_lens[usable].sum().to(dtype).clamp(min=1.0)
            return nll_per_seq.sum() / total_toks

        def viterbi_decode(
            self,
            emissions: torch.Tensor,
            word_initial_mask: Optional[torch.Tensor] = None,
            use_fibo_mask: bool = True
        ) -> torch.Tensor:
            best_paths, _, _ = self.viterbi_forward_backward_margins(
                emissions, word_initial_mask=word_initial_mask, use_fibo_mask=use_fibo_mask
            )
            return best_paths


    class FiboTriNet200(nn.Module):
        def __init__(
            self,
            vocab_size: int = 40,
            d_char: int = 128,
            d_phon: int = 64,
            d_ctx: int = 192,
            d_hidden: int = 256
        ):
            super().__init__()
            self.max_len = MAX_LETTERS
            self.d_in = d_char + d_phon + d_ctx

            self.char_emb = nn.Embedding(vocab_size, d_char, padding_idx=0)
            self.phon_proj = nn.Linear(8, d_phon)
            self.ctx_emb = nn.Embedding(vocab_size, d_ctx, padding_idx=0)

            self.conv_k3 = nn.Conv1d(self.d_in, d_hidden, kernel_size=3, padding=1)
            self.conv_k5 = nn.Conv1d(self.d_in, d_hidden, kernel_size=5, padding=2)
            self.conv_k7 = nn.Conv1d(self.d_in, d_hidden, kernel_size=7, padding=3)
            self.conv_merge = nn.Linear(d_hidden * 3, d_hidden)

            self.bilstm = nn.LSTM(
                d_hidden,
                d_hidden,
                num_layers=2,
                bidirectional=True,
                batch_first=True,
                dropout=0.2
            )

            self.head_binary = nn.Linear(d_hidden * 2, 7)
            self.head_tripolar = nn.Linear(d_hidden * 2 + 7, 15)

            self.register_buffer("pi_matrix", self._build_pi_projection_matrix())
            self.register_buffer("fibo_transition_mask", self._build_fibonacci_automaton_mask())
            self.crf = FibonacciConstrainedCRF(num_tags=15)

        def _build_pi_projection_matrix(self) -> torch.Tensor:
            return torch.tensor(build_pi_projection_matrix_list(), dtype=torch.float32)

        def _build_fibonacci_automaton_mask(self) -> torch.Tensor:
            return torch.tensor(build_fibonacci_automaton_mask_list(-1e4), dtype=torch.float32)

        def forward(
            self,
            char_ids: torch.Tensor,
            phon_feats: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            e_char = self.char_emb(char_ids)
            e_phon = F.gelu(self.phon_proj(phon_feats))
            e_ctx = self.ctx_emb(char_ids)
            x = torch.cat([e_char, e_phon, e_ctx], dim=-1)

            x_t = x.transpose(1, 2)
            c3 = F.gelu(self.conv_k3(x_t)).transpose(1, 2)
            c5 = F.gelu(self.conv_k5(x_t)).transpose(1, 2)
            c7 = F.gelu(self.conv_k7(x_t)).transpose(1, 2)
            x_conv = F.gelu(self.conv_merge(torch.cat([c3, c5, c7], dim=-1)))

            if lengths is not None:
                lengths_cpu = lengths.detach().to("cpu", dtype=torch.long).clamp(min=1, max=x_conv.size(1))
                packed = nn.utils.rnn.pack_padded_sequence(
                    x_conv,
                    lengths_cpu,
                    batch_first=True,
                    enforce_sorted=False,
                )
                packed_h, _ = self.bilstm(packed)
                h, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_h,
                    batch_first=True,
                    total_length=x_conv.size(1),
                )
            else:
                h, _ = self.bilstm(x_conv)

            logits_bin = self.head_binary(h)
            probs_bin = F.softmax(logits_bin, dim=-1)
            logits_tri = self.head_tripolar(torch.cat([h, probs_bin], dim=-1))
            return logits_bin, logits_tri


    class MultiScaleSyllabicCNN1D(nn.Module):
        """
        Bloc Front-End CNN 1D Multi-Échelles (k=3, 5) :
        Extrait immédiatement les squelettes syllabiques locaux (CV, CVC, CV0, 0V proches
        de l'alphabet binaire de Fibonacci B = {a, b, c, d, e}) avant l'entrée dans
        les 12 blocs Transformer de `FiboTriTransformer200`.
        """
        def __init__(
            self,
            d_in: int = 384,
            d_model: int = 256,
            kernels: Tuple[int, ...] = (3, 5),
            dropout: float = 0.1,
        ):
            super().__init__()
            self.d_in = d_in
            self.d_model = d_model
            self.kernels = tuple(kernels) if kernels else (3, 5)

            self.conv_k3 = nn.Conv1d(d_in, d_model, kernel_size=3, padding=1)
            self.conv_k5 = nn.Conv1d(d_in, d_model, kernel_size=5, padding=2)
            self.use_k7 = 7 in self.kernels
            if self.use_k7:
                self.conv_k7 = nn.Conv1d(d_in, d_model, kernel_size=7, padding=3)

            n_branches = 3 if self.use_k7 else 2
            self.conv_merge = nn.Linear(d_model * n_branches, d_model)
            self.input_proj = nn.Linear(d_in, d_model)
            self.layer_norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, L=200, d_in=384)
            x_t = x.transpose(1, 2)  # (B, d_in, L)
            c3 = F.gelu(self.conv_k3(x_t)).transpose(1, 2)  # (B, L, d_model) — trigrammes syllabiques CV/CVC
            c5 = F.gelu(self.conv_k5(x_t)).transpose(1, 2)  # (B, L, d_model) — schèmes morphologiques & Taf'īla
            if self.use_k7:
                c7 = F.gelu(self.conv_k7(x_t)).transpose(1, 2)
                cat_c = torch.cat([c3, c5, c7], dim=-1)
            else:
                cat_c = torch.cat([c3, c5], dim=-1)

            x_conv = F.gelu(self.conv_merge(cat_c))
            x_res = self.input_proj(x)
            return self.layer_norm(x_res + self.dropout(x_conv))


    class FiboTriTransformer200(nn.Module):
        """
        Architecture Hybride Conformer / CNN-Transformer (`FiboTriTransformer200`, N_max = 200) :
          1. Triple Plongement (Caractère 128D + Phonologique 8D->64D + Contextuel 192D = 384D)
          2. Front-End CNN 1D Multi-Échelles (k=3, 5) extrayant immédiatement les squelettes
             syllabiques locaux proches de l'alphabet binaire de Fibonacci B = {a, b, c, d, e}
          3. Encodage Positionnel Borné (N_max = 200 lettres)
          4. 12 Blocs Transformer Encoder (Multi-Head Self-Attention H=8, d_model=256, d_ff=1024, GELU)
             exploitant les motifs syllabiques structurés par le CNN pour résoudre la syntaxe (I'rāb)
             et le marquage modal tripolaire M sur toute la fenêtre de 200 lettres
          5. Double Tête Conditionnée par la Projection Surjective π :
             - Tête Binaire (7 classes B)
             - Tête Tripolaire π-Gated (15 classes M conditionnées par [H_trans || Softmax(Z_bin)])
          6. Décodeur Structurel `FibonacciConstrainedCRF` (Masque A_Ω 15×15 garantissant PVR = 0.00%).
        """
        def __init__(
            self,
            vocab_size: int = 40,
            d_char: int = 128,
            d_phon: int = 64,
            d_ctx: int = 192,
            d_model: int = 256,
            cnn_kernels: Tuple[int, ...] = (3, 5),
            num_transformer_layers: int = 12,
            nhead: int = 8,
            dim_feedforward: int = 1024,
            dropout: float = 0.1,
            norm_first: bool = True,
        ):
            super().__init__()
            self.max_len = MAX_LETTERS
            self.d_in = d_char + d_phon + d_ctx
            self.d_model = d_model
            self.cnn_kernels = tuple(cnn_kernels) if cnn_kernels else (3, 5)
            self.num_transformer_layers = num_transformer_layers
            self.nhead = nhead
            self.dim_feedforward = dim_feedforward
            self.norm_first = bool(norm_first)

            # 1. Triple Plongement Lexical & Phonologique (384D)
            self.char_emb = nn.Embedding(vocab_size, d_char, padding_idx=0)
            self.phon_proj = nn.Linear(8, d_phon)
            self.ctx_emb = nn.Embedding(vocab_size, d_ctx, padding_idx=0)

            # 2. Front-End CNN 1D Multi-Échelles (k=3, 5) juste avant les 12 blocs Transformer
            self.cnn_frontend = MultiScaleSyllabicCNN1D(
                d_in=self.d_in,
                d_model=d_model,
                kernels=self.cnn_kernels,
                dropout=dropout,
            )

            # 3. Encodage Positionnel sur la fenêtre bornée N_max = 200
            self.pos_emb = nn.Embedding(self.max_len, d_model)
            self.pos_norm = nn.LayerNorm(d_model)

            # 4. Empilement des Blocs Transformer Encoder (Pre-LN pour stabilité de convergence)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=self.norm_first,
            )
            self.transformer_blocks = nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_transformer_layers,
                enable_nested_tensor=False,
            )

            # 5. Double Tête Neuro-Symbolique conditionnée par π : M -> B
            self.head_binary = nn.Linear(d_model, 7)
            self.head_tripolar = nn.Linear(d_model + 7, 15)

            self.register_buffer("pi_matrix", self._build_pi_projection_matrix())
            self.register_buffer("fibo_transition_mask", self._build_fibonacci_automaton_mask())
            self.crf = FibonacciConstrainedCRF(num_tags=15)

        def _build_pi_projection_matrix(self) -> torch.Tensor:
            return torch.tensor(build_pi_projection_matrix_list(), dtype=torch.float32)

        def _build_fibonacci_automaton_mask(self) -> torch.Tensor:
            return torch.tensor(build_fibonacci_automaton_mask_list(-1e4), dtype=torch.float32)

        def forward(
            self,
            char_ids: torch.Tensor,
            phon_feats: torch.Tensor,
            padding_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, L = char_ids.shape
            e_char = self.char_emb(char_ids)
            e_phon = F.gelu(self.phon_proj(phon_feats))
            e_ctx = self.ctx_emb(char_ids)
            x = torch.cat([e_char, e_phon, e_ctx], dim=-1)  # (B, L, 384)

            # Étape A : Extraction locale des squelettes syllabiques B via CNN 1D (k=3, 5)
            x_cnn = self.cnn_frontend(x)  # (B, L, d_model=256)

            # Étape B : Injection positionnelle bornée (L <= 200)
            positions = torch.arange(0, L, dtype=torch.long, device=char_ids.device).unsqueeze(0).expand(B, L)
            h_in = self.pos_norm(x_cnn + self.pos_emb(positions))

            # Étape C : Résolution syntaxique & modale globale sur 200 lettres via 12 blocs Transformer
            if padding_mask is None:
                padding_mask = (char_ids == 0)
            h_trans = self.transformer_blocks(h_in, src_key_padding_mask=padding_mask)  # (B, L, 256)

            # Étape D : Double Tête π-Gated (Squelette Binaire B -> Marquage Modal Tripolaire M)
            logits_bin = self.head_binary(h_trans)  # (B, L, 7)
            probs_bin = F.softmax(logits_bin, dim=-1)
            logits_tri = self.head_tripolar(torch.cat([h_trans, probs_bin], dim=-1))  # (B, L, 15)
            return logits_bin, logits_tri


    class FiboTriCompositeLoss(nn.Module):
        def __init__(
            self,
            alpha: float = 1.0,
            beta: float = 0.4,
            gamma: float = 0.3,
            delta: float = 0.5,
            label_smoothing: float = 0.0,
        ):
            super().__init__()
            self.alpha = float(alpha)
            self.beta = float(beta)
            self.gamma = float(gamma)
            self.delta = float(delta)
            self.label_smoothing = float(label_smoothing)
            self.ce_tri = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=self.label_smoothing)
            self.ce_bin = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=self.label_smoothing)
            self.register_buffer(
                "pi_matrix",
                torch.tensor(build_pi_projection_matrix_list(), dtype=torch.float32)
            )
            forbidden = torch.zeros(15, 15)
            for u in ENDS_WITH_ZERO_STATES:
                for v in STARTS_WITH_ZERO_STATES:
                    forbidden[u, v] = 1.0
            self.register_buffer("forbidden_pairs", forbidden)

        def forward(
            self,
            logits_bin: torch.Tensor,
            logits_tri: torch.Tensor,
            y_bin: torch.Tensor,
            y_tri: torch.Tensor,
            valid_mask: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            l_tri = self.ce_tri(logits_tri.view(-1, 15), y_tri.view(-1))
            l_bin = self.ce_bin(logits_bin.view(-1, 7), y_bin.view(-1))

            mask = (y_tri != 0) if valid_mask is None else valid_mask.bool()
            probs_tri = F.softmax(logits_tri, dim=-1)

            if self.gamma > 0.0 and mask.any():
                projected_bin = torch.matmul(probs_tri, self.pi_matrix)
                log_probs_bin = F.log_softmax(logits_bin, dim=-1)
                kl_per_tok = F.kl_div(
                    log_probs_bin,
                    projected_bin.clamp(min=1e-7),
                    reduction="none",
                ).sum(dim=-1)
                l_pi = kl_per_tok[mask].mean()
            else:
                l_pi = torch.zeros((), dtype=logits_tri.dtype, device=logits_tri.device)

            if self.delta > 0.0 and logits_tri.size(1) > 1:
                pair_mask = mask[:, :-1] & mask[:, 1:]
                if pair_mask.any():
                    probs_t = probs_tri[:, :-1, :]
                    probs_t1 = probs_tri[:, 1:, :]
                    trans_violation = torch.einsum("bti,ij,btj->bt", probs_t, self.forbidden_pairs, probs_t1)
                    l_fibo = trans_violation[pair_mask].mean()
                else:
                    l_fibo = torch.zeros((), dtype=logits_tri.dtype, device=logits_tri.device)
            else:
                l_fibo = torch.zeros((), dtype=logits_tri.dtype, device=logits_tri.device)

            l_total = (
                self.alpha * l_tri
                + self.beta * l_bin
                + self.gamma * l_pi
                + self.delta * l_fibo
            )
            return {
                "loss_total": l_total,
                "loss_tripolar": l_tri,
                "loss_binary": l_bin,
                "loss_pi_consistency": l_pi,
                "loss_fibo_grammar": l_fibo,
            }


LEXICAL_VOCALIZATION_MEMORY: Dict[str, str] = {
    "ايقاع": "إِيقَاعٌ",
    "إيقاع": "إِيقَاعٌ",
    "جميل": "جَمِيلٌ",
    "قرات": "قَرَأْتُ",
    "قرأت": "قَرَأْتُ",
    "الكتاب": "الْكِتَابَ",
    "اغني": "أُغَنِّي",
    "أغني": "أُغَنِّي",
    "الشعر": "الشِّعْرَ",
    "هي": "هِيَ",
    "التي": "الَّتِي",
    "الهمتني": "أَلْهَمَتْنِي",
    "ألهمتني": "أَلْهَمَتْنِي",
    "الضال": "الضَّالِّ",
    "العام": "الْعَامَّ",
    "حار": "حَارٌّ",
    "كتب": "كَتَبَ",
    "الدرس": "الدَّرْسَ",
    "الطالب": "الطَّالِبُ",
    "المعلم": "الْمُعَلِّمُ",
    "معلم": "مُعَلِّمٌ",
    "كريم": "كَرِيمٌ",
    "العلم": "الْعِلْمُ",
    "نور": "نُورٌ",
    "والجهل": "وَالْجَهْلُ",
    "ظلام": "ظَلَامٌ",
    "في": "فِي",
    "من": "مِنَ",
    "الى": "إِلَى",
    "إلى": "إِلَى",
    "على": "عَلَى",
    "عن": "عَنْ",
    "ان": "إِنَّ",
    "إن": "إِنَّ",
    "كان": "كَانَ",
    "اللغة": "اللُّغَةُ",
    "العربية": "الْعَرَبِيَّةُ",
    "البحر": "الْبَحْرُ",
    "الطويل": "الطَّوِيلُ",
    "الخليل": "الْخَلِيلُ",
    "الفراهيدي": "الْفَرَاهِيدِيُّ",
    "الشمس": "الشَّمْسُ",
    "والقمر": "وَالْقَمَرُ",
    "تشرق": "تُشْرِقُ",
    "صباحا": "صَبَاحاً",
    "كاتب": "كَاتِبٌ",
    "مكتوب": "مَكْتُوبٌ",
    "مكتبة": "مَكْتَبَةٍ",
    "الجامعة": "الْجَامِعَةِ",
    "بحث": "بَحْثٌ",
    "علمي": "عِلْمِيٌّ",
    "جديد": "جَدِيدٌ",
    "حول": "حَوْلَ",
    "خوارزمية": "خَوَارِزْمِيَّةِ",
    "فيبوناتشي": "فِيبُونَاتْشِي",
    "والمنطق": "وَالْمَنْطِقِ",
    "الثلاثي": "الثُّلَاثِيِّ",
    "الاقطاب": "الْأَقْطَابِ",
    "الأقطاب": "الْأَقْطَابِ",
    "يعتمد": "يَعْتَمِدُ",
    "النظام": "النِّظَامُ",
    "الذكي": "الذَّكِيُّ",
    "تحليل": "تَحْلِيلِ",
    "البنية": "الْبِنْيَةِ",
    "الايقاعية": "الْإِيقَاعِيَّةِ",
    "الإيقاعية": "الْإِيقَاعِيَّةِ",
    "للكلمات": "لِلْكَلِمَاتِ",
}

PREPOSITIONS_JAR = {"في", "من", "إلى", "الى", "على", "عن", "حول", "ب"}
PARTICLES_NASB = {"إن", "ان", "أن", "كان", "لعل", "ليت"}


def _infer_morphosyntactic_priors(raw_text: str) -> str:
    words = raw_text.split(" ")
    resolved_words: List[str] = []
    prev_bare = ""

    for w_idx, w in enumerate(words):
        if not w:
            continue
        has_existing_diac = any(
            ch in w for ch in ("\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652")
        )
        bare_w = "".join(ch for ch in w if ch in ARABIC_LETTER_SET)

        if has_existing_diac:
            resolved_words.append(w)
            prev_bare = bare_w
            continue

        if bare_w in LEXICAL_VOCALIZATION_MEMORY:
            voc_w = LEXICAL_VOCALIZATION_MEMORY[bare_w]
            if prev_bare in PREPOSITIONS_JAR and len(voc_w) >= 2:
                if voc_w[-1] in ("\u064e", "\u064f"):
                    voc_w = voc_w[:-1] + "\u0650"
                elif voc_w[-1] == "\u064c":
                    voc_w = voc_w[:-1] + "\u064d"
            elif prev_bare in PARTICLES_NASB and len(voc_w) >= 2:
                if voc_w[-1] in ("\u064f", "\u0650"):
                    voc_w = voc_w[:-1] + "\u064e"
            resolved_words.append(voc_w)
            prev_bare = bare_w
            continue

        chars = list(bare_w)
        n = len(chars)
        out_chars: List[str] = []
        has_al = (n >= 3 and chars[0] in ("ا", "أ", "إ") and chars[1] == "ل")

        for i, ch in enumerate(chars):
            if has_al and i == 0:
                out_chars.append(ch + ("\u064e" if w_idx == 0 else ""))
            elif has_al and i == 1:
                if chars[2] in SUN_LETTERS:
                    out_chars.append(ch)
                else:
                    out_chars.append(ch + "\u0652")
            elif has_al and i == 2 and ch in SUN_LETTERS:
                out_chars.append(ch + "\u0651\u064e")
            elif i == n - 1:
                if ch in ("ا", "ى"):
                    out_chars.append(ch)
                elif prev_bare in PREPOSITIONS_JAR:
                    out_chars.append(ch + "\u0650")
                elif prev_bare in PARTICLES_NASB or w_idx > 1:
                    out_chars.append(ch + "\u064e")
                else:
                    out_chars.append(ch + "\u064f")
            elif i + 1 < n and chars[i + 1] in ("ا", "آ"):
                out_chars.append(ch + "\u064e")
            elif i + 1 < n and chars[i + 1] == "ي":
                out_chars.append(ch + "\u0650")
            elif i + 1 < n and chars[i + 1] == "و":
                out_chars.append(ch + "\u064f")
            elif ch in LONG_VOWEL_LETTERS and i > 0:
                out_chars.append(ch)
            else:
                if i % 2 == 0:
                    out_chars.append(ch + "\u064e")
                else:
                    out_chars.append(ch + "\u0650")

        resolved_words.append("".join(out_chars))
        prev_bare = bare_w

    return " ".join(resolved_words)


def viterbi_fibonacci_enforce_constraints(tokens: List[LetterToken]) -> Tuple[List[LetterToken], int]:
    repairs = 0
    state = "q0"

    for tok in tokens:
        if tok.is_space or tok.char in ("<PAD>", "<SPC>"):
            continue
        if tok.y_tri == 14:
            continue

        spec = TRIPOLAR_SPECS.get(tok.y_tri, TRIPOLAR_SPECS[2])
        b_sym = spec.binary_symbol

        if state == "q0":
            if b_sym not in ("b", "c"):
                repairs += 1
                pole = spec.modal_pole if spec.modal_pole in (1, 2, 3) else 1
                tok.y_tri = {1: 2, 2: 3, 3: 4}[pole]
                tok.y_bin = pi_project_tripolar_to_binary(tok.y_tri)
                tok.sandhi_rule_applied = (
                    (tok.sandhi_rule_applied + " | ") if tok.sandhi_rule_applied else ""
                ) + "Viterbi-CRF (b_0=1)"
                b_sym = "b"
            state = "q1" if b_sym == "b" else "q2"

        elif state == "q1":
            state = "q1" if b_sym in ("b", "d") else "q2"

        elif state == "q2":
            if b_sym in ("a", "d", "e"):
                repairs += 1
                if tok.char in LONG_VOWEL_LETTERS and b_sym == "a":
                    tok.y_tri = 14
                    tok.y_bin = 6
                    tok.sandhi_rule_applied = (
                        (tok.sandhi_rule_applied + " | ") if tok.sandhi_rule_applied else ""
                    ) + "Viterbi-CRF (φ)"
                    continue
                else:
                    pole = spec.modal_pole if spec.modal_pole in (1, 2, 3) else 2
                    if b_sym == "e":
                        tok.y_tri = {1: 5, 2: 6, 3: 7}[pole]
                        b_sym = "c"
                    else:
                        tok.y_tri = {1: 2, 2: 3, 3: 4}[pole]
                        b_sym = "b"
                    tok.y_bin = pi_project_tripolar_to_binary(tok.y_tri)
                    tok.sandhi_rule_applied = (
                        (tok.sandhi_rule_applied + " | ") if tok.sandhi_rule_applied else ""
                    ) + "Viterbi-CRF (Anti-00)"
            state = "q1" if b_sym == "b" else "q2"

    return tokens, repairs


def get_model_architecture_spec(
    architecture: str = "FiboTriTransformer200",
    cnn_kernels: Tuple[int, ...] = (3, 5),
    num_transformer_layers: int = 12,
    nhead: int = 8,
    d_model: int = 256,
    dim_feedforward: int = 1024,
) -> Dict[str, Any]:
    """
    Retourne la spécification architecturale complète du modèle neuro-symbolique actif :
      - `FiboTriTransformer200` (Conformer Hybride : Front-End CNN 1D Multi-Échelles k=3,5 +
        12 Blocs Transformer + Double Tête π-Gated B->M + Fibonacci-CRF A_Ω)
      - `FiboTriNet200` (CNN 1D Multi-Échelles k=3,5,7 + BiLSTM 2 Couches + Double Tête π-Gated + Fibonacci-CRF A_Ω).
    """
    arch_clean = (architecture or "FiboTriTransformer200").strip()
    is_transformer = "transformer" in arch_clean.lower() or "conformer" in arch_clean.lower()
    kernels_list = [int(k) for k in cnn_kernels] if cnn_kernels else ([3, 5] if is_transformer else [3, 5, 7])

    if is_transformer:
        return {
            "architecture_id": "FiboTriTransformer200",
            "architecture_family": "Conformer / CNN-Transformer Neuro-Symbolique",
            "max_letters_bound": MAX_LETTERS,
            "input_embedding_dim": 384,
            "cnn_frontend": {
                "module": "MultiScaleSyllabicCNN1D",
                "placed_before_transformer": True,
                "kernels": kernels_list,
                "in_channels": 384,
                "out_channels": d_model,
                "activation": "GELU + Residual LayerNorm",
                "phonological_role": (
                    "Extraction immédiate des squelettes syllabiques locaux (CV, CVC, CV0, 0V "
                    "proches de l'alphabet binaire de Fibonacci B = {a, b, c, d, e}) avant l'auto-attention."
                ),
            },
            "transformer_backbone": {
                "module": "TransformerEncoder (12 Blocks)",
                "num_layers": int(num_transformer_layers),
                "nhead": int(nhead),
                "d_model": int(d_model),
                "dim_feedforward": int(dim_feedforward),
                "activation": "GELU",
                "syntactic_role": (
                    "Exploitation des motifs syllabiques structurés par le CNN (k=3, 5) sur toute "
                    "la fenêtre de 200 lettres pour résoudre la syntaxe (I'rāb) et le marquage modal tripolaire M."
                ),
            },
            "dual_heads": {
                "head_binary_classes": 7,
                "head_tripolar_classes": 15,
                "pi_gating": "Concat([H_transformer (256D) || Softmax(Z_bin) (7D)]) -> Linear(263, 15)",
            },
            "structural_decoder": "FibonacciConstrainedCRF (Masque A_Ω 15×15, PVR = 0.00%)",
        }

    return {
        "architecture_id": "FiboTriNet200",
        "architecture_family": "CNN-BiLSTM Neuro-Symbolique",
        "max_letters_bound": MAX_LETTERS,
        "input_embedding_dim": 384,
        "cnn_frontend": {
            "module": "Conv1D Multi-Scale (k=3, 5, 7)",
            "placed_before_transformer": False,
            "kernels": [3, 5, 7],
            "in_channels": 384,
            "out_channels": d_model,
            "activation": "GELU",
            "phonological_role": "Extraction locale des trigrammes et schèmes morphologiques.",
        },
        "recurrent_backbone": {
            "module": "BiLSTM (2 Layers Bidirectional)",
            "num_layers": 2,
            "d_hidden": d_model,
            "output_dim": d_model * 2,
        },
        "dual_heads": {
            "head_binary_classes": 7,
            "head_tripolar_classes": 15,
            "pi_gating": "Concat([H_bilstm (512D) || Softmax(Z_bin) (7D)]) -> Linear(519, 15)",
        },
        "structural_decoder": "FibonacciConstrainedCRF (Masque A_Ω 15×15, PVR = 0.00%)",
    }


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "data", "checkpoints")
CHECKPOINT_FILENAMES: Dict[str, str] = {
    "FiboTriTransformer200": "fibotritransformer200_poc.pt",
    "FiboTriNet200": "fibotrinet200_poc.pt",
}

_LOADED_MODELS_LOCK = threading.Lock()
_LOADED_MODELS: Dict[str, Any] = {}
_LOADED_META: Dict[str, Dict[str, Any]] = {}
_LOADED_MTIMES: Dict[str, float] = {}


def load_neural_model(architecture: str) -> Tuple[Optional[Any], Dict[str, Any]]:
    """
    Charge et met en cache (thread-safe) le checkpoint PyTorch réel pour
    `FiboTriTransformer200` ou `FiboTriNet200`. Recharge automatiquement si
    le fichier `.pt` sur disque a été mis à jour.
    """
    arch_id = "FiboTriTransformer200" if str(architecture or "").strip() == "FiboTriTransformer200" else "FiboTriNet200"
    ckpt_name = CHECKPOINT_FILENAMES[arch_id]
    ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_name)

    if not TORCH_AVAILABLE:
        return None, {"architecture": arch_id, "checkpoint_exists": False, "loaded": False, "reason": "torch_unavailable"}
    if not os.path.isfile(ckpt_path):
        return None, {"architecture": arch_id, "checkpoint_exists": False, "loaded": False, "checkpoint_path": ckpt_path}

    mtime = os.path.getmtime(ckpt_path)
    with _LOADED_MODELS_LOCK:
        if arch_id in _LOADED_MODELS and _LOADED_MTIMES.get(arch_id) == mtime:
            return _LOADED_MODELS[arch_id], dict(_LOADED_META[arch_id])

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        init_kwargs = dict(ckpt.get("init_kwargs") or {})
        if arch_id == "FiboTriTransformer200":
            model = FiboTriTransformer200(**init_kwargs)
        else:
            model = FiboTriNet200(**init_kwargs)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        crf_nll_trained = bool(ckpt.get("crf_nll_trained", False))
        model.use_learned_crf_transitions = crf_nll_trained

        meta = {
            "architecture": arch_id,
            "checkpoint_exists": True,
            "checkpoint_file": ckpt_name,
            "checkpoint_path": ckpt_path,
            "loaded": True,
            "parameters": int(ckpt.get("parameters") or sum(p.numel() for p in model.parameters())),
            "init_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in init_kwargs.items()},
            "train_segments": int(ckpt.get("train_segments") or 0),
            "val_segments": int(ckpt.get("val_segments") or 0),
            "epochs": int(ckpt.get("epochs") or 0),
            "val_der_pct": ckpt.get("val_der_pct"),
            "val_wer_pct": ckpt.get("val_wer_pct"),
            "val_pvr_pct": ckpt.get("val_pvr_pct"),
            "crf_nll_trained": crf_nll_trained,
            "trained_at": ckpt.get("trained_at"),
            "inference_mode": "pytorch_checkpoint",
        }
        _LOADED_MODELS[arch_id] = model
        _LOADED_META[arch_id] = meta
        _LOADED_MTIMES[arch_id] = mtime
        return model, dict(meta)


def get_neural_engines_status() -> Dict[str, Any]:
    """
    Retourne l'état d'activation PyTorch réel pour les deux architectures
    (`FiboTriTransformer200` et `FiboTriNet200`).
    """
    engines: Dict[str, Dict[str, Any]] = {}
    for arch_id, ckpt_name in CHECKPOINT_FILENAMES.items():
        ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_name)
        exists = os.path.isfile(ckpt_path)
        meta: Dict[str, Any] = {
            "architecture": arch_id,
            "torch_available": TORCH_AVAILABLE,
            "checkpoint_exists": exists,
            "checkpoint_file": ckpt_name,
            "checkpoint_path": ckpt_path,
            "loaded": arch_id in _LOADED_MODELS,
            "inference_mode": "pytorch_checkpoint" if (TORCH_AVAILABLE and exists) else "heuristic_fallback",
        }
        if TORCH_AVAILABLE and exists:
            mtime = os.path.getmtime(ckpt_path)
            if arch_id in _LOADED_META and _LOADED_MTIMES.get(arch_id) == mtime:
                meta.update(_LOADED_META[arch_id])
            else:
                try:
                    _, loaded_meta = load_neural_model(arch_id)
                    meta.update(loaded_meta)
                except Exception as exc:
                    meta["load_error"] = str(exc)
                    meta["inference_mode"] = "heuristic_fallback"
        engines[arch_id] = meta

    any_active = any(e.get("inference_mode") == "pytorch_checkpoint" for e in engines.values())
    return {
        "torch_available": TORCH_AVAILABLE,
        "torch_version": torch.__version__ if TORCH_AVAILABLE else None,
        "torch_import_error": TORCH_IMPORT_ERROR,
        "checkpoints_dir": CHECKPOINTS_DIR,
        "any_checkpoint_active": any_active,
        "engines": engines,
    }


def get_crf_transitions_matrix(architecture: str = "FiboTriNet200") -> Dict[str, Any]:
    """
    Extrait la matrice apprenable `crf.transitions` (15x15) et le masque dur A_Ω (-10^4
    sur les 49 transitions interdites) pour un modèle PyTorch chargé, afin d'alimenter
    la heatmap interactive du Laboratoire FiboTri-Tachkil.
    """
    arch_id = "FiboTriTransformer200" if str(architecture or "").strip() == "FiboTriTransformer200" else "FiboTriNet200"
    labels: List[Dict[str, Any]] = []
    for cid in range(15):
        sp = TRIPOLAR_SPECS[cid]
        short_fr = (
            "PAD" if cid == 0 else
            "Sukūn" if cid == 1 else
            "Fatḥa" if cid == 2 else
            "Kasra" if cid == 3 else
            "Ḍamma" if cid == 4 else
            "Madd/Tan1" if cid == 5 else
            "Madd/Tan2" if cid == 6 else
            "Madd/Tan3" if cid == 7 else
            "Shad+1" if cid == 8 else
            "Shad+2" if cid == 9 else
            "Shad+3" if cid == 10 else
            "Cyc(010)" if cid == 11 else
            "Cyc(020)" if cid == 12 else
            "Cyc(030)" if cid == 13 else
            "φ"
        )
        labels.append({
            "id": cid,
            "code": sp.tripolar_code,
            "binary_symbol": sp.binary_symbol,
            "short_fr": short_fr,
            "label_ar": sp.label_ar,
        })

    forbidden_mask: List[List[bool]] = [
        [(u in ENDS_WITH_ZERO_STATES and v in STARTS_WITH_ZERO_STATES) for v in range(15)]
        for u in range(15)
    ]
    forbidden_count = sum(1 for u in range(15) for v in range(15) if forbidden_mask[u][v])

    model, meta = load_neural_model(arch_id)
    if model is not None and hasattr(model, "crf") and hasattr(model.crf, "transitions"):
        raw = model.crf.transitions.detach().cpu().tolist()
        transitions = [[round(float(x), 4) for x in row] for row in raw]
        source = "live_checkpoint"
    else:
        transitions = [[0.0] * 15 for _ in range(15)]
        source = "unavailable_zeros"

    allowed_pairs: List[Dict[str, Any]] = []
    for u in range(1, 15):
        for v in range(1, 15):
            if forbidden_mask[u][v]:
                continue
            allowed_pairs.append({
                "u": u,
                "v": v,
                "u_code": f"{u}:{labels[u]['short_fr']}({labels[u]['code']})",
                "v_code": f"{v}:{labels[v]['short_fr']}({labels[v]['code']})",
                "value": transitions[u][v],
            })

    vals = [p["value"] for p in allowed_pairs]
    v_min = min(vals) if vals else 0.0
    v_max = max(vals) if vals else 0.0
    v_mean = sum(vals) / len(vals) if vals else 0.0
    v_abs_max = max(abs(v_min), abs(v_max), 0.01)

    top_positive = sorted(allowed_pairs, key=lambda x: x["value"], reverse=True)[:5]
    top_negative = sorted(allowed_pairs, key=lambda x: x["value"])[:5]

    return {
        "architecture": arch_id,
        "source": source,
        "checkpoint_file": meta.get("checkpoint_file"),
        "crf_nll_trained": bool(meta.get("crf_nll_trained", False)),
        "val_der_pct": meta.get("val_der_pct"),
        "val_wer_pct": meta.get("val_wer_pct"),
        "trained_at": meta.get("trained_at"),
        "penalty_value": -10000.0,
        "labels": labels,
        "transitions": transitions,
        "forbidden_mask": forbidden_mask,
        "stats": {
            "min": round(v_min, 4),
            "max": round(v_max, 4),
            "mean": round(v_mean, 4),
            "abs_max": round(v_abs_max, 4),
            "forbidden_count": forbidden_count,
            "allowed_active_count": len(allowed_pairs),
        },
        "top_positive": top_positive,
        "top_negative": top_negative,
    }


def _run_pytorch_neural_inference(
    model: Any,
    char_ids_200: List[int],
    phon_feats_200: List[List[float]],
    tokens: List[LetterToken],
    use_fibo_crf: bool = True,
) -> Tuple[List[int], float]:
    """
    Exécute une passe forward PyTorch réelle (`FiboTriTransformer200` ou `FiboTriNet200`)
    suivie du décodage Viterbi-CRF contraint par `A_Ω` (ou argmax si `use_fibo_crf=False`).
    Retourne `(pred_y_tri_active, mean_softmax_confidence)`.
    """
    toks = tokens[:MAX_LETTERS]
    L = len(toks)
    if L == 0:
        return [], 0.0

    c_t = torch.tensor([char_ids_200[:L]], dtype=torch.long)
    p_t = torch.tensor([phon_feats_200[:L]], dtype=torch.float32)

    with torch.no_grad():
        _, logits_tri = model(c_t, p_t)  # (1, L, 15)
        probs_tri = F.softmax(logits_tri[0, :, 1:], dim=-1)  # classes 1..14
        logits_list = logits_tri[0].cpu().tolist()
        max_probs = probs_tri.max(dim=-1).values.cpu().tolist()

    active_positions = [i for i, tok in enumerate(toks) if not tok.is_space and tok.char not in ("<PAD>", "<SPC>")]
    if not active_positions:
        return [], 0.0

    em_active = [[-1e4 if k == 0 else logits_list[i][k] for k in range(15)] for i in active_positions]
    for t_idx, pos in enumerate(active_positions):
        tok = toks[pos]
        if tok.char == "إ":
            for k in range(15):
                if k not in (3, 6):
                    em_active[t_idx][k] = -1e4
        elif tok.char == "أ" and tok.pos_in_word == 0:
            for k in range(15):
                if k not in (2, 4, 5, 7):
                    em_active[t_idx][k] = -1e4
        elif tok.pos_in_word == 0 and tok.char != "ا":
            for k in (1, 8, 9, 10, 11, 12, 13, 14):
                em_active[t_idx][k] = -1e4
        if tok.char == "ى" and tok.pos_in_word == tok.word_len - 1:
            for k in range(15):
                if k != 14:
                    em_active[t_idx][k] = -1e4
    mean_conf = sum(max_probs[i] for i in active_positions) / len(active_positions)

    if use_fibo_crf:
        learned_trans = None
        if getattr(model, "use_learned_crf_transitions", False) and hasattr(model, "crf"):
            learned_trans = model.crf.transitions.detach().cpu().tolist()
        fb = viterbi_forward_backward_crf(
            em_active,
            transitions=learned_trans,
            word_initial_mask=[1 if idx == 0 else 0 for idx in range(len(active_positions))],
            use_fibo_mask=True,
        )
        preds = [int(y) for y in fb["best_tags"]]
    else:
        preds = [max(range(1, 15), key=lambda k: em_active[t][k]) for t in range(len(active_positions))]

    return preds, round(float(mean_conf), 4)


def run_neuro_symbolic_vocalization(
    text: str,
    use_fibo_crf: bool = True,
    apply_sandhi: bool = True,
    lang: str = "fr",
    architecture: str = "FiboTriNet200",
    cnn_kernels: Tuple[int, ...] = (3, 5),
    num_transformer_layers: int = 12,
    force_neural: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lang_norm = normalize_lang(lang)
    arch_spec = get_model_architecture_spec(
        architecture=architecture,
        cnn_kernels=cnn_kernels,
        num_transformer_layers=num_transformer_layers,
    )
    arch_id = arch_spec["architecture_id"]

    # Vérifier la présence d'un checkpoint PyTorch entraîné
    neural_model, neural_meta = load_neural_model(arch_id)
    neural_inference_mode = "heuristic_fallback"
    neural_confidence_mean: Optional[float] = None
    checkpoint_loaded = neural_model is not None

    if checkpoint_loaded:
        inference_text = restore_unambiguous_hamzas(text)
        sample = encode_text_to_tensors_200(inference_text, apply_sandhi=apply_sandhi, lang=lang_norm)
        sample.raw_unvocalized_text = text
        tokens = sample.tokens
        preds_active, neural_confidence_mean = _run_pytorch_neural_inference(
            neural_model,
            sample.char_ids_200,
            sample.phon_feats_200,
            tokens,
            use_fibo_crf=use_fibo_crf,
        )

        # Repérer les mots totalement nus ET les lettres individuelles sans voyelle explicite
        # (ex. « العربيّة » ou « الصّباح » qui ne portent qu'une Shadda partielle).
        word_has_any_diacritic: Dict[int, bool] = {}
        for tok in tokens:
            if tok.is_space or tok.char in ("<PAD>", "<SPC>"):
                continue
            wi = int(tok.word_index)
            word_has_any_diacritic[wi] = word_has_any_diacritic.get(wi, False) or bool(tok.diacritics)
        unvocalized_word_ids = {wi for wi, has_d in word_has_any_diacritic.items() if not has_d}

        def _token_needs_neural(tok: LetterToken) -> bool:
            if int(tok.word_index) in unvocalized_word_ids:
                return True
            is_def_alif = (tok.char == "ا" and tok.pos_in_word == 0 and tok.word_len >= 3)
            return (not tok.diacritics or tok.diacritics == SHADDA) and tok.y_tri != 14 and not is_def_alif

        any_needs_neural = any(
            _token_needs_neural(tok)
            for tok in tokens
            if not tok.is_space and tok.char not in ("<PAD>", "<SPC>")
        )

        if force_neural or any_needs_neural:
            # Appliquer les prédictions neurales à tous les tokens (si force) ou aux mots/lettres non vocalisés
            active_cursor = 0
            for tok in tokens:
                if tok.is_space or tok.char in ("<PAD>", "<SPC>"):
                    continue
                if active_cursor >= len(preds_active):
                    break
                if force_neural or _token_needs_neural(tok):
                    pred_y = preds_active[active_cursor]
                    tok.y_tri = pred_y
                    tok.y_bin = pi_project_tripolar_to_binary(pred_y)
                active_cursor += 1
            # Re-synchroniser `tok.diacritics`, `y_tri`, `y_bin` et les règles Sandhi
            # via la forme vocalisée reconstruite pour éviter que `apply_contextual_transduction_rules`
            # n'écrase les prédictions neurales avec des diacritiques d'entrée vides.
            neural_vocalized = reconstruct_vocalized_text(tokens)
            sample = encode_text_to_tensors_200(neural_vocalized, apply_sandhi=apply_sandhi, lang=lang_norm)
            sample.raw_unvocalized_text = text
            tokens = sample.tokens
            neural_inference_mode = "pytorch_active"
        else:
            # Texte déjà intégralement vocalisé : conserver les diacritiques explicites (Bayt / audit / tests)
            neural_inference_mode = "pytorch_verified"
    else:
        inferred_text = _infer_morphosyntactic_priors(text)
        sample = encode_text_to_tensors_200(inferred_text, apply_sandhi=apply_sandhi, lang=lang_norm)
        tokens = sample.tokens

    crf_repairs = 0
    if use_fibo_crf:
        tokens, crf_repairs = viterbi_fibonacci_enforce_constraints(tokens)

    active_chars = [t.char for t in tokens]
    active_y_tri = [t.y_tri for t in tokens]
    validation = validate_with_fibonacci_automaton(active_chars, active_y_tri)
    final_vocalized = reconstruct_vocalized_text(tokens)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    letter_ribbon = []
    for idx, tok in enumerate(tokens):
        spec = TRIPOLAR_SPECS.get(tok.y_tri, TRIPOLAR_SPECS[0])
        localized_label = (
            spec.label_ar_full if lang_norm == "ar"
            else (spec.label_en if lang_norm == "en" else spec.label_fr)
        )
        letter_ribbon.append({
            "index": idx,
            "char": " " if tok.is_space else tok.char,
            "char_id": tok.char_id,
            "is_space": tok.is_space,
            "word_index": tok.word_index,
            "pos_in_word": tok.pos_in_word,
            "y_tri": tok.y_tri,
            "tripolar_code": spec.tripolar_code,
            "y_bin": tok.y_bin,
            "binary_symbol": spec.binary_symbol,
            "binary_bits_rtl": spec.binary_bits_rtl,
            "modal_pole_v": spec.modal_pole,
            "geminated": spec.geminated,
            "extension": spec.extension,
            "label_ar": spec.label_ar,
            "label_fr": spec.label_fr,
            "label_en": spec.label_en,
            "label_ar_full": spec.label_ar_full,
            "label": localized_label,
            "color_hex": spec.color_hex,
            "sandhi_rule": tok.sandhi_rule_applied,
        })

    modal_distribution = {"V0_sukun": 0, "V1_fatha": 0, "V2_kasra": 0, "V3_damma": 0, "phi_silent": 0}
    for tok in tokens:
        if tok.is_space:
            continue
        spec = TRIPOLAR_SPECS.get(tok.y_tri, TRIPOLAR_SPECS[0])
        if tok.y_tri == 14:
            modal_distribution["phi_silent"] += 1
        elif spec.modal_pole == 0:
            modal_distribution["V0_sukun"] += 1
        elif spec.modal_pole == 1:
            modal_distribution["V1_fatha"] += 1
        elif spec.modal_pole == 2:
            modal_distribution["V2_kasra"] += 1
        elif spec.modal_pole == 3:
            modal_distribution["V3_damma"] += 1

    return {
        "lang": lang_norm,
        "model_architecture": arch_spec["architecture_id"],
        "architecture_spec": arch_spec,
        "raw_unvocalized_text": sample.raw_unvocalized_text,
        "vocalized_text": final_vocalized,
        "letter_count": sample.letter_count,
        "max_letters_bound": MAX_LETTERS,
        "use_fibo_crf": use_fibo_crf,
        "crf_repairs_count": crf_repairs,
        "inference_time_ms": elapsed_ms,
        "torch_backend_active": TORCH_AVAILABLE,
        "checkpoint_loaded": checkpoint_loaded,
        "checkpoint_file": neural_meta.get("checkpoint_file"),
        "neural_inference_mode": neural_inference_mode,
        "neural_confidence_mean": neural_confidence_mean,
        "model_parameters": neural_meta.get("parameters"),
        "binary_vector_y_bin": [t.y_bin for t in tokens if not t.is_space],
        "tripolar_vector_y_tri": [t.y_tri for t in tokens if not t.is_space],
        "tripolar_codes_M": [TRIPOLAR_SPECS[t.y_tri].tripolar_code for t in tokens if not t.is_space],
        "binary_symbols_B": [TRIPOLAR_SPECS[t.y_tri].binary_symbol for t in tokens if not t.is_space],
        "sandhi_rules_activated": sample.sandhi_rules,
        "modal_distribution": modal_distribution,
        "letter_ribbon": letter_ribbon,
        "fibonacci_validation": {
            "is_valid": validation.is_valid,
            "active_letter_count_n": validation.active_letter_count,
            "binary_length_l": validation.binary_length_l,
            "hamming_weight_B_l_1": validation.hamming_weight,
            "min_expected_weight": math.ceil(validation.active_letter_count / 2.0) if validation.active_letter_count > 0 else 0,
            "max_expected_length": 2 * validation.active_letter_count,
            "bit_sequence_rtl": validation.bit_sequence_rtl,
            "bit_sequence_ltr": validation.bit_sequence_ltr,
            "bounds_length_satisfied": validation.bounds_length_satisfied,
            "bounds_weight_satisfied": validation.bounds_weight_satisfied,
            "starts_with_one": validation.starts_with_one,
            "no_double_zeros": validation.no_double_zeros,
            "violations_count": validation.violations_count,
            "pvr_rate": validation.pvr_rate,
            "automaton_trace": [
                {
                    "step_index": st.step_index,
                    "letter": st.letter,
                    "tripolar_class": st.tripolar_class,
                    "tripolar_code": st.tripolar_code,
                    "binary_symbol": st.binary_symbol,
                    "bits_rtl": st.bits_rtl,
                    "state_before": st.state_before,
                    "state_after": st.state_after,
                    "is_valid": st.is_valid,
                    "violation_reason": st.violation_reason,
                }
                for st in validation.trace
            ],
        },
    }
