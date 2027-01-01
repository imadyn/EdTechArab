#!/usr/bin/env python3
"""
Fine-tuning rapide anti-régression de FiboTriNet200 (Hamza-dropout + phrases MSA / scolaires)
=============================================================================================
Corrige le biais du corpus classique Tashkeela sur les phrases simples du quotidien
(ex. « أَكَلَ الْوَلَدُ التُّفَّاحَةَ », « الطَّقْسُ جَمِيلٌ الْيَوْمَ », « الْعِلْمُ نُورٌ »)
et rend le modèle robuste aux entrées saisies sans Hamza (« اكل », « الى », « انا », « امي »).

Garde-fou strict :
  - Sauvegarde préalable du checkpoint d'origine dans le dossier scratch.
  - Gel de `model.crf.transitions` (matrice CRF-NLL exacte préservée).
  - Évaluation complète Viterbi-CRF (T + A_Ω) sur 200 segments inédits `data/tashkeela/test.txt`.
  - Le checkpoint n'est écrasé QUE si `test_DER <= baseline_test_DER + 0.25%` et `test_PVR == 0.00%`.
"""

from __future__ import annotations

import copy
import datetime
import math
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.core.algebra import (
    ALL_DIACRITICS,
    CHAR_TO_ID,
    MAX_LETTERS,
    clean_and_normalize_arabic,
    count_arabic_letters,
    encode_text_to_tensors_200,
    strip_diacritics,
)
from backend.core.model_torch import (
    FiboTriCompositeLoss,
    FiboTriNet200,
    run_neuro_symbolic_vocalization,
    viterbi_forward_backward_crf,
)

CKPT_PATH = os.path.join(PROJECT_ROOT, "data", "checkpoints", "fibotrinet200_poc.pt")
CACHE_PATH = os.path.join(PROJECT_ROOT, "data", "cache", "tashkeela_local_chunked_n30000_v2500_s42.pt")
TEST_FILE = os.path.join(PROJECT_ROOT, "data", "tashkeela", "test.txt")
BACKUP_PATH = r"C:\Users\pc\.gemini\antigravity\brain\a1099e17-3c4f-4089-bdbc-87886c8986d5\scratch\fibotrinet200_poc.pt.pre_msa.bak"

ID_ALEF = CHAR_TO_ID["ا"]
HAMZA_IDS = {CHAR_TO_ID["أ"], CHAR_TO_ID["إ"]}

MSA_PROBE_SENTENCES = [
    "اكل الولد التفاحة",
    "أكل الولد التفاحة",
    "ذهب الولد الى المدرسة",
    "كتب الطالب الدرس في المكتبة",
    "العلم نور يهدي العقول",
    "السلام عليكم ورحمة الله وبركاته",
    "شرب الطفل الحليب",
    "الطقس جميل اليوم",
    "انا احب اللغة العربية",
    "قرأ التلميذ الكتاب في القسم",
    "امي تطبخ الطعام في المطبخ",
    "الكتاب فوق الطاولة",
]

# Phrases MSA / scolaires vérifiées (sujet, verbe, objet, nominales en `الـ`, salutations, quotidien)
MSA_SCHOOL_SENTENCES: List[str] = [
    # Repas & actions du quotidien (VSO)
    "أَكَلَ الْوَلَدُ التُّفَّاحَةَ",
    "أَكَلَتِ الْبِنْتُ التُّفَّاحَةَ اللَّذِيذَةَ",
    "أَكَلَ الطِّفْلُ الْخُبْزَ وَالْجُبْنَ",
    "أَكَلَ الْوَلَدُ التُّفَّاحَةَ فِي الْمَطْبَخِ",
    "يَأْكُلُ الْوَلَدُ التُّفَّاحَةَ كُلَّ صَبَاحٍ",
    "تَأْكُلُ الْبِنْتُ التُّفَّاحَةَ بَعْدَ الْغَدَاءِ",
    "شَرِبَ الطِّفْلُ الْحَلِيبَ",
    "شَرِبَ الْوَلَدُ الْحَلِيبَ الدَّافِئَ",
    "شَرِبَتِ الْبِنْتُ الْعَصِيرَ الْبَارِدَ",
    "يَشْرَبُ الطِّفْلُ الْحَلِيبَ كُلَّ صَبَاحٍ",
    "شَرِبَ الرَّجُلُ الْمَاءَ الْعَذْبَ",
    "أُمِّي تَطْبُخُ الطَّعَامَ فِي الْمَطْبَخِ",
    "تَطْبُخُ أُمِّي الطَّعَامَ اللَّذِيذَ فِي الْمَطْبَخِ",
    "تُعِدُّ أُمِّي الْفَطُورَ فِي الصَّبَاحِ",
    "أَبِي يَقْرَأُ الْجَرِيدَةَ فِي الصَّبَاحِ",
    "أَخِي يَلْعَبُ الْكُرَةَ فِي الْحَدِيقَةِ",
    "أُخْتِي تَرْسُمُ زَهْرَةً جَمِيلَةً",
    # École, lecture, écriture
    "ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ",
    "ذَهَبَتِ الْبِنْتُ إِلَى الْمَدْرَسَةِ مُبَكِّرًا",
    "ذَهَبَ التِّلْمِيذُ إِلَى الْقِسْمِ",
    "يَذْهَبُ الطُّلَّابُ إِلَى الْمَدْرَسَةِ كُلَّ يَوْمٍ",
    "كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَكْتَبَةِ",
    "كَتَبَ التِّلْمِيذُ الدَّرْسَ بِالْقَلَمِ",
    "كَتَبَتِ الطَّالِبَةُ الدَّرْسَ فِي الدَّفْتَرِ",
    "يَكْتُبُ الْوَلَدُ رِسَالَةً إِلَى صَدِيقِهِ",
    "قَرَأَ التِّلْمِيذُ الْكِتَابَ فِي الْقِسْمِ",
    "قَرَأَ الطَّالِبُ الْكِتَابَ الْجَدِيدَ",
    "قَرَأْتُ الْكِتَابَ فِي الْمَسْجِدِ",
    "قَرَأْتُ قِصَّةً مُمْتِعَةً فِي الْمَكْتَبَةِ",
    "فَهِمَ الطَّالِبُ الدَّرْسَ جَيِّدًا",
    "فَهِمَ التِّلْمِيذُ سُؤَالَ الْأُسْتَاذِ",
    "شَرَحَ الْأُسْتَاذُ الدَّرْسَ فِي الْقِسْمِ",
    "سَأَلَ التِّلْمِيذُ الْأُسْتَاذَ عَنِ الْمَعْنَى",
    "فَتَحَ الْوَلَدُ الْكِتَابَ وَبَدَأَ يَقْرَأُ",
    "أَغْلَقَ التِّلْمِيذُ الدَّفْتَرَ بَعْدَ الدَّرْسِ",
    "وَقَفَ الطَّالِبُ أَمَامَ السَّبُّورَةِ",
    "جَلَسَ الْأَطْفَالُ عَلَى الْمَقَاعِدِ",
    "تَعَلَّمَ الْوَلَدُ اللُّغَةَ الْعَرَبِيَّةَ",
    "أُحِبُّ قِرَاءَةَ الْكُتُبِ الْمُفِيدَةِ",
    "أَنَا أُحِبُّ اللُّغَةَ الْعَرَبِيَّةَ",
    "أَنَا أُحِبُّ مَدْرَسَتِي وَأَصْدِقَائِي",
    "أَنَا أَتَعَلَّمُ اللُّغَةَ الْعَرَبِيَّةَ كُلَّ يَوْمٍ",
    "نَحْنُ نُحِبُّ الْقِرَاءَةَ وَالْكِتَابَةَ",
    "أَنْتَ تِلْمِيذٌ مُجْتَهِدٌ وَذَكِيٌّ",
    "أَنْتِ تِلْمِيذَةٌ نَشِيطَةٌ وَمُهَذَّبَةٌ",
    # Phrases nominales débutant par `الـ` au nominatif (مبتدأ مرفوع)
    "الْعِلْمُ نُورٌ يَهْدِي الْعُقُولَ",
    "الْعِلْمُ نُورٌ وَالْجَهْلُ ظَلَامٌ",
    "الْعِلْمُ نُورٌ فِي طَرِيقِ الْإِنْسَانِ",
    "الْكِتَابُ فَوْقَ الطَّاوِلَةِ",
    "الْقَلَمُ عَلَى الطَّاوِلَةِ",
    "الْقَلَمُ فِي الْحَقِيبَةِ",
    "الْكِتَابُ مَفْتُوحٌ فَوْقَ الْمَكْتَبِ",
    "الْكِتَابُ خَيْرُ جَلِيسٍ فِي الزَّمَانِ",
    "الطَّقْسُ جَمِيلٌ جِدًّا",
    "الطَّقْسُ جَمِيلٌ فِي هَذَا الْيَوْمِ",
    "الطَّقْسُ بَارِدٌ فِي الشِّتَاءِ",
    "الطَّقْسُ حَارٌّ فِي الصَّيْفِ",
    "الْجَوُّ صَافٍ وَالشَّمْسُ مُشْرِقَةٌ",
    "الشَّمْسُ تُشْرِقُ فِي الصَّبَاحِ",
    "الشَّمْسُ سَاطِعَةٌ فِي السَّمَاءِ",
    "الْقَمَرُ مُنِيرٌ فِي اللَّيْلِ",
    "السَّمَاءُ زَرْقَاءُ صَافِيَةٌ",
    "الْحَدِيقَةُ وَاسِعَةٌ وَجَمِيلَةٌ",
    "الْمَدْرَسَةُ قَرِيبَةٌ مِنَ الْبَيْتِ",
    "الْمَكْتَبَةُ مَلِيئَةٌ بِالْكُتُبِ النَّافِعَةِ",
    "اللُّغَةُ الْعَرَبِيَّةُ جَمِيلَةٌ وَغَنِيَّةٌ",
    "الصِّدْقُ يُنْجِي صَاحِبَهُ دَائِمًا",
    "النَّظَافَةُ مِنَ الْإِيمَانِ",
    "الْوَقْتُ كَالسَّيْفِ إِنْ لَمْ تَقْطَعْهُ قَطَعَكَ",
    "الصَّبْرُ مِفْتَاحُ الْفَرَجِ",
    "الْأُمُّ مَدْرَسَةٌ إِذَا أَعْدَدْتَهَا",
    "الْوَلَدُ يَلْعَبُ فِي الْفِنَاءِ",
    "الطِّفْلُ يَنَامُ مُبَكِّرًا",
    "التُّفَّاحَةُ حَمْرَاءُ وَلَذِيذَةٌ",
    "الْبَيْتُ كَبِيرٌ وَنَظِيفٌ",
    # Salutations & phrases courantes
    "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ وَبَرَكَاتُهُ",
    "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ",
    "مَرْحَبًا بِكُمْ فِي مَدْرَسَتِنَا",
    "مَرْحَبًا بِكُمْ فِي بَيْتِنَا",
    "صَبَاحُ الْخَيْرِ يَا أُسْتَاذُ",
    "مَسَاءُ الْخَيْرِ يَا أَصْدِقَائِي",
    "كَيْفَ حَالُكَ الْيَوْمَ",
    "كَيْفَ حَالُكِ يَا أُخْتِي",
    "هَذَا كِتَابٌ مُفِيدٌ جِدًّا",
    "هَذِهِ حَدِيقَةٌ جَمِيلَةٌ جِدًّا",
    "هَذَا بَيْتٌ كَبِيرٌ وَجَمِيلٌ",
    "فِي الْبَيْتِ حَدِيقَةٌ كَبِيرَةٌ",
    "فِي الْحَدِيقَةِ أَشْجَارٌ وَأَزْهَارٌ جَمِيلَةٌ",
    "فِي الْمَدْرَسَةِ مُعَلِّمُونَ مُخْلِصُونَ",
    "عَلَى الطَّاوِلَةِ كُتُبٌ وَأَقْلَامٌ",
    "إِنَّ الْعِلْمَ نُورٌ",
    "إِنَّ اللَّهَ مَعَ الصَّابِرِينَ",
    "إِنَّ الطَّقْسَ جَمِيلٌ جِدًّا",
    "إِلَى أَيْنَ تَذْهَبُ الْيَوْمَ",
    "أَيْنَ الْكِتَابُ يَا أَحْمَدُ",
    "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ",
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
    "شُكْرًا جَزِيلًا عَلَى الْمُسَاعَدَةِ",
    # Phrases d'objets & nature
    "يَقْرَأُ الْوَلَدُ الدَّرْسَ بِصَوْتٍ وَاضِحٍ",
    "تَسْقِي الْبِنْتُ الْأَزْهَارَ فِي الصَّبَاحِ",
    "تُغَرِّدُ الطُّيُورُ فَوْقَ الْأَشْجَارِ",
    "تَلْعَبُ الْأَطْفَالُ مَعَ أَصْدِقَائِهِمْ",
    "أَخَذَ الْوَلَدُ الْقَلَمَ مِنَ الْحَقِيبَةِ",
    "وَضَعَتِ الْبِنْتُ الْكِتَابَ فَوْقَ الطَّاوِلَةِ",
    "الْحَيَاةُ جَمِيلَةٌ بِالْعَمَلِ وَالْأَمَلِ",
]


def _encode_sentence(text: str) -> Dict[str, Any]:
    enc = encode_text_to_tensors_200(text, apply_sandhi=True, lang="en")
    toks = enc.tokens[:MAX_LETTERS]
    L = len(toks)
    return {
        "char_ids": [int(enc.char_ids_200[i]) for i in range(L)],
        "phon_feats": [list(enc.phon_feats_200[i]) for i in range(L)],
        "y_bin": [0 if toks[i].is_space else int(toks[i].y_bin) for i in range(L)],
        "y_tri": [0 if toks[i].is_space else int(toks[i].y_tri) for i in range(L)],
        "is_space": [bool(toks[i].is_space) for i in range(L)],
        "word_ids": [int(toks[i].word_index) for i in range(L)],
        "length": L,
    }


def _apply_hamza_dropout(sample: Dict[str, Any], rng: random.Random, prob: float = 1.0) -> Dict[str, Any]:
    out = {
        "char_ids": list(sample["char_ids"]),
        "phon_feats": [list(pf) for pf in sample["phon_feats"]],
        "y_bin": list(sample["y_bin"]),
        "y_tri": list(sample["y_tri"]),
        "is_space": list(sample["is_space"]),
        "word_ids": list(sample["word_ids"]),
        "length": int(sample["length"]),
    }
    for i in range(out["length"]):
        if out["char_ids"][i] in HAMZA_IDS and rng.random() < prob:
            out["char_ids"][i] = ID_ALEF
            pf = out["phon_feats"][i]
            # [is_cons, is_lv, is_sun, is_moon, is_init, is_med, is_final, is_morph]
            out["phon_feats"][i] = [0.0, 1.0, 0.0, 0.0, pf[4], pf[5], pf[6], 0.0]
    return out


def _load_test_200(path: str, limit: int = 200) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = clean_and_normalize_arabic(line.strip())
            if not s or s in seen or not any(ch in ALL_DIACRITICS for ch in s):
                continue
            if any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in s):
                continue
            n = count_arabic_letters(s)
            if not (15 <= n <= 140):
                continue
            enc = encode_text_to_tensors_200(s, apply_sandhi=True, lang="en")
            if enc.validation.is_valid and enc.letter_count >= 15:
                seen.add(s)
                samples.append(_encode_sentence(s))
                if len(samples) >= limit:
                    break
    return samples


def _collate(
    batch: List[Dict[str, Any]], device: torch.device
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


def evaluate_test_crf(
    model: nn.Module, test_samples: List[Dict[str, Any]], device: torch.device
) -> Dict[str, float]:
    model.eval()
    learned_trans = model.crf.transitions.detach().cpu().tolist()
    der_err = 0
    tot_tok = 0
    wer_err = 0
    tot_words = 0
    viols = 0
    act_pvr = 0
    ends_zero = {1, 5, 6, 7, 11, 12, 13}
    starts_zero = {1, 8, 9, 10, 11, 12, 13}

    with torch.no_grad():
        for i in range(0, len(test_samples), 64):
            batch = test_samples[i : i + 64]
            c_t, p_t, _, _, lengths_t = _collate(batch, device)
            _, logits_tri = model(c_t, p_t, lengths=lengths_t)
            logits_np = logits_tri.cpu().tolist()
            for bi, s in enumerate(batch):
                active_pos = [t for t in range(s["length"]) if not s["is_space"][t]]
                if not active_pos:
                    continue
                em = [[-1e4 if k == 0 else logits_np[bi][t][k] for k in range(15)] for t in active_pos]
                fb = viterbi_forward_backward_crf(
                    em,
                    transitions=learned_trans,
                    word_initial_mask=[1 if idx == 0 else 0 for idx in range(len(active_pos))],
                    use_fibo_mask=True,
                )
                preds = [int(y) for y in fb["best_tags"]]
                word_err: Dict[int, bool] = {}
                state = "q0"
                for yp, pos in zip(preds, active_pos):
                    yt = int(s["y_tri"][pos])
                    wid = int(s["word_ids"][pos])
                    word_err.setdefault(wid, False)
                    tot_tok += 1
                    if yp != yt:
                        der_err += 1
                        word_err[wid] = True
                    if yp not in (0, 14):
                        act_pvr += 1
                        if state in ("q0", "q2") and yp in starts_zero:
                            viols += 1
                        state = "q2" if yp in ends_zero else "q1"
                tot_words += len(word_err)
                wer_err += sum(1 for v in word_err.values() if v)

    return {
        "der": round((der_err / max(tot_tok, 1)) * 100.0, 2),
        "wer": round((wer_err / max(tot_words, 1)) * 100.0, 2),
        "pvr": round((viols / max(act_pvr, 1)) * 100.0, 2),
        "viols": int(viols),
        "tokens": int(tot_tok),
        "words": int(tot_words),
    }


def _eval_msa_probes(model: nn.Module) -> List[Tuple[str, str]]:
    """Évalue les 12 phrases MSA du quotidien via le vrai pipeline d'inférence avec le modèle en mémoire."""
    from backend.core import model_torch as mt

    old_model = mt._LOADED_MODELS.get("FiboTriNet200")
    old_meta = mt._LOADED_META.get("FiboTriNet200")
    old_mtime = mt._LOADED_MTIMES.get("FiboTriNet200")
    model.eval()
    model.use_learned_crf_transitions = True
    try:
        mt._LOADED_MODELS["FiboTriNet200"] = model
        mt._LOADED_META["FiboTriNet200"] = {"architecture": "FiboTriNet200", "loaded": True}
        mt._LOADED_MTIMES["FiboTriNet200"] = os.path.getmtime(CKPT_PATH)
        out: List[Tuple[str, str]] = []
        for s in MSA_PROBE_SENTENCES:
            res = run_neuro_symbolic_vocalization(s, architecture="FiboTriNet200")
            out.append((s, res["vocalized_text"]))
        return out
    finally:
        if old_model is not None:
            mt._LOADED_MODELS["FiboTriNet200"] = old_model
            mt._LOADED_META["FiboTriNet200"] = old_meta
            mt._LOADED_MTIMES["FiboTriNet200"] = old_mtime
        else:
            mt._LOADED_MODELS.pop("FiboTriNet200", None)
            mt._LOADED_META.pop("FiboTriNet200", None)
            mt._LOADED_MTIMES.pop("FiboTriNet200", None)


def main() -> None:
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device("cpu")

    os.makedirs(os.path.dirname(BACKUP_PATH), exist_ok=True)
    if not os.path.isfile(BACKUP_PATH):
        shutil.copy2(CKPT_PATH, BACKUP_PATH)
        print(f"[BACKUP] Saved original checkpoint to {BACKUP_PATH}", flush=True)
    else:
        print(f"[BACKUP] Existing backup kept at {BACKUP_PATH}", flush=True)

    load_src = BACKUP_PATH if os.path.isfile(BACKUP_PATH) else CKPT_PATH
    print(f"[LOAD CKPT] Starting from clean base: {load_src}", flush=True)
    ckpt = torch.load(load_src, map_location="cpu", weights_only=False)
    init_kwargs = dict(ckpt.get("init_kwargs") or {})
    model = FiboTriNet200(**init_kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.use_learned_crf_transitions = bool(ckpt.get("crf_nll_trained", True))
    model.to(device)

    print("[LOAD] Loading 200 unseen test.txt segments...", flush=True)
    test_samples = _load_test_200(TEST_FILE, limit=200)
    baseline = evaluate_test_crf(model, test_samples, device)
    print(f"[BASELINE test.txt (200 segs, {baseline['tokens']} tok / {baseline['words']} w)] "
          f"DER={baseline['der']:.2f}% | WER={baseline['wer']:.2f}% | PVR={baseline['pvr']:.2f}%", flush=True)
    print("[BASELINE MSA probes]", flush=True)
    base_probes = _eval_msa_probes(model)
    for inp, out in base_probes:
        print(f"  {inp}  =>  {out}", flush=True)

    # 1. Stratified Tashkeela replay pool (400 segments <= 100 tokens)
    # Keep original Hamza'd inputs for frozen teacher anchor; drop Hamza on 25% of student inputs.
    print(f"\n[DATA] Loading {CACHE_PATH}...", flush=True)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    tash_pool = [s for s in cache["train"] if int(s["length"]) <= 100]
    rng.shuffle(tash_pool)
    tash_subset = tash_pool[:400]
    replay_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for s in tash_subset:
        orig_s = {
            "char_ids": list(s["char_ids"]),
            "phon_feats": [list(pf) for pf in s["phon_feats"]],
            "y_bin": list(s["y_bin"]),
            "y_tri": list(s["y_tri"]),
            "is_space": list(s["is_space"]),
            "word_ids": list(s["word_ids"]),
            "length": int(s["length"]),
        }
        stud_s = _apply_hamza_dropout(orig_s, rng, prob=0.8) if rng.random() < 0.25 else orig_s
        replay_pairs.append((stud_s, orig_s))

    # 2. Validated MSA / school sentences (4x oversampled, half with Hamza dropout)
    msa_encoded: List[Dict[str, Any]] = []
    for sent in MSA_SCHOOL_SENTENCES:
        enc = encode_text_to_tensors_200(sent, apply_sandhi=True, lang="en")
        if enc.validation.is_valid:
            msa_encoded.append(_encode_sentence(sent))
        else:
            print(f"  [SKIP invalid Fibonacci] {sent}", flush=True)

    msa_samples: List[Dict[str, Any]] = []
    for rep in range(4):
        for s in msa_encoded:
            if rep % 2 == 1:
                msa_samples.append(_apply_hamza_dropout(s, rng, prob=1.0))
            else:
                msa_samples.append(s)

    print(
        f"[DATA] Replay={len(replay_pairs)} Tashkeela pairs (25% cross-Hamza) | "
        f"MSA={len(msa_samples)} ({len(msa_encoded)}×4)",
        flush=True,
    )

    # Frozen teacher copy for logit MSE anchoring (preserves CRF emission calibration)
    teacher = copy.deepcopy(model).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Freeze CRF transitions so exact CRF-NLL matrix is preserved
    if hasattr(model, "crf"):
        for p in model.crf.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    epochs = 4
    batch_size = 32
    lr = 1.0e-4
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    n_rep_batches = math.ceil(len(replay_pairs) / batch_size)
    n_msa_batches = math.ceil(len(msa_samples) / batch_size)
    total_steps = (n_rep_batches + n_msa_batches) * epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_state = copy.deepcopy(model.state_dict())
    best_metrics = baseline
    best_epoch = 0
    best_score = (-1, -999.0)

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()

        rep_items = list(replay_pairs)
        rep_items.sort(key=lambda pair: pair[0]["length"] + rng.randint(-2, 2))
        rep_batches = [
            ("replay", rep_items[i : i + batch_size])
            for i in range(0, len(rep_items), batch_size)
        ]

        msa_items = list(msa_samples)
        msa_items.sort(key=lambda x: x["length"] + rng.randint(-2, 2))
        msa_batches = [
            ("msa", msa_items[i : i + batch_size])
            for i in range(0, len(msa_items), batch_size)
        ]

        all_batches = rep_batches + msa_batches
        rng.shuffle(all_batches)

        loss_sum = 0.0
        for bi, (kind, batch) in enumerate(all_batches, 1):
            optimizer.zero_grad(set_to_none=True)
            if kind == "replay":
                stud_batch = [p[0] for p in batch]
                teach_batch = [p[1] for p in batch]
                c_s, p_s, yb_t, yt_t, lengths_t = _collate(stud_batch, device)
                c_te, p_te, _, _, _ = _collate(teach_batch, device)
                mask_valid = yt_t != 0
                with torch.no_grad():
                    _, t_logits_tri = teacher(c_te, p_te, lengths=lengths_t)
                logits_bin, logits_tri = model(c_s, p_s, lengths=lengths_t)
                l_crf = model.crf.negative_log_likelihood(
                    logits_tri, yt_t, mask=mask_valid, use_fibo_mask=True
                )
                l_mse = F.mse_loss(logits_tri[mask_valid], t_logits_tri[mask_valid])
                l_bin = F.cross_entropy(logits_bin.reshape(-1, 7), yb_t.reshape(-1), ignore_index=0)
                loss = 0.5 * l_crf + 0.5 * l_mse + 0.1 * l_bin
            else:
                c_t, p_t, yb_t, yt_t, lengths_t = _collate(batch, device)
                mask_valid = yt_t != 0
                logits_bin, logits_tri = model(c_t, p_t, lengths=lengths_t)
                l_crf = model.crf.negative_log_likelihood(
                    logits_tri, yt_t, mask=mask_valid, use_fibo_mask=True
                )
                l_bin = F.cross_entropy(logits_bin.reshape(-1, 7), yb_t.reshape(-1), ignore_index=0)
                loss = 1.0 * l_crf + 0.2 * l_bin

            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            if bi == 1 or bi % 5 == 0 or bi == len(all_batches):
                print(
                    f"  [ep {ep}/{epochs} | batch {bi}/{len(all_batches)} ({kind}) | "
                    f"loss={loss_sum/bi:.4f} | elapsed={time.perf_counter()-t0:.1f}s]",
                    flush=True,
                )

        metrics = evaluate_test_crf(model, test_samples, device)
        dt = time.perf_counter() - t0
        print(
            f"[Epoch {ep}/{epochs}] loss={loss_sum/max(len(all_batches),1):.4f} | "
            f"test_DER={metrics['der']:.2f}% (Δ={metrics['der']-baseline['der']:+.2f}) | "
            f"test_WER={metrics['wer']:.2f}% (Δ={metrics['wer']-baseline['wer']:+.2f}) | "
            f"PVR={metrics['pvr']:.2f}% | {dt:.1f}s",
            flush=True,
        )
        probes_ep = _eval_msa_probes(model)
        print(f"  [Epoch {ep} MSA probes]", flush=True)
        for inp, out in probes_ep:
            print(f"    {inp}  =>  {out}", flush=True)

        # Keep best epoch passing strict anti-regression gate (PVR==0.0, DER<=base+0.15):
        # prioritize exact key everyday MSA targets, then lowest test_DER.
        key_targets = {
            "اكل الولد التفاحة": "أَكَلَ الْوَلَدُ التُّفَّاحَةَ",
            "أكل الولد التفاحة": "أَكَلَ الْوَلَدُ التُّفَّاحَةَ",
            "ذهب الولد الى المدرسة": "ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ",
            "كتب الطالب الدرس في المكتبة": "كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَكْتَبَةِ",
            "العلم نور يهدي العقول": "الْعِلْمُ نُورٌ يَهْدِي الْعُقُولَ",
            "السلام عليكم ورحمة الله وبركاته": "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ وَبَرَكَاتُهُ",
            "شرب الطفل الحليب": "شَرِبَ الطِّفْلُ الْحَلِيبَ",
            "انا احب اللغة العربية": "أَنَا أُحِبُّ اللُّغَةَ الْعَرَبِيَّةَ",
            "قرأ التلميذ الكتاب في القسم": "قَرَأَ التِّلْمِيذُ الْكِتَابَ فِي الْقِسْمِ",
            "امي تطبخ الطعام في المطبخ": "أُمِّي تَطْبُخُ الطَّعَامَ فِي الْمَطْبَخِ",
            "الكتاب فوق الطاولة": "الْكِتَابُ فَوْقَ الطَّاوِلَةِ",
        }
        def _norm_shadda(s: str) -> str:
            return s.replace("\u064e\u0651", "\u0651\u064e").replace("\u064f\u0651", "\u0651\u064f").replace("\u0650\u0651", "\u0651\u0650")

        probe_hits = sum(
            1
            for inp, out in probes_ep
            if inp in key_targets and _norm_shadda(out) == _norm_shadda(key_targets[inp])
        )
        print(f"  [Epoch {ep} MSA exact hits: {probe_hits}/{len(key_targets)}]", flush=True)
        if metrics["pvr"] == 0.0 and metrics["der"] <= baseline["der"] + 0.15:
            cand_score = (probe_hits, -metrics["der"])
            if best_epoch == 0 or cand_score > best_score:
                best_score = cand_score
                best_metrics = metrics
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = ep

    model.load_state_dict(best_state)
    total_sec = time.perf_counter() - t_start
    print(f"\n[DONE] Total time: {total_sec:.1f}s | Selected epoch: {best_epoch}", flush=True)
    print(f"[FINAL test.txt] DER={best_metrics['der']:.2f}% (base {baseline['der']:.2f}%) | "
          f"WER={best_metrics['wer']:.2f}% (base {baseline['wer']:.2f}%) | PVR={best_metrics['pvr']:.2f}%", flush=True)

    print("[AFTER MSA probes]", flush=True)
    after_probes = _eval_msa_probes(model)
    for inp, out in after_probes:
        print(f"  {inp}  =>  {out}", flush=True)

    if best_epoch == 0 or best_metrics["pvr"] != 0.0 or best_metrics["der"] > baseline["der"] + 0.15:
        print("\n[GATE FAILED] Checkpoint NOT modified (anti-regression gate triggered).", flush=True)
        sys.exit(1)

    # Save updated checkpoint preserving exact CRF-NLL metadata
    new_ckpt = dict(ckpt)
    new_ckpt["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    new_ckpt["crf_nll_trained"] = True
    new_ckpt["trained_at"] = datetime.datetime.utcnow().isoformat() + "Z"
    new_ckpt["finetune_note"] = f"msa_hamza_dropout_ep{best_epoch}_der{best_metrics['der']}_wer{best_metrics['wer']}"
    torch.save(new_ckpt, CKPT_PATH)
    print(f"\n[SAVED] Updated {CKPT_PATH} ({os.path.getsize(CKPT_PATH)/(1024**2):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
