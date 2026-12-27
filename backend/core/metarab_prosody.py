"""
Moteur Hybride Metarab × FiboTri-Tachkil — Scansion Prosodique ('Ilm al-'Arūḍ) & Détection des 16 Buḥūr
========================================================================================================
Intègre le référentiel prosodique complet de l'application METARAB (`ref_bahr`, `ref_rhythm`,
`type_tb`, `bahr_combine_bis` — 7 521 signatures binaires d'hémistiches sur les 16 mers d'Al-Khalīl)
avec le moteur neuro-symbolique FIBOTRI-NET-200 (Logique Modale Tripolaire Ω = (V, →, ⊕),
Projection Surjective π : M → B, Automate Minimal de Fibonacci A_Ω et Transducteur Sandhi Table 12).
"""

from __future__ import annotations
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from backend.core.algebra import (
    BINARY_SPECS,
    TRIPOLAR_SPECS,
    encode_text_to_tensors_200,
    pi_project_tripolar_to_binary,
    strip_diacritics,
    validate_with_fibonacci_automaton,
)
from backend.core.diagnostic_scaffolding import diagnose_bayt_prosody_scaffolding
from backend.core.i18n import normalize_lang
from backend.core.model_torch import run_neuro_symbolic_vocalization

METARAB_DATA_PATH = os.path.join(os.path.dirname(__file__), "metarab_data.json")
_METARAB_CACHE: Optional[Dict[str, Any]] = None

BAHR_FR_NAMES: Dict[str, str] = {
    "B1": "at-Tawil (Le Long)",
    "B2": "al-Madid (L'Étendu)",
    "B3": "al-Basit (Le Déployé)",
    "B4": "al-Wafir (L'Abondant)",
    "B5": "al-Kamil (Le Parfait)",
    "B6": "al-Hazaj (Le Trille)",
    "B7": "ar-Rajaz (Le Tremblant)",
    "B8": "ar-Ramal (Le Courant)",
    "B9": "as-Sari' (Le Rapide)",
    "B10": "al-Munsarih (Le Fluide)",
    "B11": "al-Khafif (Le Léger)",
    "B12": "al-Mudari' (Le Similaire)",
    "B13": "al-Muqtadab (L'Abrégé)",
    "B14": "al-Mujtathth (L'Amputé)",
    "B15": "al-Mutaqarib (Le Rapproché)",
    "B16": "al-Mutadarik (Le Continu)",
}

BAHR_AR_NAMES: Dict[str, str] = {
    "B1": "الطويل",
    "B2": "المديد",
    "B3": "البسيط",
    "B4": "الوافر",
    "B5": "الكامل",
    "B6": "الهزج",
    "B7": "الرجز",
    "B8": "الرمل",
    "B9": "السريع",
    "B10": "المنسرح",
    "B11": "الخفيف",
    "B12": "المضارع",
    "B13": "المقتضب",
    "B14": "المجتث",
    "B15": "المتقارب",
    "B16": "المتدارك",
}

BAHR_EXPECTED_ROOT_FEET: Dict[str, List[int]] = {
    "B1": [1, 3, 1, 3],      # فعولن مفاعيلن فعولن مفاعيلن
    "B2": [4, 2, 4, 2],      # فاعلاتن فاعلن فاعلاتن فاعلن
    "B3": [5, 2, 5, 2],      # مستفعلن فاعلن مستفعلن فاعلن
    "B4": [7, 7, 1],         # مفاعلتن مفاعلتن فعولن
    "B5": [8, 8, 8],         # متفاعلن متفاعلن متفاعلن
    "B6": [3, 3, 3],         # مفاعيلن مفاعيلن مفاعيلن
    "B7": [5, 5, 5],         # مستفعلن مستفعلن مستفعلن
    "B8": [4, 4, 4],         # فاعلاتن فاعلاتن فاعلاتن
    "B9": [5, 5, 6],         # مستفعلن مستفعلن مفعولات
    "B10": [5, 6, 5],        # مستفعلن مفعولات مستفعلن
    "B11": [4, 5, 4],        # فاعلاتن مستفعلن فاعلاتن
    "B12": [3, 4, 3],        # مفاعيلن فاعلاتن مفاعيلن
    "B13": [6, 5, 5],        # مفعولات مستفعلن مستفعلن
    "B14": [5, 4, 4],        # مستفعلن فاعلاتن فاعلاتن
    "B15": [1, 1, 1, 1],     # فعولن فعولن فعولن فعولن (المتقارب)
    "B16": [2, 2, 2, 2],     # فاعلن فاعلن فاعلن فاعلن (المتدارك)
}

POETIC_VOCALIZATION_MAP: Dict[str, str] = {
    "قفا": "قِفَا",
    "نبك": "نَبْكِ",
    "ذكرى": "ذِكْرَى",
    "حبيب": "حَبِيبٍ",
    "ومنزل": "وَمَنْزِلِ",
    "بسقط": "بِسِقْطِ",
    "اللوى": "اللِّوَى",
    "بين": "بَيْنَ",
    "الدخول": "الدَّخُولِ",
    "فحومل": "فَحَوْمَلِ",
    "الخيل": "الْخَيْلُ",
    "والليل": "وَاللَّيْلُ",
    "والبيداء": "وَالْبَيْدَاءُ",
    "تعرفني": "تَعْرِفُنِي",
    "والسيف": "وَالسَّيْفُ",
    "والرمح": "وَالرُّمْحُ",
    "والقرطاس": "وَالْقِرْطَاسُ",
    "والقلم": "وَالْقَلَمُ",
    "هل": "هَلْ",
    "غادر": "غَادَرَ",
    "الشعراء": "الشُّعَرَاءُ",
    "متردم": "مُتَرَدَّمِ",
    "ام": "أَمْ",
    "أم": "أَمْ",
    "عرفت": "عَرَفْتَ",
    "الدار": "الدَّارَ",
    "بعد": "بَعْدَ",
    "توهم": "تَوَهُّمِ",
    "اذا": "إِذَا",
    "إذا": "إِذَا",
    "الشعب": "الشَّعْبُ",
    "يوما": "يَوْماً",
    "اراد": "أَرَادَ",
    "أراد": "أَرَادَ",
    "الحياة": "الْحَيَاةَ",
    "فلا": "فَلَا",
    "بد": "بُدَّ",
    "ان": "أَنْ",
    "أن": "أَنْ",
    "يستجيب": "يَسْتَجِيبَ",
    "القدر": "الْقَدَرُ",
}


def load_metarab_data() -> Dict[str, Any]:
    global _METARAB_CACHE
    if _METARAB_CACHE is not None:
        return _METARAB_CACHE

    with open(METARAB_DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    ref_bahr_list: List[Dict[str, Any]] = []
    for b in raw.get("ref_bahr", []):
        code_raw = str(b.get("code", ""))
        base_code = code_raw.split("-")[0] if "-" in code_raw else code_raw
        nom_ar = str(b.get("nom_ar") or b.get("name") or BAHR_AR_NAMES.get(base_code, base_code))
        nom_fr = str(b.get("nom_fr") or BAHR_FR_NAMES.get(base_code, base_code))
        sig = str(b.get("signature_binaire") or b.get("signature") or "")
        ref_bahr_list.append({
            "id": int(b["id"]),
            "code": base_code if b.get("parent_id") is None and int(b["id"]) <= 16 else code_raw,
            "raw_code": code_raw,
            "base_code": base_code,
            "nom_ar": nom_ar,
            "nom_fr": nom_fr,
            "style": str(b.get("style", "TAME")),
            "signature_binaire": sig,
            "parent_id": b.get("parent_id"),
        })

    ref_rhythm_list: List[Dict[str, Any]] = []
    for r in raw.get("ref_rhythm", []):
        nom_ar = str(r.get("nom_ar") or r.get("name") or "")
        val = str(r.get("valeur_rhythm") or r.get("valeur") or "").strip()
        trans = str(r.get("transforme") or r.get("transform") or "IDENTITE")
        ref_rhythm_list.append({
            "id": int(r["id"]),
            "code": str(r["code"]),
            "nom_ar": nom_ar,
            "valeur_rhythm": val,
            "transforme": trans,
            "parent_id": r.get("parent_id"),
        })

    rhythm_by_id = {r["id"]: r for r in ref_rhythm_list}
    rhythm_by_code = {r["code"]: r for r in ref_rhythm_list}

    vr_to_bahrs: Dict[str, List[str]] = {}
    bahr_to_vrs: Dict[str, List[str]] = {}
    for row in raw.get("bahr_combine_bis", []):
        cb = str(row.get("code_bahr", "")).strip()
        vr = str(row.get("valeur_rhythm", "")).strip()
        if not cb or not vr:
            continue
        vr_to_bahrs.setdefault(vr, [])
        if cb not in vr_to_bahrs[vr]:
            vr_to_bahrs[vr].append(cb)
        bahr_to_vrs.setdefault(cb, [])
        if vr not in bahr_to_vrs[cb]:
            bahr_to_vrs[cb].append(vr)

    _METARAB_CACHE = {
        "ref_bahr": ref_bahr_list,
        "ref_rhythm": ref_rhythm_list,
        "bahr_combine_bis": raw.get("bahr_combine_bis", []),
        "rhythm_by_id": rhythm_by_id,
        "rhythm_by_code": rhythm_by_code,
        "vr_to_bahrs": vr_to_bahrs,
        "bahr_to_vrs": bahr_to_vrs,
    }
    return _METARAB_CACHE


def _pre_enrich_poetic_hemistich(text: str) -> str:
    words = text.strip().split()
    out: List[str] = []
    for w in words:
        bare = strip_diacritics(w)
        if bare == w and bare in POETIC_VOCALIZATION_MAP:
            out.append(POETIC_VOCALIZATION_MAP[bare])
        else:
            out.append(w)
    return " ".join(out)


def compute_arud_hemistich_scansion(
    text: str,
    auto_vocalize: bool = True,
    use_fibo_crf: bool = True,
    apply_sandhi: bool = True,
    ishbaa_hemistich_end: bool = True,
    lang: str = "fr",
) -> Dict[str, Any]:
    """
    Vocalise un hémistiche via FiboTri-Net-200, applique le transducteur Sandhi (Table 12 & Éq. 20)
    et l'Ishbā' prosodique de fin d'hémistiche, puis projette via π(Y_tri) vers la signature
    binaire RTL `valeur_rhythm` de Metarab.
    """
    lang_norm = normalize_lang(lang)
    enriched = _pre_enrich_poetic_hemistich(text) if auto_vocalize else text

    voc = run_neuro_symbolic_vocalization(
        text=enriched,
        use_fibo_crf=use_fibo_crf,
        apply_sandhi=apply_sandhi,
        lang=lang_norm,
    )

    y_tri: List[int] = list(voc["tripolar_vector_y_tri"])
    y_bin: List[int] = list(voc["binary_vector_y_bin"])
    active_chars = [item["char"] for item in voc["letter_ribbon"] if not item.get("is_space")]

    ishbaa_applied = False
    if ishbaa_hemistich_end and len(y_tri) > 0:
        for idx in range(len(y_tri) - 1, -1, -1):
            cls_t = y_tri[idx]
            if cls_t in (0, 14):
                continue
            if cls_t in (2, 3, 4):
                new_cls = cls_t + 3
                y_tri[idx] = new_cls
                y_bin[idx] = pi_project_tripolar_to_binary(new_cls)
                ishbaa_applied = True
            elif cls_t in (8, 9, 10):
                new_cls = cls_t + 3
                y_tri[idx] = new_cls
                y_bin[idx] = pi_project_tripolar_to_binary(new_cls)
                ishbaa_applied = True
            break

    val_rep = validate_with_fibonacci_automaton(active_chars, y_tri)
    tripolar_codes = [TRIPOLAR_SPECS[c].tripolar_code for c in y_tri]

    return {
        "input_text": text,
        "vocalized_text": voc["vocalized_text"],
        "letter_count": voc["letter_count"],
        "tripolar_vector_y_tri": y_tri,
        "tripolar_codes": tripolar_codes,
        "binary_vector_y_bin": y_bin,
        "valeur_rhythm_rtl": val_rep.bit_sequence_rtl,
        "bit_sequence_ltr": val_rep.bit_sequence_ltr,
        "hamming_weight": val_rep.hamming_weight,
        "is_fibonacci_valid": val_rep.is_valid,
        "pvr_rate": val_rep.pvr_rate,
        "ishbaa_applied": ishbaa_applied,
        "letter_ribbon": voc["letter_ribbon"],
        "sandhi_rules_activated": voc["sandhi_rules_activated"],
    }


def decompose_rhythm_into_tafail(
    valeur_rhythm_rtl: str,
    preferred_bahr_code: Optional[str] = None,
    is_sadr: bool = True,
) -> List[Dict[str, Any]]:
    """
    Décompose une signature binaire RTL d'hémistiche (`valeur_rhythm_rtl`) en une séquence
    ordonnée de pieds métriques (`ref_rhythm` : T1..T86) de droite à gauche.
    """
    data = load_metarab_data()
    rhythms = data["ref_rhythm"]
    rhythm_by_id = data["rhythm_by_id"]
    bits = valeur_rhythm_rtl.strip()
    if not bits:
        return []

    expected_roots = BAHR_EXPECTED_ROOT_FEET.get(preferred_bahr_code or "", [])
    best_solution: Optional[List[Dict[str, Any]]] = None
    best_score = -10**9

    def _root_id(r: Dict[str, Any]) -> int:
        return int(r["parent_id"]) if r.get("parent_id") is not None else int(r["id"])

    def _dfs(pos_right: int, current_feet: List[Dict[str, Any]], score: int) -> None:
        nonlocal best_solution, best_score
        if pos_right == 0:
            final_score = score
            if expected_roots and len(current_feet) == len(expected_roots):
                final_score += 500
            elif len(current_feet) in (3, 4):
                final_score += 150
            if final_score > best_score:
                best_score = final_score
                best_solution = list(current_feet)
            return

        if len(current_feet) >= 5:
            return

        foot_idx = len(current_feet)
        expected_root = expected_roots[foot_idx] if foot_idx < len(expected_roots) else None

        for r in rhythms:
            val = r["valeur_rhythm"]
            vlen = len(val)
            if 0 < vlen <= pos_right and bits[pos_right - vlen : pos_right] == val:
                r_root = _root_id(r)
                step_score = 0
                if expected_root is not None:
                    step_score += 200 if r_root == expected_root else -80
                step_score += 40 if r["transforme"] == "IDENTITE" else 15
                _dfs(pos_right - vlen, current_feet + [r], score + step_score)

    _dfs(len(bits), [], 0)

    if not best_solution:
        roots = expected_roots if expected_roots else [1, 3, 1, 3]
        best_solution = [rhythm_by_id[rid] for rid in roots if rid in rhythm_by_id]

    total = len(best_solution)
    out: List[Dict[str, Any]] = []
    for i, r in enumerate(best_solution):
        is_last = i == total - 1
        pos_type = ("AROUD" if is_sadr else "DARB") if is_last else "HACHW"
        pos_label_ar = "العروض" if pos_type == "AROUD" else ("الضرب" if pos_type == "DARB" else f"الحشو #{i + 1}")
        root_id = _root_id(r)
        root_obj = rhythm_by_id.get(root_id, r)
        out.append({
            "foot_index": i + 1,
            "rhythm_id": r["id"],
            "rhythm_code": r["code"],
            "rhythm_nom_ar": r["nom_ar"],
            "root_nom_ar": root_obj["nom_ar"],
            "valeur_rhythm": r["valeur_rhythm"],
            "transforme": r["transforme"],
            "position_type": pos_type,
            "position_label_ar": pos_label_ar,
        })
    return out


def _levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def _find_nearest_signature(target_sig: str, candidates: List[str]) -> Tuple[str, int]:
    if not target_sig:
        return "", 0
    if not candidates or target_sig in candidates:
        return target_sig, 0
    best_dist, _, best_vr = min(
        (_levenshtein(target_sig, vr), abs(len(vr) - len(target_sig)), vr)
        for vr in candidates
    )
    return best_vr, int(best_dist)


def search_bahr_by_rhythm_signatures(rhythm_part1: str, rhythm_part2: str = "") -> Dict[str, Any]:
    """
    Identifie le Baḥr poétique (`B1..B16`) dans les 7 521 signatures de `bahr_combine_bis`
    et décompose les deux hémistiches en Tafā'īl.
    """
    data = load_metarab_data()
    vr_to_bahrs = data["vr_to_bahrs"]
    bahr_to_vrs = data["bahr_to_vrs"]

    s1 = rhythm_part1.strip()
    s2 = (rhythm_part2 or rhythm_part1).strip()

    p1_bahrs = set(vr_to_bahrs.get(s1, []))
    p2_bahrs = set(vr_to_bahrs.get(s2, []))

    best_code = "B1"
    similarity = 1.0
    match_type = "EXACT_MYSQL_BAHR_COMBINE_BIS"

    def _score_candidate_bahr(b_code: str) -> Tuple[int, int]:
        tf = decompose_rhythm_into_tafail(s1, preferred_bahr_code=b_code, is_sadr=True)
        ident_cnt = sum(1 for f in tf if f["transforme"] == "IDENTITE")
        return (ident_cnt, -int(b_code[1:]))

    common = p1_bahrs & p2_bahrs
    if common:
        best_code = sorted(common, key=_score_candidate_bahr, reverse=True)[0]
        similarity = 1.0
    elif p1_bahrs or p2_bahrs:
        union_set = p1_bahrs | p2_bahrs
        best_code = sorted(union_set, key=_score_candidate_bahr, reverse=True)[0]
        similarity = 0.95
        match_type = "PARTIAL_HEMISTICH_MATCH"
    elif s1:
        best_dist = 999.0
        for b_code, vrs in bahr_to_vrs.items():
            d1 = min((_levenshtein(s1, vr) / max(len(s1), len(vr), 1)) for vr in vrs)
            d2 = min((_levenshtein(s2, vr) / max(len(s2), len(vr), 1)) for vr in vrs) if s2 else d1
            avg_d = 0.5 * (d1 + d2)
            if avg_d < best_dist:
                best_dist = avg_d
                best_code = b_code
        similarity = round(max(0.0, 1.0 - best_dist), 4)
        match_type = "LEVENSHTEIN_PROSODIC_MATCH"

    bahr_id = int(best_code[1:]) if best_code.startswith("B") and best_code[1:].isdigit() else 1
    sadr_tafail = decompose_rhythm_into_tafail(s1, preferred_bahr_code=best_code, is_sadr=True)
    ajuz_tafail = decompose_rhythm_into_tafail(s2, preferred_bahr_code=best_code, is_sadr=False)

    vrs_best = bahr_to_vrs.get(best_code, [])
    nearest_vr1, lev_dist1 = _find_nearest_signature(s1, vrs_best)
    nearest_vr2, lev_dist2 = _find_nearest_signature(s2, vrs_best)
    ref_sadr_tafail = (
        sadr_tafail
        if (nearest_vr1 == s1 or not nearest_vr1)
        else decompose_rhythm_into_tafail(nearest_vr1, preferred_bahr_code=best_code, is_sadr=True)
    )
    ref_ajuz_tafail = (
        ajuz_tafail
        if (nearest_vr2 == s2 or not nearest_vr2)
        else decompose_rhythm_into_tafail(nearest_vr2, preferred_bahr_code=best_code, is_sadr=False)
    )

    expected_len = len(BAHR_EXPECTED_ROOT_FEET.get(best_code, [1, 2, 3]))
    bahr_style = "TAME" if len(sadr_tafail) >= expected_len else "MAJZOE"

    return {
        "bahr_id": bahr_id,
        "bahr_code": best_code,
        "bahr_nom_ar": BAHR_AR_NAMES.get(best_code, best_code),
        "bahr_nom_fr": BAHR_FR_NAMES.get(best_code, best_code),
        "bahr_style": bahr_style,
        "similarity": similarity,
        "match_type": match_type,
        "valeurRhythmPart1": s1,
        "valeurRhythmPart2": s2,
        "sadr_tafail": sadr_tafail,
        "ajuz_tafail": ajuz_tafail,
        "nearest_reference_rhythm_part1": nearest_vr1,
        "nearest_reference_rhythm_part2": nearest_vr2,
        "levenshtein_distance_part1": lev_dist1,
        "levenshtein_distance_part2": lev_dist2,
        "nearest_reference_tafail_part1": ref_sadr_tafail,
        "nearest_reference_tafail_part2": ref_ajuz_tafail,
        # Compatibilité JHipster BahrCombineDTO
        "codeBahr": best_code,
    }


def analyze_poetic_bayt_hybrid(
    sadr_text: str,
    ajuz_text: str = "",
    auto_vocalize: bool = True,
    use_fibo_crf: bool = True,
    apply_sandhi: bool = True,
    ishbaa_hemistich_end: bool = True,
    lang: str = "fr",
) -> Dict[str, Any]:
    """
    Pipeline Hybride Complet Metarab × FiboTri-Tachkil :
      1. Scansion neuro-symbolique FiboTri du Ṣadr et du 'Ajuz,
      2. Identification du Baḥr (`ref_bahr` / `bahr_combine_bis`),
      3. Décomposition pied par pied en Tafā'īl & Ziḥāfāt/`Ilal (`ref_rhythm`),
      4. Diagnostic différentiel Levenshtein & Scaffolding prosodique gradué.
    """
    lang_norm = normalize_lang(lang)
    sadr_res = compute_arud_hemistich_scansion(
        text=sadr_text,
        auto_vocalize=auto_vocalize,
        use_fibo_crf=use_fibo_crf,
        apply_sandhi=apply_sandhi,
        ishbaa_hemistich_end=ishbaa_hemistich_end,
        lang=lang_norm,
    )
    ajuz_res = compute_arud_hemistich_scansion(
        text=ajuz_text or sadr_text,
        auto_vocalize=auto_vocalize,
        use_fibo_crf=use_fibo_crf,
        apply_sandhi=apply_sandhi,
        ishbaa_hemistich_end=ishbaa_hemistich_end,
        lang=lang_norm,
    )

    bahr_ident = search_bahr_by_rhythm_signatures(
        sadr_res["valeur_rhythm_rtl"],
        ajuz_res["valeur_rhythm_rtl"],
    )

    result = {
        "lang": lang_norm,
        "sadr": sadr_res,
        "ajuz": ajuz_res,
        "bahr_identification": bahr_ident,
        "codeBahr": bahr_ident["bahr_code"],
    }
    result["diagnostic_scaffolding"] = diagnose_bayt_prosody_scaffolding(result, lang=lang_norm)
    return result


def search_bahr_by_tafail_sequence(tafail_list: List[Any]) -> Dict[str, Any]:
    """
    Compatible avec `SearchBahrComponent` (`/api/_search/ref-bahrs/bahrbybait`) :
    Prend une liste de 2, 3, 4, 6 ou 8 Tafā'īl (objets `{"valeur": "..."}` ou codes `T1..T86`),
    concatène leurs valeurs binaires de droite à gauche (`r.valeur + rhythmBahr`)
    et identifie le Baḥr correspondant.
    """
    data = load_metarab_data()
    by_code = data["rhythm_by_code"]
    by_id = data["rhythm_by_id"]

    vals: List[str] = []
    for item in tafail_list:
        if isinstance(item, dict):
            v = str(item.get("valeur") or item.get("valeur_rhythm") or "").strip()
            if not v and item.get("code") in by_code:
                v = by_code[item["code"]]["valeur_rhythm"]
            if v:
                vals.append(v)
        elif isinstance(item, str):
            s = item.strip()
            if s in by_code:
                vals.append(by_code[s]["valeur_rhythm"])
            elif s.isdigit() and int(s) in by_id:
                vals.append(by_id[int(s)]["valeur_rhythm"])
            elif set(s) <= {"0", "1"}:
                vals.append(s)

    if not vals:
        return search_bahr_by_rhythm_signatures("", "")

    n = len(vals)
    if n in (6, 8):
        half = n // 2
        sadr_vals = vals[:half]
        ajuz_vals = vals[half:]
    else:
        sadr_vals = vals
        ajuz_vals = vals

    r_sadr = ""
    for v in sadr_vals:
        r_sadr = v + r_sadr

    r_ajuz = ""
    for v in ajuz_vals:
        r_ajuz = v + r_ajuz

    return search_bahr_by_rhythm_signatures(r_sadr, r_ajuz)


def analyze_word_alkhalil_suggestions(word: str) -> List[Dict[str, Any]]:
    """
    Compatible avec `AnalyseBaitResource.java` (`GET /api/analyser-mot?word=...`)
    et enrichi avec la classification modale tripolaire FiboTri.
    """
    clean = word.strip().split()[0] if word.strip() else "الْكِتَاب"
    bare = strip_diacritics(clean)

    voc_base = run_neuro_symbolic_vocalization(clean, use_fibo_crf=True, apply_sandhi=True)
    stem_voc = voc_base["vocalized_text"]

    # Trouver la dernière lettre arabe pour décliner les cas (Marfū', Manṣūb, Majrūr, Sukūn)
    last_idx = -1
    for i in range(len(stem_voc) - 1, -1, -1):
        if strip_diacritics(stem_voc[i]):
            last_idx = i
            break
    prefix = stem_voc[: last_idx + 1] if last_idx >= 0 else bare

    cases = [
        (1, "\u064f", "مرفوع بالضمة (V=3)"),
        (2, "\u064e", "منصوب بالفتحة (V=1)"),
        (3, "\u0650", "مجرور بالكسرة (V=2)"),
        (4, "\u0652", "مجزوم / موقوف بالسكون (V=0)"),
    ]
    results: List[Dict[str, Any]] = []
    for cid, diac, case_desc in cases:
        vword = prefix + diac
        enc = encode_text_to_tensors_200(vword, apply_sandhi=True)
        active_y_tri = [t.y_tri for t in enc.tokens if not t.is_space]
        tri_codes = [TRIPOLAR_SPECS[c].tripolar_code for c in active_y_tri]
        results.append({
            "id": cid,
            "voweledword": vword,
            "stem": bare,
            "type": case_desc,
            "prefix": "ال" if bare.startswith("ال") else "#",
            "suffix": diac,
            "valeur_rhythm_rtl": enc.validation.bit_sequence_rtl,
            "tripolar_codes": tri_codes,
            "is_fibonacci_valid": enc.validation.is_valid,
        })
    return results


def get_metarab_referential_summary() -> Dict[str, Any]:
    data = load_metarab_data()
    ref_bahr = data["ref_bahr"]
    ref_rhythm = data["ref_rhythm"]

    canonical_16 = [b for b in ref_bahr if b["id"] <= 16]
    root_tafail_8 = [r for r in ref_rhythm if r.get("parent_id") is None]
    derived_zihafat_39 = [r for r in ref_rhythm if r.get("parent_id") is not None]

    return {
        "total_canonical_buhur": len(canonical_16),
        "total_ref_bahr_variants": len(ref_bahr),
        "total_ref_rhythm_feet": len(ref_rhythm),
        "total_bahr_combine_bis_signatures": len(data["bahr_combine_bis"]),
        "canonical_16_buhur": canonical_16,
        "root_tafail_8": root_tafail_8,
        "derived_zihafat_39": derived_zihafat_39,
    }
