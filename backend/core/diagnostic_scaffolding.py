"""
Module de Diagnostic Différentiel & Scaffolding par Distance de Levenshtein — FiboTri-Tachkil
=============================================================================================
Implémente :
  1. `levenshtein_alignment(seq_obs, seq_ref)` : Programmation dynamique + rétro-traçage
     (MATCH / SUBSTITUTION / INSERTION / DELETION) sur chaînes ou séquences de codes (Y_tri, Y_bin).
  2. `classify_tripolar_edit(...)` : Classification différentielle fine exploitant l'espace
     modal tripolaire Ω (15 classes) et la projection surjective π : M -> B (7 classes).
  3. `diagnose_vocalization_differential(...)` : Diagnostic différentiel tri-niveaux
     (Tripolaire M, Rythme Binaire B, Chaîne Lettres / Ḥurūf) + marge treillis CRF (ΔS, δ)
     + Scaffolding gradué (Niveaux 0..3, FR/EN/AR).
  4. `diagnose_bayt_prosody_scaffolding(...)` : Diagnostic métrique de Bayt ('Ilm al-'Arūḍ / Metarab)
     localisant les écarts binaires Levenshtein sur les pieds Tafā'īl affectés.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend.core.algebra import (
    ALL_DIACRITICS,
    BINARY_SPECS,
    DAMMA,
    DAMMATAN,
    FATHA,
    FATHATAN,
    KASRA,
    KASRATAN,
    LONG_VOWEL_LETTERS,
    LetterToken,
    SHADDA,
    SUKUN,
    TRIPOLAR_SPECS,
    clean_and_normalize_arabic,
    encode_text_to_tensors_200,
    parse_vocalized_text_to_tokens,
    pi_project_tripolar_to_binary,
    strip_diacritics,
)
from backend.core.i18n import normalize_lang
from backend.core.model_torch import (
    build_analytical_crf_emissions,
    compute_crf_severity_index,
    get_model_architecture_spec,
    run_neuro_symbolic_vocalization,
)


DIAGNOSIS_LABELS: Dict[str, Dict[str, str]] = {
    "MASTERY": {
        "fr": "Maîtrise exacte (aucun écart modal, rythmique ou phonotactique)",
        "en": "Exact mastery (no modal, rhythmic, or phonotactic divergence)",
        "ar": "إتقان تام (تطابق كامل في الأقطاب الثلاثية والإيقاع وسلامة فيبوناتشي)",
    },
    "UNVOCALIZED_INPUT": {
        "fr": "Entrée non vocalisée — échafaudage complet vers le Tachkīl neuro-symbolique",
        "en": "Unvocalized input — full scaffolding toward neuro-symbolic diacritization",
        "ar": "نص غير مشكول — سقالة تعليمية كاملة نحو التشكيل العصبي-الرمزي",
    },
    "PHONOTACTIC_00_VIOLATION": {
        "fr": "Violation phonotactique '00' (Iltiqā' as-Sākinayn détecté par l'automate A_Ω)",
        "en": "Phonotactic '00' violation (Iltiqā' as-Sākinayn detected by automaton A_Ω)",
        "ar": "خرق صوتي «00» (التقاء الساكنين المرصود بآلة فيبوناتشي A_Ω)",
    },
    "MODAL_IRAB_ONLY": {
        "fr": "Divergence purement modale / I'rāb (squelette rythmique B identique, d_bin = 0)",
        "en": "Pure modal / I'rāb divergence (identical binary rhythm B, d_bin = 0)",
        "ar": "اختلاف إعرابي/حركي صرف (البنية الإيقاعية الثنائية B متطابقة تماماً، d_bin = 0)",
    },
    "SANDHI_ASSIMILATION_GAP": {
        "fr": "Défaut de liaison contextuelle (Sandhi Table 12 / Hamzat al-waṣl / Lām solaire)",
        "en": "Contextual liaison gap (Sandhi Table 12 / Hamzat al-waṣl / Solar Lām)",
        "ar": "خلل في قواعد الوصل السياقي أو الإدغام الشمسي (الجدول 12)",
    },
    "SYLLABIC_MADD_SHADDA_ERROR": {
        "fr": "Erreur de structure syllabique (Sukūn, gémination Shadda ou prolongation Madd/Tanwīn)",
        "en": "Syllabic structure error (Sukūn, Shadda gemination, or Madd/Tanwīn extension)",
        "ar": "خطأ في البنية المقطعية (السكون أو الشدة أو المد/التنوين)",
    },
    "COMPOSITE_ERROR": {
        "fr": "Divergence composite (structure rythmique B et polarité modale M)",
        "en": "Composite divergence (binary rhythm B and modal polarity M)",
        "ar": "تباين مركب في الوزن الإيقاعي والأقطاب الحركية",
    },
    "EXACT_METER_MATCH": {
        "fr": "Concordance métrique exacte sur le Baḥr Metarab (distance Levenshtein = 0)",
        "en": "Exact metrical match against Metarab Baḥr (Levenshtein distance = 0)",
        "ar": "تطابق عروضي تام مع البحر الشعري في قاعدة متراب (مسافة ليفنشتاين = 0)",
    },
    "PHONOTACTIC_VIOLATION": {
        "fr": "Rupture phonotactique '00' altérant la scansion de l'hémistiche",
        "en": "Phonotactic '00' violation breaking hemistich scansion",
        "ar": "كسر صوتي (التقاء الساكنين 00) يخل بتقطيع الشطر",
    },
    "MINOR_ZIHAF_OR_VOCALIZATION_DRIFT": {
        "fr": "Dérive métrique mineure (Ziḥāf non référencé ou erreur ponctuelle de vocalisation)",
        "en": "Minor metrical drift (unlisted Ziḥāf or localized vocalization shift)",
        "ar": "انحراف عروضي طفيف (زحاف غير مقيّد أو خطأ موضعي في التشكيل)",
    },
    "BROKEN_METER_KASR": {
        "fr": "Rupture métrique caractérisée (Kasr al-Wazn : déficit ou excès syllabique)",
        "en": "Broken meter detected (Kasr al-Wazn: syllabic deficit or excess)",
        "ar": "كسر عروضي صريح في الوزن (نقص أو زيادة في المقاطع الصوتية)",
    },
}

ERROR_CATEGORY_LABELS: Dict[str, Dict[str, str]] = {
    "VALID_MATCH": {
        "fr": "Identique",
        "en": "Exact match",
        "ar": "مطابق",
    },
    "ERROR_PHONOTACTIC_00": {
        "fr": "Violation '00' (Iltiqā' as-Sākinayn)",
        "en": "Violation '00' (Iltiqā' as-Sākinayn)",
        "ar": "خرق التقاء الساكنين (00)",
    },
    "ERROR_SANDHI_ELISION": {
        "fr": "Liaison Sandhi / Élision φ",
        "en": "Sandhi Liaison / Elision φ",
        "ar": "وصل سياقي / حذف عروضي φ",
    },
    "ERROR_IRAB_CASE": {
        "fr": "Flexion casuelle d'I'rāb (V1/V2/V3)",
        "en": "I'rāb case ending (V1/V2/V3)",
        "ar": "خطأ في حركة الإعراب (أواخر الكلم)",
    },
    "ERROR_POLARITY_MODAL": {
        "fr": "Polarité vocalique interne (Fatḥa/Kasra/Ḍamma)",
        "en": "Internal vowel polarity (Fatḥa/Kasra/Ḍamma)",
        "ar": "خلط في بنية الكلمة (فتحة/كسرة/ضمة)",
    },
    "ERROR_SHADDA_GEMINATION": {
        "fr": "Gémination Shadda manquante ou en excès",
        "en": "Missing or extra Shadda gemination",
        "ar": "خلل في التضعيف (الشدة)",
    },
    "ERROR_MADD_TANWIN": {
        "fr": "Prolongation Madd ou Tanwīn",
        "en": "Madd extension or Tanwīn",
        "ar": "خلل في المد أو التنوين",
    },
    "ERROR_SUKUN_MOVEMENT": {
        "fr": "Opposition Sukūn (0) / Mouvement (1)",
        "en": "Sukūn (0) vs Vowel movement (1)",
        "ar": "تعارض السكون (0) والحركة (1)",
    },
    "ERROR_PROSODIC_STRUCTURE": {
        "fr": "Insertion ou suppression syllabique/graphémique",
        "en": "Syllabic or graphemic insertion/deletion",
        "ar": "زيادة أو نقص في الحروف أو المقاطع",
    },
}

SCAFFOLDING_LEVEL_TITLES: Dict[int, Dict[str, str]] = {
    0: {
        "fr": "Niveau 0 — Validation / Maîtrise",
        "en": "Level 0 — Validation / Mastery",
        "ar": "المستوى 0 — التحقق والإتقان التام",
    },
    1: {
        "fr": "Niveau 1 — Indice métacognitif ciblé",
        "en": "Level 1 — Targeted metacognitive hint",
        "ar": "المستوى 1 — تلميح معرفي موجّه",
    },
    2: {
        "fr": "Niveau 2 — Guidage phonologique & alignement d'Al-Khalīl",
        "en": "Level 2 — Phonological guidance & Al-Khalīl alignment",
        "ar": "المستوى 2 — توجيه صوتي ومواءمة إيقاع الخليل",
    },
    3: {
        "fr": "Niveau 3 — Remédiation explicite & réparation Fibonacci-CRF",
        "en": "Level 3 — Explicit remediation & Fibonacci-CRF repair",
        "ar": "المستوى 3 — معالجة صريحة وإصلاح بآلة فيبوناتشي",
    },
}


def levenshtein_alignment(
    seq_obs: Union[str, Sequence[Any]],
    seq_ref: Union[str, Sequence[Any]],
) -> Dict[str, Any]:
    """
    Calcule la distance de Levenshtein exacte avec rétro-traçage complet de l'alignement
    optimal (MATCH, SUBSTITUTION, INSERTION, DELETION) sur des chaînes ou des listes de codes.
    """
    obs = list(seq_obs)
    ref = list(seq_ref)
    m, n = len(obs), len(ref)

    dp: List[List[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        obs_i = obs[i - 1]
        row_curr = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if obs_i == ref[j - 1] else 1
            sub_val = row_prev[j - 1] + cost
            del_val = row_prev[j] + 1
            ins_val = row_curr[j - 1] + 1
            best = sub_val if sub_val <= del_val else del_val
            if ins_val < best:
                best = ins_val
            row_curr[j] = best

    operations: List[Dict[str, Any]] = []
    i, j = m, n
    counts = {"match": 0, "substitution": 0, "insertion": 0, "deletion": 0}

    while i > 0 or j > 0:
        if i > 0 and j > 0 and obs[i - 1] == ref[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            operations.append({
                "op": "MATCH",
                "obs_index": i - 1,
                "ref_index": j - 1,
                "obs_item": obs[i - 1],
                "ref_item": ref[j - 1],
            })
            counts["match"] += 1
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            operations.append({
                "op": "SUBSTITUTION",
                "obs_index": i - 1,
                "ref_index": j - 1,
                "obs_item": obs[i - 1],
                "ref_item": ref[j - 1],
            })
            counts["substitution"] += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            operations.append({
                "op": "DELETION",
                "obs_index": i - 1,
                "ref_index": None,
                "obs_item": obs[i - 1],
                "ref_item": None,
            })
            counts["deletion"] += 1
            i -= 1
        else:
            operations.append({
                "op": "INSERTION",
                "obs_index": None,
                "ref_index": j - 1,
                "obs_item": None,
                "ref_item": ref[j - 1],
            })
            counts["insertion"] += 1
            j -= 1

    operations.reverse()
    distance = int(dp[m][n])
    max_len = max(m, n, 1)
    norm_dist = round(distance / max_len, 4)
    similarity = round(max(0.0, 1.0 - norm_dist), 4)

    return {
        "distance": distance,
        "obs_length": m,
        "ref_length": n,
        "max_length": max_len,
        "normalized_distance": norm_dist,
        "similarity": similarity,
        "counts": counts,
        "operations": operations,
    }


def classify_tripolar_edit(
    obs_y_tri: Optional[int],
    ref_y_tri: Optional[int],
    char: str = "",
    is_word_final: bool = False,
    has_fibo_violation: bool = False,
) -> str:
    """
    Catégorise l'écart différentiel entre une classe tripolaire observée et la référence
    en exploitant les pôles modaux Ω (15 classes) et la projection surjective π : M -> B.
    """
    if obs_y_tri is None or ref_y_tri is None:
        if has_fibo_violation:
            return "ERROR_PHONOTACTIC_00"
        if obs_y_tri == 14 or ref_y_tri == 14:
            return "ERROR_SANDHI_ELISION"
        return "ERROR_PROSODIC_STRUCTURE"

    if obs_y_tri == ref_y_tri:
        return "VALID_MATCH"
    if has_fibo_violation:
        return "ERROR_PHONOTACTIC_00"
    if obs_y_tri == 14 or ref_y_tri == 14:
        return "ERROR_SANDHI_ELISION"

    if pi_project_tripolar_to_binary(obs_y_tri) == pi_project_tripolar_to_binary(ref_y_tri):
        return "ERROR_IRAB_CASE" if is_word_final else "ERROR_POLARITY_MODAL"

    obs_spec = TRIPOLAR_SPECS.get(obs_y_tri, TRIPOLAR_SPECS[0])
    ref_spec = TRIPOLAR_SPECS.get(ref_y_tri, TRIPOLAR_SPECS[0])
    if obs_spec.geminated != ref_spec.geminated:
        return "ERROR_SHADDA_GEMINATION"
    if obs_spec.extension != ref_spec.extension:
        return "ERROR_MADD_TANWIN"
    if (obs_y_tri == 1 and ref_y_tri in (2, 3, 4)) or (ref_y_tri == 1 and obs_y_tri in (2, 3, 4)):
        return "ERROR_SUKUN_MOVEMENT"

    return "ERROR_PROSODIC_STRUCTURE"


def map_edit_to_dyslexia_category(
    err_cat: str,
    raw_obs_diacritics: str,
    ref_y_tri: Optional[int],
    obs_tok_sandhi: Optional[str] = None,
    ref_tok_sandhi: Optional[str] = None,
    is_sandhi_context: bool = False,
) -> str:
    """
    Projette la catégorie fine FiboTri sur les 4 clusters cliniques d'erreurs dyslexiques
    évalués dans le Dys-Tashkeel Benchmark (Section 3.5 & Tableau 3) :
      1. VOCALIC_OMISSION
      2. POLARITY_SUBSTITUTION
      3. GEMINATION_PROLONGATION_DEFICIT
      4. INTER_WORD_SANDHI_BREAK
    """
    if err_cat == "ERROR_SANDHI_ELISION" or is_sandhi_context:
        return "INTER_WORD_SANDHI_BREAK"
    if ref_tok_sandhi and err_cat in ("ERROR_PHONOTACTIC_00", "ERROR_SUKUN_MOVEMENT", "ERROR_SHADDA_GEMINATION"):
        return "INTER_WORD_SANDHI_BREAK"
    if raw_obs_diacritics == "" and ref_y_tri not in (None, 1, 14):
        return "VOCALIC_OMISSION"
    if err_cat in ("ERROR_SHADDA_GEMINATION", "ERROR_MADD_TANWIN"):
        return "GEMINATION_PROLONGATION_DEFICIT"
    return "POLARITY_SUBSTITUTION"


def _localize_diag(mapping: Dict[str, Dict[str, str]], key: str, lang: str) -> str:
    entry = mapping.get(key) or {}
    return entry.get(lang) or entry.get("fr") or key


def _extract_surface_words(text: str) -> List[str]:
    cleaned = clean_and_normalize_arabic(text)
    return [w for w in cleaned.split(" ") if w]


LEVEL_TO_ADAPTIVE_MODE: Dict[int, int] = {
    0: 3,  # MASTERY -> Mode 3 (autonome + révélation à la demande + TTS)
    1: 3,  # METACOGNITIVE_HINT -> Mode 3 (indice léger sans solution immédiate + TTS)
    2: 2,  # STRUCTURAL_GUIDANCE -> Mode 2 (focus fort δ, homographes & liaisons Sandhi)
    3: 1,  # EXPLICIT_REMEDIATION -> Mode 1 (vocalisation intégrale + coloration syllabique)
}


ADAPTIVE_MODE_TITLES: Dict[int, Dict[str, str]] = {
    1: {
        "fr": "Mode 1 : Vocalisation intégrale + coloration syllabique",
        "en": "Mode 1: Full Vocalization + Syllabic Coloring",
        "ar": "النمط 1: التشكيل الكامل + التلوين المقطعي الصوتي",
    },
    2: {
        "fr": "Mode 2 : Affichage ciblé (fort λ, homographes & liaisons Sandhi)",
        "en": "Mode 2: Targeted Focus (High λ, Homographs & Sandhi Liaisons)",
        "ar": "النمط 2: العرض الموجّه (مواضع λ المرتفعة والمتجانسات ووصل الساندهي)",
    },
    3: {
        "fr": "Mode 3 : Mode autonome (révélation à la demande + TTS arabe désambiguïsée)",
        "en": "Mode 3: Autonomous Mode (On-Demand Reveal + Disambiguated Arabic TTS)",
        "ar": "النمط 3: النمط المستقل (الكشف عند الطلب + النطق الصوتي العربي الموضح)",
    },
}


SYLLABLE_TYPE_SPECS: Dict[str, Dict[str, str]] = {
    "CV": {
        "code": "CV",
        "color": "#10b981",
        "fr": "Syllabe ouverte brève (CV)",
        "en": "Short open syllable (CV)",
        "ar": "مقطع قصير مفتوح (ص + ح)",
    },
    "CVC": {
        "code": "CVC",
        "color": "#38bdf8",
        "fr": "Syllabe fermée / Sabab Khafīf (CVC)",
        "en": "Closed syllable / Sabab Khafīf (CVC)",
        "ar": "مقطع طويل مغلق / سبب خفيف (ص + ح + صْ)",
    },
    "CVV": {
        "code": "CV0",
        "color": "#059669",
        "fr": "Syllabe longue à Madd (CV0)",
        "en": "Long Madd syllable (CV0)",
        "ar": "مقطع طويل ممدود (مدّ)",
    },
    "CVN": {
        "code": "CVN",
        "color": "#0ea5e9",
        "fr": "Syllabe finale à Tanwīn (CVN)",
        "en": "Tanwīn nasalized syllable (CVN)",
        "ar": "مقطع منوّن (تنوين)",
    },
    "SHADDA_CV": {
        "code": "CّV",
        "color": "#f59e0b",
        "fr": "Géminée Chadda ouverte (CّV)",
        "en": "Geminated open syllable (CّV)",
        "ar": "مقطع مشدّد مفتوح (شدّة)",
    },
    "SHADDA_CVC": {
        "code": "CّVC",
        "color": "#f59e0b",
        "fr": "Géminée Chadda fermée (CّVC)",
        "en": "Geminated closed syllable (CّVC)",
        "ar": "مقطع مشدّد مغلق (شدّة + سكون)",
    },
    "SHADDA_CVV": {
        "code": "CّV0",
        "color": "#d97706",
        "fr": "Géminée Chadda + Madd (CّV0)",
        "en": "Geminated + Madd syllable (CّV0)",
        "ar": "مقطع مشدّد ممدود (شدّة + مدّ)",
    },
    "SHADDA_CVN": {
        "code": "CّVN",
        "color": "#d97706",
        "fr": "Géminée Chadda + Tanwīn (CّVN)",
        "en": "Geminated + Tanwīn syllable (CّVN)",
        "ar": "مقطع مشدّد منوّن",
    },
    "PHI_WASL": {
        "code": "φ",
        "color": "#a855f7",
        "fr": "Élidée Sandhi / Waṣl (φ)",
        "en": "Elided Sandhi / Waṣl (φ)",
        "ar": "حرف موصول محذوف عروضياً (φ)",
    },
    "CODA_C0": {
        "code": "C0",
        "color": "#64748b",
        "fr": "Consonne quiescente isolée (C0)",
        "en": "Standalone quiescent coda (C0)",
        "ar": "ساكن مفرد (C0)",
    },
}


ARABIC_HOMOGRAPHS_LEXICON: Dict[str, Dict[str, Any]] = {
    "كتب": {
        "candidates": ["كَتَبَ", "كُتِبَ", "كُتُبٌ", "كُتُبُ"],
        "fr": "verbe actif/passif ou pluriel « livres »",
        "en": "active/passive verb 'wrote' or plural noun 'books'",
        "ar": "كَتَبَ (فعل) / كُتِبَ (مبني للمجهول) / كُتُبٌ (جمع)",
    },
    "علم": {
        "candidates": ["عِلْمٌ", "عَلِمَ", "عَلَّمَ", "عَلَمٌ"],
        "fr": "nom « science/drapeau » ou verbe « savoir/enseigner »",
        "en": "noun 'knowledge/flag' or verb 'knew/taught'",
        "ar": "عِلْمٌ (معرفة) / عَلِمَ (فعل) / عَلَّمَ (درّس) / عَلَمٌ (راية)",
    },
    "من": {
        "candidates": ["مِنْ", "مَنْ"],
        "fr": "préposition « de » (مِنْ) ou pronom « qui » (مَنْ)",
        "en": "preposition 'from' (مِنْ) or pronoun 'who' (مَنْ)",
        "ar": "مِنْ (حرف جر) / مَنْ (اسم موصول أو استفهام)",
    },
    "ان": {
        "candidates": ["أَنَّ", "أَنْ", "إِنَّ", "إِنْ"],
        "fr": "particule emphatique, subjonctive ou conditionnelle",
        "en": "emphatic, subjunctive, or conditional particle",
        "ar": "أَنَّ / أَنْ / إِنَّ / إِنْ (حروف ناسخة أو شرطية)",
    },
    "شعر": {
        "candidates": ["شِعْرٌ", "شَعْرٌ", "شَعَرَ"],
        "fr": "« poésie » (شِعْر), « cheveu » (شَعْر) ou « ressentir » (شَعَرَ)",
        "en": "'poetry' (شِعْر), 'hair' (شَعْر), or 'felt' (شَعَرَ)",
        "ar": "شِعْرٌ (قصيدة) / شَعْرٌ / شَعَرَ (أحسّ)",
    },
    "سلم": {
        "candidates": ["سَلَّمَ", "سِلْمٌ", "سُلَّمٌ", "سَلِمَ"],
        "fr": "« saluer/livrer », « paix », « échelle » ou « être sauf »",
        "en": "'greet/hand over', 'peace', 'ladder', or 'be safe'",
        "ar": "سَلَّمَ / سِلْمٌ (سلام) / سُلَّمٌ (درج) / سَلِمَ",
    },
    "درس": {
        "candidates": ["دَرْسٌ", "دَرَسَ", "دَرَّسَ"],
        "fr": "« leçon » (دَرْس) ou verbe « étudier / enseigner »",
        "en": "'lesson' (دَرْس) or verb 'studied / taught'",
        "ar": "دَرْسٌ (اسم) / دَرَسَ (تعلّم) / دَرَّسَ (علّم)",
    },
    "ملك": {
        "candidates": ["مَلِكٌ", "مُلْكٌ", "مَلَكَ", "مَلَكٌ"],
        "fr": "« roi » (مَلِك), « royauté » (مُلْك), « posséder » ou « ange »",
        "en": "'king', 'kingdom', 'owned', or 'angel'",
        "ar": "مَلِكٌ / مُلْكٌ / مَلَكَ / مَلَكٌ",
    },
    "جد": {
        "candidates": ["جِدٌّ", "جَدٌّ", "جَدَّ"],
        "fr": "« sérieux » (جِدّ), « grand-père/chance » (جَدّ) ou « s'efforcer »",
        "en": "'seriousness', 'grandfather/fortune', or 'strived'",
        "ar": "جِدٌّ (اجتهاد) / جَدٌّ (أبو الأب) / جَدَّ (حدث)",
    },
    "حب": {
        "candidates": ["حُبٌّ", "حَبٌّ"],
        "fr": "« amour » (حُبّ) ou « grain/graine » (حَبّ)",
        "en": "'love' (حُبّ) or 'seed/grain' (حَبّ)",
        "ar": "حُبٌّ (مودة) / حَبٌّ (بذور)",
    },
    "بر": {
        "candidates": ["بَرٌّ", "بِرٌّ", "بُرٌّ"],
        "fr": "« terre ferme / pieux » (بَرّ), « piété filiale » (بِرّ) ou « blé » (بُرّ)",
        "en": "'land / righteous' (بَرّ), 'piety' (بِرّ), or 'wheat' (بُرّ)",
        "ar": "بَرٌّ (يابس أو صادق) / بِرٌّ (إحسان) / بُرٌّ (قمح)",
    },
    "قبل": {
        "candidates": ["قَبْلَ", "قَبِلَ", "قِبَلَ"],
        "fr": "« avant » (قَبْلَ), « accepter » (قَبِلَ) ou « devant/côté » (قِبَلَ)",
        "en": "'before' (قَبْلَ), 'accepted' (قَبِلَ), or 'towards' (قِبَلَ)",
        "ar": "قَبْلَ (ظرف زمان) / قَبِلَ (وافق) / قِبَلَ (جهة)",
    },
    "بعد": {
        "candidates": ["بَعْدَ", "بُعْدٌ", "بَعُدَ"],
        "fr": "« après » (بَعْدَ), « distance » (بُعْد) ou « être loin » (بَعُدَ)",
        "en": "'after' (بَعْدَ), 'distance' (بُعْد), or 'was far' (بَعُدَ)",
        "ar": "بَعْدَ (ظرف) / بُعْدٌ (مسافة) / بَعُدَ (ابتعد)",
    },
    "غير": {
        "candidates": ["غَيْرُ", "غَيَّرَ"],
        "fr": "« autre que » (غَيْرُ) ou « changer » (غَيَّرَ)",
        "en": "'other than' (غَيْرُ) or 'changed' (غَيَّرَ)",
        "ar": "غَيْرُ (أداة استثناء/اسم) / غَيَّرَ (بدّل)",
    },
    "ذهب": {
        "candidates": ["ذَهَبَ", "ذَهَبٌ"],
        "fr": "verbe « partir » (ذَهَبَ) ou nom « or » (ذَهَبٌ)",
        "en": "verb 'went' (ذَهَبَ) or noun 'gold' (ذَهَبٌ)",
        "ar": "ذَهَبَ (مضى) / ذَهَبٌ (معدن نفيس)",
    },
    "فهم": {
        "candidates": ["فَهِمَ", "فَهْمٌ", "فَهَّمَ"],
        "fr": "« comprendre », « compréhension » ou « faire comprendre »",
        "en": "'understood', 'comprehension', or 'explained'",
        "ar": "فَهِمَ (أدرك) / فَهْمٌ (إدراك) / فَهَّمَ (أوضح)",
    },
    "عقد": {
        "candidates": ["عَقَدَ", "عَقْدٌ", "عِقْدٌ", "عُقَدٌ"],
        "fr": "« nouer/contrat » (عَقْد), « collier » (عِقْد) ou « nœuds » (عُقَد)",
        "en": "'contract/tie', 'necklace', or 'knots'",
        "ar": "عَقَدَ / عَقْدٌ (اتفاق أو عشرات) / عِقْدٌ (قلادة) / عُقَدٌ",
    },
    "دين": {
        "candidates": ["دِينٌ", "دَيْنٌ"],
        "fr": "« religion » (دِين) ou « dette » (دَيْن)",
        "en": "'religion' (دِين) or 'debt' (دَيْن)",
        "ar": "دِينٌ (عقيدة) / دَيْنٌ (قرض)",
    },
    "ذكر": {
        "candidates": ["ذَكَرَ", "ذِكْرٌ", "ذَكَّرَ", "ذَكَرٌ"],
        "fr": "« mentionner », « souvenir », « rappeler » ou « masculin »",
        "en": "'mentioned', 'remembrance', 'reminded', or 'male'",
        "ar": "ذَكَرَ / ذِكْرٌ / ذَكَّرَ / ذَكَرٌ",
    },
    "قرأ": {
        "candidates": ["قَرَأَ", "قُرِئَ"],
        "fr": "actif « lire » (قَرَأَ) ou passif « être lu » (قُرِئَ)",
        "en": "active 'read' (قَرَأَ) or passive 'was read' (قُرِئَ)",
        "ar": "قَرَأَ (مبني للمعلوم) / قُرِئَ (مبني للمجهول)",
    },
    "حر": {
        "candidates": ["حُرٌّ", "حَرٌّ"],
        "fr": "« libre » (حُرّ) ou « chaleur » (حَرّ)",
        "en": "'free' (حُرّ) or 'heat' (حَرّ)",
        "ar": "حُرٌّ (طليق) / حَرٌّ (حرارة)",
    },
    "نصر": {
        "candidates": ["نَصَرَ", "نَصْرٌ"],
        "fr": "verbe « secourir » (نَصَرَ) ou nom « victoire » (نَصْرٌ)",
        "en": "verb 'assisted' (نَصَرَ) or noun 'victory' (نَصْرٌ)",
        "ar": "نَصَرَ (فعل) / نَصْرٌ (فوز)",
    },
}


def _normalize_homograph_stem(word: str) -> str:
    bare = strip_diacritics(word).strip("،؛؟.,!:;\"'()[]{}")
    for alif_var in ("أ", "إ", "آ", "ٱ"):
        bare = bare.replace(alif_var, "ا")
    return bare


def _render_token_surface(tok: LetterToken, next_char: Optional[str]) -> str:
    ch = tok.char
    if not ch:
        return ""
    if ch == "آ":
        return "آ"
    if ch == "ا" and tok.sandhi_rule_applied and "Éq. 20" in tok.sandhi_rule_applied:
        return "ا"
    y = tok.y_tri
    if y == 14:
        return ch
    if y == 1:
        return ch + SUKUN
    if y == 2:
        return ch + FATHA
    if y == 3:
        return ch + KASRA
    if y == 4:
        return ch + DAMMA
    if y == 5:
        if next_char in ("ا", "ى") and FATHATAN not in tok.diacritics:
            return ch + FATHA
        return ch + FATHATAN
    if y == 6:
        if next_char in ("ي", "ى") and KASRATAN not in tok.diacritics:
            return ch + KASRA
        return ch + KASRATAN
    if y == 7:
        if next_char == "و" and DAMMATAN not in tok.diacritics:
            return ch + DAMMA
        return ch + DAMMATAN
    if y == 8:
        return ch + SHADDA + FATHA
    if y == 9:
        return ch + SHADDA + KASRA
    if y == 10:
        return ch + SHADDA + DAMMA
    if y == 11:
        if next_char in ("ا", "ى") and FATHATAN not in tok.diacritics:
            return ch + SHADDA + FATHA
        return ch + SHADDA + FATHATAN
    if y == 12:
        if next_char in ("ي", "ى") and KASRATAN not in tok.diacritics:
            return ch + SHADDA + KASRA
        return ch + SHADDA + KASRATAN
    if y == 13:
        if next_char == "و" and DAMMATAN not in tok.diacritics:
            return ch + SHADDA + DAMMA
        return ch + SHADDA + DAMMATAN
    return ch + (tok.diacritics or "")


def _group_tokens_by_word(tokens: List[LetterToken]) -> List[List[LetterToken]]:
    grouped: Dict[int, List[LetterToken]] = {}
    for tok in tokens:
        if tok.is_space or tok.char in ("<PAD>", "<SPC>"):
            continue
        grouped.setdefault(int(tok.word_index), []).append(tok)
    return [grouped[idx] for idx in sorted(grouped.keys())]


def build_syllabic_coloring(
    tokens: List[LetterToken],
    lang: str = "fr",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Découpe la séquence tripolaire de référence en syllabes Al-Khalīl / phonologiques
    (CV, CVC, CV0, CVN, CّV, CّVC, CّV0, φ) groupées par mot pour le Mode 1.
    """
    lang_norm = normalize_lang(lang)
    words_tokens = _group_tokens_by_word(tokens)
    words_out: List[Dict[str, Any]] = []
    flat_units: List[Dict[str, Any]] = []
    used_types: Dict[str, bool] = {}

    for w_idx, w_toks in enumerate(words_tokens):
        n_w = len(w_toks)
        surfaces = [
            _render_token_surface(w_toks[i], w_toks[i + 1].char if i + 1 < n_w else None)
            for i in range(n_w)
        ]
        syllables: List[Dict[str, Any]] = []
        i = 0
        while i < n_w:
            tok = w_toks[i]
            y = tok.y_tri
            if y == 14:
                syl_type = "PHI_WASL"
                unit_toks = [tok]
                unit_text = surfaces[i]
                i += 1
            elif y in (5, 6, 7, 11, 12, 13):
                is_shadda = y >= 11
                has_tanwin = (
                    (y in (5, 11) and FATHATAN in tok.diacritics)
                    or (y in (6, 12) and KASRATAN in tok.diacritics)
                    or (y in (7, 13) and DAMMATAN in tok.diacritics)
                )
                if (
                    i + 1 < n_w
                    and w_toks[i + 1].y_tri == 14
                    and w_toks[i + 1].char in LONG_VOWEL_LETTERS
                    and not has_tanwin
                ):
                    syl_type = "SHADDA_CVV" if is_shadda else "CVV"
                    unit_toks = [tok, w_toks[i + 1]]
                    unit_text = surfaces[i] + surfaces[i + 1]
                    i += 2
                else:
                    syl_type = "SHADDA_CVN" if is_shadda else "CVN"
                    unit_toks = [tok]
                    unit_text = surfaces[i]
                    i += 1
            elif y in (2, 3, 4, 8, 9, 10):
                is_shadda = y >= 8
                if i + 1 < n_w and w_toks[i + 1].y_tri == 1:
                    syl_type = "SHADDA_CVC" if is_shadda else "CVC"
                    unit_toks = [tok, w_toks[i + 1]]
                    unit_text = surfaces[i] + surfaces[i + 1]
                    i += 2
                else:
                    syl_type = "SHADDA_CV" if is_shadda else "CV"
                    unit_toks = [tok]
                    unit_text = surfaces[i]
                    i += 1
            else:
                syl_type = "CODA_C0"
                unit_toks = [tok]
                unit_text = surfaces[i]
                i += 1

            spec = SYLLABLE_TYPE_SPECS[syl_type]
            used_types[syl_type] = True
            rhythm_bits = "".join(
                (TRIPOLAR_SPECS[t.y_tri].binary_bits_rtl if t.y_tri in TRIPOLAR_SPECS else "")
                for t in unit_toks
            )
            syl_entry = {
                "word_index": w_idx,
                "text": unit_text,
                "bare": "".join(t.char for t in unit_toks),
                "syllable_type": syl_type,
                "syllable_code": spec["code"],
                "color": spec["color"],
                "label": spec.get(lang_norm) or spec["fr"],
                "rhythm_bits": rhythm_bits,
                "tripolar_codes": [
                    TRIPOLAR_SPECS[t.y_tri].tripolar_code if t.y_tri in TRIPOLAR_SPECS else "?"
                    for t in unit_toks
                ],
            }
            syllables.append(syl_entry)
            flat_units.append(syl_entry)

        words_out.append({
            "word_index": w_idx,
            "vocalized": "".join(surfaces),
            "bare": "".join(t.char for t in w_toks),
            "syllables": syllables,
        })

    legend = [
        {
            "syllable_type": st,
            "code": SYLLABLE_TYPE_SPECS[st]["code"],
            "color": SYLLABLE_TYPE_SPECS[st]["color"],
            "label": SYLLABLE_TYPE_SPECS[st].get(lang_norm) or SYLLABLE_TYPE_SPECS[st]["fr"],
        }
        for st in SYLLABLE_TYPE_SPECS
        if st in used_types
    ]
    return words_out, flat_units, legend


def _detect_arabic_homographs(
    ref_words_meta: List[Dict[str, Any]],
    obs_surface_words: List[str],
    edit_word_indices_0: set,
    lang: str,
) -> List[Dict[str, Any]]:
    """
    Repère les mots ambigus à forme graphique nue identique (homographes arabes)
    dont la désambiguïsation dépend du Tachkīl / contexte morpho-syntaxique.
    """
    detected: List[Dict[str, Any]] = []
    for w_meta in ref_words_meta:
        w_idx0 = int(w_meta["word_index"])
        w_bare = str(w_meta["bare"])
        w_voc = str(w_meta["vocalized"])
        w_obs = obs_surface_words[w_idx0] if w_idx0 < len(obs_surface_words) else w_bare

        stem = _normalize_homograph_stem(w_bare)
        entry = ARABIC_HOMOGRAPHS_LEXICON.get(stem)
        matched_stem = stem
        if entry is None and len(stem) >= 4 and stem.startswith("ال"):
            sub_stem = stem[2:]
            if sub_stem in ARABIC_HOMOGRAPHS_LEXICON:
                entry = ARABIC_HOMOGRAPHS_LEXICON[sub_stem]
                matched_stem = sub_stem

        if entry is None:
            continue

        candidates = list(entry["candidates"])
        if w_voc and w_voc not in candidates:
            candidates = [w_voc] + candidates

        detected.append({
            "word_index": w_idx0,
            "word_number": w_idx0 + 1,
            "stem": matched_stem,
            "word_bare": w_bare,
            "word_obs": w_obs,
            "word_ref": w_voc,
            "candidate_vocalizations": candidates,
            "gloss": entry.get(lang) or entry["fr"],
            "has_error": w_idx0 in edit_word_indices_0,
        })
    return detected


def build_adaptive_scaffolding_modes(
    *,
    lang: str,
    rec_level: int,
    ref_text: str,
    obs_text: str,
    ref_tokens: List[LetterToken],
    ref_sandhi_rules: List[Dict[str, str]],
    obs_sandhi_rules: List[Dict[str, str]],
    edits: List[Dict[str, Any]],
    crf_delta_global: float,
) -> Dict[str, Any]:
    """
    Adapte les 4 paliers théoriques de scaffolding (0..3) en 3 modes opératoires :
      - Niveau 3           -> Mode 1 : vocalisation intégrale + coloration syllabique
      - Niveau 2           -> Mode 2 : affichage ciblé (fort δ, homographes, Sandhi)
      - Niveaux 0 & 1      -> Mode 3 : mode autonome avec révélation + TTS arabe désambiguïsée
    """
    lang_norm = normalize_lang(lang)
    rec_mode_id = LEVEL_TO_ADAPTIVE_MODE.get(rec_level, 2)
    rec_mode_code = {
        1: "MODE_1_FULL_SYLLABIC",
        2: "MODE_2_TARGETED_FOCUS",
        3: "MODE_3_AUTONOMOUS_TTS",
    }[rec_mode_id]

    mode1_words, flat_units, legend = build_syllabic_coloring(ref_tokens, lang=lang_norm)
    obs_words = _extract_surface_words(obs_text)

    edit_word_indices_0 = {
        int(e["word_index"]) for e in edits if e.get("word_index") is not None
    }
    edits_by_word: Dict[int, List[Dict[str, Any]]] = {}
    for e in edits:
        if e.get("word_index") is not None:
            edits_by_word.setdefault(int(e["word_index"]), []).append(e)

    delta_threshold = 0.25
    high_delta_positions: List[Dict[str, Any]] = []
    for e in edits:
        delta_t = float(e.get("crf_severity_delta_t") or 0.0)
        is_high = (
            delta_t >= delta_threshold
            or bool(e.get("fibo_violation"))
            or e.get("op") in ("INSERTION", "DELETION")
        )
        if is_high:
            high_delta_positions.append({
                "word_index": e.get("word_index"),
                "pos_in_word": e.get("pos_in_word"),
                "char": e.get("char"),
                "obs_code_M": e.get("obs_code_M"),
                "ref_code_M": e.get("ref_code_M"),
                "crf_delta_s_t": e.get("crf_delta_s_t", 0.0),
                "crf_severity_delta_t": delta_t,
                "error_category": e.get("error_category"),
                "error_label": e.get("error_label"),
                "fibo_violation": bool(e.get("fibo_violation")),
            })
    if not high_delta_positions and edits:
        # Si toutes les erreurs ont δ_t < 0.25 mais des éditions existent, retenir les plus critiques
        sorted_edits = sorted(
            edits,
            key=lambda item: float(item.get("crf_severity_delta_t") or 0.0),
            reverse=True,
        )
        for e in sorted_edits[:4]:
            high_delta_positions.append({
                "word_index": e.get("word_index"),
                "pos_in_word": e.get("pos_in_word"),
                "char": e.get("char"),
                "obs_code_M": e.get("obs_code_M"),
                "ref_code_M": e.get("ref_code_M"),
                "crf_delta_s_t": e.get("crf_delta_s_t", 0.0),
                "crf_severity_delta_t": float(e.get("crf_severity_delta_t") or 0.0),
                "error_category": e.get("error_category"),
                "error_label": e.get("error_label"),
                "fibo_violation": bool(e.get("fibo_violation")),
            })

    # Agrégation des liaisons Sandhi (règles activées + écarts ERROR_SANDHI_ELISION)
    sandhi_liaisons: List[Dict[str, Any]] = []
    seen_sandhi_keys = set()
    sandhi_word_indices_0 = set()
    for sr in list(ref_sandhi_rules or []) + list(obs_sandhi_rules or []):
        key = (str(sr.get("rule", "")), str(sr.get("word_index", "")))
        if key in seen_sandhi_keys:
            continue
        seen_sandhi_keys.add(key)
        raw_w = str(sr.get("word_index", ""))
        for part in raw_w.replace("↔", ",").replace("->", ",").split(","):
            part_clean = part.strip()
            if part_clean.isdigit():
                w_num = int(part_clean)
                if w_num >= 1:
                    sandhi_word_indices_0.add(w_num - 1)
                else:
                    sandhi_word_indices_0.add(w_num)
        sandhi_liaisons.append({
            "source": "SANDHI_RULE",
            "rule": sr.get("rule", ""),
            "word_index_label": raw_w,
            "description": sr.get("description", ""),
        })
    for e in edits:
        if e.get("error_category") == "ERROR_SANDHI_ELISION":
            w_idx = e.get("word_index")
            if w_idx is not None:
                sandhi_word_indices_0.add(int(w_idx))
            key = ("ERROR_SANDHI_ELISION", str(w_idx), str(e.get("pos_in_word")))
            if key not in seen_sandhi_keys:
                seen_sandhi_keys.add(key)
                sandhi_liaisons.append({
                    "source": "SANDHI_EDIT",
                    "rule": "ERROR_SANDHI_ELISION",
                    "word_index_label": str(int(w_idx) + 1) if w_idx is not None else "—",
                    "description": f"{e.get('char', '')}: {e.get('obs_code_M', '')} → {e.get('ref_code_M', '')} ({e.get('error_label', '')})",
                })

    detected_homographs = _detect_arabic_homographs(
        ref_words_meta=mode1_words,
        obs_surface_words=obs_words,
        edit_word_indices_0=edit_word_indices_0,
        lang=lang_norm,
    )
    homograph_word_indices_0 = {int(h["word_index"]) for h in detected_homographs}
    high_delta_word_indices_0 = {
        int(h["word_index"]) for h in high_delta_positions if h.get("word_index") is not None
    }

    focused_words: List[Dict[str, Any]] = []
    masked_tokens_str: List[str] = []
    reveal_words: List[Dict[str, Any]] = []
    bare_tokens_str: List[str] = []

    homograph_map = {int(h["word_index"]): h for h in detected_homographs}

    for w_meta in mode1_words:
        w_idx = int(w_meta["word_index"])
        w_bare = str(w_meta["bare"])
        w_voc = str(w_meta["vocalized"])
        w_edits = edits_by_word.get(w_idx, [])
        w_max_delta = max([float(e.get("crf_severity_delta_t") or 0.0) for e in w_edits], default=0.0)

        reasons: List[str] = []
        if w_idx in high_delta_word_indices_0:
            reasons.append("HIGH_DELTA")
        if w_idx in homograph_word_indices_0:
            reasons.append("HOMOGRAPH")
        if w_idx in sandhi_word_indices_0:
            reasons.append("SANDHI")

        is_targeted = bool(reasons)
        display_text = w_voc if is_targeted else w_bare
        masked_tokens_str.append(display_text)
        bare_tokens_str.append(w_bare)

        focused_words.append({
            "word_index": w_idx,
            "display_text": display_text,
            "bare": w_bare,
            "vocalized": w_voc,
            "is_targeted": is_targeted,
            "focus_reasons": reasons,
            "max_delta_t": round(w_max_delta, 4),
            "homograph_candidates": (
                homograph_map[w_idx]["candidate_vocalizations"] if w_idx in homograph_map else []
            ),
        })

        reveal_words.append({
            "word_index": w_idx,
            "word_number": w_idx + 1,
            "bare": w_bare,
            "vocalized": w_voc,
            "has_error": bool(w_edits),
            "is_homograph": w_idx in homograph_map,
            "is_sandhi": w_idx in sandhi_word_indices_0,
            "max_delta_t": round(w_max_delta, 4),
            "hint": (
                homograph_map[w_idx]["gloss"]
                if w_idx in homograph_map
                else (w_edits[0].get("error_label", "") if w_edits else "")
            ),
        })

    if lang_norm == "en":
        m1_desc = "Level 3 Remediation: complete disambiguated vocalization with Al-Khalīl syllabic segmentation (CV / CVC / CV0 / Shadda / φ)."
        m2_desc = (
            f"Level 2 Guidance: reveals only high-severity CRF positions (λ_t ≥ {delta_threshold:.2f}), "
            "ambiguous Arabic homographs, and active Sandhi liaisons while keeping mastered words bare."
        )
        m3_desc = (
            "Levels 0–1 Autonomous Mode: unvocalized autonomous reading with on-demand word reveal "
            "and disambiguated Arabic speech synthesis (TTS ar-SA)."
        )
    elif lang_norm == "ar":
        m1_desc = "المستوى 3: عرض التشكيل الكامل مع التقطيع المقطعي الملون وفق الخليل (CV / CVC / CV0 / شدّة / φ)."
        m2_desc = (
            f"المستوى 2: إظهار موجّه لمواضع الخطأ ذات مؤشر الشدة المرتفع (λ_t ≥ {delta_threshold:.2f})، "
            "والمتجانسات الكتابية، ووصل الساندهي."
        )
        m3_desc = "المستويان 0–1: قراءة مستقلة للنص غير المشكول مع كشف اختياري عند الطلب ونطق صوتي عربي (TTS ar-SA) للنص المشكول."
    else:
        m1_desc = "Palier 3 : vocalisation intégrale désambiguïsée avec coloration syllabique Al-Khalīl (CV / CVC / CV0 / Chadda / φ)."
        m2_desc = (
            f"Palier 2 : affichage sélectif des erreurs à fort λ_t (≥ {delta_threshold:.2f}), "
            "des homographes arabes et des liaisons Sandhi ; les mots déjà acquis restent non vocalisés."
        )
        m3_desc = (
            "Paliers 0–1 : lecture autonome sans voyelles, révélation à la demande mot par mot, "
            "et synthèse vocale TTS arabe (ar-SA) lue sur la forme désambiguïsée FiboTri."
        )

    return {
        "recommended_mode_id": rec_mode_id,
        "recommended_mode_code": rec_mode_code,
        "level_to_mode_mapping": {str(k): v for k, v in LEVEL_TO_ADAPTIVE_MODE.items()},
        "crf_delta_global": round(float(crf_delta_global), 4),
        "mode_1_full_syllabic": {
            "mode_id": 1,
            "mode_code": "MODE_1_FULL_SYLLABIC",
            "source_levels": [3],
            "title": ADAPTIVE_MODE_TITLES[1][lang_norm],
            "description": m1_desc,
            "vocalized_text": ref_text,
            "words": mode1_words,
            "syllabic_units": flat_units,
            "legend": legend,
        },
        "mode_2_targeted_focus": {
            "mode_id": 2,
            "mode_code": "MODE_2_TARGETED_FOCUS",
            "source_levels": [2],
            "title": ADAPTIVE_MODE_TITLES[2][lang_norm],
            "description": m2_desc,
            "delta_threshold": delta_threshold,
            "masked_text": " ".join(masked_tokens_str),
            "high_delta_positions": high_delta_positions,
            "sandhi_liaisons": sandhi_liaisons,
            "detected_homographs": detected_homographs,
            "focused_words": focused_words,
        },
        "mode_3_autonomous_tts": {
            "mode_id": 3,
            "mode_code": "MODE_3_AUTONOMOUS_TTS",
            "source_levels": [0, 1],
            "title": ADAPTIVE_MODE_TITLES[3][lang_norm],
            "description": m3_desc,
            "autonomous_bare_text": " ".join(bare_tokens_str),
            "tts_disambiguated_text": ref_text,
            "tts_lang": "ar-SA",
            "tts_rate_default": 0.9,
            "reveal_words": reveal_words,
        },
    }


def _build_vocalization_scaffolding(
    lang: str,
    primary_diagnosis: str,
    edits: List[Dict[str, Any]],
    error_breakdown: Dict[str, int],
    obs_text: str,
    ref_text: str,
    obs_ltr: str,
    ref_ltr: str,
    d_tri: int,
    d_tri_norm: float,
    d_bin: int,
    d_letters: int,
    crf_delta_s: float,
    crf_delta_global: float,
    obs_violations: int,
    has_diacritics: bool,
    has_reference: bool,
    ref_tokens: Optional[List[LetterToken]] = None,
    ref_sandhi_rules: Optional[List[Dict[str, str]]] = None,
    obs_sandhi_rules: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    if d_tri == 0 and d_bin == 0 and d_letters == 0 and obs_violations == 0:
        rec_level = 0
        rec_mode = "MASTERY"
    elif (
        obs_violations > 0
        or (not has_diacritics and not has_reference)
        or d_tri_norm > 0.35
        or crf_delta_global >= 0.70
    ):
        rec_level = 3
        rec_mode = "EXPLICIT_REMEDIATION"
    elif (
        d_tri_norm <= 0.15
        and d_letters == 0
        and crf_delta_global <= 0.25
        and primary_diagnosis not in ("SANDHI_ASSIMILATION_GAP", "SYLLABIC_MADD_SHADDA_ERROR")
    ):
        rec_level = 1
        rec_mode = "METACOGNITIVE_HINT"
    else:
        rec_level = 2
        rec_mode = "STRUCTURAL_GUIDANCE"

    affected_word_indices = sorted({int(e["word_index"]) + 1 for e in edits if e.get("word_index") is not None})
    obs_words = _extract_surface_words(obs_text)
    targeted_words = [
        obs_words[w_idx - 1] for w_idx in affected_word_indices if 1 <= w_idx <= len(obs_words)
    ]

    if lang == "en":
        word_span = ", ".join(f"#{i}" for i in affected_word_indices) if affected_word_indices else "none"
        target_preview = " / ".join(targeted_words[:4]) if targeted_words else obs_text
        l1_msg = (
            "No diacritical discrepancy detected; your vocalization satisfies the Fibonacci automaton."
            if rec_level == 0
            else f"Inspect {len(edits)} position(s) in word(s) [{word_span}] ({target_preview}) before revealing the solution."
        )
        cat_summary = ", ".join(
            f"{_localize_diag(ERROR_CATEGORY_LABELS, k, lang)} (×{v})" for k, v in error_breakdown.items()
        ) or "None"
        l2_msg = (
            f"Differential profile: {cat_summary}. "
            f"Tripolar Levenshtein d_tri={d_tri}, Binary rhythm d_bin={d_bin}, Letters (Ḥurūf) d_letters={d_letters}; "
            f"CRF lattice λ=ΔS={crf_delta_s:.2f}, normalized λ̃={crf_delta_global:.4f} (obs='{obs_ltr}' vs ref='{ref_ltr}')."
        )
        corrections = ", ".join(
            f"{e['char']}: {e['obs_code_M']}→{e['ref_code_M']}" for e in edits[:6]
        ) or "None"
        l3_msg = f"Target repair ({corrections}) -> « {ref_text} » (d_tri=0, PVR=0.00%)."
    elif lang == "ar":
        word_span = "، ".join(f"#{i}" for i in affected_word_indices) if affected_word_indices else "لا يوجد"
        target_preview = " / ".join(targeted_words[:4]) if targeted_words else obs_text
        l1_msg = (
            "التشكيل سليم بالكامل ومطابق لآلة فيبوناتشي."
            if rec_level == 0
            else f"راجع {len(edits)} موضعاً في الكلمة/الكلمات [{word_span}] ({target_preview}) قبل إظهار التصحيح."
        )
        cat_summary = "، ".join(
            f"{_localize_diag(ERROR_CATEGORY_LABELS, k, lang)} (×{v})" for k, v in error_breakdown.items()
        ) or "لا يوجد"
        l2_msg = (
            f"التشخيص التفريقي: {cat_summary}. "
            f"مسافة ليفنشتاين الثلاثية d_tri={d_tri} والإيقاعية d_bin={d_bin} والحروف d_letters={d_letters}؛ "
            f"هامش الشبكة λ=ΔS={crf_delta_s:.2f} ومؤشر الشدة المطبّع λ̃={crf_delta_global:.4f} (المقروء='{obs_ltr}' مقابل المرجع='{ref_ltr}')."
        )
        corrections = "، ".join(
            f"{e['char']}: {e['obs_code_M']}←{e['ref_code_M']}" for e in edits[:6]
        ) or "لا يوجد"
        l3_msg = f"الإصلاح التفصيلي ({corrections}) ← « {ref_text} » (PVR=0.00%)."
    else:
        word_span = ", ".join(f"#{i}" for i in affected_word_indices) if affected_word_indices else "aucun"
        target_preview = " / ".join(targeted_words[:4]) if targeted_words else obs_text
        l1_msg = (
            "Aucun écart détecté : votre vocalisation respecte intégralement l'automate de Fibonacci."
            if rec_level == 0
            else f"Vérifiez {len(edits)} position(s) dans le(s) mot(s) [{word_span}] ({target_preview}) avant de consulter le guidage."
        )
        cat_summary = ", ".join(
            f"{_localize_diag(ERROR_CATEGORY_LABELS, k, lang)} (×{v})" for k, v in error_breakdown.items()
        ) or "Aucune"
        l2_msg = (
            f"Profil différentiel : {cat_summary}. "
            f"Distance de Levenshtein tripolaire d_tri={d_tri}, binaire d_bin={d_bin}, lettres (Ḥurūf) d_lettres={d_letters} ; "
            f"treillis CRF λ=ΔS={crf_delta_s:.2f}, sévérité normalisée λ̃={crf_delta_global:.4f} (obs='{obs_ltr}' vs réf='{ref_ltr}')."
        )
        corrections = ", ".join(
            f"{e['char']}: {e['obs_code_M']}→{e['ref_code_M']}" for e in edits[:6]
        ) or "Aucune"
        l3_msg = f"Réparation explicite ({corrections}) → « {ref_text} » (d_tri=0, PVR=0,00 %)."

    steps = [
        {
            "level": 1,
            "mode": "METACOGNITIVE_HINT",
            "title": SCAFFOLDING_LEVEL_TITLES[1][lang],
            "message": l1_msg,
            "affected_word_indices": affected_word_indices,
        },
        {
            "level": 2,
            "mode": "STRUCTURAL_GUIDANCE",
            "title": SCAFFOLDING_LEVEL_TITLES[2][lang],
            "message": l2_msg,
            "binary_obs_ltr": obs_ltr,
            "binary_ref_ltr": ref_ltr,
            "error_breakdown": error_breakdown,
        },
        {
            "level": 3,
            "mode": "EXPLICIT_REMEDIATION",
            "title": SCAFFOLDING_LEVEL_TITLES[3][lang],
            "message": l3_msg,
            "repaired_text": ref_text,
            "post_repair_pvr": 0.0,
        },
    ]

    adaptive_modes = build_adaptive_scaffolding_modes(
        lang=lang,
        rec_level=rec_level,
        ref_text=ref_text,
        obs_text=obs_text,
        ref_tokens=ref_tokens or [],
        ref_sandhi_rules=ref_sandhi_rules or [],
        obs_sandhi_rules=obs_sandhi_rules or [],
        edits=edits,
        crf_delta_global=crf_delta_global,
    )

    return {
        "recommended_level": rec_level,
        "recommended_mode": rec_mode,
        "recommended_mode_id": adaptive_modes["recommended_mode_id"],
        "recommended_mode_code": adaptive_modes["recommended_mode_code"],
        "level_to_mode_mapping": adaptive_modes["level_to_mode_mapping"],
        "recommended_title": SCAFFOLDING_LEVEL_TITLES[rec_level][lang],
        "adaptive_modes": adaptive_modes,
        "steps": steps,
    }


def diagnose_vocalization_differential(
    observed_text: str,
    reference_text: Optional[str] = None,
    apply_sandhi: bool = True,
    lang: str = "fr",
    architecture: str = "FiboTriTransformer200",
) -> Dict[str, Any]:
    """
    Exécute un diagnostic différentiel couplé par distance de Levenshtein (Tripolaire M,
    Rythme binaire B et Chaîne Lettres / Ḥurūf) ainsi que le calcul du score et des marges
    du treillis Fibonacci-CRF (ΔS, indice de sévérité δ), puis génère le scaffolding en 3 niveaux.
    """
    lang_norm = normalize_lang(lang)
    arch_norm = "FiboTriNet200" if str(architecture or "").strip() == "FiboTriNet200" else "FiboTriTransformer200"
    arch_spec = get_model_architecture_spec(arch_norm)
    obs_clean = clean_and_normalize_arabic(observed_text)
    ref_clean = clean_and_normalize_arabic(reference_text) if reference_text and reference_text.strip() else ""
    has_reference = bool(ref_clean)
    has_diacritics = any(ch in ALL_DIACRITICS for ch in obs_clean)

    enc_obs = encode_text_to_tensors_200(obs_clean, apply_sandhi=apply_sandhi, lang=lang_norm)

    if has_reference:
        ref_vocalized_text = ref_clean
        enc_ref = encode_text_to_tensors_200(ref_clean, apply_sandhi=apply_sandhi, lang=lang_norm)
    else:
        voc_ref = run_neuro_symbolic_vocalization(
            obs_clean,
            use_fibo_crf=True,
            apply_sandhi=apply_sandhi,
            lang=lang_norm,
            architecture=arch_norm,
        )
        ref_vocalized_text = clean_and_normalize_arabic(voc_ref["vocalized_text"])
        enc_ref = encode_text_to_tensors_200(ref_vocalized_text, apply_sandhi=apply_sandhi, lang=lang_norm)

    raw_obs_non_space = [
        tok
        for tok in parse_vocalized_text_to_tokens(obs_clean)
        if not tok.is_space and tok.char not in ("<PAD>", "<SPC>")
    ]
    raw_ref_non_space = [
        tok
        for tok in parse_vocalized_text_to_tokens(ref_clean)
        if not tok.is_space and tok.char not in ("<PAD>", "<SPC>")
    ] if has_reference else []
    obs_non_space = [
        (idx, tok)
        for idx, tok in enumerate(enc_obs.tokens)
        if not tok.is_space and tok.char not in ("<PAD>", "<SPC>")
    ]
    ref_non_space = [
        (idx, tok)
        for idx, tok in enumerate(enc_ref.tokens)
        if not tok.is_space and tok.char not in ("<PAD>", "<SPC>")
    ]

    obs_y_tri = [tok.y_tri for _, tok in obs_non_space]
    ref_y_tri = [tok.y_tri for _, tok in ref_non_space]
    obs_letters = [tok.char for _, tok in obs_non_space]
    ref_letters = [tok.char for _, tok in ref_non_space]

    # Préserver les ruptures Sandhi explicites (ex. Sukūn sur Lām solaire ou avant Hamzat al-Waṣl)
    # uniquement lorsque la graphie diacritique observée diffère réellement de la référence.
    sandhi_break_obs_indices = set()
    if obs_clean != ref_clean and len(raw_obs_non_space) == len(obs_non_space):
        n_obs_ns = len(obs_non_space)
        for k in range(n_obs_ns):
            raw_diac = raw_obs_non_space[k].diacritics or ""
            obs_tok_k = obs_non_space[k][1]
            if SUKUN not in raw_diac:
                continue
            ref_tok_k = ref_non_space[k][1] if (len(ref_non_space) == n_obs_ns) else None
            if has_reference and len(raw_ref_non_space) == n_obs_ns:
                raw_ref_diac = raw_ref_non_space[k].diacritics or ""
                if raw_diac == raw_ref_diac:
                    continue
            is_ref_sandhi_elided = bool(
                ref_tok_k is not None
                and ref_tok_k.char == obs_tok_k.char
                and (
                    ref_tok_k.y_tri == 14
                    or (ref_tok_k.sandhi_rule_applied and ("Sandhi" in ref_tok_k.sandhi_rule_applied or "Solaire" in ref_tok_k.sandhi_rule_applied or "Solar" in ref_tok_k.sandhi_rule_applied))
                )
            )
            is_wasl_boundary_sukun = False
            if (
                obs_tok_k.pos_in_word == obs_tok_k.word_len - 1
                and k + 1 < n_obs_ns
                and obs_non_space[k + 1][1].pos_in_word == 0
                and obs_non_space[k + 1][1].y_tri == 14
                and obs_non_space[k + 1][1].char == "ا"
            ):
                if ref_tok_k is not None and ref_tok_k.char == obs_tok_k.char and ref_tok_k.y_tri != 1:
                    is_wasl_boundary_sukun = True
            if is_ref_sandhi_elided or is_wasl_boundary_sukun:
                obs_y_tri[k] = 1
                sandhi_break_obs_indices.add(k)

    lev_tri = levenshtein_alignment(obs_y_tri, ref_y_tri)
    lev_bin = levenshtein_alignment(enc_obs.validation.bit_sequence_ltr, enc_ref.validation.bit_sequence_ltr)
    lev_letters = levenshtein_alignment(obs_letters, ref_letters)
    lev_letters["obs_letters"] = "".join(obs_letters)
    lev_letters["ref_letters"] = "".join(ref_letters)

    violated_token_indices = {
        st.step_index for st in enc_obs.validation.trace if not st.is_valid
    }

    aligned_obs_y: List[int] = []
    aligned_ref_y: List[int] = []
    aligned_word_init: List[int] = []
    aligned_word_final: List[bool] = []
    pending_edits: List[Tuple[int, Dict[str, Any]]] = []
    error_breakdown: Dict[str, int] = {}

    for op_idx, op_item in enumerate(lev_tri["operations"]):
        obs_idx = op_item["obs_index"]
        ref_idx = op_item["ref_index"]
        obs_orig_idx, obs_tok = obs_non_space[obs_idx] if obs_idx is not None else (None, None)
        _, ref_tok = ref_non_space[ref_idx] if ref_idx is not None else (None, None)

        anchor_tok = obs_tok or ref_tok
        obs_y = obs_y_tri[obs_idx] if obs_idx is not None else None
        ref_y = ref_y_tri[ref_idx] if ref_idx is not None else None
        is_word_init = 1 if op_idx == 0 else 0
        is_word_final = bool(anchor_tok and anchor_tok.pos_in_word == anchor_tok.word_len - 1)

        aligned_obs_y.append(int(obs_y) if obs_y is not None else 0)
        aligned_ref_y.append(int(ref_y) if ref_y is not None else 0)
        aligned_word_init.append(is_word_init)
        aligned_word_final.append(is_word_final)

        if op_item["op"] == "MATCH":
            continue

        has_viol = bool(obs_orig_idx is not None and obs_orig_idx in violated_token_indices)
        err_cat = classify_tripolar_edit(
            obs_y_tri=obs_y,
            ref_y_tri=ref_y,
            char=(anchor_tok.char if anchor_tok else ""),
            is_word_final=is_word_final,
            has_fibo_violation=has_viol,
        )
        raw_obs_diac = (
            (raw_obs_non_space[obs_idx].diacritics or "")
            if (obs_idx is not None and obs_idx < len(raw_obs_non_space))
            else ""
        )
        is_sandhi_ctx = bool(obs_idx is not None and obs_idx in sandhi_break_obs_indices)
        dys_cat = map_edit_to_dyslexia_category(
            err_cat=err_cat,
            raw_obs_diacritics=raw_obs_diac,
            ref_y_tri=ref_y,
            obs_tok_sandhi=(obs_tok.sandhi_rule_applied if obs_tok is not None else None),
            ref_tok_sandhi=(ref_tok.sandhi_rule_applied if ref_tok is not None else None),
            is_sandhi_context=is_sandhi_ctx,
        )
        error_breakdown[err_cat] = error_breakdown.get(err_cat, 0) + 1

        obs_sp = TRIPOLAR_SPECS.get(obs_y) if obs_y is not None else None
        ref_sp = TRIPOLAR_SPECS.get(ref_y) if ref_y is not None else None

        pending_edits.append((
            op_idx,
            {
                "op": op_item["op"],
                "obs_pos": obs_idx,
                "ref_pos": ref_idx,
                "char": anchor_tok.char if anchor_tok else "",
                "word_index": anchor_tok.word_index if anchor_tok else None,
                "pos_in_word": anchor_tok.pos_in_word if anchor_tok else None,
                "is_word_final": is_word_final,
                "obs_y_tri": obs_y,
                "ref_y_tri": ref_y,
                "obs_code_M": obs_sp.tripolar_code if obs_sp else "∅",
                "ref_code_M": ref_sp.tripolar_code if ref_sp else "∅",
                "obs_symbol_B": obs_sp.binary_symbol if obs_sp else "∅",
                "ref_symbol_B": ref_sp.binary_symbol if ref_sp else "∅",
                "error_category": err_cat,
                "dyslexia_category": dys_cat,
                "raw_obs_diacritics": raw_obs_diac,
                "error_label": _localize_diag(ERROR_CATEGORY_LABELS, err_cat, lang_norm),
                "fibo_violation": has_viol,
            },
        ))

    emissions = build_analytical_crf_emissions(aligned_ref_y, is_word_final_flags=aligned_word_final)
    crf_severity = compute_crf_severity_index(
        emissions,
        aligned_obs_y,
        word_initial_mask=aligned_word_init,
        tau=4.0,
        use_fibo_mask=True,
    )

    edits: List[Dict[str, Any]] = []
    for op_idx, edit_obj in pending_edits:
        edit_obj["crf_delta_s_t"] = crf_severity["local_margins_delta_s"][op_idx]
        edit_obj["crf_severity_delta_t"] = crf_severity["local_severity_delta"][op_idx]
        edits.append(edit_obj)

    obs_violations = int(enc_obs.validation.violations_count)
    d_tri = int(lev_tri["distance"])
    d_bin = int(lev_bin["distance"])
    d_letters = int(lev_letters["distance"])

    if d_tri == 0 and d_bin == 0 and d_letters == 0 and obs_violations == 0:
        primary_diag = "MASTERY"
    elif not has_diacritics and not has_reference:
        primary_diag = "UNVOCALIZED_INPUT"
    elif obs_violations > 0:
        primary_diag = "PHONOTACTIC_00_VIOLATION"
    elif d_bin == 0 and d_tri > 0 and d_letters == 0:
        primary_diag = "MODAL_IRAB_ONLY"
    else:
        sandhi_cnt = error_breakdown.get("ERROR_SANDHI_ELISION", 0)
        syllabic_cnt = (
            error_breakdown.get("ERROR_SHADDA_GEMINATION", 0)
            + error_breakdown.get("ERROR_MADD_TANWIN", 0)
            + error_breakdown.get("ERROR_SUKUN_MOVEMENT", 0)
        )
        other_cnt = sum(error_breakdown.values()) - sandhi_cnt - syllabic_cnt
        if sandhi_cnt > 0 and sandhi_cnt >= syllabic_cnt and sandhi_cnt >= other_cnt and d_letters == 0:
            primary_diag = "SANDHI_ASSIMILATION_GAP"
        elif syllabic_cnt > 0 and syllabic_cnt >= other_cnt and d_letters == 0:
            primary_diag = "SYLLABIC_MADD_SHADDA_ERROR"
        else:
            primary_diag = "COMPOSITE_ERROR"

    scaffolding = _build_vocalization_scaffolding(
        lang=lang_norm,
        primary_diagnosis=primary_diag,
        edits=edits,
        error_breakdown=error_breakdown,
        obs_text=obs_clean,
        ref_text=enc_ref.vocalized_text,
        obs_ltr=enc_obs.validation.bit_sequence_ltr,
        ref_ltr=enc_ref.validation.bit_sequence_ltr,
        d_tri=d_tri,
        d_tri_norm=float(lev_tri["normalized_distance"]),
        d_bin=d_bin,
        d_letters=d_letters,
        crf_delta_s=float(crf_severity["delta_s"]),
        crf_delta_global=float(crf_severity["delta_global"]),
        obs_violations=obs_violations,
        has_diacritics=has_diacritics,
        has_reference=has_reference,
        ref_tokens=enc_ref.tokens,
        ref_sandhi_rules=enc_ref.sandhi_rules,
        obs_sandhi_rules=enc_obs.sandhi_rules,
    )

    return {
        "mode": "vocalization",
        "lang": lang_norm,
        "model_architecture": arch_norm,
        "architecture_spec": arch_spec,
        "observed_text": obs_clean,
        "reference_text": enc_ref.vocalized_text,
        "reference_source": "explicit" if has_reference else "fibotri_oracle",
        "has_diacritics": has_diacritics,
        "observed_validation": {
            "is_valid": enc_obs.validation.is_valid,
            "violations_count": obs_violations,
            "pvr_rate": enc_obs.validation.pvr_rate,
            "bit_sequence_ltr": enc_obs.validation.bit_sequence_ltr,
            "bit_sequence_rtl": enc_obs.validation.bit_sequence_rtl,
        },
        "reference_validation": {
            "is_valid": enc_ref.validation.is_valid,
            "violations_count": enc_ref.validation.violations_count,
            "pvr_rate": enc_ref.validation.pvr_rate,
            "bit_sequence_ltr": enc_ref.validation.bit_sequence_ltr,
            "bit_sequence_rtl": enc_ref.validation.bit_sequence_rtl,
        },
        "levenshtein_tripolar": lev_tri,
        "levenshtein_binary_rhythm": lev_bin,
        "levenshtein_letters": lev_letters,
        "levenshtein_surface_diacritics": lev_letters,
        "crf_severity": crf_severity,
        "crf_lambda_global": float(crf_severity["delta_s"]),
        "crf_lambda_norm": float(crf_severity["delta_global"]),
        "primary_diagnosis": primary_diag,
        "primary_diagnosis_label": _localize_diag(DIAGNOSIS_LABELS, primary_diag, lang_norm),
        "error_breakdown": error_breakdown,
        "edits": edits,
        "scaffolding": scaffolding,
    }


def _compute_hemistich_foot_spans_rtl(
    ref_bits_rtl: str,
    ref_tafail: List[Dict[str, Any]],
) -> List[Tuple[int, int, Dict[str, Any]]]:
    """
    Calcule les bornes [start, end) dans `ref_bits_rtl` pour chaque pied métrique
    ordonné de droite à gauche (foot_index 1 au bout droit, AROUD/DARB au bout gauche).
    """
    if not ref_bits_rtl or not ref_tafail:
        return []
    total_len = sum(len(str(f.get("valeur_rhythm", ""))) for f in ref_tafail)
    if total_len != len(ref_bits_rtl):
        return []

    spans: List[Tuple[int, int, Dict[str, Any]]] = []
    pos_right = len(ref_bits_rtl)
    for foot in ref_tafail:
        flen = len(str(foot.get("valeur_rhythm", "")))
        start = pos_right - flen
        spans.append((start, pos_right, foot))
        pos_right = start
    return spans


def _diagnose_single_hemistich_prosody(
    hemistich_res: Dict[str, Any],
    ref_bits_rtl: str,
    ref_tafail: List[Dict[str, Any]],
) -> Dict[str, Any]:
    obs_bits = str(hemistich_res.get("valeur_rhythm_rtl", "")).strip()
    target_bits = (ref_bits_rtl or obs_bits).strip()
    lev = levenshtein_alignment(obs_bits, target_bits)

    spans = _compute_hemistich_foot_spans_rtl(target_bits, ref_tafail)
    affected_tafail_map: Dict[int, Dict[str, Any]] = {}
    non_match_ops: List[Dict[str, Any]] = []

    last_ref_idx = max(0, len(target_bits) - 1)
    for op_item in lev["operations"]:
        if op_item["ref_index"] is not None:
            last_ref_idx = int(op_item["ref_index"])
        if op_item["op"] == "MATCH":
            continue

        mapped_foot = None
        if spans:
            ref_pos = int(op_item["ref_index"]) if op_item["ref_index"] is not None else last_ref_idx
            for start, end, foot in spans:
                if start <= ref_pos < end:
                    mapped_foot = foot
                    f_idx = int(foot.get("foot_index", 0))
                    if f_idx not in affected_tafail_map:
                        affected_tafail_map[f_idx] = {
                            "foot_index": f_idx,
                            "rhythm_code": foot.get("rhythm_code", ""),
                            "rhythm_nom_ar": foot.get("rhythm_nom_ar", ""),
                            "valeur_rhythm": foot.get("valeur_rhythm", ""),
                            "position_type": foot.get("position_type", ""),
                            "position_label_ar": foot.get("position_label_ar", ""),
                        }
                    break

        non_match_ops.append({
            **op_item,
            "affected_foot_index": mapped_foot.get("foot_index") if mapped_foot else None,
            "affected_foot_ar": mapped_foot.get("rhythm_nom_ar") if mapped_foot else None,
        })

    return {
        "observed_rhythm_rtl": obs_bits,
        "reference_rhythm_rtl": target_bits,
        "is_fibonacci_valid": bool(hemistich_res.get("is_fibonacci_valid", True)),
        "levenshtein": lev,
        "non_match_operations": non_match_ops,
        "affected_tafail": list(affected_tafail_map.values()),
    }


def diagnose_bayt_prosody_scaffolding(
    bayt_analysis: Dict[str, Any],
    lang: str = "fr",
) -> Dict[str, Any]:
    """
    Diagnostic différentiel prosodique ('Ilm al-'Arūḍ / Metarab) d'un Bayt complet
    en alignant les signatures RTL du Ṣadr et de l''Ajuz contre la référence la plus
    proche de `bahr_combine_bis` par distance de Levenshtein, puis scaffolding gradué.
    """
    lang_norm = normalize_lang(lang)
    bahr = bayt_analysis.get("bahr_identification", {}) or {}
    sadr_res = bayt_analysis.get("sadr", {}) or {}
    ajuz_res = bayt_analysis.get("ajuz", {}) or {}

    ref_p1 = str(bahr.get("nearest_reference_rhythm_part1") or sadr_res.get("valeur_rhythm_rtl") or "")
    ref_p2 = str(bahr.get("nearest_reference_rhythm_part2") or ajuz_res.get("valeur_rhythm_rtl") or "")

    ref_sadr_tafail = bahr.get("nearest_reference_tafail_part1") or bahr.get("sadr_tafail") or []
    ref_ajuz_tafail = bahr.get("nearest_reference_tafail_part2") or bahr.get("ajuz_tafail") or []

    sadr_diag = _diagnose_single_hemistich_prosody(sadr_res, ref_p1, ref_sadr_tafail)
    ajuz_diag = _diagnose_single_hemistich_prosody(ajuz_res, ref_p2, ref_ajuz_tafail)

    d1 = int(sadr_diag["levenshtein"]["distance"])
    d2 = int(ajuz_diag["levenshtein"]["distance"])
    total_dist = d1 + d2
    max_norm = max(
        float(sadr_diag["levenshtein"]["normalized_distance"]),
        float(ajuz_diag["levenshtein"]["normalized_distance"]),
    )
    has_fibo_viol = (not sadr_diag["is_fibonacci_valid"]) or (not ajuz_diag["is_fibonacci_valid"])

    if total_dist == 0 and not has_fibo_viol:
        primary_diag = "EXACT_METER_MATCH"
        rec_level = 0
        rec_mode = "MASTERY"
    elif has_fibo_viol:
        primary_diag = "PHONOTACTIC_VIOLATION"
        rec_level = 3
        rec_mode = "EXPLICIT_REMEDIATION"
    elif total_dist <= 2 and max_norm <= 0.12:
        primary_diag = "MINOR_ZIHAF_OR_VOCALIZATION_DRIFT"
        rec_level = 1 if total_dist == 1 else 2
        rec_mode = "METACOGNITIVE_HINT" if rec_level == 1 else "STRUCTURAL_GUIDANCE"
    else:
        primary_diag = "BROKEN_METER_KASR"
        rec_level = 3 if max_norm > 0.2 else 2
        rec_mode = "EXPLICIT_REMEDIATION" if rec_level == 3 else "STRUCTURAL_GUIDANCE"

    bahr_ar = str(bahr.get("bahr_nom_ar") or "")
    bahr_code = str(bahr.get("bahr_code") or "")
    affected_all = (
        [f"Ṣadr:{f['rhythm_nom_ar']}" for f in sadr_diag["affected_tafail"]]
        + [f"'Ajuz:{f['rhythm_nom_ar']}" for f in ajuz_diag["affected_tafail"]]
    )
    affected_str = ", ".join(affected_all) if affected_all else "—"

    if lang_norm == "en":
        l1 = (
            f"Meter {bahr_code} ({bahr_ar}) matches exactly (d_sadr=0, d_ajuz=0)."
            if rec_level == 0
            else f"Prosodic divergence detected (d_sadr={d1}, d_ajuz={d2}) around foot/feet: {affected_str}."
        )
        l2 = (
            f"Levenshtein RTL alignment vs nearest {bahr_code} signature: "
            f"Ṣadr obs='{sadr_diag['observed_rhythm_rtl']}' vs ref='{sadr_diag['reference_rhythm_rtl']}' (d={d1}); "
            f"'Ajuz obs='{ajuz_diag['observed_rhythm_rtl']}' vs ref='{ajuz_diag['reference_rhythm_rtl']}' (d={d2})."
        )
        l3 = (
            f"Target reference signatures for {bahr_code} ({bahr_ar}): Ṣadr='{ref_p1}', 'Ajuz='{ref_p2}'."
        )
    elif lang_norm == "ar":
        l1 = (
            f"الوزن العروضي مطابق تماماً لبحر {bahr_ar} ({bahr_code}) بمسافة 0."
            if rec_level == 0
            else f"رُصد تباين عروضي (d_sadr={d1}، d_ajuz={d2}) في التفعيلة/التفعيلات: {affected_str}."
        )
        l2 = (
            f"مواءمة ليفنشتاين (RTL) مع أقرب شطر في {bahr_code}: "
            f"الصدر '{sadr_diag['observed_rhythm_rtl']}' مقابل '{sadr_diag['reference_rhythm_rtl']}' (d={d1})؛ "
            f"العجز '{ajuz_diag['observed_rhythm_rtl']}' مقابل '{ajuz_diag['reference_rhythm_rtl']}' (d={d2})."
        )
        l3 = f"التوقيع المرجعي المستهدف لبحر {bahr_ar} ({bahr_code}): الصدر='{ref_p1}'، العجز='{ref_p2}'."
    else:
        l1 = (
            f"Le mètre {bahr_code} ({bahr_ar}) concorde exactement (d_ṣadr=0, d_'ajuz=0)."
            if rec_level == 0
            else f"Écart prosodique détecté (d_ṣadr={d1}, d_'ajuz={d2}) sur le(s) pied(s) : {affected_str}."
        )
        l2 = (
            f"Alignement Levenshtein RTL face à {bahr_code} : "
            f"Ṣadr obs='{sadr_diag['observed_rhythm_rtl']}' vs réf='{sadr_diag['reference_rhythm_rtl']}' (d={d1}) ; "
            f"'Ajuz obs='{ajuz_diag['observed_rhythm_rtl']}' vs réf='{ajuz_diag['reference_rhythm_rtl']}' (d={d2})."
        )
        l3 = f"Signatures cibles de {bahr_code} ({bahr_ar}) dans bahr_combine_bis : Ṣadr='{ref_p1}', 'Ajuz='{ref_p2}'."

    steps = [
        {"level": 1, "mode": "METACOGNITIVE_HINT", "title": SCAFFOLDING_LEVEL_TITLES[1][lang_norm], "message": l1},
        {"level": 2, "mode": "STRUCTURAL_GUIDANCE", "title": SCAFFOLDING_LEVEL_TITLES[2][lang_norm], "message": l2},
        {"level": 3, "mode": "EXPLICIT_REMEDIATION", "title": SCAFFOLDING_LEVEL_TITLES[3][lang_norm], "message": l3},
    ]

    sadr_voc = str(sadr_res.get("vocalized_text") or "")
    ajuz_voc = str(ajuz_res.get("vocalized_text") or "")
    tts_bayt_text = " ، ".join([p for p in (sadr_voc, ajuz_voc) if p])

    return {
        "mode": "bayt",
        "lang": lang_norm,
        "bahr_code": bahr_code,
        "bahr_nom_ar": bahr_ar,
        "primary_diagnosis": primary_diag,
        "primary_diagnosis_label": _localize_diag(DIAGNOSIS_LABELS, primary_diag, lang_norm),
        "total_levenshtein_distance": total_dist,
        "sadr": sadr_diag,
        "ajuz": ajuz_diag,
        "scaffolding": {
            "recommended_level": rec_level,
            "recommended_mode": rec_mode,
            "recommended_mode_id": LEVEL_TO_ADAPTIVE_MODE.get(rec_level, 2),
            "level_to_mode_mapping": {str(k): v for k, v in LEVEL_TO_ADAPTIVE_MODE.items()},
            "tts_disambiguated_text": tts_bayt_text,
            "recommended_title": SCAFFOLDING_LEVEL_TITLES[rec_level][lang_norm],
            "steps": steps,
        },
    }
