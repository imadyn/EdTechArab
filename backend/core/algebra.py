"""
Module Algébrique et Phonologique — FiboTri-Tachkil Studio (Multilingue FR/EN/AR)
=================================================================================
Implémentation formelle des travaux de référence :
1. Article 1 : "Rhythms of Arabic words and Fibonacci words" (Benkoudad, Azizi & El Amrani, 2021)
   - Alphabet source B = {a, b, c, d, e} + muet (phi) + <PAD>/<SPC>
   - Codage binaire X dans {0, 1, 01, 10, 010} (lu de droite à gauche selon la convention d'Al-Khalil)
   - Automate fini déterministe minimal à 3 états (q0, q1, q2) interdisant "00" (iltiqā' as-sākinayn)
     et imposant b0 = 1 en début de mot.
   - Règles de transformation contextuelle (Sandhi inter-mots Table 12 & Syllabe ultra-longue Éq. 20).

2. Article 2 : "From the Fibonacci Sequence to Tripolar Modal Logic" (Kharbach, Benkoudad & Kaddari, 2026)
   - Espace modal tripolaire Omega = (V, ->, (+)) avec V = {0, 1, 2, 3}
     0 : Sukūn (Repos/Frontière), 1 : Fatḥa (Expansion), 2 : Kasra (Intériorisation), 3 : Ḍamma (Synthèse)
   - Alphabet modal tripolaire M à 13 symboles + phi + <PAD>/<SPC> (Classes 0..14)
   - Opérateur de projection surjective pi : M -> B et V -> {0, 1}
   - Loi de récurrence tripolaire T_n = 9 T_{n-1} + 3 T_{n-2} (T_1 = 6, T_2 = 57).

Contrainte de dimensionnement cœur : N_max = 200 lettres arabes par segment.
"""

from __future__ import annotations
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from backend.core.i18n import (
    TRIPOLAR_CLASS_LABELS,
    format_sandhi_rule_i18n,
    normalize_lang,
)

MAX_LETTERS = 200

# ============================================================================
# 1. CONSTANTES UNICODE & ALPHABET ARABE (Table 3 - Article 1)
# ============================================================================

FATHATAN = "\u064b"  # ً
DAMMATAN = "\u064c"  # ٌ
KASRATAN = "\u064d"  # ٍ
FATHA    = "\u064e"  # َ
DAMMA    = "\u064f"  # ُ
KASRA    = "\u0650"  # ِ
SHADDA   = "\u0651"  # ّ
SUKUN    = "\u0652"  # ْ
DAGGER_ALIF = "\u0670"  # ٰ
TATWEEL  = "\u0640"  # ـ

ALL_DIACRITICS = {
    FATHATAN, DAMMATAN, KASRATAN,
    FATHA, DAMMA, KASRA,
    SHADDA, SUKUN, DAGGER_ALIF
}

ARABIC_LETTERS_LIST = [
    "<PAD>",  # 0 : Padding
    "<SPC>",  # 1 : Espace / frontière de mot
    "ء", "أ", "إ", "آ", "ؤ", "ئ", "ا", "ب", "ة", "ت", "ث", "ج", "ح", "خ",
    "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف", "ق",
    "ك", "ل", "م", "ن", "ه", "و", "ى", "ي", "<UNK>"
]

CHAR_TO_ID: Dict[str, int] = {ch: idx for idx, ch in enumerate(ARABIC_LETTERS_LIST)}
ID_TO_CHAR: Dict[int, str] = {idx: ch for idx, ch in enumerate(ARABIC_LETTERS_LIST)}
VOCAB_SIZE = len(ARABIC_LETTERS_LIST)

ARABIC_LETTER_SET = set(ARABIC_LETTERS_LIST[2:-1])

SUN_LETTERS = {"ت", "ث", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ل", "ن"}
MOON_LETTERS = {"ء", "أ", "إ", "آ", "ا", "ب", "ج", "ح", "خ", "ع", "غ", "ف", "ق", "ك", "م", "ه", "و", "ي"}
SOLAR_LETTERS = SUN_LETTERS
LUNAR_LETTERS = MOON_LETTERS
LONG_VOWEL_LETTERS = {"ا", "آ", "و", "ي", "ى"}


def strip_diacritics(text: str) -> str:
    return "".join(ch for ch in text if ch not in ALL_DIACRITICS and ch != TATWEEL)


# ============================================================================
# 2. DÉFINITION DES TABLES DE CLASSES BINAIRES (0..6) ET TRIPOLAIRES (0..14)
# ============================================================================

@dataclass(frozen=True)
class TripolarClassSpec:
    class_id: int
    tripolar_code: str
    binary_class_id: int
    binary_symbol: str
    binary_bits_rtl: str
    modal_pole: int
    geminated: int
    extension: int
    label_ar: str
    label_fr: str
    label_en: str
    label_ar_full: str
    color_hex: str
    unicode_diacritic: str


TRIPOLAR_SPECS: Dict[int, TripolarClassSpec] = {
    0: TripolarClassSpec(
        0, "<PAD>", 0, "<PAD>", "", -1, 0, 0,
        "فراغ",
        TRIPOLAR_CLASS_LABELS[0]["fr"],
        TRIPOLAR_CLASS_LABELS[0]["en"],
        TRIPOLAR_CLASS_LABELS[0]["ar"],
        "#94a3b8", ""
    ),
    1: TripolarClassSpec(
        1, "0", 1, "a", "0", 0, 0, 0,
        "سكون (0)",
        TRIPOLAR_CLASS_LABELS[1]["fr"],
        TRIPOLAR_CLASS_LABELS[1]["en"],
        TRIPOLAR_CLASS_LABELS[1]["ar"],
        "#64748b", SUKUN
    ),
    2: TripolarClassSpec(
        2, "1", 2, "b", "1", 1, 0, 0,
        "فتحة (1)",
        TRIPOLAR_CLASS_LABELS[2]["fr"],
        TRIPOLAR_CLASS_LABELS[2]["en"],
        TRIPOLAR_CLASS_LABELS[2]["ar"],
        "#10b981", FATHA
    ),
    3: TripolarClassSpec(
        3, "2", 2, "b", "1", 2, 0, 0,
        "كسرة (2)",
        TRIPOLAR_CLASS_LABELS[3]["fr"],
        TRIPOLAR_CLASS_LABELS[3]["en"],
        TRIPOLAR_CLASS_LABELS[3]["ar"],
        "#3b82f6", KASRA
    ),
    4: TripolarClassSpec(
        4, "3", 2, "b", "1", 3, 0, 0,
        "ضمة (3)",
        TRIPOLAR_CLASS_LABELS[4]["fr"],
        TRIPOLAR_CLASS_LABELS[4]["en"],
        TRIPOLAR_CLASS_LABELS[4]["ar"],
        "#f59e0b", DAMMA
    ),
    5: TripolarClassSpec(
        5, "01", 3, "c", "01", 1, 0, 1,
        "مد/تنوين فتح (01)",
        TRIPOLAR_CLASS_LABELS[5]["fr"],
        TRIPOLAR_CLASS_LABELS[5]["en"],
        TRIPOLAR_CLASS_LABELS[5]["ar"],
        "#059669", FATHATAN
    ),
    6: TripolarClassSpec(
        6, "02", 3, "c", "01", 2, 0, 1,
        "مد/تنوين كسر (02)",
        TRIPOLAR_CLASS_LABELS[6]["fr"],
        TRIPOLAR_CLASS_LABELS[6]["en"],
        TRIPOLAR_CLASS_LABELS[6]["ar"],
        "#2563eb", KASRATAN
    ),
    7: TripolarClassSpec(
        7, "03", 3, "c", "01", 3, 0, 1,
        "مد/تنوين ضم (03)",
        TRIPOLAR_CLASS_LABELS[7]["fr"],
        TRIPOLAR_CLASS_LABELS[7]["en"],
        TRIPOLAR_CLASS_LABELS[7]["ar"],
        "#d97706", DAMMATAN
    ),
    8: TripolarClassSpec(
        8, "10", 4, "d", "10", 1, 1, 0,
        "شدة وفتحة (10)",
        TRIPOLAR_CLASS_LABELS[8]["fr"],
        TRIPOLAR_CLASS_LABELS[8]["en"],
        TRIPOLAR_CLASS_LABELS[8]["ar"],
        "#34d399", SHADDA + FATHA
    ),
    9: TripolarClassSpec(
        9, "20", 4, "d", "10", 2, 1, 0,
        "شدة وكسرة (20)",
        TRIPOLAR_CLASS_LABELS[9]["fr"],
        TRIPOLAR_CLASS_LABELS[9]["en"],
        TRIPOLAR_CLASS_LABELS[9]["ar"],
        "#60a5fa", SHADDA + KASRA
    ),
    10: TripolarClassSpec(
        10, "30", 4, "d", "10", 3, 1, 0,
        "شدة وضمة (30)",
        TRIPOLAR_CLASS_LABELS[10]["fr"],
        TRIPOLAR_CLASS_LABELS[10]["en"],
        TRIPOLAR_CLASS_LABELS[10]["ar"],
        "#fbbf24", SHADDA + DAMMA
    ),
    11: TripolarClassSpec(
        11, "010", 5, "e", "010", 1, 1, 1,
        "شدة ومد/تنوين فتح (010)",
        TRIPOLAR_CLASS_LABELS[11]["fr"],
        TRIPOLAR_CLASS_LABELS[11]["en"],
        TRIPOLAR_CLASS_LABELS[11]["ar"],
        "#047857", SHADDA + FATHATAN
    ),
    12: TripolarClassSpec(
        12, "020", 5, "e", "010", 2, 1, 1,
        "شدة ومد/تنوين كسر (020)",
        TRIPOLAR_CLASS_LABELS[12]["fr"],
        TRIPOLAR_CLASS_LABELS[12]["en"],
        TRIPOLAR_CLASS_LABELS[12]["ar"],
        "#1d4ed8", SHADDA + KASRATAN
    ),
    13: TripolarClassSpec(
        13, "030", 5, "e", "010", 3, 1, 1,
        "شدة ومد/تنوين ضم (030)",
        TRIPOLAR_CLASS_LABELS[13]["fr"],
        TRIPOLAR_CLASS_LABELS[13]["en"],
        TRIPOLAR_CLASS_LABELS[13]["ar"],
        "#b45309", SHADDA + DAMMATAN
    ),
    14: TripolarClassSpec(
        14, "φ", 6, "φ", "", -1, 0, 0,
        "حرف صامت (φ)",
        TRIPOLAR_CLASS_LABELS[14]["fr"],
        TRIPOLAR_CLASS_LABELS[14]["en"],
        TRIPOLAR_CLASS_LABELS[14]["ar"],
        "#a855f7", ""
    ),
}

BINARY_SPECS = {
    0: {"symbol": "<PAD>", "bits_rtl": "",    "desc": "Padding / Space"},
    1: {"symbol": "a",     "bits_rtl": "0",   "desc": "Sukūn (Silence 0)"},
    2: {"symbol": "b",     "bits_rtl": "1",   "desc": "Short Vowel (Movement 1)"},
    3: {"symbol": "c",     "bits_rtl": "01",  "desc": "Madd or Tanwīn (01)"},
    4: {"symbol": "d",     "bits_rtl": "10",  "desc": "Shadda + Short Vowel (10)"},
    5: {"symbol": "e",     "bits_rtl": "010", "desc": "Shadda + Madd/Tanwīn (010)"},
    6: {"symbol": "φ",     "bits_rtl": "",    "desc": "Silent Elided Letter (φ)"},
}


# ============================================================================
# 3. OPÉRATEUR DE PROJECTION SURJECTIVE π & SUITES RÉCURRENTES (Articles 1 & 2)
# ============================================================================

def pi_project_tripolar_to_binary(y_tri: int) -> int:
    return TRIPOLAR_SPECS.get(y_tri, TRIPOLAR_SPECS[0]).binary_class_id


def pi_project_pole_to_bit(pole_v: int) -> int:
    return 0 if pole_v <= 0 else 1


def compute_combinatorial_sequences(max_n: int = 10) -> List[Dict[str, int]]:
    results = []
    u_vals: Dict[int, int] = {1: 2, 2: 7}
    r_vals: Dict[int, int] = {1: 2, 2: 5, 3: 11}
    t_vals: Dict[int, int] = {1: 6, 2: 57}

    for n in range(1, max_n + 1):
        if n >= 3:
            u_vals[n] = 3 * u_vals[n - 1] + u_vals[n - 2]
            t_vals[n] = 9 * t_vals[n - 1] + 3 * t_vals[n - 2]
        if n >= 4:
            r_vals[n] = 3 * r_vals[n - 1] - r_vals[n - 2] - 2 * r_vals[n - 3]

        naive = 13 ** n
        reduction_pct = round((1.0 - (t_vals[n] / naive)) * 100.0, 2) if naive > 0 else 0.0
        results.append({
            "n": n,
            "u_n_alphabet_B": u_vals[n],
            "R_n_unique_binary": r_vals[n],
            "T_n_tripolar_modal": t_vals[n],
            "naive_13_pow_n": naive,
            "space_reduction_percent": reduction_pct,
        })
    return results


# ============================================================================
# 4. AUTOMATE FINI DÉTERMINISTE MINIMAL D'AL-KHALIL (3 ÉTATS q0, q1, q2)
# ============================================================================

@dataclass
class AutomatonTraceStep:
    step_index: int
    letter: str
    tripolar_class: int
    tripolar_code: str
    binary_symbol: str
    bits_rtl: str
    state_before: str
    state_after: str
    is_valid: bool
    violation_reason: Optional[str] = None


@dataclass
class FibonacciValidationReport:
    is_valid: bool
    active_letter_count: int
    binary_length_l: int
    hamming_weight: int
    bit_sequence_rtl: str
    bit_sequence_ltr: str
    bounds_length_satisfied: bool
    bounds_weight_satisfied: bool
    starts_with_one: bool
    no_double_zeros: bool
    violations_count: int
    pvr_rate: float
    trace: List[AutomatonTraceStep] = field(default_factory=list)


def validate_with_fibonacci_automaton(
    letters: List[str],
    y_tri_seq: List[int]
) -> FibonacciValidationReport:
    state = "q0"
    trace: List[AutomatonTraceStep] = []
    bits_from_right_to_left: List[str] = []
    active_letters = 0
    violations = 0

    for idx, (ch, y_tri) in enumerate(zip(letters, y_tri_seq)):
        spec = TRIPOLAR_SPECS.get(y_tri, TRIPOLAR_SPECS[0])
        b_sym = spec.binary_symbol
        bits_rtl = spec.binary_bits_rtl

        if y_tri == 0 or ch in ("<PAD>", "<SPC>", " "):
            continue

        if y_tri == 14 or b_sym == "φ":
            trace.append(AutomatonTraceStep(
                step_index=idx,
                letter=ch,
                tripolar_class=y_tri,
                tripolar_code="φ",
                binary_symbol="φ",
                bits_rtl="",
                state_before=state,
                state_after=state,
                is_valid=True,
                violation_reason=None
            ))
            continue

        active_letters += 1
        state_before = state
        step_valid = True
        reason = None

        if state == "q0":
            if b_sym == "b":
                state = "q1"
            elif b_sym == "c":
                state = "q2"
            else:
                step_valid = False
                violations += 1
                reason = f"Invalid initialization on '{ch}' ({b_sym}={bits_rtl}): must start with movement (1)."
                state = "q1" if b_sym in ("b", "d") else "q2"

        elif state == "q1":
            if b_sym in ("b", "d"):
                state = "q1"
            elif b_sym in ("a", "c", "e"):
                state = "q2"

        elif state == "q2":
            if b_sym == "b":
                state = "q1"
            elif b_sym == "c":
                state = "q2"
            else:
                step_valid = False
                violations += 1
                reason = f"Iltiqā' as-Sākinayn (00) violation on '{ch}' ({b_sym}={bits_rtl}) after state q2."
                state = "q1" if b_sym in ("b", "d") else "q2"

        bits_from_right_to_left.append(bits_rtl)

        trace.append(AutomatonTraceStep(
            step_index=idx,
            letter=ch,
            tripolar_class=y_tri,
            tripolar_code=spec.tripolar_code,
            binary_symbol=b_sym,
            bits_rtl=bits_rtl,
            state_before=state_before,
            state_after=state,
            is_valid=step_valid,
            violation_reason=reason
        ))

    full_rtl_str = "".join(reversed(bits_from_right_to_left))
    chronological_bits = "".join(bits_rtl[::-1] for bits_rtl in bits_from_right_to_left)

    l_len = len(chronological_bits)
    hamming_w = chronological_bits.count("1")
    n_count = active_letters

    if n_count > 0:
        bounds_l = (n_count <= l_len <= 2 * n_count)
        bounds_w = (math.ceil(n_count / 2.0) <= hamming_w <= n_count)
        starts_one = chronological_bits.startswith("1")
        no_00 = ("00" not in chronological_bits)
        pvr = round((violations / n_count) * 100.0, 2)
    else:
        bounds_l = True
        bounds_w = True
        starts_one = True
        no_00 = True
        pvr = 0.0

    is_valid = (violations == 0) and starts_one and no_00

    return FibonacciValidationReport(
        is_valid=is_valid,
        active_letter_count=n_count,
        binary_length_l=l_len,
        hamming_weight=hamming_w,
        bit_sequence_rtl=full_rtl_str,
        bit_sequence_ltr=chronological_bits,
        bounds_length_satisfied=bounds_l,
        bounds_weight_satisfied=bounds_w,
        starts_with_one=starts_one,
        no_double_zeros=no_00,
        violations_count=violations,
        pvr_rate=pvr,
        trace=trace
    )


# ============================================================================
# 5. PIPELINE DE NORMALISATION, SEGMENTATION (<= 200 LETTRES) & TRANSDUCTION
# ============================================================================

def clean_and_normalize_arabic(text: str) -> str:
    if not text:
        return ""
    text = text.replace(TATWEEL, "")
    vowels_pattern = f"([{FATHA}{DAMMA}{KASRA}{FATHATAN}{DAMMATAN}{KASRATAN}])({SHADDA})"
    text = re.sub(vowels_pattern, r"\2\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_arabic_letters(text: str) -> int:
    return sum(1 for ch in text if ch in ARABIC_LETTER_SET)


def segment_text_max_200(text: str, max_letters: int = MAX_LETTERS) -> List[str]:
    text = clean_and_normalize_arabic(text)
    if count_arabic_letters(text) <= max_letters:
        return [text] if text else []

    clauses = re.split(r"([.،؛!\?\n]+)", text)
    merged_clauses: List[str] = []
    buf = ""
    for part in clauses:
        if re.match(r"^[.،؛!\?\n]+$", part):
            buf += part
            merged_clauses.append(buf.strip())
            buf = ""
        else:
            if buf:
                merged_clauses.append(buf.strip())
            buf = part
    if buf.strip():
        merged_clauses.append(buf.strip())

    segments: List[str] = []
    current_words: List[str] = []
    current_count = 0

    for clause in merged_clauses:
        words = clause.split(" ")
        for w in words:
            if not w:
                continue
            w_letters = count_arabic_letters(w)
            if current_count + w_letters <= max_letters:
                current_words.append(w)
                current_count += w_letters
            else:
                if current_words:
                    segments.append(" ".join(current_words))
                if w_letters > max_letters:
                    sub_buf = []
                    sub_cnt = 0
                    for ch in w:
                        if ch in ARABIC_LETTER_SET:
                            if sub_cnt == max_letters:
                                segments.append("".join(sub_buf))
                                sub_buf = []
                                sub_cnt = 0
                            sub_cnt += 1
                        sub_buf.append(ch)
                    current_words = ["".join(sub_buf)] if sub_buf else []
                    current_count = sub_cnt
                else:
                    current_words = [w]
                    current_count = w_letters

    if current_words:
        segments.append(" ".join(current_words))

    return segments


@dataclass
class LetterToken:
    char: str
    char_id: int
    diacritics: str
    word_index: int
    pos_in_word: int
    word_len: int
    is_space: bool = False
    y_tri: int = 0
    y_bin: int = 0
    sandhi_rule_applied: Optional[str] = None


def parse_vocalized_text_to_tokens(text: str) -> List[LetterToken]:
    text = clean_and_normalize_arabic(text)
    raw_items: List[Tuple[str, str]] = []

    for ch in text:
        if ch in ALL_DIACRITICS:
            if raw_items and raw_items[-1][0] != " ":
                prev_ch, prev_diac = raw_items[-1]
                raw_items[-1] = (prev_ch, prev_diac + ch)
        elif ch == " ":
            if not raw_items or raw_items[-1][0] != " ":
                raw_items.append((" ", ""))
        elif ch in ARABIC_LETTER_SET:
            raw_items.append((ch, ""))
        else:
            continue

    tokens: List[LetterToken] = []
    words: List[List[Tuple[str, str]]] = []
    cur_word: List[Tuple[str, str]] = []
    for ch, diac in raw_items:
        if ch == " ":
            if cur_word:
                words.append(cur_word)
                cur_word = []
        else:
            cur_word.append((ch, diac))
    if cur_word:
        words.append(cur_word)

    for w_idx, w_letters in enumerate(words):
        w_len = len(w_letters)
        for pos, (ch, diac) in enumerate(w_letters):
            cid = CHAR_TO_ID.get(ch, CHAR_TO_ID["<UNK>"])
            tokens.append(LetterToken(
                char=ch,
                char_id=cid,
                diacritics=diac,
                word_index=w_idx,
                pos_in_word=pos,
                word_len=w_len,
                is_space=False
            ))
        if w_idx < len(words) - 1:
            tokens.append(LetterToken(
                char="<SPC>",
                char_id=CHAR_TO_ID["<SPC>"],
                diacritics="",
                word_index=w_idx,
                pos_in_word=-1,
                word_len=0,
                is_space=True
            ))

    return tokens


def _classify_single_letter_diacritics(
    ch: str,
    diac: str,
    next_ch: Optional[str],
    next_diac: Optional[str]
) -> Tuple[int, bool]:
    has_shadda = SHADDA in diac
    has_fathatan = FATHATAN in diac
    has_dammatan = DAMMATAN in diac
    has_kasratan = KASRATAN in diac
    has_fatha = (FATHA in diac) or (DAGGER_ALIF in diac)
    has_damma = DAMMA in diac
    has_kasra = KASRA in diac
    has_sukun = SUKUN in diac

    next_is_bare_madd = False
    if next_ch in LONG_VOWEL_LETTERS and (not next_diac or next_diac == SUKUN):
        if has_fatha and next_ch in ("ا", "ى", "آ"):
            next_is_bare_madd = True
        elif has_kasra and next_ch in ("ي", "ى"):
            next_is_bare_madd = True
        elif has_damma and next_ch == "و":
            next_is_bare_madd = True

    if ch == "آ":
        return (11 if has_shadda else 5), False

    if has_shadda:
        if has_fathatan or (has_fatha and next_is_bare_madd):
            return 11, next_is_bare_madd
        if has_kasratan or (has_kasra and next_is_bare_madd):
            return 12, next_is_bare_madd
        if has_dammatan or (has_damma and next_is_bare_madd):
            return 13, next_is_bare_madd
        if has_fatha:
            return 8, False
        if has_kasra:
            return 9, False
        if has_damma:
            return 10, False
        return 8, False

    if has_fathatan or (has_fatha and next_is_bare_madd):
        return 5, next_is_bare_madd
    if has_kasratan or (has_kasra and next_is_bare_madd):
        return 6, next_is_bare_madd
    if has_dammatan or (has_damma and next_is_bare_madd):
        return 7, next_is_bare_madd

    if has_fatha:
        return 2, False
    if has_kasra:
        return 3, False
    if has_damma:
        return 4, False

    if has_sukun:
        return 1, False

    return 1, False


def apply_contextual_transduction_rules(
    tokens: List[LetterToken],
    apply_sandhi: bool = True,
    lang: str = "fr"
) -> Tuple[List[LetterToken], List[Dict[str, str]]]:
    """
    Automate de Transduction Contextuelle (Table 12 & Équation 20 de l'Article 1)
    avec génération des règles activées en Français, Anglais et Arabe.
    """
    lang_norm = normalize_lang(lang)
    activated_rules: List[Dict[str, str]] = []
    letter_indices = [i for i, tok in enumerate(tokens) if not tok.is_space]

    def _add_rule(r_key: str, w_idx: str, ch1: str = "", ch2: str = "", cls_val: str = "") -> None:
        r_obj = format_sandhi_rule_i18n(r_key, w_idx, ch1, ch2, cls_val)
        r_obj["rule"] = r_obj[f"rule_{lang_norm}"]
        r_obj["description"] = r_obj[f"description_{lang_norm}"]
        activated_rules.append(r_obj)

    skip_as_madd_carrier = set()
    for idx_pos, tok_idx in enumerate(letter_indices):
        tok = tokens[tok_idx]
        if tok_idx in skip_as_madd_carrier:
            tok.y_tri = 14
            tok.y_bin = 6
            tok.sandhi_rule_applied = "Madd (Kitāba 'Arūḍiyya)"
            continue

        next_ch, next_diac, next_tok_idx = None, None, None
        if idx_pos + 1 < len(letter_indices):
            cand_idx = letter_indices[idx_pos + 1]
            if tokens[cand_idx].word_index == tok.word_index:
                next_ch = tokens[cand_idx].char
                next_diac = tokens[cand_idx].diacritics
                next_tok_idx = cand_idx

        if tok.char == "ا" and tok.pos_in_word == tok.word_len - 1 and idx_pos > 0:
            prev_tok = tokens[letter_indices[idx_pos - 1]]
            if prev_tok.char == "و" and prev_tok.word_index == tok.word_index:
                tok.y_tri = 14
                tok.y_bin = 6
                tok.sandhi_rule_applied = "Alif al-Wiqāya (φ)"
                _add_rule("alif_wiqaya", str(tok.word_index))
                continue

        if next_ch == "ا" and FATHATAN in (tok.diacritics + (next_diac or "")):
            has_sh = SHADDA in tok.diacritics
            tok.y_tri = 11 if has_sh else 5
            tok.y_bin = pi_project_tripolar_to_binary(tok.y_tri)
            if next_tok_idx is not None:
                skip_as_madd_carrier.add(next_tok_idx)
            continue

        y_tri, consumed_next = _classify_single_letter_diacritics(
            tok.char, tok.diacritics, next_ch, next_diac
        )
        tok.y_tri = y_tri
        tok.y_bin = pi_project_tripolar_to_binary(y_tri)
        if consumed_next and next_tok_idx is not None:
            skip_as_madd_carrier.add(next_tok_idx)

    # Règle Solaire / Lunaire sur chaque mot commençant par ال
    words_map: Dict[int, List[int]] = {}
    for tok_idx in letter_indices:
        words_map.setdefault(tokens[tok_idx].word_index, []).append(tok_idx)

    for w_idx, w_tok_indices in words_map.items():
        if len(w_tok_indices) >= 3:
            t0 = tokens[w_tok_indices[0]]
            t1 = tokens[w_tok_indices[1]]
            t2 = tokens[w_tok_indices[2]]
            if t0.char in ("ا", "أ", "إ") and t1.char == "ل":
                if w_idx == 0 and t0.y_tri == 1:
                    t0.y_tri = 2
                    t0.y_bin = 2
                if t2.char in SUN_LETTERS:
                    t1.y_tri = 14
                    t1.y_bin = 6
                    t1.sandhi_rule_applied = "Lām Solaire (φ=14)"
                    if t2.y_tri in (1, 2):
                        t2.y_tri = 8
                    elif t2.y_tri == 3:
                        t2.y_tri = 9
                    elif t2.y_tri == 4:
                        t2.y_tri = 10
                    elif t2.y_tri == 5:
                        t2.y_tri = 11
                    elif t2.y_tri == 6:
                        t2.y_tri = 12
                    elif t2.y_tri == 7:
                        t2.y_tri = 13
                    t2.y_bin = pi_project_tripolar_to_binary(t2.y_tri)
                    _add_rule("solar", str(w_idx), ch1=t2.char, cls_val=str(t2.y_tri))
                elif t2.char in MOON_LETTERS:
                    t1.y_tri = 1
                    t1.y_bin = 1
                    t1.sandhi_rule_applied = "Lām Lunaire (0)"
                    if t2.y_tri == 1:
                        t2.y_tri = 2
                        t2.y_bin = 2
                    _add_rule("lunar", str(w_idx), ch1=t2.char)

        # Cas où le mot commence par un préfixe monoconsonantique (وَ / فَ / بِ / كَ) attaché à الـ
        if len(w_tok_indices) >= 4:
            p0 = tokens[w_tok_indices[0]]
            t0 = tokens[w_tok_indices[1]]
            t1 = tokens[w_tok_indices[2]]
            t2 = tokens[w_tok_indices[3]]
            if p0.char in ("و", "ف", "ب", "ك") and t0.char in ("ا", "أ", "إ") and t1.char == "ل":
                # p0 conserve sa voyelle brève (et ne forme pas un Madd avec la hamzat al-waṣl)
                if p0.y_tri == 5:
                    p0.y_tri = 2
                elif p0.y_tri == 6:
                    p0.y_tri = 3
                elif p0.y_tri == 7:
                    p0.y_tri = 4
                elif p0.y_tri == 1:
                    p0.y_tri = 3 if p0.char == "ب" else 2
                p0.y_bin = pi_project_tripolar_to_binary(p0.y_tri)

                # La hamzat al-waṣl après préfixe est élidée (φ = 14)
                t0.y_tri = 14
                t0.y_bin = 6
                t0.sandhi_rule_applied = "Hamzat al-Waṣl après préfixe (φ=14)"

                if t2.char in SUN_LETTERS:
                    t1.y_tri = 14
                    t1.y_bin = 6
                    t1.sandhi_rule_applied = "Lām Solaire (φ=14)"
                    if t2.y_tri in (1, 2):
                        t2.y_tri = 8
                    elif t2.y_tri == 3:
                        t2.y_tri = 9
                    elif t2.y_tri == 4:
                        t2.y_tri = 10
                    elif t2.y_tri == 5:
                        t2.y_tri = 11
                    elif t2.y_tri == 6:
                        t2.y_tri = 12
                    elif t2.y_tri == 7:
                        t2.y_tri = 13
                    t2.y_bin = pi_project_tripolar_to_binary(t2.y_tri)
                    _add_rule("solar", str(w_idx), ch1=t2.char, cls_val=str(t2.y_tri))
                elif t2.char in MOON_LETTERS:
                    t1.y_tri = 1
                    t1.y_bin = 1
                    t1.sandhi_rule_applied = "Lām Lunaire (0)"
                    if t2.y_tri == 1:
                        t2.y_tri = 2
                        t2.y_bin = 2
                    _add_rule("lunar", str(w_idx), ch1=t2.char)

    # Règle des 3 Cas de Liaison (Sandhi / Hamzat al-waṣl — Table 12 Article 1)
    if apply_sandhi and len(words_map) > 1:
        sorted_w_ids = sorted(words_map.keys())
        for k in range(len(sorted_w_ids) - 1):
            w1_indices = words_map[sorted_w_ids[k]]
            w2_indices = words_map[sorted_w_ids[k + 1]]
            if not w1_indices or not w2_indices:
                continue

            first_w2 = tokens[w2_indices[0]]
            is_hamzat_wasl = (
                first_w2.char == "ا"
                and (
                    (len(w2_indices) >= 2 and tokens[w2_indices[1]].char == "ل")
                    or first_w2.diacritics == ""
                )
            )
            if not is_hamzat_wasl:
                continue

            first_w2.y_tri = 14
            first_w2.y_bin = 6
            first_w2.sandhi_rule_applied = "Hamzat al-waṣl (φ, Table 12)"

            last_w1 = tokens[w1_indices[-1]]
            prev_w1 = tokens[w1_indices[-2]] if len(w1_indices) >= 2 else None
            w_pair_str = f"{sorted_w_ids[k]}->{sorted_w_ids[k+1]}"

            if last_w1.char in LONG_VOWEL_LETTERS and (last_w1.y_tri in (1, 14) or (prev_w1 and prev_w1.y_tri in (5, 6, 7, 11, 12, 13))):
                last_w1.y_tri = 14
                last_w1.y_bin = 6
                last_w1.sandhi_rule_applied = "Sandhi Case 2 (Table 12)"
                if prev_w1 is not None:
                    reduction_map = {5: 2, 6: 3, 7: 4, 11: 8, 12: 9, 13: 10}
                    if prev_w1.y_tri in reduction_map:
                        prev_w1.y_tri = reduction_map[prev_w1.y_tri]
                        prev_w1.y_bin = pi_project_tripolar_to_binary(prev_w1.y_tri)
                _add_rule("sandhi_case_2", w_pair_str, ch1=last_w1.char)

            elif last_w1.char in LONG_VOWEL_LETTERS and last_w1.y_tri in (2, 3, 4, 8, 9, 10):
                _add_rule("sandhi_case_3", w_pair_str, ch1=last_w1.char)

            else:
                if last_w1.y_tri == 1:
                    last_w1.y_tri = 2 if (len(w1_indices) == 2 and tokens[w1_indices[0]].char == "م" and last_w1.char == "ن") else 3
                    last_w1.y_bin = pi_project_tripolar_to_binary(last_w1.y_tri)
                    last_w1.sandhi_rule_applied = "Sandhi Case 1 (Table 12)"
                _add_rule("sandhi_case_1", w_pair_str, ch1=last_w1.char)

    # Syllabe Ultra-Longue (Équation 20 de l'Article 1)
    for idx_pos in range(1, len(letter_indices) - 1):
        curr_idx = letter_indices[idx_pos]
        prev_idx = letter_indices[idx_pos - 1]
        next_idx = letter_indices[idx_pos + 1]

        t_prev = tokens[prev_idx]
        t_curr = tokens[curr_idx]
        t_next = tokens[next_idx]

        if (
            t_curr.word_index == t_prev.word_index == t_next.word_index
            and t_curr.char == "ا"
            and t_next.y_tri in (8, 9, 10, 11, 12, 13)
        ):
            if t_prev.y_tri in (8, 9, 10, 11, 12, 13):
                t_prev.y_tri = 11
            else:
                t_prev.y_tri = 5
            t_prev.y_bin = pi_project_tripolar_to_binary(t_prev.y_tri)

            t_curr.y_tri = 2
            t_curr.y_bin = 2
            t_curr.sandhi_rule_applied = "Éq. 20 (Madd + Chadda)"
            _add_rule("equation_20", str(t_curr.word_index), ch1=t_curr.char, ch2=t_next.char, cls_val=t_prev.char)

    return tokens, activated_rules


# ============================================================================
# 6. EXTRACTION DES TENSEURS DE DIMENSION FIXE N = 200 (X, E_phon, Y_bin, Y_tri)
# ============================================================================

def compute_phonological_features_8d(tok: LetterToken) -> List[float]:
    if tok.is_space or tok.char in ("<PAD>", "<SPC>"):
        return [0.0] * 8

    ch = tok.char
    is_lv = 1.0 if ch in LONG_VOWEL_LETTERS else 0.0
    is_cons = 1.0 if (ch in ARABIC_LETTER_SET and ch not in LONG_VOWEL_LETTERS) else 0.0
    is_sun = 1.0 if ch in SUN_LETTERS else 0.0
    is_moon = 1.0 if ch in MOON_LETTERS else 0.0
    is_init = 1.0 if tok.pos_in_word == 0 else 0.0
    is_final = 1.0 if tok.pos_in_word == tok.word_len - 1 else 0.0
    is_med = 1.0 if (0 < tok.pos_in_word < tok.word_len - 1) else 0.0
    is_morph = 1.0 if ch in {"ء", "أ", "إ", "آ", "ؤ", "ئ", "ة"} else 0.0

    return [is_cons, is_lv, is_sun, is_moon, is_init, is_med, is_final, is_morph]


@dataclass
class EncodedTensorSample200:
    raw_unvocalized_text: str
    vocalized_text: str
    letter_count: int
    char_ids_200: List[int]
    phon_feats_200: List[List[float]]
    y_bin_200: List[int]
    y_tri_200: List[int]
    tokens: List[LetterToken]
    sandhi_rules: List[Dict[str, str]]
    validation: FibonacciValidationReport


def encode_text_to_tensors_200(
    text: str,
    apply_sandhi: bool = True,
    lang: str = "fr"
) -> EncodedTensorSample200:
    segments = segment_text_max_200(text, max_letters=MAX_LETTERS)
    primary_segment = segments[0] if segments else ""

    tokens = parse_vocalized_text_to_tokens(primary_segment)
    tokens, sandhi_rules = apply_contextual_transduction_rules(
        tokens, apply_sandhi=apply_sandhi, lang=lang
    )

    tokens_bounded = tokens[:MAX_LETTERS]

    char_ids_200: List[int] = []
    phon_feats_200: List[List[float]] = []
    y_bin_200: List[int] = []
    y_tri_200: List[int] = []

    active_chars: List[str] = []
    active_y_tri: List[int] = []

    for tok in tokens_bounded:
        char_ids_200.append(tok.char_id)
        phon_feats_200.append(compute_phonological_features_8d(tok))
        y_bin_200.append(tok.y_bin)
        y_tri_200.append(tok.y_tri)
        active_chars.append(tok.char)
        active_y_tri.append(tok.y_tri)

    pad_len = MAX_LETTERS - len(tokens_bounded)
    for _ in range(pad_len):
        char_ids_200.append(0)
        phon_feats_200.append([0.0] * 8)
        y_bin_200.append(0)
        y_tri_200.append(0)

    unvocalized_str = "".join(" " if t.is_space else t.char for t in tokens_bounded)
    vocalized_str = reconstruct_vocalized_text(tokens_bounded)
    letter_cnt = sum(1 for t in tokens_bounded if not t.is_space)

    validation = validate_with_fibonacci_automaton(active_chars, active_y_tri)

    return EncodedTensorSample200(
        raw_unvocalized_text=unvocalized_str,
        vocalized_text=vocalized_str,
        letter_count=letter_cnt,
        char_ids_200=char_ids_200,
        phon_feats_200=phon_feats_200,
        y_bin_200=y_bin_200,
        y_tri_200=y_tri_200,
        tokens=tokens_bounded,
        sandhi_rules=sandhi_rules,
        validation=validation
    )


def reconstruct_vocalized_text(tokens: List[LetterToken]) -> str:
    out: List[str] = []
    n_tok = len(tokens)
    for i, tok in enumerate(tokens):
        if tok.is_space or tok.char == "<SPC>":
            out.append(" ")
            continue
        if tok.char == "<PAD>":
            continue

        next_char = tokens[i + 1].char if (i + 1 < n_tok and not tokens[i + 1].is_space) else None
        y = tok.y_tri

        if ch := tok.char:
            if ch == "آ":
                out.append("آ")
                continue

            if ch == "ا" and tok.sandhi_rule_applied and "Éq. 20" in tok.sandhi_rule_applied:
                out.append(ch)
                continue

            if y == 14:
                out.append(ch)
            elif y == 1:
                out.append(ch + SUKUN)
            elif y == 2:
                if ch == "ا" and tok.pos_in_word == 0 and next_char == "ل" and tok.word_len >= 3:
                    out.append(ch)
                else:
                    out.append(ch + FATHA)
            elif y == 3:
                out.append(ch + KASRA)
            elif y == 4:
                out.append(ch + DAMMA)
            elif y == 5:
                if next_char in ("ا", "ى"):
                    out.append(ch + FATHA)
                else:
                    out.append(ch + FATHATAN)
            elif y == 6:
                if next_char in ("ي", "ى"):
                    out.append(ch + KASRA)
                else:
                    out.append(ch + KASRATAN)
            elif y == 7:
                if next_char == "و":
                    out.append(ch + DAMMA)
                else:
                    out.append(ch + DAMMATAN)
            elif y == 8:
                out.append(ch + SHADDA + FATHA)
            elif y == 9:
                out.append(ch + SHADDA + KASRA)
            elif y == 10:
                out.append(ch + SHADDA + DAMMA)
            elif y == 11:
                if next_char in ("ا", "ى"):
                    out.append(ch + SHADDA + FATHA)
                else:
                    out.append(ch + SHADDA + FATHATAN)
            elif y == 12:
                if next_char in ("ي", "ى"):
                    out.append(ch + SHADDA + KASRA)
                else:
                    out.append(ch + SHADDA + KASRATAN)
            elif y == 13:
                if next_char == "و":
                    out.append(ch + SHADDA + DAMMA)
                else:
                    out.append(ch + SHADDA + DAMMATAN)
            else:
                out.append(ch)

    return "".join(out)


# ============================================================================
# 7. RESTAURATION SÛRE DES HAMZAS NON AMBIGUËS (ENTRÉES CLAVIER MSA / SCOLAIRE)
# ============================================================================

UNAMBIGUOUS_HAMZA_RESTORE_MAP: Dict[str, str] = {
    "الى": "إلى",
    "انا": "أنا",
    "انت": "أنت",
    "انتم": "أنتم",
    "انتما": "أنتما",
    "انتن": "أنتن",
    "اذا": "إذا",
    "اين": "أين",
    "ايضا": "أيضا",
    "اكل": "أكل",
    "اكلت": "أكلت",
    "ياكل": "يأكل",
    "تاكل": "تأكل",
    "اخذ": "أخذ",
    "اخذت": "أخذت",
    "ياخذ": "يأخذ",
    "احب": "أحب",
    "احبت": "أحبت",
    "امي": "أمي",
    "ابي": "أبي",
    "اخي": "أخي",
    "اختي": "أختي",
    "اسرة": "أسرة",
    "اسرتي": "أسرتي",
    "استاذ": "أستاذ",
    "استاذة": "أستاذة",
    "احمد": "أحمد",
    "اسامة": "أسامة",
    "امير": "أمير",
    "اميرة": "أميرة",
    "انسان": "إنسان",
    "اسلام": "إسلام",
    "ايمان": "إيمان",
    "اريد": "أريد",
    "اعرف": "أعرف",
    "اتعلم": "أتعلم",
    "اقول": "أقول",
    "اطفال": "أطفال",
    "الوان": "ألوان",
    "اشجار": "أشجار",
    "ازهار": "أزهار",
    "اصدقاء": "أصدقاء",
    "اوراق": "أوراق",
    "اقلام": "أقلام",
    "ابواب": "أبواب",
    "ايام": "أيام",
    "اوقات": "أوقات",
    "اخبار": "أخبار",
    "افكار": "أفكار",
    "اعمال": "أعمال",
    "امام": "أمام",
    "اكثر": "أكثر",
    "اكبر": "أكبر",
    "اصغر": "أصغر",
    "اجمل": "أجمل",
    "احسن": "أحسن",
    "افضل": "أفضل",
    "اول": "أول",
    "اخرى": "أخرى",
    "احد": "أحد",
    "احدى": "إحدى",
    "اربع": "أربع",
    "اربعة": "أربعة",
    "الاول": "الأول",
    "الاطفال": "الأطفال",
    "الاشجار": "الأشجار",
    "الازهار": "الأزهار",
    "الاصدقاء": "الأصدقاء",
    "الايام": "الأيام",
    "الاقلام": "الأقلام",
    "الابواب": "الأبواب",
    "الاسرة": "الأسرة",
    "الاستاذ": "الأستاذ",
    "الانسان": "الإنسان",
    "الاسلام": "الإسلام",
    "الايقاع": "الإيقاع",
    "الايقاعية": "الإيقاعية",
    "الاقطاب": "الأقطاب",
}


def restore_unambiguous_hamzas(text: str) -> str:
    """
    Restaure les Hamzas (أ/إ) sur les mots arabes fréquents strictement non ambigus
    souvent saisis sans Hamza au clavier (ex. « اكل » -> « أكل », « الى » -> « إلى »).
    Ne touche JAMAIS aux tokens portant déjà un diacritique ni aux mots ambigus
    (ex. « ان », « ابن », « اسم », « اكتب »). Préserve strictement la longueur caractère par caractère.
    """
    if not text:
        return text

    parts = re.split(r"(\s+)", str(text))
    restored_parts: List[str] = []
    for part in parts:
        if not part or part.isspace() or any(ch in ALL_DIACRITICS for ch in part):
            restored_parts.append(part)
            continue

        # Conserver la ponctuation éventuelle en début/fin de token
        m = re.match(r"^([^\u0621-\u064A]*)([\u0621-\u064A]+)([^\u0621-\u064A]*)$", part)
        if not m:
            restored_parts.append(part)
            continue

        prefix_punct, core, suffix_punct = m.groups()
        if core in UNAMBIGUOUS_HAMZA_RESTORE_MAP:
            restored_core = UNAMBIGUOUS_HAMZA_RESTORE_MAP[core]
        elif len(core) >= 4 and core[0] in ("و", "ف") and core[1:] in UNAMBIGUOUS_HAMZA_RESTORE_MAP:
            restored_core = core[0] + UNAMBIGUOUS_HAMZA_RESTORE_MAP[core[1:]]
        else:
            restored_core = core
        restored_parts.append(f"{prefix_punct}{restored_core}{suffix_punct}")

    return "".join(restored_parts)
