"""
Module d'Internationalisation (i18n : FR / EN / AR) — FiboTri-Tachkil Studio
============================================================================
Fournit l'ensemble des libellés scientifiques, phonologiques, algébriques et
de rapport d'audit en trois langues :
  - 'fr' : Français
  - 'en' : Anglais (English)
  - 'ar' : Arabe (العربية)
"""

from __future__ import annotations
from typing import Dict

SUPPORTED_LANGUAGES = ("fr", "en", "ar")


def normalize_lang(lang: str) -> str:
    if not lang:
        return "fr"
    lang_clean = lang.strip().lower()[:2]
    return lang_clean if lang_clean in SUPPORTED_LANGUAGES else "fr"


# Significations phonologiques et modales des 15 classes tripolaires (0..14) en FR / EN / AR
TRIPOLAR_CLASS_LABELS: Dict[int, Dict[str, str]] = {
    0: {
        "fr": "Remplissage (<PAD>) ou séparateur de mot (<SPC>)",
        "en": "Padding (<PAD>) or word boundary separator (<SPC>)",
        "ar": "فراغ تكميلي (<PAD>) أو فاصل بين الكلمات (<SPC>)",
    },
    1: {
        "fr": "Sukūn — État modal neutre de repos / frontière (V=0)",
        "en": "Sukūn — Neutral modal state of rest / syllable boundary (V=0)",
        "ar": "سكون — حالة منطقية محايدة للسكون والحدود المقطعية (V=0)",
    },
    2: {
        "fr": "Fatḥa — État modal d'ouverture et d'expansion (V=1)",
        "en": "Fatḥa — Modal state of opening and outward expansion (V=1)",
        "ar": "فتحة — حالة منطقية للانفتاح والتوسع الصوتي (V=1)",
    },
    3: {
        "fr": "Kasra — État modal d'intériorisation et tension (V=2)",
        "en": "Kasra — Modal state of internalization and receptive tension (V=2)",
        "ar": "كسرة — حالة منطقية للانقباض والتعمق الداخلي (V=2)",
    },
    4: {
        "fr": "Ḍamma — État modal d'unification et de synthèse (V=3)",
        "en": "Ḍamma — Modal state of unification and completive synthesis (V=3)",
        "ar": "ضمة — حالة منطقية للجمع والتوحيد والتركيب (V=3)",
    },
    5: {
        "fr": "Prolongation Madd Fatḥa (ـَا) ou Tanwīn Fatḥ (ـً)",
        "en": "Madd Fatḥa prolongation (ـَا) or Tanwīn Fatḥ nunation (ـً)",
        "ar": "مد بالألف بعد فتحة (ـَا) أو تنوين فتح (ـً)",
    },
    6: {
        "fr": "Prolongation Madd Kasra (ـِي) ou Tanwīn Kasr (ـٍ)",
        "en": "Madd Kasra prolongation (ـِي) or Tanwīn Kasr nunation (ـٍ)",
        "ar": "مد بالياء بعد كسرة (ـِي) أو تنوين كسر (ـٍ)",
    },
    7: {
        "fr": "Prolongation Madd Ḍamma (ـُو) ou Tanwīn Ḍamm (ـٌ)",
        "en": "Madd Ḍamma prolongation (ـُو) or Tanwīn Ḍamm nunation (ـٌ)",
        "ar": "مد بالواو بعد ضمة (ـُو) أو تنوين ضم (ـٌ)",
    },
    8: {
        "fr": "Gémination Chadda + Fatḥa (ـَّ)",
        "en": "Gemination Shadda + Fatḥa (ـَّ)",
        "ar": "تضعيف بالشدة مع الفتحة (ـَّ)",
    },
    9: {
        "fr": "Gémination Chadda + Kasra (ـِّ)",
        "en": "Gemination Shadda + Kasra (ـِّ)",
        "ar": "تضعيف بالشدة مع الكسرة (ـِّ)",
    },
    10: {
        "fr": "Gémination Chadda + Ḍamma (ـُّ)",
        "en": "Gemination Shadda + Ḍamma (ـُّ)",
        "ar": "تضعيف بالشدة مع الضمة (ـُّ)",
    },
    11: {
        "fr": "Cycle complet Chadda + Madd/Tanwīn Fatḥ (ـًّا / ـَّا)",
        "en": "Full cycle Shadda + Madd/Tanwīn Fatḥ (ـًّا / ـَّا)",
        "ar": "دورة إيقاعية كاملة: شدة مع مد بالألف أو تنوين فتح (ـًّا / ـَّا)",
    },
    12: {
        "fr": "Cycle complet Chadda + Madd/Tanwīn Kasr (ـٍّ / ـِّي)",
        "en": "Full cycle Shadda + Madd/Tanwīn Kasr (ـٍّ / ـِّي)",
        "ar": "دورة إيقاعية كاملة: شدة مع مد بالياء أو تنوين كسر (ـٍّ / ـِّي)",
    },
    13: {
        "fr": "Cycle complet Chadda + Madd/Tanwīn Ḍamm (ـٌّ / ـُّو)",
        "en": "Full cycle Shadda + Madd/Tanwīn Ḍamm (ـٌّ / ـُّو)",
        "ar": "دورة إيقاعية كاملة: شدة مع مد بالواو أو تنوين ضم (ـٌّ / ـُّو)",
    },
    14: {
        "fr": "Lettre graphique muette élidée en liaison (Sandhi / Lām solaire)",
        "en": "Silent orthographic letter elided in liaison (Sandhi / Solar Lām)",
        "ar": "حرف خطي صامت يُحذف عروضياً في الوصل (همزة وصل / لام شمسية / ألف وقاية)",
    },
}


def format_sandhi_rule_i18n(
    rule_key: str,
    word_index: str,
    ch1: str = "",
    ch2: str = "",
    cls_val: str = "",
) -> Dict[str, str]:
    """
    Génère un objet de règle de transduction contextuelle avec ses traductions en FR, EN et AR.
    """
    if rule_key == "alif_wiqaya":
        return {
            "rule_key": rule_key,
            "word_index": word_index,
            "rule_fr": "Alif al-Wiqāya (Muet φ)",
            "rule_en": "Alif al-Wiqāya (Silent φ)",
            "rule_ar": "ألف الوقاية الصامتة (φ)",
            "description_fr": "Élision prosodique de l'Alif al-wiqāya final après Wāw al-Jamā'a (φ, classe 14).",
            "description_en": "Prosodic elision of final Alif al-wiqāya after Wāw al-Jamā'a (φ, class 14).",
            "description_ar": "حذف ألف الوقاية المتطرفة بعد واو الجماعة في الكتابة العروضية (φ، الفئة 14).",
        }
    if rule_key == "solar":
        return {
            "rule_key": rule_key,
            "word_index": word_index,
            "rule_fr": "Assimilation Solaire (ال + lettre solaire)",
            "rule_en": "Solar Assimilation (ال + sun letter)",
            "rule_ar": "إدغام اللام الشمسية (ال + حرف شمسي)",
            "description_fr": f"Le Lām devant '{ch1}' devient muet (φ=14) et '{ch1}' est géminé (classe {cls_val}).",
            "description_en": f"The Lām before sun letter '{ch1}' becomes silent (φ=14) and '{ch1}' is geminated (class {cls_val}).",
            "description_ar": f"تُحذف اللام عروضياً أمام الحرف الشمسي '{ch1}' (φ=14) ويُشدد الحرف '{ch1}' (الفئة {cls_val}).",
        }
    if rule_key == "lunar":
        return {
            "rule_key": rule_key,
            "word_index": word_index,
            "rule_fr": "Article Lunaire (ال + lettre lunaire)",
            "rule_en": "Lunar Definite Article (ال + moon letter)",
            "rule_ar": "إظهار اللام القمرية (ال + حرف قمري)",
            "description_fr": f"Le Lām devant '{ch1}' conserve son Sukūn (classe 1, invariance rythmique 101).",
            "description_en": f"The Lām before moon letter '{ch1}' retains its Sukūn (class 1, rhythmic invariance 101).",
            "description_ar": f"تثبت اللام القمرية بالسكون أمام الحرف '{ch1}' (الفئة 1، ثبات إيقاعي 101).",
        }
    if rule_key == "sandhi_case_1":
        return {
            "rule_key": rule_key,
            "word_index": word_index,
            "rule_fr": "Sandhi Cas 1 (Table 12)",
            "rule_en": "Sandhi Case 1 (Table 12)",
            "rule_ar": "قاعدة الوصل الأولى (الجدول 12)",
            "description_fr": f"Consonne finale '{ch1}' en mouvement devant Hamzat al-waṣl muette (φ=14).",
            "description_en": f"Final consonant '{ch1}' takes vowel movement before silent Hamzat al-waṣl (φ=14).",
            "description_ar": f"تحريك الحرف الصحيح الأخير '{ch1}' وحذف همزة الوصل لفظاً (φ=14) لمنع التقاء الساكنين.",
        }
    if rule_key == "sandhi_case_2":
        return {
            "rule_key": rule_key,
            "word_index": word_index,
            "rule_fr": "Sandhi Cas 2 (Table 12)",
            "rule_en": "Sandhi Case 2 (Table 12)",
            "rule_ar": "قاعدة الوصل الثانية (الجدول 12)",
            "description_fr": f"Voyelle longue finale '{ch1}' et Hamzat al-waṣl deviennent muettes (φ=14) pour éviter 00.",
            "description_en": f"Final long vowel '{ch1}' and Hamzat al-waṣl both become silent (φ=14) to prevent 00.",
            "description_ar": f"حذف حرف المد المتطرف '{ch1}' وهمزة الوصل عروضياً (φ=14) لمنع التقاء ساكنين (00).",
        }
    if rule_key == "sandhi_case_3":
        return {
            "rule_key": rule_key,
            "word_index": word_index,
            "rule_fr": "Sandhi Cas 3 (Table 12)",
            "rule_en": "Sandhi Case 3 (Table 12)",
            "rule_ar": "قاعدة الوصل الثالثة (الجدول 12)",
            "description_fr": f"Semi-voyelle finale '{ch1}' mobile : seule la Hamzat al-waṣl devient muette (φ=14).",
            "description_en": f"Mobile final glide '{ch1}' (x != 0): only Hamzat al-waṣl becomes silent (φ=14).",
            "description_ar": f"بقاء حرف اللين المتحرك '{ch1}' وحذف همزة الوصل فقط في الدرج (φ=14).",
        }
    # Syllabe Ultra-Longue (Équation 20)
    return {
        "rule_key": "equation_20",
        "word_index": word_index,
        "rule_fr": "Syllabe Ultra-Longue (Équation 20)",
        "rule_en": "Ultra-Long Syllable (Equation 20)",
        "rule_ar": "المقطع فائق الطول (المعادلة 20)",
        "description_fr": f"Madd '{ch1}' suivi de la géminée '{ch2}' : '{cls_val}' reçoit l'extension et '{ch1}' reçoit 1.",
        "description_en": f"Madd '{ch1}' followed by geminated '{ch2}': '{cls_val}' receives extension and '{ch1}' receives 1.",
        "description_ar": f"ألف المد '{ch1}' متبوعة بحرف مشدد '{ch2}': إسناد التمديد للحرف '{cls_val}' وحركة بسيطة للألف لمنع 00.",
    }
