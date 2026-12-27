#!/usr/bin/env python3
"""
Lanceur Principal Multilingue (FR / EN / AR) — « FiboTri-Tachkil Studio »
=========================================================================
Usage :
  python run_studio.py                      # Démarre le serveur Web & API sur http://127.0.0.1:8000
  python run_studio.py --demo --lang fr     # Démonstration CLI en Français
  python run_studio.py --demo --lang en     # Démonstration CLI en Anglais
  python run_studio.py --demo --lang ar     # Démonstration CLI en Arabe
  python run_studio.py --port 8080          # Démarre sur un port personnalisé
"""

from __future__ import annotations
import argparse
import sys

from backend.api.server import run_standalone_server
from backend.core.algebra import compute_combinatorial_sequences
from backend.core.i18n import normalize_lang
from backend.core.model_torch import run_neuro_symbolic_vocalization
from backend.db.repository import init_db


def run_cli_demonstration(lang: str = "fr") -> None:
    lang_norm = normalize_lang(lang)
    init_db()

    headers = {
        "fr": (
            "DÉMONSTRATION SCIENTIFIQUE CLI — FIBOTRI-TACHKIL STUDIO (N_max = 200)",
            "1. CROISSANCE COMBINATOIRE & RÉDUCTION DE L'ESPACE D'ÉTATS (n = 1..7) :",
            "2. VALIDATION DES CAS CANONIQUES (TABLE 12, ÉQUATION 20 & PROJECTION π) :",
        ),
        "en": (
            "SCIENTIFIC CLI DEMONSTRATION — FIBOTRI-TACHKIL STUDIO (N_max = 200)",
            "1. COMBINATORIAL GROWTH & STATE-SPACE REDUCTION (n = 1..7):",
            "2. CANONICAL CASES VALIDATION (TABLE 12, EQUATION 20 & PROJECTION π):",
        ),
        "ar": (
            "العرض العلمي التطبيقي — استوديو فيبوتري-تشكيل (N_max = 200 حرف)",
            "1. النمو التوافقي وتقليص فضاء البحث (n = 1..7):",
            "2. التحقق من الحالات المرجعية (الجدول 12، المعادلة 20 والإسقاط π):",
        ),
    }[lang_norm]

    print("=" * 78)
    print(f"  {headers[0]}")
    print("  Refs: Benkoudad et al. (2021) & Kharbach, Benkoudad & Kaddari (2026)")
    print("=" * 78)

    print(f"\n{headers[1]}")
    print("-" * 78)
    print(f"{'n':>3} | {'R(n) Cube':>10} | {'u(n) Bin B':>10} | {'T_n Tripolar':>14} | {'13^n Naive':>14} | {'Reduction':>10}")
    print("-" * 78)
    for row in compute_combinatorial_sequences(7):
        print(
            f"{row['n']:>3} | {row['R_n_unique_binary']:>10,d} | {row['u_n_alphabet_B']:>10,d} | "
            f"{row['T_n_tripolar_modal']:>14,d} | {row['naive_13_pow_n']:>14,d} | -{row['space_reduction_percent']:>7.2f}%"
        )

    print(f"\n{headers[2]}")
    print("-" * 78)
    demo_phrases = [
        ("Direct Concatenation (Article 1)", "إِيقَاعٌ جَمِيلٌ"),
        ("Sandhi Case 1: Consonant + Hamzat al-waṣl", "قَرَأْتُ الْكِتَابَ"),
        ("Sandhi Case 2: Long Vowel + Hamzat al-waṣl + Solar", "أُغَنِّي الشِّعْرَ"),
        ("Sandhi Case 3: Mobile Glide + Hamzat al-waṣl", "هِيَ الَّتِي أَلْهَمَتْنِي"),
        ("Ultra-Long Syllable (Equation 20: Madd + Shadda)", "الضَّالِّ وَالْعَامَّ حَارٌّ"),
        ("Inference on Unvocalized Arabic Text (MSA)", "يعتمد النظام الذكي على تحليل البنية الايقاعية والمنطق الثلاثي الاقطاب"),
    ]

    for title, phrase in demo_phrases:
        res = run_neuro_symbolic_vocalization(phrase, use_fibo_crf=True, apply_sandhi=True, lang=lang_norm)
        val = res["fibonacci_validation"]
        print(f"\n[{title}]")
        print(f"  Vocalized         : {res['vocalized_text']}")
        print(f"  Tripolar Codes M  : {' '.join(res['tripolar_codes_M'])}")
        print(f"  Projection π (B)  : {' '.join(res['binary_symbols_B'])}")
        print(f"  Rhythm r_m(n) RTL : {val['bit_sequence_rtl']}  (n={val['active_letter_count_n']}, l={val['binary_length_l']}, B_l(1)={val['hamming_weight_B_l_1']})")
        print(f"  Fibonacci Valid   : {val['is_valid']} | PVR={val['pvr_rate']:.2f}% | Time={res['inference_time_ms']} ms")
        if res["sandhi_rules_activated"]:
            for r in res["sandhi_rules_activated"]:
                print(f"  -> [{lang_norm.upper()}] {r['rule']} : {r['description']}")

    print("\n" + "=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="FiboTri-Tachkil Studio — Serveur & Démonstrateur POC Multilingue (FR/EN/AR)")
    parser.add_argument("--host", default="127.0.0.1", help="Hôte d'écoute HTTP (défaut: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port d'écoute HTTP (défaut: 8000)")
    parser.add_argument("--demo", action="store_true", help="Exécuter la démonstration CLI et quitter")
    parser.add_argument("--lang", default="fr", choices=["fr", "en", "ar"], help="Langue d'affichage CLI (fr, en, ar)")
    args = parser.parse_args()

    if args.demo:
        run_cli_demonstration(lang=args.lang)
        sys.exit(0)

    run_standalone_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
