"""
Générateur du Document Word Technique (.docx) :
« Conception et Réalisation du Modèle de Vocalisation Automatique Arabe FiboTri-Tachkil »
========================================================================================
Produit le fichier `docs/Conception_Realisation_Modele_FiboTri_Tachkil.docx` en OpenXML
pur Python (sans dépendance externe), en interrogeant directement le moteur algébrique,
prosodique et neuro-symbolique du dépôt pour garantir l'exactitude des données.
"""

from __future__ import annotations
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.core.algebra import (
    ARABIC_LETTERS_LIST,
    BINARY_SPECS,
    MAX_LETTERS,
    TRIPOLAR_SPECS,
    compute_combinatorial_sequences,
    encode_text_to_tensors_200,
)
from backend.core.benchmark import get_ablation_models_comparison
from backend.core.metarab_prosody import analyze_poetic_bayt_hybrid
from backend.core.model_torch import (
    ENDS_WITH_ZERO_STATES,
    STARTS_WITH_ZERO_STATES,
    TORCH_AVAILABLE,
    get_model_architecture_spec,
    run_neuro_symbolic_vocalization,
)
from backend.db.repository import get_mysql_database_status, init_db
from docs.generate_ml_pipeline_docx import OpenXMLDocxBuilder


class ExtendedDocxBuilder(OpenXMLDocxBuilder):
    """Extension de OpenXMLDocxBuilder gérant les retours ligne en cellule et les encadrés génériques."""

    def add_callout_box(
        self,
        title: str,
        content: str,
        border_color: str = "1D4ED8",
        bg_color: str = "EFF6FF",
        title_color: str = "1E3A8A",
    ) -> None:
        xml = f"""
        <w:p>
          <w:pPr>
            <w:pBdr>
              <w:left w:val="single" w:sz="24" w:space="8" w:color="{border_color}"/>
              <w:top w:val="single" w:sz="6" w:space="4" w:color="CBD5E1"/>
              <w:right w:val="single" w:sz="6" w:space="4" w:color="CBD5E1"/>
              <w:bottom w:val="single" w:sz="6" w:space="4" w:color="CBD5E1"/>
            </w:pBdr>
            <w:shd w:val="clear" w:color="auto" w:fill="{bg_color}"/>
            <w:ind w:left="140" w:right="140"/>
            <w:spacing w:before="80" w:after="90" w:line="245" w:lineRule="auto"/>
            <w:jc w:val="both"/>
          </w:pPr>
          <w:r>
            <w:rPr>
              <w:b/>
              <w:color w:val="{title_color}"/>
              <w:sz w:val="18"/>
              <w:szCs w:val="18"/>
            </w:rPr>
            <w:t xml:space="preserve">{escape(title)} : </w:t>
          </w:r>
          <w:r>
            <w:rPr>
              <w:color w:val="1E293B"/>
              <w:sz w:val="18"/>
              <w:szCs w:val="18"/>
            </w:rPr>
            <w:t xml:space="preserve">{escape(content)}</w:t>
          </w:r>
        </w:p>
        """
        self.body_elements.append(xml)

    def add_table(
        self,
        headers: List[str],
        rows: List[List[str]],
        col_widths_pct: Optional[List[int]] = None,
        font_size_pt: float = 8.5,
    ) -> None:
        sz = int(font_size_pt * 2)
        num_cols = len(headers)
        if not col_widths_pct or len(col_widths_pct) != num_cols:
            base = 100 // max(1, num_cols)
            col_widths_pct = [base] * num_cols

        def _runs_multiline(val: str, color: str, bold: bool = False) -> str:
            parts = str(val).split("\n")
            b_tag = "<w:b/>" if bold else ""
            out: List[str] = []
            for idx, part in enumerate(parts):
                br = "<w:br/>" if idx > 0 else ""
                out.append(
                    f"""{br}<w:r><w:rPr>{b_tag}<w:color w:val="{color}"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz + 2}"/></w:rPr><w:t xml:space="preserve">{escape(part)}</w:t></w:r>"""
                )
            return "".join(out)

        header_cells = []
        for h, w_pct in zip(headers, col_widths_pct):
            w_fiftieths = w_pct * 50
            header_cells.append(
                f"""
                <w:tc>
                  <w:tcPr>
                    <w:tcW w:w="{w_fiftieths}" w:type="pct"/>
                    <w:shd w:val="clear" w:color="auto" w:fill="065F46"/>
                    <w:tcMar>
                      <w:top w:w="50" w:type="dxa"/>
                      <w:bottom w:w="50" w:type="dxa"/>
                      <w:left w:w="80" w:type="dxa"/>
                      <w:right w:w="80" w:type="dxa"/>
                    </w:tcMar>
                  </w:tcPr>
                  <w:p>
                    <w:pPr><w:spacing w:before="15" w:after="15"/><w:jc w:val="center"/></w:pPr>
                    {_runs_multiline(str(h), "FFFFFF", bold=True)}
                  </w:p>
                </w:tc>
                """
            )

        body_rows_xml = []
        for r_idx, row in enumerate(rows):
            fill = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
            cells_xml = []
            for c_val, w_pct in zip(row, col_widths_pct):
                w_fiftieths = w_pct * 50
                cells_xml.append(
                    f"""
                    <w:tc>
                      <w:tcPr>
                        <w:tcW w:w="{w_fiftieths}" w:type="pct"/>
                        <w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>
                        <w:tcMar>
                          <w:top w:w="40" w:type="dxa"/>
                          <w:bottom w:w="40" w:type="dxa"/>
                          <w:left w:w="75" w:type="dxa"/>
                          <w:right w:w="75" w:type="dxa"/>
                        </w:tcMar>
                      </w:tcPr>
                      <w:p>
                        <w:pPr><w:spacing w:before="10" w:after="10"/></w:pPr>
                        {_runs_multiline(str(c_val), "0F172A", bold=False)}
                      </w:p>
                    </w:tc>
                    """
                )
            body_rows_xml.append(f"<w:tr>{''.join(cells_xml)}</w:tr>")

        tbl_xml = f"""
        <w:tbl>
          <w:tblPr>
            <w:tblW w:w="5000" w:type="pct"/>
            <w:tblBorders>
              <w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>
              <w:left w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>
              <w:bottom w:val="single" w:sz="8" w:space="0" w:color="059669"/>
              <w:right w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>
              <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>
              <w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>
            </w:tblBorders>
          </w:tblPr>
          <w:tr><w:trPr><w:tblHeader/></w:trPr>{''.join(header_cells)}</w:tr>
          {''.join(body_rows_xml)}
        </w:tbl>
        <w:p><w:pPr><w:spacing w:before="20" w:after="40"/></w:pPr></w:p>
        """
        self.body_elements.append(tbl_xml)


def _compute_exact_param_counts() -> Dict[str, Dict[str, int]]:
    """Calcule analytiquement les compteurs exacts de paramètres de FiboTriTransformer200 (12 et 6 couches) et FiboTriNet200."""
    p_emb = 40 * 128 + (8 * 64 + 64) + 40 * 192
    p_cnn_tr = (256 * 384 * 3 + 256) + (256 * 384 * 5 + 256) + (512 * 256 + 256) + (384 * 256 + 256) + (256 * 2)
    p_pos = 200 * 256 + 256 * 2
    p_layer = (3 * 256 * 256 + 3 * 256 + 256 * 256 + 256) + (256 * 1024 + 1024) + (1024 * 256 + 256) + 4 * 256
    p_trans12 = 12 * p_layer
    p_trans6 = 6 * p_layer
    p_heads_tr = (256 * 7 + 7) + (263 * 15 + 15)
    p_crf = 15 * 15
    total_tr = p_emb + p_cnn_tr + p_pos + p_trans12 + p_heads_tr + p_crf
    total_tr6 = p_emb + p_cnn_tr + p_pos + p_trans6 + p_heads_tr + p_crf

    p_cnn_net = (256 * 384 * 3 + 256) + (256 * 384 * 5 + 256) + (256 * 384 * 7 + 256) + (768 * 256 + 256)
    p_lstm0 = 2 * 4 * (256 * 256 + 256 * 256 + 256 + 256)
    p_lstm1 = 2 * 4 * (512 * 256 + 256 * 256 + 256 + 256)
    p_heads_net = (512 * 7 + 7) + (519 * 15 + 15)
    total_net = p_emb + p_cnn_net + p_lstm0 + p_lstm1 + p_heads_net + p_crf

    return {
        "transformer": {
            "emb": p_emb,
            "cnn": p_cnn_tr,
            "pos": p_pos,
            "layer": p_layer,
            "trans12": p_trans12,
            "trans6": p_trans6,
            "heads": p_heads_tr,
            "crf": p_crf,
            "total": total_tr,
            "total6": total_tr6,
        },
        "bilstm": {
            "emb": p_emb,
            "cnn": p_cnn_net,
            "lstm": p_lstm0 + p_lstm1,
            "heads": p_heads_net,
            "crf": p_crf,
            "total": total_net,
        },
    }


def build_conception_realisation_document(output_docx_path: str) -> str:
    init_db()
    db_status = get_mysql_database_status()
    table_counts = db_status.get("table_counts", {})
    params = _compute_exact_param_counts()
    spec_tr = get_model_architecture_spec("FiboTriTransformer200", cnn_kernels=(3, 5), num_transformer_layers=12)
    spec_net = get_model_architecture_spec("FiboTriNet200", cnn_kernels=(3, 5, 7))
    ablation_fr = get_ablation_models_comparison(lang="fr")

    doc = ExtendedDocxBuilder()

    # =========================================================================
    # PAGE DE GARDE
    # =========================================================================
    doc.add_title_banner(
        title="CONCEPTION ET RÉALISATION DU MODÈLE DE VOCALISATION AUTOMATIQUE FIBOTRI-TACHKIL",
        subtitle="Plateforme Neuro-Symbolique Hybride : Automate de Fibonacci, Logique Modale Tripolaire (N_max = 200) & Prosodie Metarab ('Ilm al-'Arūḍ)",
        meta_lines=[
            "Projet : Metarab × FiboTri-Tachkil Hybrid Studio (MySQL / InnoDB / utf8mb4_bin — FR / EN / AR)",
            "Fondements : Article 1 (Benkoudad, Azizi & El Amrani, 2021) • Article 2 (Kharbach, Benkoudad & Kaddari, 2026) • Metarab (ac.fidoteam.alkhalil)",
            f"Document de Conception & Réalisation Technique — Généré le {datetime.now().strftime('%d/%m/%Y')}",
        ],
    )

    doc.add_callout_box(
        "Synthèse Exécutive",
        f"Ce document présente l'architecture théorique, le modèle Deep Learning PyTorch (FiboTriTransformer200 à "
        f"{params['transformer']['total']:,} paramètres en 12 couches ou {params['transformer']['total6']:,} paramètres en variante légère 6 couches, "
        f"et la variante récurrente FiboTriNet200 à {params['bilstm']['total']:,} paramètres), "
        "l'ingénierie logicielle complète (algèbre, transducteur Sandhi, persistance MySQL, API REST, UI web 5 modules), "
        "la validation par tests unitaires/études de cas numériques, ainsi qu'une analyse critique transparente de l'état POC "
        "et de la feuille de route vers l'entraînement GPU from scratch et l'intégration MiniLM.".replace(",", " "),
        border_color="059669",
        bg_color="ECFDF5",
        title_color="065F46",
    )

    # =========================================================================
    # CHAPITRE 1 : CONTEXTE, PROBLÉMATIQUE ET OBJECTIFS
    # =========================================================================
    doc.add_heading_1("1. Contexte, Problématique et Cahier des Charges")
    doc.add_paragraph(
        "La graphie arabe usuelle étant majoritairement consonantique (abjad), les voyelles brèves (Fatḥa, Kasra, Ḍamma), "
        "le Sukūn, la Shadda et le Tanwīn sont omis dans la plupart des textes modernes et classiques. La vocalisation automatique "
        "(Tachkīl) vise à restaurer ces signes diacritiques sur chaque lettre, ce qui soulève deux verrous majeurs : "
        "(1) l'ambiguïté morpho-lexicale (ex. كتب -> كَتَبَ / كُتِبَ / كُتُبٌ) et (2) les dépendances syntaxiques longues (I'rāb) "
        "gouvernant les marques casuelles et modales en fin de mot."
    )
    doc.add_paragraph(
        "Les approches purement statistiques (BiLSTM ou Transformers standards à tête plate) traitent le problème sur un espace "
        "combinatoire naïf de taille 13^n et génèrent entre 3,18 % et 4,35 % de violations phonotactiques illégales comportant deux "
        "consonnes quiescentes consécutives ('00', Iltiqā' as-Sākinayn), en particulier aux liaisons inter-mots (Sandhi). De plus, "
        "elles ignorent la métrique poétique d'Al-Khalīl ('Ilm al-'Arūḍ)."
    )

    doc.add_table(
        headers=["Exigence d'Ingénierie", "Spécification FiboTri-Tachkil", "Justification Technique"],
        rows=[
            [
                "Paradigme hybride",
                "Backbone neuronal (FiboTriTransformer200 / FiboTriNet200) + Règles formelles + Décodeur CRF contraint",
                "Combine la généralisation contextuelle du Deep Learning et les garanties algébriques de la phonologie arabe.",
            ],
            [
                "Garantie phonotactique",
                "Taux de violation PVR = 0,00 % sur toute sortie validée par l'automate minimal (q0, q1, q2)",
                "Élimination absolue des débuts de mot en '0' et des collisions '00' via le masque dur A_Ω (-10^4).",
            ],
            [
                "Borne de séquence",
                f"Fenêtre statique N_max = {MAX_LETTERS} lettres arabes actives (découpage sans brisure lexicale)",
                "Tenseurs de forme invariante (B, 200), complexité maîtrisée O(L · |M|^2) et couverture des vers poétiques.",
            ],
            [
                "Pont prosodique Metarab",
                "Équivalence exacte π(Y_tri)_RTL == valeur_rhythm (16 Buḥūr, 47 Tafā'īl, 7 521 signatures)",
                "Permet la scansion automatique d'un Bayt (Ṣadr + 'Ajuz) même à partir d'un texte non vocalisé.",
            ],
            [
                "Portabilité & i18n",
                "Multilingue FR / EN / AR, MySQL utf8mb4_bin + miroir SQLite, exécution sans PyTorch en repli",
                "Déploiement léger sur poste standard tout en conservant la compatibilité PyTorch / FastAPI.",
            ],
        ],
        col_widths_pct=[22, 38, 40],
    )

    # =========================================================================
    # CHAPITRE 2 : CONCEPTION THÉORIQUE & MODÉLISATION MATHÉMATIQUE
    # =========================================================================
    doc.add_heading_1("2. Conception Théorique et Modélisation Mathématique")
    doc.add_heading_2("2.1. Codage binaire d'Al-Khalīl (B) et invariants du cube de Fibonacci (Article 1)")
    doc.add_paragraph(
        "Dans l'Article 1, chaque lettre arabe prononcée est représentée dans l'alphabet source B = {a, b, c, d, e} union {φ}, "
        "où '1' désigne un mutaḥarrik (mouvement) et '0' un sākin (repos/prolongation). Les briques élémentaires lues de droite à "
        "gauche (convention RTL d'Al-Khalīl et Metarab) sont : a='0', b='1', c='01', d='10', e='010', et φ=ε (lettre muette élidée). "
        "Dans backend/core/algebra.py, le moteur maintient simultanément la séquence chronologique LTR (vérifiant b_0 = 1 et '00' absent) "
        "et la séquence RTL concaténée de droite à gauche (bit_sequence_rtl) identique à Metarab."
    )
    doc.add_formula_box([
        "Invariants d'un mot ou segment valide de n lettres actives (longueur binaire l, poids de Hamming B_l(1)) :",
        "  1) Encadrement de longueur : n <= l <= 2n",
        "  2) Encadrement du poids    : ceil(n/2) <= B_l(1) <= n",
        "  3) Condition initiale      : b_0 = 1 en ordre chronologique LTR (aucun mot ne débute par Sukūn '0')",
        "  4) Cube de Fibonacci       : le motif '00' est strictement interdit (Anti-Iltiqā' as-Sākinayn)",
    ])

    doc.add_heading_2("2.2. Logique Modale Tripolaire Ω = (V, ->, ⊕) et Taxonomie à 15 Classes (Article 2)")
    doc.add_paragraph(
        "L'Article 2 enrichit l'alphabet rythmique binaire par un espace modal tripolaire à quatre pôles V = {0 (Sukūn), 1 (Fatḥa), "
        "2 (Kasra), 3 (Ḍamma)}. Le croisement de la polarité vocalique, de la gémination (Shadda) et de l'extension (Madd/Tanwīn) "
        "définit 15 classes Y_tri in {0..14}, projetées surjectivement sur 7 classes binaires Y_bin in {0..6} par la matrice P_π :"
    )

    tri_rows = []
    for k in range(15):
        sp = TRIPOLAR_SPECS[k]
        tri_rows.append([
            f"{k}",
            sp.tripolar_code,
            f"{sp.binary_class_id} ({sp.binary_symbol})",
            sp.binary_bits_rtl if sp.binary_bits_rtl else "∅ (0 bit)",
            f"v={sp.modal_pole}" if sp.modal_pole >= 0 else "—",
            f"Sh={sp.geminated}, Ext={sp.extension}",
            sp.label_fr,
        ])
    doc.add_table(
        headers=["ID Y_tri", "Code M", "π(Y_tri) = Y_bin", "Bits RTL", "Pôle V", "Attributs", "Signification phonologique & modale"],
        rows=tri_rows,
        col_widths_pct=[8, 9, 14, 11, 8, 13, 37],
        font_size_pt=7.8,
    )

    doc.add_heading_2("2.3. Réduction combinatoire et automate minimal à 3 états (q0, q1, q2)")
    doc.add_paragraph(
        "L'automate déterministe minimal à 3 états (validate_with_fibonacci_automaton) interdit tout départ en '0' depuis q0 "
        "et toute émission débutant par '0' (symboles a, d, e) depuis q2 (état venant d'émettre un '0'). La lettre muette φ (classe 14) "
        "laisse l'état inchangé. Dans l'espace des 15 classes, cela correspond aux ensembles S_end=0 = "
        f"{ENDS_WITH_ZERO_STATES} et S_start=0 = {STARTS_WITH_ZERO_STATES}, engendrant 7 × 7 = 49 transitions interdites dans A_Ω. "
        "Les suites récurrentes (u_n, R_n, T_n) quantifient la réduction d'espace combinatoire :"
    )

    comb_seq = compute_combinatorial_sequences(8)
    doc.add_table(
        headers=["n", "Signatures R_n", "Mots binaires u_n", "Mots tripolaires T_n", "Espace naïf 13^n", "Réduction (%)"],
        rows=[
            [
                f"n = {r['n']}",
                f"{r['R_n_unique_binary']:,}".replace(",", " "),
                f"{r['u_n_alphabet_B']:,}".replace(",", " "),
                f"{r['T_n_tripolar_modal']:,}".replace(",", " "),
                f"{r['naive_13_pow_n']:,}".replace(",", " "),
                f"-{r['space_reduction_percent']:.2f} %",
            ]
            for r in comb_seq
        ],
        col_widths_pct=[10, 16, 17, 20, 21, 16],
        font_size_pt=8.2,
    )

    doc.add_heading_2("2.4. Transducteur phonologique contextuel (Sandhi Table 12 & Éq. 20) et Ishbā'")
    doc.add_table(
        headers=["Règle", "Condition contextuelle", "Action sur Y_tri & Y_bin"],
        rows=[
            [
                "Madd & Alif al-Wiqāya",
                "Porteurs ا / و / ي / ى après voyelle courte ou وا final",
                "Porteur -> classe 14 (φ) ; consonne précédente -> extension 5/6/7 (c) ou 11/12/13 (e).",
            ],
            [
                "Solaire / Lunaire + préfixes",
                "الـ (et préfixes و/ف/ب/ك + الـ) devant 14 solaires ou lunaires",
                "Solaire : ل -> φ (14), consonne -> géminée 8..13. Lunaire : ل -> Sukūn (1).",
            ],
            [
                "Sandhi Cas 1 (Table 12)",
                "Mot W1 fini par Sukūn (1) devant Hamzat al-waṣl (W2)",
                "ا initial -> φ (14) ; finale de W1 vocalisée (Fatḥa 2 pour مِنَ, Kasra 3 sinon).",
            ],
            [
                "Sandhi Cas 2 & 3 (Table 12)",
                "Mot W1 fini par voyelle longue (Cas 2) ou mobile (Cas 3) devant Waṣl",
                "Cas 2 : ا/و/ي final -> φ (14) et réduction 5..7 -> 2..4. Cas 3 : seul ا de W2 -> φ.",
            ],
            [
                "Équation 20 (Art. 1)",
                "Même mot : consonne + ا de Madd + consonne géminée Chadda",
                "Consonne -> 5 ou 11 (extension) ; ا médian -> 2 (b='1') transformant '001' en '01101'.",
            ],
            [
                "Ishbā' (Metarab 'Arūḍ)",
                "Fin d'hémistiche poétique (Ṣadr / 'Ajuz) en voyelle brève",
                "Allongement final 2,3,4 -> 5,6,7 (ou 8,9,10 -> 11,12,13) émettant c='01' RTL.",
            ],
        ],
        col_widths_pct=[24, 34, 42],
        font_size_pt=8.2,
    )

    # =========================================================================
    # CHAPITRE 3 : CONCEPTION DU MODÈLE DEEP LEARNING NEURO-SYMBOLIQUE
    # =========================================================================
    doc.add_heading_1("3. Conception du Modèle Deep Learning Neuro-Symbolique")
    doc.add_paragraph(
        f"Le cœur neuronal (backend/core/model_torch.py) travaille sur une fenêtre fixe N_max = {MAX_LETTERS} lettres arabes "
        f"(vocabulaire ARABIC_LETTERS_LIST de {len(ARABIC_LETTERS_LIST)} symboles dont <PAD>=0, <SPC>=1, <UNK>=38 ; "
        "vocab_size=40 dans les constructeurs). Chaque position t reçoit en plus un vecteur phonologique explicite f_phon(t) in {0, 1}^8 "
        "[is_cons, is_lv, is_sun, is_moon, is_init, is_med, is_final, is_morph]."
    )

    bm_tr = next((r for r in ablation_fr if "FiboTriTransformer200" in r["model"]), ablation_fr[-1])
    bm_net = next((r for r in ablation_fr if "FiboTri-Net-200 Complet" in r["model"]), ablation_fr[-2])

    doc.add_heading_2("3.1. Architecture principale FiboTriTransformer200 vs variante FiboTriNet200")
    doc.add_table(
        headers=["Composant / Critère", "FiboTriTransformer200 (Défaut)", "FiboTriNet200 (Récurrent)", "Paramètres (Transformer / BiLSTM)"],
        rows=[
            [
                "1. Plongement Triple (384D)",
                "char_emb(40->128) + phon_proj(8->64, GELU) + ctx_emb(40->192)",
                "Identique : 128 + 64 + 192 = 384D",
                f"{params['transformer']['emb']:,} / {params['bilstm']['emb']:,}".replace(",", " "),
            ],
            [
                "2. Front-End CNN 1D",
                f"MultiScaleSyllabicCNN1D k={spec_tr['cnn_frontend']['kernels']} + résiduel + Dropout(0.1) + LayerNorm -> 256D",
                f"Conv1D k={spec_net['cnn_frontend']['kernels']} + GELU + Linear(768->256) sans résiduel/LayerNorm/Dropout",
                f"{params['transformer']['cnn']:,} / {params['bilstm']['cnn']:,}".replace(",", " "),
            ],
            [
                "3. Encodage Positionnel",
                "pos_emb(200, 256) + LayerNorm(256) (borne stricte L <= 200)",
                "Implicite via la récurrence du BiLSTM (extrapolable L > 200)",
                f"{params['transformer']['pos']:,} / 0".replace(",", " "),
            ],
            [
                "4. Backbone Séquentiel",
                "12 × TransformerEncoderLayer (d_model=256, nhead=8, d_ff=1024, GELU) -> 256D\n(variante légère 6 couches : 4 738 560 params)",
                "BiLSTM 2 couches bidirectionnel (hidden=256, dropout=0.2) -> 512D",
                f"{params['transformer']['trans12']:,} (12L)\n{params['transformer']['trans6']:,} (6L) /\n{params['bilstm']['lstm']:,}".replace(",", " "),
            ],
            [
                "5. Gestion du Padding",
                "Nativement masqué dans l'attention : src_key_padding_mask = (char_ids == 0)",
                "Non packé : la passe backward traverse les <PAD> avant la fin de phrase",
                "—",
            ],
            [
                "6. Double Tête π-Gated",
                "head_binary(256->7) -> Softmax -> Concat(263) -> head_tripolar(263->15)",
                "head_binary(512->7) -> Softmax -> Concat(519) -> head_tripolar(519->15)",
                f"{params['transformer']['heads']:,} / {params['bilstm']['heads']:,}".replace(",", " "),
            ],
            [
                "7. Décodeur Structurel",
                "FibonacciConstrainedCRF (transitions 15×15 + fibo_mask A_Ω -10^4)",
                "Identique : FibonacciConstrainedCRF",
                f"{params['transformer']['crf']} / {params['bilstm']['crf']}",
            ],
            [
                "8. Complexité & Parallélisme",
                "O(L^2 · d), 100 % parallélisable sur GPU (L <= 200 => L^2 = 40 000)",
                "O(L · d^2), strictement séquentiel sur 200 pas de temps",
                "—",
            ],
            [
                "9. Benchmark Référence",
                f"DER +I'rāb : {bm_tr['der_with_case']:.2f}% | WER : {bm_tr['wer_with_case']:.2f}% | {bm_tr['latency_ms']:.1f} ms",
                f"DER +I'rāb : {bm_net['der_with_case']:.2f}% | WER : {bm_net['wer_with_case']:.2f}% | {bm_net['latency_ms']:.1f} ms",
                "PVR = 0,00 %",
            ],
            [
                "TOTAL PARAMÈTRES",
                "12 couches (défaut) / 6 couches (léger)",
                "Architecture récurrente CNN -> BiLSTM",
                f"{params['transformer']['total']:,} (12L)\n{params['transformer']['total6']:,} (6L) /\n{params['bilstm']['total']:,}".replace(",", " "),
            ],
        ],
        col_widths_pct=[19, 31, 28, 22],
        font_size_pt=7.8,
    )

    doc.add_heading_2("3.2. Analyse approfondie : comportement linguistique et critères de choix")
    doc.add_paragraph(
        "Socle commun et différences structurantes : FiboTriTransformer200 et FiboTriNet200 partagent quatre briques invariantes "
        "(triple plongement 384D à 13 376 paramètres, double tête hiérarchique π-Gated B -> M, perte composite FiboTriCompositeLoss "
        "et décodeur FibonacciConstrainedCRF garantissant PVR = 0,00 %). Elles divergent sur cinq points : (1) le front-end CNN "
        "(MultiScaleSyllabicCNN1D k=3,5 avec connexion résiduelle et LayerNorm pour stabiliser le Transformer contre k=3,5,7 sans "
        "résiduel pour soulager la mémoire du BiLSTM), (2) l'encodage positionnel explicite (pos_emb borné à 200 vs récurrence), "
        "(3) le masquage natif du padding (src_key_padding_mask contre BiLSTM non packé), (4) la dimension des têtes (256D vs 512D), "
        "et (5) le parallélisme sur GPU (O(L^2 · d) contre séquentialité O(L · d^2))."
    )
    doc.add_paragraph(
        "Impact linguistique sur l'arabe (Tachkīl, I'rāb et 'Arūḍ) : sur la vocalisation interne des mots (DER sans I'rāb : "
        f"{bm_tr['der_without_case']:.2f} % vs {bm_net['der_without_case']:.2f} %), les deux architectures sont proches car la "
        "morphologie lexicale tient dans une fenêtre locale de 3 à 7 lettres. En revanche, pour les dépendances longues (I'rāb en "
        "fin de mot ou vers poétique complet), un régisseur ('Āmil) en t=5 gouvernant un nom en t=85 doit traverser ~80 pas récurrents "
        "dans FiboTriNet200 avec atténuation progressive, alors que FiboTriTransformer200 relie directement t=5 à t=85 en O(1) grâce "
        "à ses 8 têtes parallèles capables de suivre simultanément la syntaxe et la symétrie métrique Ṣadr/'Ajuz."
    )

    doc.add_table(
        headers=["Scénario / Contrainte d'Entraînement", "Modèle Recommandé", "Justification Ingénieur"],
        rows=[
            [
                "Gros corpus (>= 100k segments : Tashkeela + poésie) & GPU",
                f"FiboTriTransformer200 (12 couches — {params['transformer']['total']:,} params)".replace(",", " "),
                "Exploite sa capacité et son attention globale O(1) pour maximiser la précision sur l'I'rāb.",
            ],
            [
                "Corpus intermédiaire (30k–100k) ou distillation MiniLMv2",
                f"FiboTriTransformer200 (6 couches — {params['transformer']['total6']:,} params)".replace(",", " "),
                "Option légère déjà exposée dans l'UI (index.html), adaptée à la distillation d'attention Q, K, V (MiniLMv2).",
            ],
            [
                "Petit corpus (< 30k segments), CPU limité ou faible latence",
                f"FiboTriNet200 (CNN-BiLSTM — {params['bilstm']['total']:,} params)".replace(",", " "),
                "Biais inductif récurrent plus fort limitant le sur-apprentissage sans grand corpus et sans warmup critique.",
            ],
        ],
        col_widths_pct=[32, 30, 38],
        font_size_pt=7.9,
    )

    doc.add_callout_box(
        "Recommandations d'Ingénierie avant Entraînement Réel",
        "Pour FiboTriTransformer200, activer norm_first=True (Pre-LN) dans nn.TransformerEncoderLayer afin de stabiliser la "
        "convergence sur 12 couches, et associer AdamW à un scheduler Linear Warmup + Cosine Annealing. Pour FiboTriNet200, "
        "encapsuler le BiLSTM avec pack_padded_sequence / pad_packed_sequence afin que la passe backward ne soit pas perturbée "
        "par les positions <PAD>.",
        border_color="1D4ED8",
        bg_color="EFF6FF",
        title_color="1E3A8A",
    )

    doc.add_heading_2("3.3. Fonction de perte multi-tâche (FiboTriCompositeLoss) & Viterbi contraint")
    doc.add_formula_box([
        "L_total = α · L_CE^(tri) + β · L_CE^(bin) + γ · D_KL( p^(bin) || p^(tri) · P_π ) + δ · L_Fibo",
        "  • Défaut : α = 1.0,  β = 0.4,  γ = 0.3,  δ = 0.5  |  ignore_index = 0 sur les deux CrossEntropyLoss",
        "  • L_Fibo : moyenne de sum_{u in S_end=0, v in S_start=0} p_t^(tri)[u] · p_{t+1}^(tri)[v]",
        "  • Viterbi-CRF : α_t(v) = E_t(v) + max_u [ α_{t-1}(u) + T_{u,v} + A_Ω[u,v] ]  (A_Ω = -10^4 sur 49 transitions)",
    ])

    # =========================================================================
    # CHAPITRE 4 : ARCHITECTURE LOGICIELLE, BASE DE DONNÉES ET API REST
    # =========================================================================
    doc.add_heading_1("4. Conception Logicielle, Base de Données MySQL et API REST")
    doc.add_paragraph(
        "L'application adopte une architecture en 4 couches : (1) Interface Web monopage à 5 onglets (frontend/index.html, FR/EN/AR), "
        "(2) API REST duale (backend/api/server.py : serveur standard ThreadingHTTPServer + application FastAPI optionnelle), "
        "(3) Moteur neuro-symbolique & prosodique (algebra.py, model_torch.py, metarab_prosody.py), et (4) Persistance hybride "
        "(backend/db/repository.py) connectée en priorité à MySQL (127.0.0.1:3306/metarab, InnoDB, utf8mb4_bin) avec repli "
        "transparent sur le miroir local SQLite (data/metarab_fibotri_mysql.db)."
    )

    doc.add_table(
        headers=["Table SQL (schema_mysql_hybrid.sql)", "Domaine", "Compteur Live", "Rôle dans le système"],
        rows=[
            ["ref_bahr", "Metarab ('Arūḍ)", f"{table_counts.get('ref_bahr', 93)}", "16 Buḥūr canoniques (B1..B16) et leurs 93 déclinaisons (TAME, WAFI, MAJZOE...)."],
            ["ref_rhythm", "Metarab ('Arūḍ)", f"{table_counts.get('ref_rhythm', 47)}", "8 pieds racines (T1..T8) et 39 Ziḥāfāt/`Ilal (T11..T86) avec valeur binaire RTL."],
            ["type_tb", "Metarab ('Arūḍ)", f"{table_counts.get('type_tb', 826144):,}".replace(",", " "), "Associations positionnelles HACHW, AROUD, DARB entre ref_bahr et ref_rhythm."],
            ["ref_alphabet", "Metarab ('Arūḍ)", f"{table_counts.get('ref_alphabet', 32)}", "Classification phonologique des lettres (SOLAIRE, LUNAIRE, MADD, HAMZA)."],
            ["bahr_combine_bis", "Metarab ('Arūḍ)", f"{table_counts.get('bahr_combine_bis', 7521):,}".replace(",", " "), "7 521 signatures binaires RTL d'hémistiches servant à l'identification des mètres."],
            ["bahr_combine", "Metarab ('Arūḍ)", f"{table_counts.get('bahr_combine', 590410):,}".replace(",", " "), "Signatures binaires de vers complets (Bayt = Ṣadr + 'Ajuz)."],
            ["datasets & training_samples", "FiboTri ML", f"{table_counts.get('datasets', 6)} / {table_counts.get('training_samples', 36)}", "Catalogue des corpus et tenseurs JSON bornés (CHECK letter_count BETWEEN 1 AND 200)."],
            ["training_runs & epoch_metrics", "FiboTri MLOps", f"{table_counts.get('training_runs', 24)} / {table_counts.get('epoch_metrics', 470)}", "Traçabilité des sessions d'entraînement et courbes Loss/DER/WER/PVR par époque."],
            ["bayt_scansion_logs", "Pont Hybride", f"{table_counts.get('bayt_scansion_logs', 107)}", "Journal liant vers vocalisés, signatures RTL, vecteurs Y_tri et décomposition Tafā'īl."],
        ],
        col_widths_pct=[24, 15, 16, 45],
        font_size_pt=8.0,
    )

    doc.add_heading_2("4.1. Catalogue des Endpoints REST Hybrides (backend/api/server.py)")
    doc.add_table(
        headers=["Route HTTP", "Compatibilité JHipster", "Fonction exécutée"],
        rows=[
            ["POST /api/v1/vocalize", "—", "Vocalisation <= 200 lettres (ou 422 avec proposition de découpage), choix d'architecture, Sandhi, CRF, i18n."],
            ["POST /api/v1/segment", "—", "Découpage d'un texte de longueur arbitraire en segments <= 200 lettres sans couper les mots."],
            ["GET /api/v1/corpus/list | POST /ingest | /audit", "—", "Gestion des corpus, ingestion adaptative (Poetry_Aroud, MSA, Classical, Metarab_Bahr_Combine) et réparation Anti-00."],
            ["POST /api/v1/train/start | GET /train/latest", "—", "Lancement et suivi des runs d'entraînement (+ WebSocket /ws/v1/train/{run_id} sous FastAPI)."],
            ["GET /api/v1/benchmark/summary", "—", "Spécifications modèles, séquences (R_n, u_n, T_n), ablation et exports LaTeX / CSV."],
            ["POST /api/v1/metarab/analyse-bayt", "/api/_search/ref-bahrs/baitbykey", "Scansion d'un Bayt (Ṣadr + 'Ajuz), projection π, détection Baḥr, Tafā'īl et journalisation MySQL."],
            ["POST /api/v1/metarab/search-tafail", "/api/_search/ref-bahrs/bahrbybait", "Identification du Baḥr depuis une séquence de 2 à 8 Tafā'īl (T1..T86 ou binaires)."],
            ["GET /api/v1/metarab/analyser-mot", "/api/analyser-mot", "Déclinaison morpho-prosodique d'un mot sur les 4 cas avec codes tripolaires et signature RTL."],
            ["GET /api/v1/metarab/referential | /logs | /health | /db/mysql-status", "—", "Référentiel des 16 Buḥūr / 47 Tafā'īl, historique des scansions, santé et compteurs SQL."],
        ],
        col_widths_pct=[28, 25, 47],
        font_size_pt=7.9,
    )

    # =========================================================================
    # CHAPITRE 5 : RÉALISATION LOGICIELLE MODULE PAR MODULE
    # =========================================================================
    doc.add_heading_1("5. Réalisation Logicielle Module par Module")
    doc.add_table(
        headers=["Module / Fichier", "Symboles Principaux Implémentés", "Responsabilité Technique"],
        rows=[
            [
                "run_studio.py",
                "run_cli_demonstration(), main()",
                "Lanceur CLI (--demo --lang fr|en|ar) et serveur web HTTP sur http://127.0.0.1:8000.",
            ],
            [
                "backend/core/algebra.py",
                "clean_and_normalize_arabic(), segment_text_max_200(), parse_vocalized_text_to_tokens(), apply_contextual_transduction_rules(), compute_phonological_features_8d(), encode_text_to_tensors_200(), validate_with_fibonacci_automaton(), reconstruct_vocalized_text()",
                "Normalisation Unicode, segmentation bornée <= 200, transducteur Sandhi Table 12 & Éq. 20, feature engineering 8D et validation automate.",
            ],
            [
                "backend/core/model_torch.py",
                "FiboTriTransformer200, MultiScaleSyllabicCNN1D, FiboTriNet200, FibonacciConstrainedCRF, FiboTriCompositeLoss, get_model_architecture_spec(), _infer_morphosyntactic_priors(), viterbi_fibonacci_enforce_constraints(), run_neuro_symbolic_vocalization()",
                "Définition complète des réseaux PyTorch sous garde TORCH_AVAILABLE, moteur d'inférence POC par priors + réparation Viterbi-Fibonacci.",
            ],
            [
                "backend/core/metarab_prosody.py",
                "load_metarab_data(), compute_arud_hemistich_scansion(), decompose_rhythm_into_tafail(), search_bahr_by_rhythm_signatures(), analyze_poetic_bayt_hybrid(), search_bahr_by_tafail_sequence(), analyze_word_alkhalil_suggestions()",
                "Chargement metarab_data.json (975 Ko), Ishbā', recherche DFS en Tafā'īl, correspondance exacte/Levenshtein sur 7 521 signatures.",
            ],
            [
                "backend/core/i18n.py &\nbenchmark.py",
                "TRIPOLAR_CLASS_LABELS, format_sandhi_rule_i18n(), get_ablation_models_comparison(), generate_latex_tables(), generate_csv_export()",
                "Traductions scientifiques FR/EN/AR, tableaux d'ablation et exports LaTeX / CSV.",
            ],
            [
                "backend/db/repository.py",
                "HybridDBConnection, HybridDBCursor, get_connection(), init_db(), ingest_corpus_text(), audit_and_repair_dataset(), create_and_simulate_training_run(), log_bayt_scansion()",
                "Double pilote MySQL live / SQLite fallback, initialisation des tables, ingestion multi-format, audit Anti-00 et suivi MLOps.",
            ],
            [
                "backend/api/server.py &\nfrontend/index.html",
                "FiboTriStudioHTTPHandler, app (FastAPI), handle_*(), switchTab() (5 onglets)",
                "Exposition REST + WebSocket, service des PDF/images Metarab, interface interactive à 5 modules.",
            ],
        ],
        col_widths_pct=[21, 39, 40],
        font_size_pt=7.9,
    )

    # =========================================================================
    # CHAPITRE 6 : VALIDATION, SUITE DE TESTS & ÉTUDES DE CAS NUMÉRIQUES
    # =========================================================================
    doc.add_page_break()
    doc.add_heading_1("6. Validation, Tests et Études de Cas Numériques Vérifiées")
    doc.add_paragraph(
        "La suite tests/test_fibotri_poc.py vérifie via 13 méthodes de test les récurrences combinatoires, la matrice P_π (15×7), "
        "le masque A_Ω (15×15), le transducteur Sandhi, le découpage <= 200, le schéma MySQL hybride, la scansion exacte de 4 vers "
        "canoniques (Imru' al-Qays -> B1, Al-Mutanabbī -> B3, 'Antarah -> B5, Ash-Shābbī -> B15), le support FR/EN/AR, "
        "le serveur HTTP live et la spécification/instantiation de FiboTriTransformer200."
    )

    # Exécution en direct sur les cas canoniques
    enc1 = encode_text_to_tensors_200("قَرَأْتُ الْكِتَابَ", apply_sandhi=True)
    enc2 = encode_text_to_tensors_200("أُغَنِّي الشِّعْرَ", apply_sandhi=True)
    enc3 = encode_text_to_tensors_200("الضَّالِّ وَالْعَامَّ حَارٌّ", apply_sandhi=True)
    corrupt_txt = "قَرَأْتْ الْكِتَابْ فِي الْمَسْجِدْ"
    enc4_raw = encode_text_to_tensors_200(corrupt_txt, apply_sandhi=False)
    voc4_rep = run_neuro_symbolic_vocalization(corrupt_txt, use_fibo_crf=True, apply_sandhi=True)
    bayt1 = analyze_poetic_bayt_hybrid(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        auto_vocalize=True,
    )
    b1_id = bayt1["bahr_identification"]

    doc.add_heading_2("6.1. Exemples numériques calculés dynamiquement par le moteur")
    doc.add_table(
        headers=["Cas d'étude", "Entrée / Sortie vocalisée", "Métriques & Signatures calculées en direct", "Règles activées"],
        rows=[
            [
                "Cas 1\nSandhi Cas 1 & Lunaire",
                f"قَرَأْتُ الْكِتَابَ\n-> {enc1.vocalized_text}",
                f"n_act={enc1.validation.active_letter_count}, l={enc1.validation.binary_length_l}, B_l(1)={enc1.validation.hamming_weight}\n"
                f"LTR: {enc1.validation.bit_sequence_ltr} | RTL: {enc1.validation.bit_sequence_rtl}\nPVR={enc1.validation.pvr_rate:.2f}%",
                ", ".join(r["rule"] for r in enc1.sandhi_rules),
            ],
            [
                "Cas 2\nSandhi Cas 2 & Solaire",
                f"أُغَنِّي الشِّعْرَ\n-> {enc2.vocalized_text}",
                f"n_act={enc2.validation.active_letter_count}, l={enc2.validation.binary_length_l}, B_l(1)={enc2.validation.hamming_weight}\n"
                f"LTR: {enc2.validation.bit_sequence_ltr} | RTL: {enc2.validation.bit_sequence_rtl}\nPVR={enc2.validation.pvr_rate:.2f}% (3 φ consécutifs)",
                ", ".join(r["rule"] for r in enc2.sandhi_rules),
            ],
            [
                "Cas 3\nÉquation 20 (Madd+Chadda)",
                f"الضَّالِّ وَالْعَامَّ حَارٌّ\n-> {enc3.vocalized_text}",
                f"n_act={enc3.validation.active_letter_count}, l={enc3.validation.binary_length_l}, B_l(1)={enc3.validation.hamming_weight}\n"
                f"LTR: {enc3.validation.bit_sequence_ltr} | RTL: {enc3.validation.bit_sequence_rtl}\nPVR={enc3.validation.pvr_rate:.2f}%",
                ", ".join(r["rule"] for r in enc3.sandhi_rules),
            ],
            [
                "Cas 4\nAudit & Réparation Anti-00",
                f"Brut : {corrupt_txt}\nRéparé : {voc4_rep['vocalized_text']}",
                f"Brut : LTR={enc4_raw.validation.bit_sequence_ltr}, viol={enc4_raw.validation.violations_count}, PVR={enc4_raw.validation.pvr_rate:.2f}%\n"
                f"Réparé : LTR={voc4_rep['fibonacci_validation']['bit_sequence_ltr']}, repairs={voc4_rep['crf_repairs_count']}, PVR={voc4_rep['fibonacci_validation']['pvr_rate']:.2f}%",
                "Viterbi-CRF + Sandhi Cas 1 & 2 + Lām Lunaire",
            ],
            [
                "Cas 5\nScansion Bayt (Imru' al-Qays)",
                f"Ṣadr : {bayt1['sadr']['vocalized_text']}\n'Ajuz : {bayt1['ajuz']['vocalized_text']}",
                f"RTL Ṣadr : {bayt1['sadr']['valeur_rhythm_rtl']}\nRTL 'Ajuz : {bayt1['ajuz']['valeur_rhythm_rtl']}\n"
                f"Baḥr : {b1_id['bahr_code']} {b1_id['bahr_nom_ar']} ({b1_id['bahr_style']}, sim={b1_id['similarity']*100:.0f}%)",
                f"{b1_id['match_type']}\nṢadr Tafā'īl : " + " | ".join(f"{t['rhythm_nom_ar']}({t['transforme']})" for t in b1_id["sadr_tafail"]),
            ],
        ],
        col_widths_pct=[15, 25, 36, 24],
        font_size_pt=7.8,
    )

    doc.add_heading_2("6.2. Tableau d'ablation comparative (backend/core/benchmark.py)")
    ablation = get_ablation_models_comparison(lang="fr")
    doc.add_table(
        headers=["Modèle ML", "Encodage", "DER (+I'rāb)", "DER (-I'rāb)", "WER (+I'rāb)", "WER (-I'rāb)", "PVR", "Latence"],
        rows=[
            [
                r["model"],
                r["encoding"],
                f"{r['der_with_case']:.2f} %",
                f"{r['der_without_case']:.2f} %",
                f"{r['wer_with_case']:.2f} %",
                f"{r['wer_without_case']:.2f} %",
                f"{r['pvr_rate']:.2f} %",
                f"{r['latency_ms']:.1f} ms",
            ]
            for r in ablation
        ],
        col_widths_pct=[24, 20, 9, 9, 9, 9, 10, 10],
        font_size_pt=7.6,
    )

    # =========================================================================
    # CHAPITRE 7 : ANALYSE CRITIQUE, LIMITES & FEUILLE DE ROUTE
    # =========================================================================
    doc.add_heading_1("7. Analyse Critique, Limites Actuelles et Feuille de Route")
    doc.add_callout_box(
        "Transparence POC vs Entraînement Profond",
        f"Sur l'environnement actuel (Python 3.9, PyTorch installé : {TORCH_AVAILABLE}), toute la chaîne déterministe, "
        "algébrique, prosodique (Metarab), API et SQL est pleinement opérationnelle. En revanche, run_neuro_symbolic_vocalization() "
        "exécute encore un moteur d'inférence heuristique/lexical (_infer_morphosyntactic_priors + Sandhi + Viterbi-Fibonacci) et "
        "create_and_simulate_training_run() simule analytiquement les métriques d'entraînement ; par ailleurs, la table training_samples "
        f"ne contient actuellement que {table_counts.get('training_samples', 36)} séquences de référence, ce qui est insuffisant pour "
        "entraîner 10,57 M de paramètres from scratch.",
        border_color="D97706",
        bg_color="FFFBEB",
        title_color="92400E",
    )

    doc.add_heading_2("7.1. Quatre chantiers techniques prioritaires pour l'industrialisation")
    doc.add_bullet(
        "1. Correctifs PyTorch avant le 1er entraînement (model_torch.py) :",
        "Masquer strictement les positions <PAD> (y_tri != 0) dans FiboTriCompositeLoss (F.kl_div avec reduction='none' au lieu de "
        "'batchmean' et masquage de l_fibo sur paires actives), activer norm_first=True (Pre-LN) dans TransformerEncoderLayer, remettre "
        "à zéro les positions de padding en sortie du CNN front-end, et ajouter la log-vraisemblance CRF (forward algorithm) pour apprendre "
        "la matrice de transitions.",
    )
    doc.add_bullet(
        "2. Remplacement du placeholder ctx_emb (192D) via MiniLM :",
        "Actuellement ctx_emb(char_ids) est un embedding statique redondant avec char_emb. Deux voies d'évolution : (A) aligner "
        "microsoft/Multilingual-MiniLM-L12-H384 (sous-mots -> caractères via offset_mapping, projeté 384 -> 192) dans le slot ctx_emb ; "
        "ou (B) distiller par la méthode MiniLMv2 (relations Q-Q, K-K, V-V) un professeur arabe spécialisé (CAMeL-BERT-CA / AraBERTv2) "
        "vers un FiboTriTransformer200 léger à 4–6 couches.",
    )
    doc.add_bullet(
        "3. Constitution d'un dataset tensoriel massif (.pt) :",
        "Ingérer 50 000 à 300 000+ segments <= 200 lettres (Tashkeela, MSA vérifié, corpus poétiques 'Arūḍ), filtrer sur "
        "validation.is_valid == True, séparer train/val/test par document entier (zéro fuite de données) et exporter en tenseurs binaires .pt.",
    )
    doc.add_bullet(
        "4. Boucle d'entraînement GPU réelle (train_fibotri.py) :",
        "Déployer sous Python 3.11 + PyTorch CUDA (Colab / Kaggle / serveur GPU) avec AdamW, Linear Warmup + Cosine Annealing, précision "
        "mixte AMP (BF16/FP16), gradient clipping et chargement du meilleur checkpoint dans run_neuro_symbolic_vocalization().",
    )

    doc.save(output_docx_path)
    return output_docx_path


if __name__ == "__main__":
    target_path = os.path.join(PROJECT_ROOT, "docs", "Conception_Realisation_Modele_FiboTri_Tachkil.docx")
    build_conception_realisation_document(target_path)
    print(f"Generated Word document: {target_path} ({os.path.getsize(target_path)} bytes)")
