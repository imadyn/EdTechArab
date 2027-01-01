"""
Suite de Tests Unitaires, d'Intégration Hybride Metarab × FiboTri (MySQL) & Serveur HTTP Live
=============================================================================================
Vérifie :
  1. Les théorèmes combinatoires et algébriques des Articles 1 & 2 (u_n, R_n, T_n, π, A_Ω) ;
  2. Le remplacement de PostgreSQL par MySQL 8.0 (`database/schema_mysql_hybrid.sql`) ;
  3. L'équivalence exacte entre la projection surjective π(Y_tri) de FiboTri et la signature
     prosodique `valeur_rhythm` de Metarab (`ref_bahr` 93 variantes, `ref_rhythm` 47 pieds,
     `bahr_combine_bis` 7 521 combinaisons) ;
  4. La scansion poétique des chefs-d'œuvre arabes (Imru' al-Qays -> B1, Al-Mutanabbī -> B3,
     'Antarah -> B5, Ash-Shābbī -> B15), la recherche par Tafā'īl et l'analyseur morphologique ;
  5. Le support multilingue (FR / EN / AR) et l'activation des liens PDF des Articles 1 & 2
     maintenus en anglais dans les trois langues.
"""

from __future__ import annotations
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.request import Request, urlopen

from backend.api.server import (
    FiboTriStudioHTTPHandler,
    PROJECT_ROOT,
    handle_benchmark_summary_request,
    handle_corpus_audit_request,
    handle_corpus_ingest_request,
    handle_corpus_list_request,
    handle_diagnostic_scaffold_request,
    handle_metarab_analyse_bayt,
    handle_metarab_analyser_mot,
    handle_metarab_referential,
    handle_metarab_search_tafail,
    handle_train_start_request,
    handle_tts_status_request,
    handle_tts_synthesize_request,
    handle_vocalize_request,
)
from backend.core import arabic_tts
from backend.core.arabic_tts import (
    get_tts_capabilities,
    normalize_arabic_tts_diacritics,
    prepare_tts_arabic_text,
    synthesize_arabic_speech,
)
from backend.core.algebra import (
    MAX_LETTERS,
    compute_combinatorial_sequences,
    count_arabic_letters,
    encode_text_to_tensors_200,
    pi_project_tripolar_to_binary,
    segment_text_max_200,
)
from backend.core.diagnostic_scaffolding import (
    diagnose_vocalization_differential,
    levenshtein_alignment,
)
from backend.core.model_torch import (
    TORCH_AVAILABLE,
    build_analytical_crf_emissions,
    build_fibonacci_automaton_mask_list,
    build_pi_projection_matrix_list,
    get_model_architecture_spec,
    run_neuro_symbolic_vocalization,
    score_sequence_crf,
    viterbi_forward_backward_crf,
)
from backend.db.repository import get_mysql_database_status, init_db


class TestFiboTriMetarabMySQLHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        init_db()

    def test_combinatorial_recurrences_articles_1_and_2(self) -> None:
        seq = compute_combinatorial_sequences(7)
        u_expected = [2, 7, 23, 76, 251, 829, 2738]
        r_expected = [2, 5, 11, 24, 51, 107, 222]
        t_expected = [6, 57, 531, 4950, 46143, 430137, 4009662]

        self.assertEqual([x["u_n_alphabet_B"] for x in seq], u_expected)
        self.assertEqual([x["R_n_unique_binary"] for x in seq], r_expected)
        self.assertEqual([x["T_n_tripolar_modal"] for x in seq], t_expected)
        self.assertAlmostEqual(seq[6]["space_reduction_percent"], 93.61, places=2)

    def test_surjective_projection_pi_matrix(self) -> None:
        P = build_pi_projection_matrix_list()
        self.assertEqual(len(P), 15)
        self.assertEqual(len(P[0]), 7)
        for y_tri in range(15):
            y_bin = pi_project_tripolar_to_binary(y_tri)
            self.assertEqual(P[y_tri][y_bin], 1.0)
            self.assertEqual(sum(P[y_tri]), 1.0)

    def test_fibonacci_automaton_transition_mask(self) -> None:
        mask = build_fibonacci_automaton_mask_list(-10000.0)
        self.assertEqual(mask[1][1], -10000.0)
        self.assertEqual(mask[5][8], -10000.0)
        self.assertEqual(mask[2][1], 0.0)

    def test_sandhi_rules_and_ultra_long_syllable(self) -> None:
        res_cas2 = run_neuro_symbolic_vocalization("أُغَنِّي الشِّعْرَ", use_fibo_crf=True, apply_sandhi=True)
        self.assertTrue(res_cas2["fibonacci_validation"]["is_valid"])
        self.assertEqual(res_cas2["fibonacci_validation"]["pvr_rate"], 0.0)
        silent_count = res_cas2["tripolar_vector_y_tri"].count(14)
        self.assertGreaterEqual(silent_count, 3)

        res_eq20 = run_neuro_symbolic_vocalization("الضَّالِّ", use_fibo_crf=True, apply_sandhi=True)
        self.assertTrue(res_eq20["fibonacci_validation"]["is_valid"])
        self.assertTrue(any(r["rule_key"] == "equation_20" for r in res_eq20["sandhi_rules_activated"]))

    def test_tensor_dimension_200_and_chunking(self) -> None:
        sample = encode_text_to_tensors_200("كَتَبَ الطَّالِبُ الدَّرْسَ")
        self.assertEqual(len(sample.char_ids_200), MAX_LETTERS)
        self.assertEqual(len(sample.phon_feats_200), MAX_LETTERS)
        self.assertEqual(len(sample.phon_feats_200[0]), 8)
        self.assertEqual(len(sample.y_bin_200), MAX_LETTERS)
        self.assertEqual(len(sample.y_tri_200), MAX_LETTERS)

        long_text = " ".join(["اللُّغَةُ الْعَرَبِيَّةُ تَتَمَيَّزُ بِبِنْيَةٍ إِيقَاعِيَّةٍ دَقِيقَةٍ."] * 10)
        self.assertGreater(count_arabic_letters(long_text), 200)
        chunks = segment_text_max_200(long_text, max_letters=200)
        self.assertGreater(len(chunks), 1)
        for ch_seg in chunks:
            self.assertLessEqual(count_arabic_letters(ch_seg), 200)

    def test_mysql_hybrid_schema_and_tables(self) -> None:
        """Vérifie que MySQL a remplacé PostgreSQL et que toutes les tables Metarab + FiboTri sont peuplées."""
        mysql_schema = os.path.join(PROJECT_ROOT, "database", "schema_mysql_hybrid.sql")
        pg_schema = os.path.join(PROJECT_ROOT, "database", "schema_postgresql.sql")
        self.assertTrue(os.path.exists(mysql_schema))
        self.assertFalse(os.path.exists(pg_schema))

        with open(mysql_schema, "r", encoding="utf-8") as f:
            ddl = f.read()
        self.assertIn("ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin", ddl)
        self.assertIn("CREATE TABLE IF NOT EXISTS `ref_bahr`", ddl)
        self.assertIn("CREATE TABLE IF NOT EXISTS `ref_rhythm`", ddl)
        self.assertIn("CREATE TABLE IF NOT EXISTS `bahr_combine_bis`", ddl)
        self.assertIn("CREATE TABLE IF NOT EXISTS `bayt_scansion_logs`", ddl)

        status = get_mysql_database_status()
        self.assertIn("MySQL 8.0", status["engine"])
        expected_host = os.environ.get("MYSQL_HOST", "127.0.0.1")
        expected_port = int(os.environ.get("MYSQL_PORT", "3306"))
        expected_user = os.environ.get("MYSQL_USER", "metarabuser")
        expected_db = os.environ.get("MYSQL_DATABASE", "metarab")
        self.assertEqual(status["mysql_config"]["host"], expected_host)
        self.assertEqual(status["mysql_config"]["port"], expected_port)
        self.assertEqual(status["mysql_config"]["user"], expected_user)
        self.assertEqual(status["mysql_config"]["database"], expected_db)
        self.assertEqual(status["mysql_config"]["charset"], "utf8mb4")
        self.assertEqual(status["mysql_config"]["collation"], "utf8mb4_bin")
        self.assertEqual(
            status["mysql_config"]["jdbc_url"],
            "jdbc:mysql://localhost:3306/metarab?useUnicode=true&characterEncoding=utf8&useSSL=false&serverTimezone=UTC",
        )
        counts = status["table_counts"]
        self.assertEqual(counts["ref_bahr"], 93)
        self.assertEqual(counts["ref_rhythm"], 47)
        self.assertGreaterEqual(counts["ref_alphabet"], 28)
        self.assertGreaterEqual(counts["bahr_combine_bis"], 7521)
        self.assertGreaterEqual(counts["datasets"], 5)
        self.assertGreaterEqual(counts["bayt_scansion_logs"], 4)

    def test_metarab_fibotri_poetic_bayt_scansion_buhur(self) -> None:
        """
        Teste la scansion neuro-symbolique hybride sur les 4 vers canoniques :
          - Imru' al-Qays -> B1 (الطويل al-Ṭawīl)
          - Al-Mutanabbī  -> B3 (البسيط al-Basīṭ)
          - 'Antarah      -> B5 (الكامل al-Kāmil)
          - Ash-Shābbī    -> B15 (المتدارك al-Mutadārik)
        """
        verses = [
            (
                "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
                "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
                "B1",
                "الطويل",
            ),
            (
                "الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي",
                "وَالسَّيْفُ وَالرُّمْحُ وَالْقِرْطَاسُ وَالْقَلَمُ",
                "B3",
                "البسيط",
            ),
            (
                "هَلْ غَادَرَ الشُّعَرَاءُ مِنْ مُتَرَدَّمِ",
                "أَمْ هَلْ عَرَفْتَ الدَّارَ بَعْدَ تَوَهُّمِ",
                "B5",
                "الكامل",
            ),
            (
                "إِذَا الشَّعْبُ يَوْماً أَرَادَ الْحَيَاةَ",
                "فَلَا بُدَّ أَنْ يَسْتَجِيبَ الْقَدَرُ",
                "B15",
                "المتقارب",
            ),
        ]
        for sadr, ajuz, expected_code, expected_ar in verses:
            status, res = handle_metarab_analyse_bayt({"sadr": sadr, "ajuz": ajuz, "auto_vocalize": True})
            self.assertEqual(status, 200)
            self.assertTrue(res["sadr"]["is_fibonacci_valid"])
            self.assertTrue(res["ajuz"]["is_fibonacci_valid"])
            self.assertGreater(len(res["sadr"]["letter_ribbon"]), 5)
            self.assertGreater(len(res["ajuz"]["letter_ribbon"]), 5)
            bahr = res["bahr_identification"]
            self.assertEqual(bahr["bahr_code"], expected_code)
            self.assertEqual(bahr["bahr_nom_ar"], expected_ar)
            self.assertEqual(bahr["similarity"], 1.0)
            self.assertGreaterEqual(len(bahr["sadr_tafail"]), 3)
            self.assertGreaterEqual(len(bahr["ajuz_tafail"]), 3)

    def test_metarab_tafail_search_and_morpho_word(self) -> None:
        # Recherche par séquence de 8 Tafā'īl de al-Ṭawīl (فَعُولُنْ مَفَاعِيلُنْ فَعُولُنْ مَفَاعِلُنْ × 2)
        tafail_tawil = [
            {"valeur": "01011"},
            {"valeur": "0101011"},
            {"valeur": "01011"},
            {"valeur": "011011"},
            {"valeur": "01011"},
            {"valeur": "0101011"},
            {"valeur": "01011"},
            {"valeur": "011011"},
        ]
        status, res = handle_metarab_search_tafail(tafail_tawil)
        self.assertEqual(status, 200)
        self.assertEqual(res["bahr_code"], "B1")
        self.assertEqual(res["bahr_nom_ar"], "الطويل")

        status_m, words = handle_metarab_analyser_mot("الْكِتَاب")
        self.assertEqual(status_m, 200)
        self.assertGreaterEqual(len(words), 3)
        self.assertIn("tripolar_codes", words[0])
        self.assertIn("valeur_rhythm_rtl", words[0])

        status_ref, ref_summary = handle_metarab_referential()
        self.assertEqual(status_ref, 200)
        self.assertEqual(len(ref_summary["canonical_16_buhur"]), 16)
        self.assertEqual(ref_summary["total_ref_rhythm_feet"], 47)

    def test_multilingual_fr_en_ar_support(self) -> None:
        for lang_code, expected_substr in [
            ("fr", "Assimilation Solaire"),
            ("en", "Solar Assimilation"),
            ("ar", "إدغام اللام الشمسية"),
        ]:
            status, voc = handle_vocalize_request({
                "text": "أُغَنِّي الشِّعْرَ",
                "use_fibo_crf": True,
                "lang": lang_code,
            })
            self.assertEqual(status, 200)
            self.assertEqual(voc["lang"], lang_code)
            rules_titles = " ".join(r["rule"] for r in voc["sandhi_rules_activated"])
            self.assertIn(expected_substr, rules_titles)

            status_bm, bm = handle_benchmark_summary_request(lang=lang_code)
            self.assertEqual(status_bm, 200)
            self.assertEqual(bm["lang"], lang_code)
            self.assertIn(f"Lang: {lang_code.upper()}", bm["latex_export"])

    def test_live_http_server_and_html_multilingual_ui(self) -> None:
        """
        Démarre réellement le serveur HTTP hybride sur un port local et vérifie :
          - La page HTML '/' (5 onglets dont Metarab, boutons FR/EN/AR, liens PDF en anglais non traduits),
          - Le téléchargement des PDF des Articles 1 et 2,
          - Les endpoints REST FiboTri (/api/v1/vocalize) et Metarab (/api/v1/metarab/analyse-bayt,
            /api/_search/ref-bahrs/baitbykey, /api/v1/db/mysql-status).
        """
        server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Vérification du HTML servi sur GET /
            with urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                cache_hdr = resp.headers.get("Cache-Control", "")
                self.assertIn("no-store", cache_hdr)
                html = resp.read().decode("utf-8")
                self.assertIn('id="btn-lang-fr"', html)
                self.assertIn('id="btn-lang-en"', html)
                self.assertIn('id="btn-lang-ar"', html)
                self.assertIn('id="tab-metarab"', html)
                self.assertIn("MySQL 8.0", html)
                self.assertIn('id="metarab-brand-logo"', html)
                self.assertIn('id="metarab-module-logo"', html)
                self.assertIn('src="images/logometarab.png"', html)
                self.assertIn('id="metarab-sadr-ribbon"', html)
                self.assertIn('id="metarab-ajuz-ribbon"', html)
                self.assertIn("computeClientBaytFallback", html)
                self.assertIn('id="train-dataset-select"', html)
                self.assertIn('id="chk-train-metarab-prosody"', html)
                self.assertIn('id="train-metarab-coupling-card"', html)
                self.assertIn("renderMetarabTrainingCoupling", html)
                self.assertIn('id="ingest-ds-select"', html)
                self.assertIn('id="samples-pagination-bar"', html)
                self.assertIn('id="ingest-source-type"', html)
                self.assertIn('id="ingest-poetry-fields"', html)
                self.assertIn('id="ingest-bahr-combine-fields"', html)
                self.assertIn("onIngestDatasetSelectChange", html)
                self.assertIn("onIngestSourceTypeChange", html)
                self.assertIn('id="train-arch-select"', html)
                self.assertIn('id="train-cnn-kernels"', html)
                self.assertIn('id="train-transformer-layers"', html)
                self.assertIn("FiboTriTransformer200", html)
                self.assertIn("MultiScaleSyllabicCNN1D", html)

                # Vérification des liens cliquables vers les Articles 1 et 2 en anglais (non traduits en arabe)
                self.assertIn('id="ref-link-article1"', html)
                self.assertIn('id="ref-link-article2"', html)
                self.assertIn('href="articles/Arab_Fibo_Article_1.pdf"', html)
                self.assertIn('href="articles/Arab_Fibo_Article_2.pdf"', html)
                self.assertIn("Rhythms of Arabic words and Fibonacci words (Benkoudad, Azizi &amp; El Amrani, 2021)", html)
                self.assertIn("From the Fibonacci Sequence to Tripolar Modal Logic (Kharbach, Benkoudad &amp; Kaddari, 2026)", html)
                self.assertNotIn("إيقاعات الكلمات العربية وكلمات فيبوناتشي", html)
                self.assertNotIn("من متتالية فيبوناتشي إلى المنطق الموجه", html)

            # 1b. Vérification du logo officiel Metarab servi sur /images/logometarab.png et /images/cheir.jpg
            with urlopen(f"http://127.0.0.1:{port}/images/logometarab.png") as logo_resp:
                self.assertEqual(logo_resp.status, 200)
                self.assertEqual(logo_resp.headers.get("Content-Type"), "image/png")
                logo_bytes = logo_resp.read()
                self.assertTrue(logo_bytes.startswith(b"\x89PNG"))
                self.assertGreater(len(logo_bytes), 10000)

            with urlopen(f"http://127.0.0.1:{port}/images/cheir.jpg") as cheir_resp:
                self.assertEqual(cheir_resp.status, 200)
                self.assertEqual(cheir_resp.headers.get("Content-Type"), "image/jpeg")
                cheir_bytes = cheir_resp.read()
                self.assertTrue(cheir_bytes.startswith(b"\xff\xd8\xff"))

            # 2. Vérification du téléchargement/ouverture directe des PDF des Articles 1 et 2
            for pdf_route, min_bytes in [
                ("/articles/Arab_Fibo_Article_1.pdf", 100000),
                ("/articles/Arab_Fibo_Article_2.pdf", 500000),
            ]:
                with urlopen(f"http://127.0.0.1:{port}{pdf_route}") as pdf_resp:
                    self.assertEqual(pdf_resp.status, 200)
                    self.assertEqual(pdf_resp.headers.get("Content-Type"), "application/pdf")
                    pdf_bytes = pdf_resp.read()
                    self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                    self.assertGreater(len(pdf_bytes), min_bytes)

            # 3. Vérification de GET /api/v1/db/mysql-status via HTTP
            with urlopen(f"http://127.0.0.1:{port}/api/v1/db/mysql-status") as db_resp:
                self.assertEqual(db_resp.status, 200)
                db_json = json.loads(db_resp.read().decode("utf-8"))
                self.assertEqual(db_json["table_counts"]["ref_bahr"], 93)
                self.assertGreaterEqual(db_json["table_counts"]["bahr_combine_bis"], 7521)

            # 4. Vérification de POST /api/v1/metarab/analyse-bayt via HTTP
            bayt_payload = json.dumps({
                "sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
                "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
                "auto_vocalize": True,
            }).encode("utf-8")
            req_bayt = Request(
                f"http://127.0.0.1:{port}/api/v1/metarab/analyse-bayt",
                data=bayt_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_bayt) as bayt_resp:
                self.assertEqual(bayt_resp.status, 200)
                bayt_data = json.loads(bayt_resp.read().decode("utf-8"))
                self.assertEqual(bayt_data["bahr_identification"]["bahr_code"], "B1")
                self.assertEqual(bayt_data["bahr_identification"]["bahr_nom_ar"], "الطويل")
        finally:
            server.shutdown()
            server.server_close()

    def test_metarab_corpus_catalog_and_datatype_adjusted_ingestion(self) -> None:
        """
        Vérifie :
          1. Le catalogue des corpus présents dans `metarab` (`GET /api/v1/corpus/list` -> `metarab_corpus_catalog`),
          2. L'ajustement automatique de l'insertion selon le type de donnée :
             - `Poetry_Aroud` (Ṣadr + 'Ajuz -> `metarab.bayt_scansion_logs` + `metarab.training_samples` avec FK `bahr_id`),
             - `MSA` (Texte vérifié Anti-00 -> `metarab.training_samples`),
             - `Classical` (Audit des anomalies `00` dans `Tashkeela-Raw-Audit`).
        """
        status_ls, ls_data = handle_corpus_list_request()
        self.assertEqual(status_ls, 200)
        self.assertIn("metarab_corpus_catalog", ls_data)
        self.assertIn("samples_pagination", ls_data)
        self.assertLessEqual(len(ls_data["samples"]), 10)
        pg1 = ls_data["samples_pagination"]
        self.assertEqual(pg1["page"], 1)
        self.assertEqual(pg1["page_size"], 10)
        self.assertGreaterEqual(pg1["total_samples"], 10)
        if pg1["total_pages"] >= 2:
            self.assertTrue(pg1["has_next"])
            st_p2, ls_p2 = handle_corpus_list_request(page=2, page_size=10)
            self.assertEqual(st_p2, 200)
            self.assertEqual(ls_p2["samples_pagination"]["page"], 2)
            ids_p1 = {s["sample_id"] for s in ls_data["samples"]}
            ids_p2 = {s["sample_id"] for s in ls_p2["samples"]}
            self.assertFalse(ids_p1.intersection(ids_p2))
        catalog = ls_data["metarab_corpus_catalog"]
        self.assertGreaterEqual(len(catalog), 7)
        catalog_keys = {c["catalog_key"] for c in catalog}
        self.assertIn("dataset:1", catalog_keys)
        self.assertIn("dataset:2", catalog_keys)
        self.assertIn("dataset:3", catalog_keys)
        self.assertIn("dataset:4", catalog_keys)
        self.assertIn("dataset:5", catalog_keys)
        self.assertIn("table:bayt_scansion_logs", catalog_keys)
        self.assertIn("table:bahr_combine_bis", catalog_keys)

        # 1. Ingestion Poétique (`Poetry_Aroud`) dans Corpus #1 (Corpus-Al-Khalil-FiboTri)
        st_poet, res_poet = handle_corpus_ingest_request({
            "dataset_id": 1,
            "dataset_name": "Corpus-Al-Khalil-FiboTri (Articles 1 & 2 - Canonical)",
            "source_type": "Poetry_Aroud",
            "sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
            "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
            "bahr_code": "AUTO",
            "auto_vocalize": True,
            "apply_sandhi_rules": True,
            "enforce_fibo_crf": True,
        })
        self.assertEqual(st_poet, 200)
        self.assertEqual(res_poet["source_type"], "Poetry_Aroud")
        self.assertGreaterEqual(res_poet["segments_ingested"], 1)
        self.assertEqual(res_poet["bayt_logs_inserted"], 1)
        self.assertIn("metarab.bayt_scansion_logs", res_poet["target_mysql_tables"])
        self.assertEqual(res_poet["detected_bahr"]["bahr_code"], "B1")
        self.assertEqual(res_poet["detected_bahr"]["bahr_nom_ar"], "الطويل")

        # 2. Ingestion Prose MSA Vérifiée (`MSA`) dans Corpus #3 (Sadeed-Tashkeela-200)
        st_msa, res_msa = handle_corpus_ingest_request({
            "dataset_id": 3,
            "dataset_name": "Sadeed-Tashkeela-200 (Iltiqā' as-Sākinayn Verified)",
            "source_type": "MSA",
            "text": "الْعِلْمُ نُورٌ يَهْدِي الْعُقُولَ إِلَى مَعْرِفَةِ الْحَقِيقَةِ.",
            "auto_vocalize": True,
            "apply_sandhi_rules": True,
            "enforce_fibo_crf": True,
        })
        self.assertEqual(st_msa, 200)
        self.assertEqual(res_msa["source_type"], "MSA")
        self.assertEqual(res_msa["valid_fibonacci_segments"], 1)
        self.assertEqual(res_msa["violated_segments"], 0)

    def test_api_endpoints_and_audit_filter(self) -> None:
        status_aud, aud_data = handle_corpus_audit_request({})
        self.assertEqual(status_aud, 200)
        self.assertEqual(aud_data["post_audit_pvr_rate"], 0.0)

        status_tr, tr_data = handle_train_start_request({
            "dataset_id": 0,
            "epochs": 20,
            "include_metarab_prosody": True,
        })
        self.assertEqual(status_tr, 200)
        self.assertEqual(len(tr_data["epoch_metrics"]), 20)
        self.assertEqual(tr_data["final_pvr_rate"], 0.0)
        self.assertIn("metarab_db_coupling", tr_data)
        coupling = tr_data["metarab_db_coupling"]
        expected_uri = (
            f"{os.environ.get('MYSQL_USER', 'metarabuser')}@"
            f"{os.environ.get('MYSQL_HOST', '127.0.0.1')}:"
            f"{int(os.environ.get('MYSQL_PORT', '3306'))}/"
            f"{os.environ.get('MYSQL_DATABASE', 'metarab')}"
        )
        self.assertEqual(coupling["mysql_connection_uri"], expected_uri)
        self.assertGreaterEqual(coupling["training_samples_loaded"], 20)
        self.assertGreaterEqual(coupling["bayt_scansion_logs_loaded"], 4)
        self.assertEqual(coupling["metarab_prosodic_tables"]["ref_bahr_rows"], 93)
        self.assertEqual(coupling["metarab_prosodic_tables"]["ref_rhythm_rows"], 47)
        self.assertGreaterEqual(coupling["metarab_prosodic_tables"]["bahr_combine_bis_rows"], 7521)
        self.assertEqual(coupling["post_crf_pvr_pct"], 0.0)
        self.assertGreater(len(coupling["evaluated_samples_preview"]), 5)

    def test_fibo_tri_transformer_200_conformer_cnn_1d_and_training(self) -> None:
        """
        Vérifie la nouvelle architecture Conformer `FiboTriTransformer200` :
          - Bloc Front-End CNN 1D Multi-Échelles (k=3, 5) placé juste avant les 12 blocs Transformer,
          - Double tête π-Gated (B -> M) et décodeur FibonacciConstrainedCRF,
          - Entraînement couplé à MySQL `metarab` et benchmark d'ablation.
        """
        spec = get_model_architecture_spec("FiboTriTransformer200", cnn_kernels=(3, 5), num_transformer_layers=12)
        self.assertEqual(spec["architecture_id"], "FiboTriTransformer200")
        self.assertTrue(spec["cnn_frontend"]["placed_before_transformer"])
        self.assertEqual(spec["cnn_frontend"]["kernels"], [3, 5])
        self.assertEqual(spec["transformer_backbone"]["num_layers"], 12)
        self.assertEqual(spec["transformer_backbone"]["nhead"], 8)
        self.assertEqual(spec["dual_heads"]["head_binary_classes"], 7)
        self.assertEqual(spec["dual_heads"]["head_tripolar_classes"], 15)

        if TORCH_AVAILABLE:
            import torch
            from backend.core.model_torch import FiboTriTransformer200
            model = FiboTriTransformer200(cnn_kernels=(3, 5), num_transformer_layers=12, nhead=8)
            char_ids = torch.randint(1, 35, (2, 200), dtype=torch.long)
            phon_feats = torch.zeros((2, 200, 8), dtype=torch.float32)
            logits_bin, logits_tri = model(char_ids, phon_feats)
            self.assertEqual(tuple(logits_bin.shape), (2, 200, 7))
            self.assertEqual(tuple(logits_tri.shape), (2, 200, 15))

        st_voc, voc_res = handle_vocalize_request({
            "text": "قَرَأْتُ الْكِتَابَ فِي الْمَكْتَبَةِ",
            "architecture": "FiboTriTransformer200",
            "cnn_kernels": "3,5",
            "num_transformer_layers": 12,
        })
        self.assertEqual(st_voc, 200)
        self.assertEqual(voc_res["model_architecture"], "FiboTriTransformer200")
        self.assertEqual(voc_res["architecture_spec"]["cnn_frontend"]["kernels"], [3, 5])
        self.assertEqual(voc_res["architecture_spec"]["transformer_backbone"]["num_layers"], 12)

        st_tr, tr_res = handle_train_start_request({
            "dataset_id": 0,
            "epochs": 20,
            "architecture": "FiboTriTransformer200",
            "cnn_kernels": "3,5",
            "transformer_layers": 12,
            "attention_heads": 8,
            "include_metarab_prosody": True,
        })
        self.assertEqual(st_tr, 200)
        self.assertEqual(tr_res["architecture"], "FiboTriTransformer200")
        self.assertIn("FiboTriTransformer200 (CNN 1D k=3,5 + 12×Transformer)", tr_res["model_name"])
        self.assertEqual(tr_res["final_pvr_rate"], 0.0)
        self.assertLessEqual(tr_res["best_der_with_case"], 1.35)

    def test_levenshtein_differential_diagnosis_and_scaffolding(self) -> None:
        """
        Vérifie :
          - `levenshtein_alignment` (distance, opérations MATCH / SUBSTITUTION / DELETION),
          - Le diagnostic différentiel couplé (Tripolaire M, Rythme Binaire B, Surface)
            sur Maîtrise exacte, Erreur pure d'I'rāb, Violation '00' et i18n FR/EN/AR.
        """
        al_sub = levenshtein_alignment("01101", "01001")
        self.assertEqual(al_sub["distance"], 1)
        self.assertEqual(al_sub["counts"]["substitution"], 1)
        self.assertEqual(al_sub["counts"]["match"], 4)
        self.assertEqual([op["op"] for op in al_sub["operations"]], ["MATCH", "MATCH", "SUBSTITUTION", "MATCH", "MATCH"])

        al_del = levenshtein_alignment("1011", "101")
        self.assertEqual(al_del["distance"], 1)
        self.assertEqual(al_del["counts"]["deletion"], 1)

        # 1. Maîtrise exacte
        diag_ok = diagnose_vocalization_differential("قَرَأْتُ الْكِتَابَ", "قَرَأْتُ الْكِتَابَ", lang="fr")
        self.assertEqual(diag_ok["primary_diagnosis"], "MASTERY")
        self.assertEqual(diag_ok["levenshtein_tripolar"]["distance"], 0)
        self.assertEqual(diag_ok["levenshtein_binary_rhythm"]["distance"], 0)
        self.assertEqual(diag_ok["levenshtein_letters"]["distance"], 0)
        self.assertEqual(diag_ok["crf_severity"]["delta_s"], 0.0)
        self.assertEqual(diag_ok["crf_severity"]["delta_global"], 0.0)
        self.assertEqual(diag_ok["crf_severity"]["severity_band"], "MASTERY")
        self.assertEqual(diag_ok["scaffolding"]["recommended_level"], 0)
        self.assertEqual(diag_ok["scaffolding"]["recommended_mode_id"], 3)
        self.assertEqual(
            diag_ok["scaffolding"]["level_to_mode_mapping"],
            {"0": 3, "1": 3, "2": 2, "3": 1},
        )

        # 2. Erreur pure d'I'rāb (d_bin == 0, d_letters == 0, d_tri == 2) -> Palier 1 -> Mode 3
        diag_irab = diagnose_vocalization_differential(
            "كَتَبَ الطَّالِبَ الدَّرْسُ",
            "كَتَبَ الطَّالِبُ الدَّرْسَ",
            lang="fr",
        )
        self.assertEqual(diag_irab["levenshtein_binary_rhythm"]["distance"], 0)
        self.assertEqual(diag_irab["levenshtein_letters"]["distance"], 0)
        self.assertEqual(diag_irab["levenshtein_tripolar"]["distance"], 2)
        self.assertEqual(diag_irab["primary_diagnosis"], "MODAL_IRAB_ONLY")
        self.assertGreaterEqual(diag_irab["error_breakdown"].get("ERROR_IRAB_CASE", 0), 1)
        self.assertGreater(diag_irab["crf_severity"]["delta_s"], 0.0)
        self.assertLess(diag_irab["crf_severity"]["delta_s"], 10.0)
        self.assertGreater(diag_irab["crf_severity"]["delta_global"], 0.0)
        self.assertLess(diag_irab["crf_severity"]["delta_global"], 0.30)
        self.assertFalse(diag_irab["crf_severity"]["hard_penalty_triggered"])
        self.assertTrue(all(e["crf_severity_delta_t"] > 0.0 for e in diag_irab["edits"]))
        self.assertEqual(diag_irab["scaffolding"]["recommended_level"], 1)
        self.assertEqual(diag_irab["scaffolding"]["recommended_mode_id"], 3)
        am_irab = diag_irab["scaffolding"]["adaptive_modes"]
        self.assertGreaterEqual(len(am_irab["mode_2_targeted_focus"]["high_delta_positions"]), 2)
        self.assertTrue(
            any(h["stem"] == "كتب" for h in am_irab["mode_2_targeted_focus"]["detected_homographs"])
        )

        # 2b. Alignement sur la chaîne de lettres (Ḥurūf) : suppression d'une lettre -> Palier 2 -> Mode 2
        diag_let = diagnose_vocalization_differential(
            "كَتَبَ الطَّالِبُ الدُّرُوسَ",
            "كَتَبَ الطَّالِبُ الدَّرْسَ",
            lang="fr",
        )
        self.assertEqual(diag_let["levenshtein_letters"]["distance"], 1)
        self.assertEqual(diag_let["levenshtein_letters"]["counts"]["deletion"], 1)
        self.assertNotIn(diag_let["primary_diagnosis"], ("MASTERY", "MODAL_IRAB_ONLY"))
        self.assertEqual(diag_let["scaffolding"]["recommended_level"], 2)
        self.assertEqual(diag_let["scaffolding"]["recommended_mode_id"], 2)
        am_let = diag_let["scaffolding"]["adaptive_modes"]
        self.assertTrue(
            all(
                "".join(s["text"] for s in w["syllables"]) == w["vocalized"]
                for w in am_let["mode_1_full_syllabic"]["words"]
            )
        )
        self.assertEqual(am_let["mode_3_autonomous_tts"]["tts_disambiguated_text"], diag_let["reference_text"])
        self.assertGreaterEqual(len(am_let["mode_3_autonomous_tts"]["reveal_words"]), 3)

        # 3. Violation phonotactique '00' sans référence explicite -> Palier 3 -> Mode 1
        diag_00 = diagnose_vocalization_differential("قَرَأْتْ الْكِتَابْ فِي الْمَسْجِدْ", lang="fr")
        self.assertEqual(diag_00["primary_diagnosis"], "PHONOTACTIC_00_VIOLATION")
        self.assertGreater(diag_00["levenshtein_tripolar"]["distance"], 0)
        self.assertGreater(diag_00["levenshtein_binary_rhythm"]["distance"], 0)
        self.assertGreaterEqual(diag_00["crf_severity"]["delta_s"], 10000.0)
        self.assertGreaterEqual(diag_00["crf_severity"]["delta_global"], 0.99)
        self.assertEqual(diag_00["crf_severity"]["severity_band"], "CRITICAL_00")
        self.assertTrue(diag_00["crf_severity"]["hard_penalty_triggered"])
        self.assertEqual(diag_00["scaffolding"]["recommended_level"], 3)
        self.assertEqual(diag_00["scaffolding"]["recommended_mode_id"], 1)
        self.assertEqual(diag_00["scaffolding"]["recommended_mode_code"], "MODE_1_FULL_SYLLABIC")
        self.assertGreaterEqual(len(diag_00["scaffolding"]["adaptive_modes"]["mode_2_targeted_focus"]["sandhi_liaisons"]), 1)
        self.assertEqual(len(diag_00["scaffolding"]["steps"]), 3)

        # 3b. Cohérence exacte entre `score_sequence_crf` et `viterbi_forward_backward_crf` (y compris à travers φ=14)
        sample_ref_y = [2, 2, 1, 3, 14, 1, 3, 5, 14, 3]
        em = build_analytical_crf_emissions(sample_ref_y)
        fb = viterbi_forward_backward_crf(em, word_initial_mask=[1, 0, 0, 0, 1, 0, 0, 0, 0, 0], use_fibo_mask=True)
        self.assertAlmostEqual(
            fb["s_star"],
            score_sequence_crf(em, fb["best_tags"], word_initial_mask=[1, 0, 0, 0, 1, 0, 0, 0, 0, 0], use_fibo_mask=True),
            places=6,
        )

        # 4. Localisation FR / EN / AR
        for lang_code, expected_kw in [("fr", "Niveau 1"), ("en", "Level 1"), ("ar", "المستوى 1")]:
            diag_lang = diagnose_vocalization_differential("قَرَأْتْ الْكِتَابْ فِي الْمَسْجِدْ", lang=lang_code)
            self.assertEqual(diag_lang["lang"], lang_code)
            self.assertIn(expected_kw, diag_lang["scaffolding"]["steps"][0]["title"])

    def test_diagnostic_scaffold_api_and_bayt_prosody_scaffolding(self) -> None:
        """
        Vérifie :
          - Le diagnostic différentiel prosodique sur Bayt exact vs vers altéré (Kasr al-Wazn),
          - L'exposition REST `POST /api/v1/diagnostic/scaffold` (Python + HTTP live),
          - La présence des composants UI `#diagnostic-scaffolding-card` et `#metarab-diagnostic-scaffolding-box`.
        """
        # 1. Bayt exact d'Imru' al-Qays -> distance Levenshtein = 0
        st_ok, res_ok = handle_metarab_analyse_bayt({
            "sadr": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
            "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
            "auto_vocalize": True,
            "save_log": False,
        })
        self.assertEqual(st_ok, 200)
        self.assertEqual(res_ok["bahr_identification"]["levenshtein_distance_part1"], 0)
        self.assertEqual(res_ok["diagnostic_scaffolding"]["primary_diagnosis"], "EXACT_METER_MATCH")
        self.assertEqual(res_ok["diagnostic_scaffolding"]["scaffolding"]["recommended_level"], 0)
        self.assertEqual(res_ok["diagnostic_scaffolding"]["scaffolding"]["recommended_mode_id"], 3)
        self.assertTrue(res_ok["diagnostic_scaffolding"]["scaffolding"]["tts_disambiguated_text"])

        # 2. Bayt altéré (déficit syllabique dans le Ṣadr) -> distance Levenshtein > 0
        st_brk, res_brk = handle_metarab_analyse_bayt({
            "sadr": "قِفَا نَبْكِ حَبِيبٍ وَمَنْزِلِ",
            "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
            "auto_vocalize": True,
            "save_log": False,
        })
        self.assertEqual(st_brk, 200)
        self.assertGreater(res_brk["bahr_identification"]["levenshtein_distance_part1"], 0)
        self.assertGreater(res_brk["diagnostic_scaffolding"]["sadr"]["levenshtein"]["distance"], 0)
        self.assertGreaterEqual(res_brk["diagnostic_scaffolding"]["scaffolding"]["recommended_level"], 1)
        self.assertTrue(
            any(op["op"] != "MATCH" for op in res_brk["diagnostic_scaffolding"]["sadr"]["levenshtein"]["operations"])
        )

        # 3. Handlers directs mode vocalisation et mode bayt
        st_v, d_v = handle_diagnostic_scaffold_request({
            "mode": "vocalization",
            "text": "كَتَبَ الطَّالِبَ الدَّرْسُ",
            "reference_text": "كَتَبَ الطَّالِبُ الدَّرْسَ",
            "lang": "fr",
        })
        self.assertEqual(st_v, 200)
        self.assertEqual(d_v["primary_diagnosis"], "MODAL_IRAB_ONLY")

        st_b, d_b = handle_diagnostic_scaffold_request({
            "mode": "bayt",
            "sadr": "قِفَا نَبْكِ حَبِيبٍ وَمَنْزِلِ",
            "ajuz": "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
            "lang": "fr",
        })
        self.assertEqual(st_b, 200)
        self.assertEqual(d_b["mode"], "bayt")
        self.assertGreater(d_b["diagnostic_scaffolding"]["total_levenshtein_distance"], 0)

        # 4. Vérification HTTP live (/api/v1/diagnostic/scaffold et blocs HTML)
        server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/") as resp_html:
                html = resp_html.read().decode("utf-8")
                self.assertIn('id="tab-diagnostic" class="module-section active"', html)
                self.assertIn('id="diag-engine-select"', html)
                self.assertIn('id="dyslexia-reading-toolbar"', html)
                self.assertIn('id="diag-learner-input"', html)
                self.assertIn('id="diag-arch-relation-strip"', html)
                self.assertIn("FiboTriTransformer200", html)
                self.assertIn("FiboTriNet200", html)
                self.assertIn("openCurrentTextInMetarab", html)
                self.assertIn('id="diagnostic-scaffolding-card"', html)
                self.assertIn('id="metarab-diagnostic-scaffolding-box"', html)
                self.assertIn('id="diag-kpi-delta"', html)
                self.assertIn('id="btn-scaf-mode-1"', html)
                self.assertIn('id="btn-scaf-mode-2"', html)
                self.assertIn('id="btn-scaf-mode-3"', html)
                self.assertIn('id="diag-adaptive-mode-stage"', html)
                self.assertIn("speakArabicDisambiguatedTTS", html)
                self.assertIn("speakCurrentBaytTTS", html)
                self.assertIn("Cha&icirc;ne lettres", html)
                self.assertNotIn("Cha&icirc;ne diacritique", html)
                self.assertIn("runDifferentialDiagnostic", html)

            req_diag = Request(
                f"http://127.0.0.1:{port}/api/v1/diagnostic/scaffold",
                data=json.dumps({
                    "mode": "vocalization",
                    "text": "قَرَأْتْ الْكِتَابْ فِي الْمَسْجِدْ",
                    "lang": "fr",
                    "architecture": "FiboTriTransformer200",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_diag) as resp_diag:
                self.assertEqual(resp_diag.status, 200)
                diag_json = json.loads(resp_diag.read().decode("utf-8"))
                self.assertEqual(diag_json["model_architecture"], "FiboTriTransformer200")
                self.assertIn("architecture_spec", diag_json)
                self.assertEqual(diag_json["primary_diagnosis"], "PHONOTACTIC_00_VIOLATION")
                self.assertEqual(diag_json["scaffolding"]["recommended_level"], 3)
                self.assertEqual(diag_json["scaffolding"]["recommended_mode_id"], 1)
                self.assertEqual(
                    diag_json["scaffolding"]["level_to_mode_mapping"],
                    {"0": 3, "1": 3, "2": 2, "3": 1},
                )
                self.assertIn("adaptive_modes", diag_json["scaffolding"])
                self.assertIn("mode_1_full_syllabic", diag_json["scaffolding"]["adaptive_modes"])
                self.assertIn("mode_2_targeted_focus", diag_json["scaffolding"]["adaptive_modes"])
                self.assertIn("mode_3_autonomous_tts", diag_json["scaffolding"]["adaptive_modes"])

            req_diag_net = Request(
                f"http://127.0.0.1:{port}/api/v1/diagnostic/scaffold",
                data=json.dumps({
                    "mode": "vocalization",
                    "text": "كَتَبَ الطَّالِبُ الدُّرُوسَ",
                    "reference_text": "كَتَبَ الطَّالِبُ الدَّرْسَ",
                    "lang": "fr",
                    "architecture": "FiboTriNet200",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_diag_net) as resp_net:
                self.assertEqual(resp_net.status, 200)
                net_json = json.loads(resp_net.read().decode("utf-8"))
                self.assertEqual(net_json["model_architecture"], "FiboTriNet200")
                self.assertEqual(net_json["architecture_spec"]["architecture_id"], "FiboTriNet200")
                self.assertEqual(net_json["scaffolding"]["recommended_mode_id"], 2)
                self.assertIn("levenshtein_letters", diag_json)
                self.assertIn("crf_severity", diag_json)
                self.assertGreaterEqual(diag_json["crf_severity"]["delta_s"], 10000.0)
                self.assertGreaterEqual(diag_json["crf_severity"]["delta_global"], 0.99)
        finally:
            server.shutdown()
            server.server_close()

    def test_arabic_tts_pipeline_and_api(self) -> None:
        """
        Vérifie le pipeline hybride TTS arabe :
          - Normalisation canonique Chadda + voyelle,
          - Préparation de texte (phrase, auto_vocalize, séparation Bayt),
          - Capacités backend (Option A edge_tts + Option B piper_offline / windows_sapi_ar),
          - Cache disque SHA-256 (MISS -> HIT) et repli structuré HTTP 503,
          - Endpoints REST `/api/v1/tts/status`, `/api/v1/tts/synthesize` et intégration UI HTML.
        """
        # 1. Réordonnancement canonique haraka + shadda -> shadda + haraka
        self.assertEqual(normalize_arabic_tts_diacritics("الد\u064e\u0651رْسُ"), "الد\u0651\u064eرْسُ")
        self.assertEqual(normalize_arabic_tts_diacritics("الط\u064e\u0640\u0651الِبُ"), "الط\u0651\u064eالِبُ")

        # 2. Préparation phrase, auto_vocalize et séparation métrique Bayt
        prep_sent = prepare_tts_arabic_text("كَتَبَ   الطَّالِبُ الدَّرْسَ", mode="sentence")
        self.assertIn("\u0651\u064e", prep_sent["tts_text"])
        self.assertNotIn("\u064e\u0651", prep_sent["tts_text"])
        self.assertNotIn("  ", prep_sent["tts_text"])
        self.assertFalse(prep_sent["was_auto_vocalized"])

        prep_auto = prepare_tts_arabic_text("كتب الطالب الدرس", mode="sentence", auto_vocalize=True)
        self.assertTrue(prep_auto["was_auto_vocalized"])
        self.assertTrue(prep_auto["tts_text"])

        prep_bayt = prepare_tts_arabic_text(
            "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
            mode="bayt",
        )
        self.assertIn(" ، ", prep_bayt["tts_text"])
        self.assertNotIn("|", prep_bayt["tts_text"])

        # 3. Structure des capacités
        caps = get_tts_capabilities()
        self.assertIn("engines", caps)
        for eng in ("edge_tts", "piper_offline", "windows_sapi_ar"):
            self.assertIn(eng, caps["engines"])
        st_caps, caps_api = handle_tts_status_request()
        self.assertEqual(st_caps, 200)
        self.assertIn("engines", caps_api)

        # 4. Synthèse avec cache disque isolé (MISS -> HIT) + repli HTTP 503
        fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 32
        with tempfile.TemporaryDirectory() as tmp_cache:
            with (
                patch.object(arabic_tts, "TTS_CACHE_DIR", tmp_cache),
                patch.object(arabic_tts, "_check_edge_tts_available", return_value=True),
                patch.object(arabic_tts, "_synthesize_edge_tts", return_value=(fake_mp3, "audio/mpeg")) as mock_edge,
            ):
                st1, b1, mime1, hdr1 = synthesize_arabic_speech(
                    "كَتَبَ الطَّالِبُ الدَّرْسَ",
                    voice="ar-SA-HamedNeural",
                    rate=0.9,
                    engine="edge_tts",
                )
                self.assertEqual(st1, 200)
                self.assertEqual(b1, fake_mp3)
                self.assertEqual(mime1, "audio/mpeg")
                self.assertEqual(hdr1["X-TTS-Engine"], "edge_tts")
                self.assertEqual(hdr1["X-TTS-Cache"], "MISS")
                self.assertEqual(mock_edge.call_count, 1)

                st2, b2, mime2, hdr2 = synthesize_arabic_speech(
                    "كَتَبَ الطَّالِبُ الدَّرْسَ",
                    voice="ar-SA-HamedNeural",
                    rate=0.9,
                    engine="edge_tts",
                )
                self.assertEqual(st2, 200)
                self.assertEqual(b2, fake_mp3)
                self.assertEqual(mime2, "audio/mpeg")
                self.assertEqual(hdr2["X-TTS-Cache"], "HIT")
                self.assertEqual(mock_edge.call_count, 1)

            # Repli propre HTTP 503 si aucun moteur backend disponible
            with (
                patch.object(arabic_tts, "TTS_CACHE_DIR", tmp_cache),
                patch.object(arabic_tts, "_check_edge_tts_available", return_value=False),
                patch.object(arabic_tts, "_check_piper_available", return_value=(False, None)),
                patch.object(arabic_tts, "_discover_windows_arabic_sapi_voices", return_value=[]),
            ):
                st503, body503, _, _ = handle_tts_synthesize_request({
                    "text": "كَتَبَ الطَّالِبُ الدَّرْسَ",
                    "engine": "auto",
                })
                self.assertEqual(st503, 503)
                self.assertEqual(body503["code"], "TTS_BACKEND_UNAVAILABLE")
                self.assertEqual(body503["fallback"], "browser_web_speech")

        # 5. Vérification HTTP live (/api/v1/tts/status, /api/v1/tts/synthesize & UI HTML)
        with tempfile.TemporaryDirectory() as tmp_cache:
            with (
                patch.object(arabic_tts, "TTS_CACHE_DIR", tmp_cache),
                patch.object(arabic_tts, "_check_edge_tts_available", return_value=True),
                patch.object(arabic_tts, "_synthesize_edge_tts", return_value=(fake_mp3, "audio/mpeg")),
            ):
                server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    with urlopen(f"http://127.0.0.1:{port}/") as resp_html:
                        html = resp_html.read().decode("utf-8")
                        self.assertIn('id="tts-voice-select"', html)
                        self.assertIn("/api/v1/tts/synthesize", html)
                        self.assertIn("loadTtsCapabilities", html)

                    with urlopen(f"http://127.0.0.1:{port}/api/v1/tts/status") as resp_st:
                        self.assertEqual(resp_st.status, 200)
                        st_json = json.loads(resp_st.read().decode("utf-8"))
                        self.assertTrue(st_json["available"])
                        self.assertEqual(st_json["default_engine"], "edge_tts")

                    req_tts = Request(
                        f"http://127.0.0.1:{port}/api/v1/tts/synthesize",
                        data=json.dumps({
                            "text": "كَتَبَ الطَّالِبُ الدَّرْسَ",
                            "voice": "ar-SA-HamedNeural",
                            "rate": 0.9,
                            "mode": "sentence",
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req_tts) as resp_tts:
                        self.assertEqual(resp_tts.status, 200)
                        self.assertEqual(resp_tts.headers.get("Content-Type"), "audio/mpeg")
                        self.assertEqual(resp_tts.headers.get("X-TTS-Engine"), "edge_tts")
                        self.assertEqual(resp_tts.headers.get("X-TTS-Cache"), "MISS")
                        self.assertEqual(resp_tts.read(), fake_mp3)
                finally:
                    server.shutdown()
                    server.server_close()

    def test_dyslexia_four_category_classification(self) -> None:
        """
        Vérifie la projection exacte des écarts différentiels sur les 4 catégories cliniques
        du Dys-Tashkeel Benchmark (Section 3.5 & Tableau 3) :
          1. VOCALIC_OMISSION
          2. POLARITY_SUBSTITUTION
          3. GEMINATION_PROLONGATION_DEFICIT
          4. INTER_WORD_SANDHI_BREAK
        """
        gold = "كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَدْرَسَةِ"

        # 1. Omission vocalique (ك sans fatha)
        d_omit = diagnose_vocalization_differential("كتبَ الطَّالِبُ الدَّرْسَ فِي الْمَدْرَسَةِ", gold, lang="en")
        self.assertTrue(any(e["dyslexia_category"] == "VOCALIC_OMISSION" for e in d_omit["edits"]))
        self.assertIn("crf_lambda_global", d_omit)

        # 2. Substitution de polarité (تُ au lieu de تَ)
        d_pol = diagnose_vocalization_differential("كَتُبَ الطَّالِبُ الدَّرْسَ فِي الْمَدْرَسَةِ", gold, lang="en")
        self.assertTrue(any(e["dyslexia_category"] == "POLARITY_SUBSTITUTION" for e in d_pol["edits"]))

        # 3. Déficit de gémination (suppression de Chadda sur دَّ dans الدَّرْسَ -> دَ)
        gold_gem = "مُعَلِّمٌ جَمِيلٌ"
        d_gem = diagnose_vocalization_differential("مُعَلِمٌ جَمِيلٌ", gold_gem, lang="en")
        self.assertTrue(any(e["dyslexia_category"] == "GEMINATION_PROLONGATION_DEFICIT" for e in d_gem["edits"]))

        # 4. Rupture Sandhi inter-mots (Sukūn explicite sur Lām solaire ou avant Waṣl)
        gold_sandhi = "قَرَأَ الشَّمْسَ فِي الْبَيْتِ"
        d_san = diagnose_vocalization_differential("قَرَأَ الْشَّمْسَ فِي الْبَيْتِ", gold_sandhi, lang="en")
        self.assertTrue(any(e["dyslexia_category"] == "INTER_WORD_SANDHI_BREAK" for e in d_san["edits"]))

        # 4b. Rupture Sandhi Case 1 (Sukūn sur مِنْ avant Waṣl الْكِتَابِ)
        d_san2 = diagnose_vocalization_differential("مِنْ الْكِتَابِ", "مِنَ الْكِتَابِ", lang="en")
        self.assertTrue(any(e["dyslexia_category"] == "INTER_WORD_SANDHI_BREAK" for e in d_san2["edits"]))

    def test_neural_checkpoints_status_and_live_inference(self) -> None:
        """
        Vérifie l'activation PyTorch réelle de `FiboTriTransformer200` et `FiboTriNet200` :
          - `GET /api/v1/models/status` expose les deux moteurs et leur statut checkpoint,
          - `POST /api/v1/vocalize` sur texte arabe nu active bien l'inférence PyTorch réelle
            avec PVR = 0.00% lorsque les checkpoints sont présents dans `data/checkpoints/`.
        """
        server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/v1/models/status") as resp:
                self.assertEqual(resp.status, 200)
                st = json.loads(resp.read().decode("utf-8"))
                self.assertIn("engines", st)
                self.assertIn("FiboTriTransformer200", st["engines"])
                self.assertIn("FiboTriNet200", st["engines"])

            for arch in ("FiboTriTransformer200", "FiboTriNet200"):
                eng = st["engines"][arch]
                req = Request(
                    f"http://127.0.0.1:{port}/api/v1/vocalize",
                    data=json.dumps({
                        "text": "كتب الطالب الدرس في المكتبة",
                        "architecture": arch,
                        "use_fibo_crf": True,
                        "apply_sandhi": True,
                        "lang": "fr",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as resp_voc:
                    self.assertEqual(resp_voc.status, 200)
                    voc = json.loads(resp_voc.read().decode("utf-8"))
                    self.assertEqual(voc["model_architecture"], arch)
                    self.assertEqual(voc["fibonacci_validation"]["pvr_rate"], 0.0)
                    self.assertIn("neural_inference_mode", voc)
                    if eng["checkpoint_exists"]:
                        self.assertTrue(voc["checkpoint_loaded"])
                        self.assertEqual(voc["neural_inference_mode"], "pytorch_active")
                        self.assertIsNotNone(voc["neural_confidence_mean"])
        finally:
            server.shutdown()
            server.server_close()

    def test_benchmark_sota_sources_and_measured_poc_ablation(self) -> None:
        """
        Vérifie la rigueur scientifique de la section Benchmark & Exports :
          - Séparation nette `published_sota` (sources/URLs vérifiées, aucun PVR inventé)
            vs `fibotri_poc_measured` (aligné sur `docs/benchmarks/*.json`),
          - Exposition de `dys_tashkeel_benchmark` (macro F1 = 97.19%) et `runtime_profiling` (PVR = 0.00%),
          - Présence des citations dans LaTeX/CSV et des nouveaux blocs HTML sur `GET /`.
        """
        poc_path = os.path.join(PROJECT_ROOT, "docs", "benchmarks", "poc_ablation_results.json")
        with open(poc_path, "r", encoding="utf-8") as f:
            poc_json = json.load(f)

        status, bm = handle_benchmark_summary_request(lang="fr")
        self.assertEqual(status, 200)
        rows = bm["ablation_comparison"]
        self.assertEqual(len(rows), 13)

        sota_rows = [r for r in rows if r["group"] == "published_sota"]
        poc_rows = [r for r in rows if r["group"] == "fibotri_poc_measured"]
        self.assertEqual(len(sota_rows), 7)
        self.assertEqual(len(poc_rows), 6)

        for r in rows:
            self.assertTrue(r["verified"])
            self.assertTrue(r["source_citation"])
            self.assertTrue(r["evaluation_scope"])

        for r in sota_rows:
            self.assertIsNone(r["pvr_rate"])
            self.assertIsNone(r["latency_ms"])
            self.assertTrue(r["source_url"].startswith("https://"))

        self.assertAlmostEqual(
            poc_rows[0]["der_with_case"],
            poc_json["configurations"]["unconstrained_softmax_ce"]["test"]["der_pct"],
            places=2,
        )
        self.assertAlmostEqual(
            poc_rows[1]["der_with_case"],
            poc_json["configurations"]["soft_constrained"]["test"]["der_pct"],
            places=2,
        )
        self.assertAlmostEqual(
            poc_rows[2]["der_with_case"],
            poc_json["configurations"]["full_fibotri_viterbi_crf"]["test"]["der_pct"],
            places=2,
        )
        self.assertEqual(poc_rows[2]["pvr_rate"], 0.0)
        # Checkpoints Studio CPU évalués sur 200 segments inédits `test.txt`
        st_models = bm["studio_checkpoints"]["models"]
        st_net = st_models["FiboTriNet200"]
        st_tr = st_models["FiboTriTransformer200"]
        self.assertAlmostEqual(poc_rows[3]["der_with_case"], st_net["test_der_with_case_pct"], places=2)
        self.assertAlmostEqual(poc_rows[3]["der_without_case"], st_net["test_der_without_case_pct"], places=2)
        self.assertAlmostEqual(poc_rows[3]["wer_with_case"], st_net["test_wer_with_case_pct"], places=2)
        self.assertAlmostEqual(poc_rows[3]["wer_without_case"], st_net["test_wer_without_case_pct"], places=2)
        self.assertIsNotNone(poc_rows[3]["latency_ms"])
        self.assertEqual(poc_rows[3]["pvr_rate"], 0.0)
        self.assertAlmostEqual(poc_rows[4]["der_with_case"], st_tr["test_der_with_case_pct"], places=2)
        self.assertAlmostEqual(poc_rows[4]["der_without_case"], st_tr["test_der_without_case_pct"], places=2)
        self.assertAlmostEqual(poc_rows[4]["wer_with_case"], st_tr["test_wer_with_case_pct"], places=2)
        self.assertAlmostEqual(poc_rows[4]["wer_without_case"], st_tr["test_wer_without_case_pct"], places=2)
        self.assertIsNotNone(poc_rows[4]["latency_ms"])
        self.assertEqual(poc_rows[4]["pvr_rate"], 0.0)
        self.assertEqual(poc_rows[5]["pvr_rate"], 0.0)

        self.assertAlmostEqual(bm["dys_tashkeel_benchmark"]["macro_average"]["f1_pct"], 97.19, places=2)
        self.assertEqual(bm["runtime_profiling"]["pvr_rate_pct"], 0.0)
        self.assertIn("Fadel et al.", bm["latex_export"])
        self.assertIn("14.24\\%", bm["latex_export"])
        self.assertIn(f"{st_net['test_der_with_case_pct']:.2f}\\%", bm["latex_export"])
        self.assertIn(f"{st_tr['test_der_with_case_pct']:.2f}\\%", bm["latex_export"])
        self.assertIn("97.19\\%", bm["latex_export"])
        self.assertIn("source_citation", bm["csv_export"])
        self.assertIn("https://arxiv.org/abs/2504.21635", bm["csv_export"])

        server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/") as resp_html:
                html = resp_html.read().decode("utf-8")
                self.assertIn('id="dys-benchmark-tbody"', html)
                self.assertIn('id="runtime-profiling-kpis"', html)
                self.assertIn('id="benchmark-method-note"', html)
            with urlopen(f"http://127.0.0.1:{port}/api/v1/benchmark/summary?lang=en") as resp_bm:
                self.assertEqual(resp_bm.status, 200)
                bm_live = json.loads(resp_bm.read().decode("utf-8"))
                self.assertEqual(len(bm_live["ablation_comparison"]), 13)
                self.assertIn("Lang: EN", bm_live["latex_export"])
        finally:
            server.shutdown()
            server.server_close()

    def test_cpu_training_optimizations_preln_and_packed_bilstm(self) -> None:
        """
        Vérifie les optimisations CPU des Axes A & B :
          - `FiboTriTransformer200` 4 couches Pre-LN (`d_model=192, d_ff=512, nhead=6, norm_first=True`),
          - `FiboTriNet200` avec `lengths` (`pack_padded_sequence`),
          - `FiboTriCompositeLoss(label_smoothing=0.05)` masquée sur les tokens actifs sans NaN.
        """
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch non disponible")
        import torch
        from backend.core.model_torch import FiboTriCompositeLoss, FiboTriNet200, FiboTriTransformer200

        t_model = FiboTriTransformer200(
            cnn_kernels=(3, 5),
            d_model=192,
            dim_feedforward=512,
            num_transformer_layers=4,
            nhead=6,
            norm_first=True,
        )
        self.assertTrue(t_model.norm_first)
        char_ids = torch.randint(1, 35, (2, 200), dtype=torch.long)
        phon_feats = torch.zeros((2, 200, 8), dtype=torch.float32)
        lb, lt = t_model(char_ids, phon_feats)
        self.assertEqual(tuple(lb.shape), (2, 200, 7))
        self.assertEqual(tuple(lt.shape), (2, 200, 15))
        self.assertTrue(torch.isfinite(lt).all())

        n_model = FiboTriNet200()
        c_pad = torch.randint(1, 35, (2, 20), dtype=torch.long)
        c_pad[0, 12:] = 0
        p_pad = torch.zeros((2, 20, 8), dtype=torch.float32)
        lengths = torch.tensor([12, 20], dtype=torch.long)
        lb_n, lt_n = n_model(c_pad, p_pad, lengths=lengths)
        self.assertEqual(tuple(lb_n.shape), (2, 20, 7))
        self.assertEqual(tuple(lt_n.shape), (2, 20, 15))
        self.assertTrue(torch.isfinite(lt_n).all())

        y_bin = torch.randint(1, 6, (2, 20), dtype=torch.long)
        y_tri = torch.randint(1, 14, (2, 20), dtype=torch.long)
        y_bin[0, 12:] = 0
        y_tri[0, 12:] = 0
        crit = FiboTriCompositeLoss(alpha=1.0, beta=0.3, gamma=0.3, delta=0.5, label_smoothing=0.05)
        out = crit(lb_n, lt_n, y_bin, y_tri)
        self.assertTrue(torch.isfinite(out["loss_total"]))
        self.assertGreater(float(out["loss_total"].item()), 0.0)

    def test_live_pytorch_manual_training_api_and_ui(self) -> None:
        """
        Vérifie le vrai moteur d'entraînement manuel PyTorch CPU (`FiboTri-Tachkil Lab`) :
          - Chargement depuis MySQL `metarab`,
          - Micro-entraînement HTTP live `POST /api/v1/train/pytorch/start` -> `GET /api/v1/train/pytorch/status`
            (`save_checkpoint=False` pour ne pas écraser les checkpoints Studio entraînés),
          - Présence des contrôles UI (mode, source, upload .txt, stop, progression live).
        """
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch non disponible")
        import time
        from backend.core.live_trainer import load_training_samples_by_source

        tr_db, va_db, sum_db = load_training_samples_by_source(data_source="mysql_metarab", dataset_id=0)
        self.assertGreaterEqual(len(tr_db), 1)
        self.assertGreaterEqual(len(va_db), 1)
        self.assertEqual(sum_db["data_source"], "mysql_metarab")

        custom_corpus = "\n".join([
            "كَتَبَ الطَّالِبُ الدَّرْسَ فِي الْمَكْتَبَةِ",
            "قَرَأْتُ الْكِتَابَ فِي الْمَسْجِدِ",
            "الْعِلْمُ نُورٌ يَهْدِي الْعُقُولَ",
            "مُعَلِّمٌ جَمِيلٌ يَكْتُبُ الشِّعْرَ",
            "فَهِمَ الطَّالِبُ الدَّرْسَ الْجَدِيدَ",
            "الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي",
        ])

        server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/") as resp_html:
                html = resp_html.read().decode("utf-8")
                self.assertIn('id="train-exec-mode"', html)
                self.assertIn('id="train-data-source"', html)
                self.assertIn('id="chk-train-use-crf-nll"', html)
                self.assertIn('id="train-lr-crf"', html)
                self.assertIn('id="slider-group-delta"', html)
                self.assertIn('onTrainCrfNllToggle', html)
                self.assertIn('id="train-custom-file"', html)
                self.assertIn('id="btn-stop-pytorch-train"', html)
                self.assertIn('id="train-live-progress-box"', html)

            req_start = Request(
                f"http://127.0.0.1:{port}/api/v1/train/pytorch/start",
                data=json.dumps({
                    "architecture": "FiboTriTransformer200",
                    "transformer_layers": 4,
                    "data_source": "custom_upload",
                    "custom_text": custom_corpus,
                    "epochs": 1,
                    "batch_size": 4,
                    "learning_rate": 0.001,
                    "resume_from_checkpoint": False,
                    "save_checkpoint": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_start) as resp_s:
                self.assertEqual(resp_s.status, 202)
                st_init = json.loads(resp_s.read().decode("utf-8"))
                self.assertIn(st_init["status"], ("PREPARING", "RUNNING"))

            final_st = None
            for _ in range(40):
                time.sleep(0.25)
                with urlopen(f"http://127.0.0.1:{port}/api/v1/train/pytorch/status") as resp_p:
                    st_cur = json.loads(resp_p.read().decode("utf-8"))
                    if st_cur["status"] in ("COMPLETED", "FAILED", "STOPPED"):
                        final_st = st_cur
                        break

            self.assertIsNotNone(final_st, "Le job PyTorch ne s'est pas terminé dans le délai imparti.")
            self.assertEqual(final_st["status"], "COMPLETED", f"Erreur: {final_st.get('error')}")
            self.assertEqual(len(final_st["epoch_metrics"]), 1)
            self.assertGreater(final_st["epoch_metrics"][0]["train_loss"], 0.0)
            self.assertEqual(final_st["final_pvr"], 0.0)
            self.assertIsNone(final_st["saved_checkpoint"])
        finally:
            server.shutdown()
            server.server_close()

    def test_crf_nll_gradient_and_learned_transitions(self) -> None:
        """
        Vérifie l'entraînement exact par CRF Negative Log-Likelihood (`negative_log_likelihood`) :
          - Scalaire fini > 0,
          - Gradient non nul et fini sur `crf.transitions` et sur `emissions`,
          - Respect strict de PVR = 0.00% lors du décodage Viterbi avec transitions apprises + A_Ω.
        """
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch non disponible")
        import torch
        from backend.core.model_torch import (
            ENDS_WITH_ZERO_STATES,
            STARTS_WITH_ZERO_STATES,
            FibonacciConstrainedCRF,
            viterbi_forward_backward_crf,
        )

        crf = FibonacciConstrainedCRF(num_tags=15)
        emissions = torch.randn(2, 6, 15, requires_grad=True)
        # Séquences Fibonacci valides (aucun '00' : classe 2=Fatḥa '1', classe 5=Fatḥa+Sukūn '01')
        tags = torch.tensor([
            [2, 2, 5, 2, 0, 0],
            [2, 5, 2, 2, 5, 2],
        ], dtype=torch.long)
        nll = crf.negative_log_likelihood(emissions, tags, mask=(tags != 0), use_fibo_mask=True)
        self.assertTrue(torch.isfinite(nll))
        self.assertGreater(float(nll.item()), 0.0)

        nll.backward()
        self.assertIsNotNone(crf.transitions.grad)
        self.assertTrue(torch.isfinite(crf.transitions.grad).all())
        self.assertGreater(float(crf.transitions.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(emissions.grad)
        self.assertTrue(torch.isfinite(emissions.grad).all())

        # Même si une transition interdite ('00' : 1 -> 1) reçoit un biais positif énorme,
        # le masque dur A_Ω (-10^4) garantit PVR = 0.00%.
        biased_trans = [[0.0] * 15 for _ in range(15)]
        biased_trans[1][1] = 25.0
        em_list = [[0.0] * 15 for _ in range(5)]
        for t in range(5):
            em_list[t][0] = -1e4
            em_list[t][1] = 5.0
            em_list[t][2] = 1.0
        fb = viterbi_forward_backward_crf(
            em_list,
            transitions=biased_trans,
            word_initial_mask=[1, 0, 0, 0, 0],
            use_fibo_mask=True,
        )
        preds = fb["best_tags"]
        state = "q0"
        violations = 0
        for y in preds:
            if y in (0, 14):
                continue
            if state in ("q0", "q2") and y in STARTS_WITH_ZERO_STATES:
                violations += 1
            state = "q2" if y in ENDS_WITH_ZERO_STATES else "q1"
        self.assertEqual(violations, 0)

        # Vérifier l'extraction API de la matrice 15x15 crf.transitions & masque A_Ω + UI heatmap
        from backend.core.model_torch import get_crf_transitions_matrix
        mat = get_crf_transitions_matrix("FiboTriNet200")
        self.assertEqual(len(mat["transitions"]), 15)
        self.assertEqual(len(mat["transitions"][0]), 15)
        self.assertEqual(mat["stats"]["forbidden_count"], 49)
        self.assertEqual(len(mat["top_positive"]), 5)
        self.assertEqual(len(mat["top_negative"]), 5)

        server = ThreadingHTTPServer(("127.0.0.1", 0), FiboTriStudioHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/v1/models/crf-transitions?arch=FiboTriNet200") as resp_m:
                self.assertEqual(resp_m.status, 200)
                payload = json.loads(resp_m.read().decode("utf-8"))
                self.assertEqual(payload["stats"]["forbidden_count"], 49)
                self.assertEqual(len(payload["labels"]), 15)
            with urlopen(f"http://127.0.0.1:{port}/") as resp_h:
                html = resp_h.read().decode("utf-8")
                self.assertIn('id="crf-transitions-heatmap-card"', html)
                self.assertIn("renderCrfTransitionsHeatmap", html)
        finally:
            server.shutdown()
            server.server_close()

    def test_neural_orthographic_constraints_and_partial_diacritics(self) -> None:
        """
        Vérifie :
          1. L'architecture par défaut est désormais `FiboTriNet200` (meilleur checkpoint live) ;
          2. Les contraintes orthographiques arabes empêchent `إْلَى` (Kasra sur `إ` -> `إِلَى`) ;
          3. Les mots partiellement vocalisés (ex. Shadda seule dans `العربيّة` / `الصّباح`)
             déclenchent l'inférence neurale lettre par lettre (`pytorch_active`) ;
          4. L'article défini en début de phrase (`العلم نور`) s'affiche sans `اَ` parasite (`الْعِلْم`).
        """
        res_simple = run_neuro_symbolic_vocalization("ذهب الولد إلى المدرسة")
        self.assertEqual(res_simple["model_architecture"], "FiboTriNet200")
        self.assertEqual(res_simple["neural_inference_mode"], "pytorch_active")
        self.assertEqual(res_simple["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertIn("إِلَى", res_simple["vocalized_text"])
        self.assertNotIn("إْلَى", res_simple["vocalized_text"])

        res_part1 = run_neuro_symbolic_vocalization("أنا أحب اللغة العربيّة")
        self.assertEqual(res_part1["neural_inference_mode"], "pytorch_active")
        self.assertEqual(res_part1["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertNotIn("الْعَرْبِيَّةْ", res_part1["vocalized_text"])

        res_part2 = run_neuro_symbolic_vocalization("الشّمس تشرق في الصّباح")
        self.assertEqual(res_part2["neural_inference_mode"], "pytorch_active")
        self.assertEqual(res_part2["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertNotIn("الصَّبْاح", res_part2["vocalized_text"])

        res_init = run_neuro_symbolic_vocalization("العلم نور")
        self.assertEqual(res_init["neural_inference_mode"], "pytorch_active")
        self.assertEqual(res_init["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertNotIn("اَلْ", res_init["vocalized_text"])

    def test_hamza_restoration_and_msa_everyday_vocalization(self) -> None:
        """
        Vérifie la restauration sûre des Hamzas non ambiguës et la vocalisation
        MSA quotidienne après fine-tuning Teacher-Anchor CRF-NLL de FiboTriNet200.
        """
        from backend.core.algebra import restore_unambiguous_hamzas

        self.assertEqual(restore_unambiguous_hamzas("اكل الولد التفاحة"), "أكل الولد التفاحة")
        self.assertEqual(restore_unambiguous_hamzas("ان ابن اسم"), "ان ابن اسم")
        self.assertEqual(restore_unambiguous_hamzas("أُغَنِّي الشِّعْرَ"), "أُغَنِّي الشِّعْرَ")

        def _norm_shadda(s: str) -> str:
            return s.replace("\u064e\u0651", "\u0651\u064e").replace("\u064f\u0651", "\u0651\u064f").replace("\u0650\u0651", "\u0651\u0650")

        r1 = run_neuro_symbolic_vocalization("اكل الولد التفاحة")
        self.assertEqual(r1["model_architecture"], "FiboTriNet200")
        self.assertEqual(r1["neural_inference_mode"], "pytorch_active")
        self.assertEqual(r1["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertNotIn("اَكُلِّ", r1["vocalized_text"])
        self.assertEqual(_norm_shadda(r1["vocalized_text"]), _norm_shadda("أَكَلَ الْوَلَدُ التُّفَّاحَةَ"))

        r2 = run_neuro_symbolic_vocalization("ذهب الولد الى المدرسة")
        self.assertEqual(r2["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertEqual(_norm_shadda(r2["vocalized_text"]), _norm_shadda("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ"))

        r3 = run_neuro_symbolic_vocalization("العلم نور يهدي العقول")
        self.assertEqual(r3["fibonacci_validation"]["pvr_rate"], 0.0)
        self.assertTrue(r3["vocalized_text"].startswith("الْعِلْمُ نُورٌ"))


if __name__ == "__main__":
    unittest.main()
