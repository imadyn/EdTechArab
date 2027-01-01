"""
Couche API & Orchestration Hybride — Metarab × FiboTri-Tachkil Studio (MySQL / FR / EN / AR)
============================================================================================
Expose l'ensemble des endpoints REST neuro-symboliques FiboTri-Tachkil (Section 6.2)
ainsi que les endpoints prosodiques et morphologiques de Metarab (`ac.fidoteam.alkhalil`),
reliés à la base de données MySQL 8.0 (`metarab` / `schema_mysql_hybrid.sql`).
"""

from __future__ import annotations
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qs, urlparse

from backend.core.algebra import (
    BINARY_SPECS,
    MAX_LETTERS,
    TRIPOLAR_SPECS,
    compute_combinatorial_sequences,
    count_arabic_letters,
    segment_text_max_200,
)
from backend.core.arabic_tts import (
    get_tts_capabilities,
    synthesize_arabic_speech,
)
from backend.core.benchmark import (
    generate_csv_export,
    generate_latex_tables,
    get_ablation_models_comparison,
    get_metrics_by_word_length,
    load_dys_tashkeel_results,
    load_poc_ablation_results,
    load_runtime_profiling_results,
    load_studio_checkpoints_results,
)
from backend.core.diagnostic_scaffolding import diagnose_vocalization_differential
from backend.core.i18n import SUPPORTED_LANGUAGES, normalize_lang
from backend.core.live_trainer import (
    get_pytorch_training_status,
    start_pytorch_training_job,
    stop_pytorch_training_job,
)
from backend.core.metarab_prosody import (
    analyze_poetic_bayt_hybrid,
    analyze_word_alkhalil_suggestions,
    get_metarab_referential_summary,
    search_bahr_by_rhythm_signatures,
    search_bahr_by_tafail_sequence,
)
from backend.core.model_torch import (
    get_crf_transitions_matrix,
    get_model_architecture_spec,
    get_neural_engines_status,
    run_neuro_symbolic_vocalization,
)
from backend.db.repository import (
    audit_and_repair_dataset,
    count_samples,
    create_and_simulate_training_run,
    get_metarab_corpus_catalog,
    get_mysql_database_status,
    get_training_run_details,
    ingest_corpus_text,
    init_db,
    list_bayt_scansion_logs,
    list_datasets,
    list_samples,
    log_bayt_scansion,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
IMAGES_DIR = os.path.join(FRONTEND_DIR, "images")
ARTICLES_DIR = os.path.join(PROJECT_ROOT, "docs", "articles")

ARTICLE_PDF_ROUTES: Dict[str, Tuple[str, str]] = {
    "/articles/article1.pdf": ("Arab_Fibo_Article_1.pdf", "Arab_Fibo_Article_1.pdf"),
    "/articles/Arab_Fibo_Article_1.pdf": ("Arab_Fibo_Article_1.pdf", "Arab_Fibo_Article_1.pdf"),
    "/articles/article2.pdf": ("Arab_Fibo_Article_2.pdf", "Arab_Fibo_Article_2.pdf"),
    "/articles/Arab_Fibo_Article_2.pdf": ("Arab_Fibo_Article_2.pdf", "Arab_Fibo_Article_2.pdf"),
}

STATIC_IMAGE_ROUTES: Dict[str, Tuple[str, str]] = {
    "/images/logometarab.png": ("logometarab.png", "image/png"),
    "/images/logometarab.PNG": ("logometarab.png", "image/png"),
    "/content/images/logometarab.PNG": ("logometarab.png", "image/png"),
    "/content/images/logometarab.png": ("logometarab.png", "image/png"),
    "/favicon.ico": ("logometarab.png", "image/png"),
    "/images/cheir.jpg": ("cheir.jpg", "image/jpeg"),
    "/content/images/cheir.jpg": ("cheir.jpg", "image/jpeg"),
}


def resolve_static_image_path(filename: str) -> Optional[str]:
    candidates = [
        os.path.join(IMAGES_DIR, filename),
        os.path.join(PROJECT_ROOT, "..", "metarab-main", "src", "main", "webapp", "content", "images", filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def resolve_article_pdf_path(filename: str) -> Optional[str]:
    candidates = [
        os.path.join(ARTICLES_DIR, filename),
        os.path.join(FRONTEND_DIR, "articles", filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def handle_vocalize_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    text = str(payload.get("text", "")).strip()
    use_fibo_crf = bool(payload.get("use_fibo_crf", True))
    apply_sandhi = bool(payload.get("apply_sandhi", True))
    auto_segment = bool(payload.get("auto_segment", False))
    lang = normalize_lang(str(payload.get("lang", "fr")))

    if not text:
        err_msg = {
            "fr": "Le champ 'text' ne peut pas être vide.",
            "en": "The 'text' field cannot be empty.",
            "ar": "لا يمكن أن يكون حقل النص فارغاً.",
        }[lang]
        return 400, {"error": err_msg}

    n_letters = count_arabic_letters(text)
    if n_letters > MAX_LETTERS and not auto_segment:
        segments = segment_text_max_200(text, max_letters=MAX_LETTERS)
        err_msg = {
            "fr": f"Dépassement de la borne stricte N_max = {MAX_LETTERS} lettres arabes ({n_letters} lettres détectées).",
            "en": f"Exceeded strict bound N_max = {MAX_LETTERS} Arabic letters ({n_letters} letters detected).",
            "ar": f"تجاوز الحد الأقصى المسموح به ({MAX_LETTERS} حرفاً عربياً، تم رصد {n_letters} حرفاً).",
        }[lang]
        return 422, {
            "error": err_msg,
            "letter_count": n_letters,
            "max_letters": MAX_LETTERS,
            "proposed_segments": segments,
        }

    architecture = str(payload.get("architecture", "FiboTriTransformer200")).strip()
    raw_kernels = payload.get("cnn_kernels", (3, 5))
    if isinstance(raw_kernels, str):
        cnn_kernels = tuple(int(k.strip()) for k in raw_kernels.split(",") if k.strip().isdigit()) or (3, 5)
    elif isinstance(raw_kernels, (list, tuple)):
        cnn_kernels = tuple(int(k) for k in raw_kernels) or (3, 5)
    else:
        cnn_kernels = (3, 5)
    num_transformer_layers = int(payload.get("num_transformer_layers", 12))
    force_neural = bool(payload.get("force_neural", False))

    result = run_neuro_symbolic_vocalization(
        text=text,
        use_fibo_crf=use_fibo_crf,
        apply_sandhi=apply_sandhi,
        lang=lang,
        architecture=architecture,
        cnn_kernels=cnn_kernels,
        num_transformer_layers=num_transformer_layers,
        force_neural=force_neural,
    )
    return 200, result


def handle_models_status_request() -> Tuple[int, Dict[str, Any]]:
    """Retourne l'état d'activation PyTorch réel pour FiboTriTransformer200 et FiboTriNet200."""
    return 200, get_neural_engines_status()


def handle_crf_transitions_request(arch: str = "FiboTriNet200") -> Tuple[int, Dict[str, Any]]:
    """Retourne la matrice crf.transitions (15x15) et le masque dur A_Ω (-10^4)."""
    return 200, get_crf_transitions_matrix(architecture=arch)


def handle_segment_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    text = str(payload.get("text", "")).strip()
    max_letters = int(payload.get("max_letters", MAX_LETTERS))
    segments = segment_text_max_200(text, max_letters=min(max_letters, MAX_LETTERS))
    detailed = [
        {"segment_index": i + 1, "text": seg, "letter_count": count_arabic_letters(seg)}
        for i, seg in enumerate(segments)
    ]
    return 200, {
        "original_letter_count": count_arabic_letters(text),
        "max_letters": MAX_LETTERS,
        "segments_count": len(detailed),
        "segments": detailed,
    }


def handle_diagnostic_scaffold_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """
    Endpoint unifié de diagnostic différentiel par distance de Levenshtein et
    scaffolding progressif (Niveaux 0..3) en mode vocalisation ou scansion Bayt.
    """
    lang = normalize_lang(str(payload.get("lang", "fr")))
    mode = str(payload.get("mode", "")).strip().lower()
    text = str(payload.get("text", "")).strip()
    sadr_text = str(payload.get("sadr") or payload.get("part1") or payload.get("shatr1") or "").strip()
    ajuz_text = str(payload.get("ajuz") or payload.get("part2") or payload.get("shatr2") or "").strip()
    apply_sandhi = bool(payload.get("apply_sandhi", True))

    if mode == "bayt" or ((sadr_text or ajuz_text) and not text):
        if not sadr_text and not ajuz_text:
            err_msg = {
                "fr": "Veuillez renseigner au moins un hémistiche (Ṣadr ou 'Ajuz).",
                "en": "Please provide at least one hemistich (Ṣadr or 'Ajuz).",
                "ar": "يرجى إدخال الشطر الأول (الصدر) أو الشطر الثاني (العجز).",
            }[lang]
            return 400, {"error": err_msg}

        bayt_res = analyze_poetic_bayt_hybrid(
            sadr_text=sadr_text,
            ajuz_text=ajuz_text,
            auto_vocalize=bool(payload.get("auto_vocalize", True)),
            use_fibo_crf=bool(payload.get("use_fibo_crf", True)),
            apply_sandhi=apply_sandhi,
            ishbaa_hemistich_end=bool(payload.get("ishbaa_hemistich_end", True)),
            lang=lang,
        )
        return 200, {
            "mode": "bayt",
            "bahr_identification": bayt_res["bahr_identification"],
            "sadr": bayt_res["sadr"],
            "ajuz": bayt_res["ajuz"],
            "diagnostic_scaffolding": bayt_res["diagnostic_scaffolding"],
        }

    if not text:
        err_msg = {
            "fr": "Le champ 'text' ne peut pas être vide.",
            "en": "The 'text' field cannot be empty.",
            "ar": "لا يمكن أن يكون حقل النص فارغاً.",
        }[lang]
        return 400, {"error": err_msg}

    n_letters = count_arabic_letters(text)
    if n_letters > MAX_LETTERS:
        segments = segment_text_max_200(text, max_letters=MAX_LETTERS)
        err_msg = {
            "fr": f"Dépassement de la borne stricte N_max = {MAX_LETTERS} lettres arabes ({n_letters} lettres détectées).",
            "en": f"Exceeded strict bound N_max = {MAX_LETTERS} Arabic letters ({n_letters} letters detected).",
            "ar": f"تجاوز الحد الأقصى المسموح به ({MAX_LETTERS} حرفاً عربياً، تم رصد {n_letters} حرفاً).",
        }[lang]
        return 422, {
            "error": err_msg,
            "letter_count": n_letters,
            "max_letters": MAX_LETTERS,
            "proposed_segments": segments,
        }

    ref_raw = payload.get("reference_text")
    reference_text = str(ref_raw).strip() if ref_raw is not None and str(ref_raw).strip() else None
    architecture = str(payload.get("architecture") or "FiboTriTransformer200")
    result = diagnose_vocalization_differential(
        observed_text=text,
        reference_text=reference_text,
        apply_sandhi=apply_sandhi,
        lang=lang,
        architecture=architecture,
    )
    return 200, result


def handle_corpus_list_request(
    dataset_id: Optional[int] = None,
    page: int = 1,
    page_size: int = 10,
) -> Tuple[int, Dict[str, Any]]:
    total_samples = count_samples(dataset_id=dataset_id)
    size = max(1, min(100, int(page_size or 10)))
    total_pages = max(1, (total_samples + size - 1) // size)
    cur_page = max(1, min(total_pages, int(page or 1)))
    offset = (cur_page - 1) * size
    samples = list_samples(dataset_id=dataset_id, limit=size, offset=offset)
    return 200, {
        "datasets": list_datasets(),
        "metarab_corpus_catalog": get_metarab_corpus_catalog(),
        "samples": samples,
        "samples_pagination": {
            "page": cur_page,
            "page_size": size,
            "total_samples": total_samples,
            "total_pages": total_pages,
            "start_index": (offset + 1) if samples else 0,
            "end_index": offset + len(samples),
            "has_prev": cur_page > 1,
            "has_next": cur_page < total_pages,
        },
        "recent_bayt_logs": list_bayt_scansion_logs(limit=15),
        "mysql_status": get_mysql_database_status(),
    }


def handle_corpus_ingest_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    raw_ds_id = payload.get("dataset_id")
    dataset_id = int(raw_ds_id) if raw_ds_id is not None and str(raw_ds_id).strip() not in ("", "0", "-1") else None
    dataset_name = str(payload.get("dataset_name", "Corpus-Al-Khalil-FiboTri (Articles 1 & 2 - Canonical)")).strip()
    source_type = str(payload.get("source_type", "Poetry_Aroud")).strip()
    raw_text = str(payload.get("text", "")).strip()
    sadr_text = str(payload.get("sadr") or payload.get("sadr_text") or "").strip()
    ajuz_text = str(payload.get("ajuz") or payload.get("ajuz_text") or "").strip()
    bahr_code = str(payload.get("bahr_code", "AUTO")).strip()
    valeur_rhythm = str(payload.get("valeur_rhythm", "")).strip()
    max_letters = int(payload.get("max_letters", MAX_LETTERS))
    apply_sandhi = bool(payload.get("apply_sandhi_rules", True))
    auto_vocalize = bool(payload.get("auto_vocalize", True))
    enforce_crf_raw = payload.get("enforce_fibo_crf")
    enforce_fibo_crf = bool(enforce_crf_raw) if enforce_crf_raw is not None else None
    split_type = str(payload.get("split_type", "train")).strip()

    if not raw_text and not sadr_text and not ajuz_text and not valeur_rhythm:
        return 400, {"error": "Empty corpus text."}

    res = ingest_corpus_text(
        dataset_name=dataset_name,
        source_type=source_type,
        raw_corpus_text=raw_text,
        max_letters=max_letters,
        apply_sandhi_rules=apply_sandhi,
        split_type=split_type,
        dataset_id=dataset_id,
        sadr_text=sadr_text,
        ajuz_text=ajuz_text,
        bahr_code=bahr_code,
        valeur_rhythm_override=valeur_rhythm,
        auto_vocalize=auto_vocalize,
        enforce_fibo_crf=enforce_fibo_crf,
    )
    return 200, res


def handle_corpus_audit_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    ds_id = payload.get("dataset_id")
    ds_id_int = int(ds_id) if ds_id is not None and str(ds_id).strip() != "" else None
    res = audit_and_repair_dataset(dataset_id=ds_id_int)
    return 200, res


def handle_train_start_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    dataset_id = int(payload.get("dataset_id", 0))
    epochs = min(50, max(5, int(payload.get("epochs", 20))))
    batch_size = int(payload.get("batch_size", 128))
    learning_rate = float(payload.get("learning_rate", 0.001))
    alpha = float(payload.get("alpha", 1.0))
    beta = float(payload.get("beta", 0.4))
    gamma = float(payload.get("gamma", 0.3))
    delta = float(payload.get("delta", 0.5))
    include_metarab_prosody = bool(payload.get("include_metarab_prosody", True))
    architecture = str(payload.get("architecture", "FiboTriTransformer200")).strip()
    cnn_kernels = str(payload.get("cnn_kernels", "3,5")).strip()
    transformer_layers = int(payload.get("transformer_layers", 12))
    attention_heads = int(payload.get("attention_heads", 8))

    res = create_and_simulate_training_run(
        dataset_id=dataset_id,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta,
        include_metarab_prosody=include_metarab_prosody,
        architecture=architecture,
        cnn_kernels=cnn_kernels,
        transformer_layers=transformer_layers,
        attention_heads=attention_heads,
    )
    return 200, res


def handle_pytorch_train_start_request(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    return start_pytorch_training_job(payload if isinstance(payload, dict) else {})


def handle_pytorch_train_status_request() -> Tuple[int, Dict[str, Any]]:
    return 200, get_pytorch_training_status()


def handle_pytorch_train_stop_request() -> Tuple[int, Dict[str, Any]]:
    return stop_pytorch_training_job()


def handle_benchmark_summary_request(lang: str = "fr") -> Tuple[int, Dict[str, Any]]:
    lang_norm = normalize_lang(lang)
    poc_ablation = load_poc_ablation_results()
    dys_tashkeel = load_dys_tashkeel_results()
    runtime_prof = load_runtime_profiling_results()
    return 200, {
        "lang": lang_norm,
        "supported_languages": list(SUPPORTED_LANGUAGES),
        "model_architectures": [
            get_model_architecture_spec("FiboTriTransformer200", cnn_kernels=(3, 5), num_transformer_layers=12),
            get_model_architecture_spec("FiboTriNet200", cnn_kernels=(3, 5, 7)),
        ],
        "combinatorial_sequences": compute_combinatorial_sequences(8),
        "ablation_comparison": get_ablation_models_comparison(lang=lang_norm),
        "poc_ablation_metadata": {
            "architecture": poc_ablation.get("architecture"),
            "parameters": poc_ablation.get("parameters"),
            "device": poc_ablation.get("device"),
            "torch_version": poc_ablation.get("torch_version"),
            "corpus": poc_ablation.get("corpus"),
            "total_segments": poc_ablation.get("total_segments"),
            "split": poc_ablation.get("split"),
            "hyperparams": poc_ablation.get("hyperparams"),
        },
        "dys_tashkeel_benchmark": dys_tashkeel,
        "runtime_profiling": runtime_prof,
        "studio_checkpoints": load_studio_checkpoints_results(),
        "metrics_by_word_length": get_metrics_by_word_length(),
        "latex_export": generate_latex_tables(lang=lang_norm),
        "csv_export": generate_csv_export(lang=lang_norm),
        "mysql_status": get_mysql_database_status(),
        "tripolar_classes_reference": [
            {
                "class_id": k,
                "tripolar_code": v.tripolar_code,
                "binary_class_id": v.binary_class_id,
                "binary_symbol": v.binary_symbol,
                "binary_bits_rtl": v.binary_bits_rtl,
                "modal_pole": v.modal_pole,
                "label_ar": v.label_ar,
                "label_fr": v.label_fr,
                "label_en": v.label_en,
                "label_ar_full": v.label_ar_full,
                "color_hex": v.color_hex,
            }
            for k, v in TRIPOLAR_SPECS.items()
        ],
        "binary_classes_reference": BINARY_SPECS,
    }


# =============================================================================
# HANDLERS HYBRIDES METARAB × FIBOTRI ('ILM AL-'ARŪḌ + MYSQL)
# =============================================================================

def handle_metarab_analyse_bayt(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """
    Endpoint hybride principal :
      - Accepte `sadr` (ou `part1` / `shatr1`) et `ajuz` (ou `part2` / `shatr2`),
      - Ou bien directement `valeurRhythmPart1` et `valeurRhythmPart2` (format JHipster Metarab `baitbykey`).
      - Exécute la vocalisation neuro-symbolique `FiboTri-Net-200`, la projection surjective π,
        la scansion 'Arūḍienne, l'identification du Baḥr (`ref_bahr` / `bahr_combine_bis`)
        et la décomposition en Tafā'īl & Ziḥāfāt/`Ilal (`ref_rhythm`),
      - Journalise l'analyse dans la table MySQL `bayt_scansion_logs`.
    """
    lang = normalize_lang(str(payload.get("lang", "fr")))
    sadr_text = str(payload.get("sadr") or payload.get("part1") or payload.get("shatr1") or "").strip()
    ajuz_text = str(payload.get("ajuz") or payload.get("part2") or payload.get("shatr2") or "").strip()

    rhythm_p1 = str(payload.get("valeurRhythmPart1", "")).strip()
    rhythm_p2 = str(payload.get("valeurRhythmPart2", "")).strip()

    if not sadr_text and not ajuz_text and (rhythm_p1 or rhythm_p2):
        # Compatibilité directe avec `POST /api/_search/ref-bahrs/baitbykey` de Metarab
        bahr_res = search_bahr_by_rhythm_signatures(rhythm_p1, rhythm_p2 or rhythm_p1)
        return 200, bahr_res

    if not sadr_text and not ajuz_text:
        err_msg = {
            "fr": "Veuillez renseigner au moins un hémistiche (Ṣadr ou 'Ajuz).",
            "en": "Please provide at least one hemistich (Ṣadr or 'Ajuz).",
            "ar": "يرجى إدخال الشطر الأول (الصدر) أو الشطر الثاني (العجز).",
        }[lang]
        return 400, {"error": err_msg}

    auto_vocalize = bool(payload.get("auto_vocalize", True))
    use_fibo_crf = bool(payload.get("use_fibo_crf", True))
    apply_sandhi = bool(payload.get("apply_sandhi", True))
    ishbaa_hemistich_end = bool(payload.get("ishbaa_hemistich_end", True))
    save_log = bool(payload.get("save_log", True))

    result = analyze_poetic_bayt_hybrid(
        sadr_text=sadr_text,
        ajuz_text=ajuz_text,
        auto_vocalize=auto_vocalize,
        use_fibo_crf=use_fibo_crf,
        apply_sandhi=apply_sandhi,
        ishbaa_hemistich_end=ishbaa_hemistich_end,
        lang=lang,
    )
    if save_log:
        log_id = log_bayt_scansion(result)
        result["mysql_log_id"] = log_id

    return 200, result


def handle_metarab_search_tafail(payload: Any) -> Tuple[int, Dict[str, Any]]:
    """
    Recherche de Baḥr par séquence de Tafā'īl (2, 3, 4, 6 ou 8 pieds).
    Compatible à la fois avec :
      - `POST /api/v1/metarab/search-tafail` (`{"tafail": [...]}`)
      - `POST /api/_search/ref-bahrs/bahrbybait` de Metarab (liste directe `[...]`).
    """
    if isinstance(payload, list):
        tafail_list = payload
    elif isinstance(payload, dict):
        tafail_list = payload.get("tafail") or payload.get("rhythmList") or []
    else:
        tafail_list = []

    res = search_bahr_by_tafail_sequence(tafail_list)
    return 200, res


def handle_metarab_analyser_mot(word: str) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Compatible avec `GET /api/analyser-mot?word=...` (`AnalyseBaitResource.java`)
    et enrichi avec la classification tripolaire FiboTri.
    """
    res = analyze_word_alkhalil_suggestions(word)
    return 200, res


def handle_metarab_referential() -> Tuple[int, Dict[str, Any]]:
    """
    Retourne le référentiel MySQL complet de Metarab (`ref_bahr`, `ref_rhythm`,
    statistiques `bahr_combine_bis`, vers canoniques et état MySQL).
    """
    summary = get_metarab_referential_summary()
    summary["mysql_status"] = get_mysql_database_status()
    summary["recent_bayt_logs"] = list_bayt_scansion_logs(limit=15)
    return 200, summary


def handle_tts_status_request(refresh: bool = False) -> Tuple[int, Dict[str, Any]]:
    """Retourne les capacités TTS arabes disponibles (Option A edge-tts + Option B offline)."""
    return 200, get_tts_capabilities(refresh=refresh)


def handle_tts_synthesize_request(
    payload: Dict[str, Any],
) -> Tuple[int, Union[bytes, Dict[str, Any]], str, Dict[str, str]]:
    """Synthétise un texte arabe désambiguïsé (MP3/WAV) avec cache disque SHA-256."""
    if not isinstance(payload, dict):
        return 400, {"error": "Invalid JSON payload.", "code": "TTS_INVALID_INPUT"}, "application/json; charset=utf-8", {}
    text = str(payload.get("text") or "")
    voice = payload.get("voice")
    rate = payload.get("rate", 0.9)
    engine = str(payload.get("engine") or "auto")
    mode = str(payload.get("mode") or "sentence")
    auto_vocalize = bool(payload.get("auto_vocalize", False))
    apply_sandhi = bool(payload.get("apply_sandhi", True))
    lang = normalize_lang(str(payload.get("lang") or "fr"))
    use_cache = bool(payload.get("use_cache", True))
    return synthesize_arabic_speech(
        text=text,
        voice=str(voice) if voice else None,
        rate=rate,
        engine=engine,
        mode=mode,
        auto_vocalize=auto_vocalize,
        apply_sandhi=apply_sandhi,
        lang=lang,
        use_cache=use_cache,
    )


try:
    from fastapi import FastAPI, Request, WebSocket
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

    app = FastAPI(
        title="Metarab × FiboTri-Tachkil Hybrid Studio API (MySQL Edition — FR / EN / AR)",
        description=(
            "Plateforme Hybride Neuro-Symbolique unifiant FiboTri-Tachkil (Vocalisation Arabe N_max=200, "
            "Logique Modale Tripolaire & Automate de Fibonacci) et Metarab ('Ilm al-'Arūḍ, 16 Buḥūr, "
            "47 Tafā'īl, 7 521 combinaisons prosodiques) sous MySQL 8.0."
        ),
        version="2.0.0-mysql-hybrid",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _on_startup() -> None:
        init_db()
        get_neural_engines_status()

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> str:
        index_path = os.path.join(FRONTEND_DIR, "index.html")
        with open(index_path, "r", encoding="utf-8") as f:
            return f.read()

    @app.get("/images/{image_name}")
    @app.get("/content/images/{image_name}")
    def serve_static_image(image_name: str):
        route_key = f"/images/{image_name}"
        if route_key in STATIC_IMAGE_ROUTES:
            fname, mime = STATIC_IMAGE_ROUTES[route_key]
            img_path = resolve_static_image_path(fname)
            if img_path:
                return FileResponse(img_path, media_type=mime)
        return JSONResponse(status_code=404, content={"error": f"Image not found: {image_name}"})

    @app.get("/articles/{article_name}")
    def serve_article_pdf(article_name: str):
        route_key = f"/articles/{article_name}"
        if route_key in ARTICLE_PDF_ROUTES:
            fname, download_name = ARTICLE_PDF_ROUTES[route_key]
            pdf_path = resolve_article_pdf_path(fname)
            if pdf_path:
                return FileResponse(
                    pdf_path,
                    media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{download_name}"'},
                )
        return JSONResponse(status_code=404, content={"error": f"Article PDF not found: {article_name}"})

    @app.get("/api/v1/health")
    def api_health() -> JSONResponse:
        neural = get_neural_engines_status()
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "studio": "Metarab × FiboTri-Tachkil Hybrid Studio (MySQL Edition)",
                "database_engine": "MySQL 8.0 (InnoDB / utf8mb4_bin)",
                "max_letters": MAX_LETTERS,
                "languages": list(SUPPORTED_LANGUAGES),
                "neural_engines_active": neural["any_checkpoint_active"],
            },
        )

    @app.get("/api/v1/models/status")
    def api_models_status() -> JSONResponse:
        status, data = handle_models_status_request()
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/models/crf-transitions")
    def api_models_crf_transitions(arch: str = "FiboTriNet200") -> JSONResponse:
        status, data = handle_crf_transitions_request(arch=arch)
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/db/mysql-status")
    def api_mysql_status() -> JSONResponse:
        return JSONResponse(status_code=200, content=get_mysql_database_status())

    @app.post("/api/v1/vocalize")
    def api_vocalize(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_vocalize_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/segment")
    def api_segment(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_segment_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/diagnostic/scaffold")
    def api_diagnostic_scaffold(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_diagnostic_scaffold_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/tts/status")
    def api_tts_status(refresh: bool = False) -> JSONResponse:
        status, data = handle_tts_status_request(refresh=refresh)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/tts/synthesize")
    def api_tts_synthesize(payload: Dict[str, Any]):
        status, body, mime, headers = handle_tts_synthesize_request(payload)
        if status == 200 and isinstance(body, (bytes, bytearray)):
            resp_headers = {
                **headers,
                "Cache-Control": "public, max-age=86400",
                "Access-Control-Expose-Headers": "X-TTS-Engine, X-TTS-Voice, X-TTS-Cache, X-TTS-Text-Len",
            }
            return Response(content=bytes(body), media_type=mime, headers=resp_headers)
        return JSONResponse(status_code=status, content=body)

    @app.get("/api/v1/corpus/list")
    def api_corpus_list(dataset_id: Optional[int] = None, page: int = 1, page_size: int = 10) -> JSONResponse:
        status, data = handle_corpus_list_request(dataset_id=dataset_id, page=page, page_size=page_size)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/corpus/ingest")
    def api_corpus_ingest(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_corpus_ingest_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/corpus/audit")
    def api_corpus_audit(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_corpus_audit_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/train/start")
    def api_train_start(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_train_start_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/train/pytorch/start")
    def api_train_pytorch_start(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_pytorch_train_start_request(payload)
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/train/pytorch/status")
    def api_train_pytorch_status() -> JSONResponse:
        status, data = handle_pytorch_train_status_request()
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/train/pytorch/stop")
    def api_train_pytorch_stop() -> JSONResponse:
        status, data = handle_pytorch_train_stop_request()
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/train/latest")
    def api_train_latest(run_id: Optional[str] = None) -> JSONResponse:
        return JSONResponse(status_code=200, content=get_training_run_details(run_id))

    @app.get("/api/v1/benchmark/summary")
    def api_benchmark_summary(lang: str = "fr") -> JSONResponse:
        status, data = handle_benchmark_summary_request(lang=lang)
        return JSONResponse(status_code=status, content=data)

    # --- Endpoints Hybrides Metarab × FiboTri ---
    @app.get("/api/v1/metarab/referential")
    def api_metarab_referential() -> JSONResponse:
        status, data = handle_metarab_referential()
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/metarab/logs")
    def api_metarab_logs(limit: int = 25) -> JSONResponse:
        return JSONResponse(status_code=200, content={"logs": list_bayt_scansion_logs(limit=limit)})

    @app.post("/api/v1/metarab/analyse-bayt")
    @app.post("/api/_search/ref-bahrs/baitbykey")
    def api_metarab_analyse_bayt(payload: Dict[str, Any]) -> JSONResponse:
        status, data = handle_metarab_analyse_bayt(payload)
        return JSONResponse(status_code=status, content=data)

    @app.post("/api/v1/metarab/search-tafail")
    @app.post("/api/_search/ref-bahrs/bahrbybait")
    async def api_metarab_search_tafail(request: Request) -> JSONResponse:
        body = await request.json()
        status, data = handle_metarab_search_tafail(body)
        return JSONResponse(status_code=status, content=data)

    @app.get("/api/v1/metarab/analyser-mot")
    @app.get("/api/analyser-mot")
    def api_metarab_analyser_mot(word: str = "") -> JSONResponse:
        status, data = handle_metarab_analyser_mot(word)
        return JSONResponse(status_code=status, content=data)

    @app.websocket("/ws/v1/train/{run_id}")
    async def ws_train_stream(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        details = get_training_run_details(run_id)
        for m in details.get("epoch_metrics", []):
            await websocket.send_json(m)
        await websocket.close()

except ImportError:
    app = None


class FiboTriStudioHTTPHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_content: str) -> None:
        body = html_content.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(body)

    def _send_pdf(self, pdf_path: str, display_name: str) -> None:
        with open(pdf_path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Disposition", f'inline; filename="{display_name}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_binary_file(self, file_path: str, content_type: str) -> None:
        with open(file_path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_audio_bytes(
        self,
        body: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "X-TTS-Engine, X-TTS-Voice, X-TTS-Cache, X-TTS-Text-Len")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            index_path = os.path.join(FRONTEND_DIR, "index.html")
            if os.path.exists(index_path):
                with open(index_path, "r", encoding="utf-8") as f:
                    self._send_html(f.read())
            else:
                self._send_json(404, {"error": "frontend/index.html not found."})
            return

        if path in STATIC_IMAGE_ROUTES:
            fname, mime = STATIC_IMAGE_ROUTES[path]
            img_path = resolve_static_image_path(fname)
            if img_path:
                self._send_binary_file(img_path, mime)
            else:
                self._send_json(404, {"error": f"Image file not found: {fname}"})
            return

        if path in ARTICLE_PDF_ROUTES:
            fname, display_name = ARTICLE_PDF_ROUTES[path]
            pdf_path = resolve_article_pdf_path(fname)
            if pdf_path:
                self._send_pdf(pdf_path, display_name)
            else:
                self._send_json(404, {"error": f"PDF file not found: {fname}"})
            return

        if path == "/api/v1/health":
            neural = get_neural_engines_status()
            self._send_json(200, {
                "status": "ok",
                "studio": "Metarab × FiboTri-Tachkil Hybrid Studio (MySQL Edition)",
                "database_engine": "MySQL 8.0 (InnoDB / utf8mb4_bin)",
                "max_letters": MAX_LETTERS,
                "languages": list(SUPPORTED_LANGUAGES),
                "neural_engines_active": neural["any_checkpoint_active"],
            })
            return

        if path == "/api/v1/models/status":
            status, data = handle_models_status_request()
            self._send_json(status, data)
            return

        if path == "/api/v1/models/crf-transitions":
            arch = qs.get("arch", ["FiboTriNet200"])[0]
            status, data = handle_crf_transitions_request(arch=arch)
            self._send_json(status, data)
            return

        if path == "/api/v1/db/mysql-status":
            self._send_json(200, get_mysql_database_status())
            return

        if path == "/api/v1/tts/status":
            refresh_flag = str(qs.get("refresh", ["0"])[0]).lower() in ("1", "true", "yes")
            status, data = handle_tts_status_request(refresh=refresh_flag)
            self._send_json(status, data)
            return

        if path == "/api/v1/corpus/list":
            ds_id_str = qs.get("dataset_id", [None])[0]
            ds_id = int(ds_id_str) if ds_id_str else None
            page_val = int(qs.get("page", ["1"])[0] or "1")
            size_val = int(qs.get("page_size", ["10"])[0] or "10")
            status, data = handle_corpus_list_request(dataset_id=ds_id, page=page_val, page_size=size_val)
            self._send_json(status, data)
            return

        if path == "/api/v1/train/latest":
            run_id = qs.get("run_id", [None])[0]
            self._send_json(200, get_training_run_details(run_id))
            return

        if path == "/api/v1/train/pytorch/status":
            status, data = handle_pytorch_train_status_request()
            self._send_json(status, data)
            return

        if path == "/api/v1/benchmark/summary":
            lang_q = qs.get("lang", ["fr"])[0]
            status, data = handle_benchmark_summary_request(lang=lang_q)
            self._send_json(status, data)
            return

        if path == "/api/v1/metarab/referential":
            status, data = handle_metarab_referential()
            self._send_json(status, data)
            return

        if path == "/api/v1/metarab/logs":
            limit_str = qs.get("limit", ["25"])[0]
            self._send_json(200, {"logs": list_bayt_scansion_logs(limit=int(limit_str))})
            return

        if path in ("/api/v1/metarab/analyser-mot", "/api/analyser-mot"):
            word_q = qs.get("word", [""])[0]
            status, data = handle_metarab_analyser_mot(word_q)
            self._send_json(status, data)
            return

        self._send_json(404, {"error": f"Unknown GET route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        content_len = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"
        try:
            payload = json.loads(raw_body) if raw_body else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON payload."})
            return

        if path == "/api/v1/vocalize":
            status, data = handle_vocalize_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/segment":
            status, data = handle_segment_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/diagnostic/scaffold":
            status, data = handle_diagnostic_scaffold_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/tts/synthesize":
            status, body, mime, headers = handle_tts_synthesize_request(payload)
            if status == 200 and isinstance(body, (bytes, bytearray)):
                self._send_audio_bytes(bytes(body), mime, headers)
            else:
                self._send_json(status, body)
            return

        if path == "/api/v1/corpus/ingest":
            status, data = handle_corpus_ingest_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/corpus/audit":
            status, data = handle_corpus_audit_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/train/start":
            status, data = handle_train_start_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/train/pytorch/start":
            status, data = handle_pytorch_train_start_request(payload)
            self._send_json(status, data)
            return

        if path == "/api/v1/train/pytorch/stop":
            status, data = handle_pytorch_train_stop_request()
            self._send_json(status, data)
            return

        if path in ("/api/v1/metarab/analyse-bayt", "/api/_search/ref-bahrs/baitbykey"):
            status, data = handle_metarab_analyse_bayt(payload if isinstance(payload, dict) else {})
            self._send_json(status, data)
            return

        if path in ("/api/v1/metarab/search-tafail", "/api/_search/ref-bahrs/bahrbybait"):
            status, data = handle_metarab_search_tafail(payload)
            self._send_json(status, data)
            return

        self._send_json(404, {"error": f"Unknown POST route: {path}"})

    def log_message(self, format: str, *args: Any) -> None:
        pass


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def _format_neural_startup_lines(neural: Dict[str, Any]) -> List[str]:
    """Formate l'état PyTorch / checkpoints pour l'affichage explicite au démarrage."""
    lines: List[str] = []
    if neural.get("torch_available"):
        lines.append(f"  PyTorch       : ACTIF (v{neural.get('torch_version')}) — Python: {sys.executable}")
    else:
        err = neural.get("torch_import_error") or "ImportError"
        lines.append(f"  PyTorch       : INDISPONIBLE ({err}) — Python: {sys.executable}")

    if neural.get("any_checkpoint_active"):
        lines.append("  Moteur IA     : MODE NEURONAL ACTIF (pytorch_checkpoint)")
    else:
        lines.append("  Moteur IA     : MÉTHODE DE SECOURS (heuristic_fallback)")

    engines = neural.get("engines") or {}
    for arch_id in ("FiboTriNet200", "FiboTriTransformer200"):
        eng = engines.get(arch_id) or {}
        if eng.get("inference_mode") == "pytorch_checkpoint":
            params_m = float(eng.get("parameters") or 0) / 1e6
            der = eng.get("val_der_pct")
            wer = eng.get("val_wer_pct")
            der_txt = f"{float(der):.2f}%" if der is not None else "N/A"
            wer_txt = f"{float(wer):.2f}%" if wer is not None else "N/A"
            lines.append(
                f"    [OK] {arch_id} -> {eng.get('checkpoint_file')} "
                f"({params_m:.2f}M params, DER={der_txt}, WER={wer_txt})"
            )
        else:
            if not neural.get("torch_available"):
                reason = "PyTorch indisponible"
            elif not eng.get("checkpoint_exists"):
                reason = f"checkpoint absent ({eng.get('checkpoint_path')})"
            elif eng.get("load_error"):
                reason = f"erreur de chargement ({eng['load_error']})"
            else:
                reason = "non chargé"
            lines.append(f"    [FALLBACK] {arch_id} -> {reason}")
    return lines


def run_standalone_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    init_db()
    neural = get_neural_engines_status()
    db_status = get_mysql_database_status()
    server = ReusableThreadingHTTPServer((host, port), FiboTriStudioHTTPHandler)
    print(f"======================================================================")
    print(f"  Metarab × FiboTri-Tachkil Hybrid Studio (MySQL 8.0 — FR/EN/AR)")
    print(f"  URL Studio UI : http://{host}:{port}")
    print(f"  API FiboTri   : http://{host}:{port}/api/v1/vocalize")
    print(f"  API Metarab   : http://{host}:{port}/api/v1/metarab/analyse-bayt")
    print(f"  Borne stricte : N_max = {MAX_LETTERS} lettres arabes par séquence")
    print(f"  Base MySQL    : {db_status.get('engine', 'N/A')}")
    for line in _format_neural_startup_lines(neural):
        print(line)
    print(f"======================================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur Metarab × FiboTri-Tachkil Hybrid Studio.")
        server.server_close()
