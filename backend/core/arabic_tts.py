"""
Pipeline Hybride de Synthèse Vocale (TTS) Arabe Désambiguïsée — FiboTri-Tachkil
================================================================================
Architecture en cascade à 3 niveaux :
  1. Option A (neuronal, haute fidélité au Tachkīl) : `edge-tts`
     (`ar-SA-HamedNeural`, `ar-SA-ZariyahNeural`, `ar-EG-SalmaNeural`, etc.)
     + cache disque déterministe SHA-256 (`data/tts_cache/`).
  2. Option B (100 % hors-ligne) :
     - `piper-tts` (modèle ONNX arabe local dans `data/tts_models/` ou `FIBOTRI_PIPER_MODEL`),
     - Voix Windows SAPI / OneCore arabes (`ar-*`) si installées sur le système.
  3. Niveau 3 (repli client navigateur) : HTTP `503` structuré (`TTS_BACKEND_UNAVAILABLE`)
     déclenchant `window.speechSynthesis` côté frontend.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from typing import Any, Dict, List, Optional, Tuple, Union

from backend.core.algebra import (
    ALL_DIACRITICS,
    ARABIC_LETTER_SET,
    clean_and_normalize_arabic,
)
from backend.core.model_torch import run_neuro_symbolic_vocalization

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
TTS_CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "tts_cache")
TTS_MODELS_DIR = os.path.join(PROJECT_ROOT, "data", "tts_models")

MAX_TTS_CHARS = 600
MAX_CACHE_ENTRIES = 200
DEFAULT_EDGE_VOICE = "ar-SA-HamedNeural"

EDGE_ARABIC_VOICES: List[Dict[str, str]] = [
    {"id": "ar-SA-HamedNeural", "label": "Hamed (ar-SA, masculin)", "locale": "ar-SA", "gender": "male"},
    {"id": "ar-SA-ZariyahNeural", "label": "Zariyah (ar-SA, féminin)", "locale": "ar-SA", "gender": "female"},
    {"id": "ar-EG-SalmaNeural", "label": "Salma (ar-EG, féminin)", "locale": "ar-EG", "gender": "female"},
    {"id": "ar-EG-ShakirNeural", "label": "Shakir (ar-EG, masculin)", "locale": "ar-EG", "gender": "male"},
    {"id": "ar-MA-JamalNeural", "label": "Jamal (ar-MA, masculin)", "locale": "ar-MA", "gender": "male"},
    {"id": "ar-MA-MounaNeural", "label": "Mouna (ar-MA, féminin)", "locale": "ar-MA", "gender": "female"},
]
EDGE_VOICE_IDS = {v["id"] for v in EDGE_ARABIC_VOICES}

_CACHE_LOCK = threading.Lock()
_SAPI_LOCK = threading.Lock()
_SAPI_VOICES_CACHE: Optional[List[Dict[str, str]]] = None

_HARAKA_BEFORE_SHADDA_RE = re.compile(r"([\u064B-\u0650\u0652\u0670])\u0651")
_BAYT_SEP_RE = re.compile(r"\s*(?:\|{1,2}|/{1,2}|\*{2,}|—|–|[\r\n]+|\s{3,})\s*")


def normalize_arabic_tts_diacritics(text: str) -> str:
    """
    Réordonne les diacritiques combinés vers la forme canonique attendue par les
    moteurs TTS arabes (`Consonne + Chadda U+0651 + Voyelle`) et compresse les espaces.
    """
    if not text:
        return ""
    norm = text.replace("\u0640", "")  # Tatweel
    prev = None
    while prev != norm:
        prev = norm
        norm = _HARAKA_BEFORE_SHADDA_RE.sub("\u0651\\1", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def prepare_tts_arabic_text(
    text: str,
    mode: str = "sentence",
    auto_vocalize: bool = False,
    apply_sandhi: bool = True,
    lang: str = "fr",
) -> Dict[str, Any]:
    """
    Prépare et normalise un texte arabe pour une synthèse vocale fidèle au Tachkīl.
    """
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("Empty text provided for Arabic TTS synthesis.")

    mode_norm = str(mode or "sentence").strip().lower()
    if mode_norm not in ("sentence", "bayt", "word"):
        mode_norm = "sentence"

    if mode_norm == "bayt":
        parts = [clean_and_normalize_arabic(p) for p in _BAYT_SEP_RE.split(raw) if p.strip()]
        prepared = " ، ".join(p for p in parts if p)
    else:
        prepared = clean_and_normalize_arabic(raw)

    if not prepared:
        raise ValueError("Text contains no speakable content after normalization.")

    has_arabic = any(ch in ARABIC_LETTER_SET for ch in prepared)
    has_diacritics = any(ch in ALL_DIACRITICS for ch in prepared)
    was_auto_vocalized = False

    if auto_vocalize and has_arabic and not has_diacritics:
        if mode_norm == "bayt" and " ، " in prepared:
            hemistichs = [h.strip() for h in prepared.split(" ، ") if h.strip()]
            voc_parts = []
            for h in hemistichs:
                voc = run_neuro_symbolic_vocalization(
                    h,
                    use_fibo_crf=True,
                    apply_sandhi=apply_sandhi,
                    lang=lang,
                )
                voc_parts.append(str(voc.get("vocalized_text") or h))
            prepared = " ، ".join(voc_parts)
        else:
            voc = run_neuro_symbolic_vocalization(
                prepared,
                use_fibo_crf=True,
                apply_sandhi=apply_sandhi,
                lang=lang,
            )
            prepared = str(voc.get("vocalized_text") or prepared)
        was_auto_vocalized = True

    prepared = normalize_arabic_tts_diacritics(prepared)
    if len(prepared) > MAX_TTS_CHARS:
        prepared = prepared[:MAX_TTS_CHARS].rsplit(" ", 1)[0].strip() or prepared[:MAX_TTS_CHARS]

    return {
        "tts_text": prepared,
        "was_auto_vocalized": was_auto_vocalized,
        "char_count": len(prepared),
        "mode": mode_norm,
    }


def _check_edge_tts_available() -> bool:
    return importlib.util.find_spec("edge_tts") is not None


def _discover_piper_model_path() -> Optional[str]:
    env_model = str(os.environ.get("FIBOTRI_PIPER_MODEL") or "").strip()
    if env_model and os.path.isfile(env_model):
        return env_model
    if os.path.isdir(TTS_MODELS_DIR):
        onnx_files = sorted(
            f for f in os.listdir(TTS_MODELS_DIR)
            if f.lower().endswith(".onnx") and os.path.isfile(os.path.join(TTS_MODELS_DIR, f))
        )
        if onnx_files:
            return os.path.join(TTS_MODELS_DIR, onnx_files[0])
    return None


def _check_piper_available() -> Tuple[bool, Optional[str]]:
    model_path = _discover_piper_model_path()
    has_runtime = (importlib.util.find_spec("piper") is not None) or (shutil.which("piper") is not None)
    return bool(has_runtime and model_path), model_path


def _discover_windows_arabic_sapi_voices(refresh: bool = False) -> List[Dict[str, str]]:
    global _SAPI_VOICES_CACHE
    if sys.platform != "win32":
        return []
    with _SAPI_LOCK:
        if _SAPI_VOICES_CACHE is not None and not refresh:
            return list(_SAPI_VOICES_CACHE)

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | "
            "ForEach-Object { $v = $_.VoiceInfo; if ($v.Culture.Name.StartsWith('ar')) { "
            "Write-Output ($v.Culture.Name + '|' + $v.Name) } }"
        )
        voices: List[Dict[str, str]] = []
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    line = line.strip()
                    if "|" not in line:
                        continue
                    culture, name = line.split("|", 1)
                    voices.append({
                        "id": name.strip(),
                        "label": f"{name.strip()} ({culture.strip()})",
                        "locale": culture.strip(),
                        "engine": "windows_sapi_ar",
                    })
        except Exception:
            voices = []
        _SAPI_VOICES_CACHE = voices
        return list(voices)


def _count_cache_entries() -> int:
    if not os.path.isdir(TTS_CACHE_DIR):
        return 0
    return sum(
        1 for f in os.listdir(TTS_CACHE_DIR)
        if f.endswith(".mp3") or f.endswith(".wav")
    )


def get_tts_capabilities(refresh: bool = False) -> Dict[str, Any]:
    """
    Retourne l'état en direct de tous les moteurs TTS arabes backend (Option A + Option B)
    ainsi que la liste des voix et la taille du cache disque.
    """
    edge_ok = _check_edge_tts_available()
    piper_ok, piper_model = _check_piper_available()
    piper_runtime_ok = (importlib.util.find_spec("piper") is not None) or (shutil.which("piper") is not None)
    sapi_ar_voices = _discover_windows_arabic_sapi_voices(refresh=refresh)
    sapi_ok = len(sapi_ar_voices) > 0

    if edge_ok:
        default_engine: Optional[str] = "edge_tts"
        default_voice: Optional[str] = DEFAULT_EDGE_VOICE
    elif piper_ok:
        default_engine = "piper_offline"
        default_voice = os.path.basename(piper_model or "piper")
    elif sapi_ok:
        default_engine = "windows_sapi_ar"
        default_voice = sapi_ar_voices[0]["id"]
    else:
        default_engine = None
        default_voice = None

    voices_out: List[Dict[str, str]] = []
    if edge_ok:
        for v in EDGE_ARABIC_VOICES:
            voices_out.append({**v, "engine": "edge_tts"})
    if piper_ok and piper_model:
        voices_out.append({
            "id": "piper_offline",
            "label": f"Piper ONNX ({os.path.basename(piper_model)})",
            "locale": "ar",
            "engine": "piper_offline",
        })
    voices_out.extend(sapi_ar_voices)

    return {
        "available": bool(edge_ok or piper_ok or sapi_ok),
        "default_engine": default_engine,
        "default_voice": default_voice,
        "engines": {
            "edge_tts": {
                "installed": edge_ok,
                "offline": False,
                "voices": [v["id"] for v in EDGE_ARABIC_VOICES] if edge_ok else [],
            },
            "piper_offline": {
                "installed": piper_ok,
                "runtime_installed": piper_runtime_ok,
                "offline": True,
                "model_path": piper_model,
            },
            "windows_sapi_ar": {
                "installed": sapi_ok,
                "offline": True,
                "voices": [v["id"] for v in sapi_ar_voices],
            },
        },
        "voices": voices_out,
        "cache_entries": _count_cache_entries(),
        "cache_dir": TTS_CACHE_DIR,
        "models_dir": TTS_MODELS_DIR,
    }


def _cache_key(engine: str, voice: str, rate: float, mode: str, tts_text: str) -> str:
    payload = f"{engine}|{voice}|{rate:.2f}|{mode}|{tts_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(key: str, ext: str) -> str:
    return os.path.join(TTS_CACHE_DIR, f"{key}.{ext}")


def _read_cache(key: str, ext: str) -> Optional[bytes]:
    path = _cache_path(key, ext)
    with _CACHE_LOCK:
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as f:
                data = f.read()
            os.utime(path, None)
            return data if data else None
        except OSError:
            return None


def _prune_cache_locked() -> None:
    if not os.path.isdir(TTS_CACHE_DIR):
        return
    files = []
    for name in os.listdir(TTS_CACHE_DIR):
        if not (name.endswith(".mp3") or name.endswith(".wav")):
            continue
        full = os.path.join(TTS_CACHE_DIR, name)
        try:
            files.append((os.path.getmtime(full), full))
        except OSError:
            continue
    if len(files) <= MAX_CACHE_ENTRIES:
        return
    files.sort(key=lambda item: item[0])
    for _, old_path in files[: len(files) - MAX_CACHE_ENTRIES]:
        try:
            os.remove(old_path)
        except OSError:
            pass


def _write_cache(key: str, ext: str, audio_bytes: bytes) -> None:
    if not audio_bytes:
        return
    with _CACHE_LOCK:
        os.makedirs(TTS_CACHE_DIR, exist_ok=True)
        path = _cache_path(key, ext)
        tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_path, "wb") as f:
                f.write(audio_bytes)
            os.replace(tmp_path, path)
            _prune_cache_locked()
        except OSError:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass


def _run_async_coro(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result_box: Dict[str, Any] = {}
    error_box: Dict[str, BaseException] = {}

    def _runner() -> None:
        try:
            result_box["value"] = asyncio.run(coro)
        except BaseException as exc:
            error_box["error"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout=30)
    if t.is_alive():
        raise TimeoutError("Async TTS synthesis timed out.")
    if "error" in error_box:
        raise error_box["error"]
    return result_box.get("value")


def _synthesize_edge_tts(tts_text: str, voice: str, rate: float) -> Tuple[bytes, str]:
    import edge_tts

    clamped_rate = max(0.5, min(1.5, float(rate)))
    pct = int(round((clamped_rate - 1.0) * 100))
    rate_str = f"{pct:+d}%"

    async def _stream() -> bytes:
        comm = edge_tts.Communicate(tts_text, voice=voice, rate=rate_str)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                buf.extend(chunk["data"])
        return bytes(buf)

    audio = _run_async_coro(_stream())
    if not audio:
        raise RuntimeError("edge-tts returned an empty audio stream.")
    return audio, "audio/mpeg"


def _synthesize_piper_offline(tts_text: str, rate: float, model_path: str) -> Tuple[bytes, str]:
    clamped_rate = max(0.5, min(1.5, float(rate)))
    length_scale = 1.0 / clamped_rate

    if importlib.util.find_spec("piper") is not None:
        from piper.voice import PiperVoice

        pv = PiperVoice.load(model_path)
        bio = io.BytesIO()
        with wave.open(bio, "wb") as wav_file:
            try:
                pv.synthesize(tts_text, wav_file, length_scale=length_scale)
            except TypeError:
                pv.synthesize(tts_text, wav_file)
        data = bio.getvalue()
        if data:
            return data, "audio/wav"

    piper_bin = shutil.which("piper")
    if piper_bin:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            proc = subprocess.run(
                [piper_bin, "--model", model_path, "--output_file", tmp_wav, "--length_scale", f"{length_scale:.2f}"],
                input=tts_text.encode("utf-8"),
                capture_output=True,
                timeout=30,
            )
            if proc.returncode != 0:
                stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"piper CLI failed ({proc.returncode}): {stderr_txt}")
            with open(tmp_wav, "rb") as f:
                data = f.read()
            if not data:
                raise RuntimeError("piper CLI produced an empty WAV file.")
            return data, "audio/wav"
        finally:
            try:
                if os.path.exists(tmp_wav):
                    os.remove(tmp_wav)
            except OSError:
                pass

    raise RuntimeError("Piper runtime is not available.")


def _synthesize_windows_sapi_ar(tts_text: str, voice: str, rate: float) -> Tuple[bytes, str]:
    if sys.platform != "win32":
        raise RuntimeError("Windows SAPI TTS is only available on Windows.")

    clamped_rate = max(0.5, min(1.5, float(rate)))
    sapi_rate = max(-10, min(10, int(round((clamped_rate - 1.0) * 10))))

    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt", delete=False) as tf_in:
        tf_in.write(tts_text)
        txt_path = tf_in.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_out:
        wav_path = tf_out.name

    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.SelectVoice($env:FIBOTRI_TTS_VOICE); "
        "$synth.Rate = [int]$env:FIBOTRI_TTS_RATE; "
        "$synth.SetOutputToWaveFile($env:FIBOTRI_TTS_OUT); "
        "$text = [System.IO.File]::ReadAllText($env:FIBOTRI_TTS_IN, [System.Text.Encoding]::UTF8); "
        "$synth.Speak($text); "
        "$synth.Dispose();"
    )
    env = os.environ.copy()
    env["FIBOTRI_TTS_VOICE"] = voice
    env["FIBOTRI_TTS_RATE"] = str(sapi_rate)
    env["FIBOTRI_TTS_IN"] = txt_path
    env["FIBOTRI_TTS_OUT"] = wav_path

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=25,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"SAPI synthesis failed: {(proc.stderr or proc.stdout).strip()}")
        with open(wav_path, "rb") as f:
            data = f.read()
        if not data:
            raise RuntimeError("SAPI produced an empty WAV file.")
        return data, "audio/wav"
    finally:
        for p in (txt_path, wav_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def synthesize_arabic_speech(
    text: str,
    voice: Optional[str] = None,
    rate: float = 0.9,
    engine: str = "auto",
    mode: str = "sentence",
    auto_vocalize: bool = False,
    apply_sandhi: bool = True,
    lang: str = "fr",
    use_cache: bool = True,
) -> Tuple[int, Union[bytes, Dict[str, Any]], str, Dict[str, str]]:
    """
    Orchestre la synthèse TTS arabe en cascade (Option A `edge_tts` -> Option B
    `piper_offline` -> `windows_sapi_ar`) avec cache SHA-256 et repli HTTP 503 propre.
    """
    try:
        prep = prepare_tts_arabic_text(
            text=text,
            mode=mode,
            auto_vocalize=auto_vocalize,
            apply_sandhi=apply_sandhi,
            lang=lang,
        )
    except ValueError as exc:
        return 400, {"error": str(exc), "code": "TTS_INVALID_INPUT"}, "application/json; charset=utf-8", {}

    tts_text = prep["tts_text"]
    mode_norm = prep["mode"]
    try:
        rate_val = max(0.5, min(1.5, float(rate)))
    except (TypeError, ValueError):
        rate_val = 0.9

    req_engine = str(engine or "auto").strip().lower()
    if req_engine in ("edge", "edge-tts"):
        req_engine = "edge_tts"
    elif req_engine in ("piper", "offline"):
        req_engine = "piper_offline"
    elif req_engine in ("sapi", "windows"):
        req_engine = "windows_sapi_ar"

    if req_engine == "auto":
        candidates = ["edge_tts", "piper_offline", "windows_sapi_ar"]
    elif req_engine in ("edge_tts", "piper_offline", "windows_sapi_ar"):
        candidates = [req_engine]
    else:
        return (
            400,
            {"error": f"Unknown TTS engine: {engine}", "code": "TTS_UNKNOWN_ENGINE"},
            "application/json; charset=utf-8",
            {},
        )

    errors: Dict[str, str] = {}
    sapi_voices = _discover_windows_arabic_sapi_voices() if "windows_sapi_ar" in candidates else []

    for eng in candidates:
        if eng == "edge_tts":
            if not _check_edge_tts_available():
                errors[eng] = "edge-tts package not installed."
                continue
            resolved_voice = str(voice).strip() if (voice and str(voice).strip() in EDGE_VOICE_IDS) else DEFAULT_EDGE_VOICE
            ext = "mp3"
            mime = "audio/mpeg"
            key = _cache_key(eng, resolved_voice, rate_val, mode_norm, tts_text)
            if use_cache:
                cached = _read_cache(key, ext)
                if cached:
                    return 200, cached, mime, {
                        "X-TTS-Engine": eng,
                        "X-TTS-Voice": resolved_voice,
                        "X-TTS-Cache": "HIT",
                        "X-TTS-Text-Len": str(len(tts_text)),
                    }
            try:
                audio_bytes, mime = _synthesize_edge_tts(tts_text, resolved_voice, rate_val)
            except Exception as exc:
                errors[eng] = str(exc)
                continue
            if use_cache:
                _write_cache(key, ext, audio_bytes)
            return 200, audio_bytes, mime, {
                "X-TTS-Engine": eng,
                "X-TTS-Voice": resolved_voice,
                "X-TTS-Cache": "MISS",
                "X-TTS-Text-Len": str(len(tts_text)),
            }

        if eng == "piper_offline":
            piper_ok, model_path = _check_piper_available()
            if not piper_ok or not model_path:
                errors[eng] = "Piper offline runtime or Arabic ONNX model not found in data/tts_models/."
                continue
            resolved_voice = os.path.basename(model_path)
            ext = "wav"
            mime = "audio/wav"
            key = _cache_key(eng, resolved_voice, rate_val, mode_norm, tts_text)
            if use_cache:
                cached = _read_cache(key, ext)
                if cached:
                    return 200, cached, mime, {
                        "X-TTS-Engine": eng,
                        "X-TTS-Voice": resolved_voice,
                        "X-TTS-Cache": "HIT",
                        "X-TTS-Text-Len": str(len(tts_text)),
                    }
            try:
                audio_bytes, mime = _synthesize_piper_offline(tts_text, rate_val, model_path)
            except Exception as exc:
                errors[eng] = str(exc)
                continue
            if use_cache:
                _write_cache(key, ext, audio_bytes)
            return 200, audio_bytes, mime, {
                "X-TTS-Engine": eng,
                "X-TTS-Voice": resolved_voice,
                "X-TTS-Cache": "MISS",
                "X-TTS-Text-Len": str(len(tts_text)),
            }

        if eng == "windows_sapi_ar":
            if not sapi_voices:
                errors[eng] = "No Arabic (ar-*) Windows SAPI voice installed."
                continue
            available_ids = {v["id"] for v in sapi_voices}
            resolved_voice = str(voice).strip() if (voice and str(voice).strip() in available_ids) else sapi_voices[0]["id"]
            ext = "wav"
            mime = "audio/wav"
            key = _cache_key(eng, resolved_voice, rate_val, mode_norm, tts_text)
            if use_cache:
                cached = _read_cache(key, ext)
                if cached:
                    return 200, cached, mime, {
                        "X-TTS-Engine": eng,
                        "X-TTS-Voice": resolved_voice,
                        "X-TTS-Cache": "HIT",
                        "X-TTS-Text-Len": str(len(tts_text)),
                    }
            try:
                audio_bytes, mime = _synthesize_windows_sapi_ar(tts_text, resolved_voice, rate_val)
            except Exception as exc:
                errors[eng] = str(exc)
                continue
            if use_cache:
                _write_cache(key, ext, audio_bytes)
            return 200, audio_bytes, mime, {
                "X-TTS-Engine": eng,
                "X-TTS-Voice": resolved_voice,
                "X-TTS-Cache": "MISS",
                "X-TTS-Text-Len": str(len(tts_text)),
            }

    return (
        503,
        {
            "error": "Aucun moteur TTS arabe backend disponible actuellement ; bascule vers le repli navigateur.",
            "code": "TTS_BACKEND_UNAVAILABLE",
            "fallback": "browser_web_speech",
            "errors": errors,
            "tts_text": tts_text,
        },
        "application/json; charset=utf-8",
        {},
    )
