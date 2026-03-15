"""
Transcriptor Speech-to-Text usando Whisper (local).
Convierte los archivos .wav generados por TTS a texto para calcular WER.
"""

import logging
from pathlib import Path
from functools import lru_cache

import whisper

from src.config import WHISPER_MODEL

logger = logging.getLogger(__name__)

# Cache del modelo Whisper para evitar recargarlo en cada test
_model = None


def _get_model() -> whisper.Whisper:
    """Carga el modelo Whisper una sola vez (singleton)."""
    global _model
    if _model is None:
        logger.info(f"Cargando modelo Whisper '{WHISPER_MODEL}'...")
        _model = whisper.load_model(WHISPER_MODEL)
        logger.info("Modelo Whisper cargado.")
    return _model


def transcribe(audio_path: str | Path, language: str = "en") -> str:
    """
    Transcribe un archivo de audio a texto usando Whisper.

    Args:
        audio_path: Ruta al archivo .wav.
        language: Código de idioma (default: "en").

    Returns:
        Texto transcrito, normalizado (lowercase, stripped).
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio no encontrado: {audio_path}")

    model = _get_model()

    result = model.transcribe(
        str(audio_path),
        language=language,
        fp16=False,  # Compatibilidad con CPU
    )

    text = result.get("text", "").strip()
    logger.debug(f"Transcripción de {audio_path.name}: '{text[:80]}...'")
    return text


def transcribe_with_segments(
    audio_path: str | Path, language: str = "en"
) -> dict:
    """
    Transcribe con información detallada de segmentos.

    Returns:
        Dict con 'text' (str), 'segments' (list), y 'language' (str).
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio no encontrado: {audio_path}")

    model = _get_model()

    result = model.transcribe(
        str(audio_path),
        language=language,
        fp16=False,
        word_timestamps=True,
    )

    return {
        "text": result.get("text", "").strip(),
        "segments": result.get("segments", []),
        "language": result.get("language", language),
    }
