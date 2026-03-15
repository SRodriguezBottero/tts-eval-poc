"""
Configuración central del POC.
Carga variables de entorno y define constantes/umbrales para las pruebas.
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_FILE = ROOT_DIR / "prompts.json"
RESULTS_DIR = ROOT_DIR / "results"
AUDIO_DIR = RESULTS_DIR / "audio"
REPORTS_DIR = RESULTS_DIR / "reports"

# Crear directorios si no existen
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── API Keys ───────────────────────────────────────────────────────────────

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")

# ── Whisper Config ─────────────────────────────────────────────────────────

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# ── Audio Settings ─────────────────────────────────────────────────────────

AUDIO_SAMPLE_RATE = 24000  # Hz — estándar para la mayoría de APIs TTS
AUDIO_FORMAT = "wav"

# ── Modelos TTS ────────────────────────────────────────────────────────────


@dataclass
class TTSModelConfig:
    """Configuración de un modelo TTS."""
    name: str
    provider: str
    model_id: str
    voice: str
    enabled: bool = True
    extra: dict = field(default_factory=dict)


MODELS = [
    TTSModelConfig(
        name="openai",
        provider="openai",
        model_id="tts-1-hd",
        voice="alloy",
    ),
    TTSModelConfig(
        name="google",
        provider="google",
        model_id="default",
        voice="en-US-Neural2-C",
        extra={"language_code": "en-US"},
    ),
    TTSModelConfig(
        name="aws_polly",
        provider="aws_polly",
        model_id="generative",
        voice="Ruth",
        extra={"engine": "generative"},
    ),
    TTSModelConfig(
        name="elevenlabs",
        provider="elevenlabs",
        model_id="eleven_multilingual_v2",
        voice="pMsXgVXv3BLzUgSXRplE",
    ),
    TTSModelConfig(
        name="deepgram",
        provider="deepgram",
        model_id="aura-asteria-en",
        voice="asteria",
    ),
]

MODEL_NAMES = [m.name for m in MODELS]


def get_model_config(name: str) -> TTSModelConfig:
    """Obtiene la configuración de un modelo por nombre."""
    for m in MODELS:
        if m.name == name:
            return m
    raise ValueError(f"Modelo '{name}' no encontrado. Opciones: {MODEL_NAMES}")


# ── Umbrales de prueba ────────────────────────────────────────────────────
# Basados en los resultados publicados por Labelbox como referencia.


@dataclass
class Thresholds:
    """Umbrales para las pruebas automatizadas."""
    # WER
    wer_max: float = 0.10           # 10% — umbral permisivo para POC
    wer_high: float = 0.02          # 0-2% — clasificación "High" (0-1 errores)
    wer_medium: float = 0.05        # 2-5% — clasificación "Medium" (2-3 errores)

    # Audio quality
    snr_min_db: float = 20.0        # dB — mínimo aceptable
    clipping_max_ratio: float = 0.01  # <1% de muestras con clipping
    max_silence_gap_sec: float = 3.0  # Silencios > 3s son anómalos

    # Latency
    latency_short_max_sec: float = 5.0   # Prompts cortos (<50 palabras)
    latency_long_max_sec: float = 15.0   # Prompts largos (>200 palabras)

    # Pronunciation
    pronunciation_min_accuracy: float = 0.80  # 80% de palabras clave detectadas


THRESHOLDS = Thresholds()


# ── Prompts ────────────────────────────────────────────────────────────────


def load_prompts(category: str | None = None) -> list[dict]:
    """
    Carga los prompts de prueba desde prompts.json.

    Args:
        category: "simple", "intermediate", "complex", o None para todos.

    Returns:
        Lista de dicts con id, text, category.
    """
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    if category:
        return data.get(category, [])

    all_prompts = []
    for cat in ["simple", "intermediate", "complex"]:
        for prompt in data.get(cat, []):
            prompt["complexity"] = cat
            all_prompts.append(prompt)
    return all_prompts
