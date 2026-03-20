"""
Cliente TTS unificado.
Wrapper para cada proveedor que genera audio y lo guarda como .wav.
"""

import io
import time
import struct
import logging
from pathlib import Path
from dataclasses import dataclass

from src.config import (
    TTSModelConfig,
    get_model_config,
    AUDIO_DIR,
    AUDIO_SAMPLE_RATE,
    OPENAI_API_KEY,
    ELEVENLABS_API_KEY,
    DEEPGRAM_API_KEY,
    AWS_REGION,
)

logger = logging.getLogger(__name__)


@dataclass
class TTSResult:
    """Resultado de una generación TTS."""
    model_name: str
    prompt_id: str
    audio_path: Path
    latency_sec: float
    sample_rate: int
    success: bool
    error: str | None = None


def generate(model_name: str, text: str, prompt_id: str) -> TTSResult:
    """
    Genera audio TTS con el modelo indicado.

    Args:
        model_name: Nombre del modelo (ej: "openai", "google").
        text: Texto a sintetizar.
        prompt_id: ID del prompt (para nombrar el archivo).

    Returns:
        TTSResult con la ruta al archivo .wav y metadata.
    """
    config = get_model_config(model_name)
    output_dir = AUDIO_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{prompt_id}.wav"

    # Si ya existe el audio, no regenerar (cache)
    if output_path.exists():
        return TTSResult(
            model_name=model_name,
            prompt_id=prompt_id,
            audio_path=output_path,
            latency_sec=0.0,
            sample_rate=AUDIO_SAMPLE_RATE,
            success=True,
        )

    generators = {
        "openai": _generate_openai,
        "google": _generate_google,
        "aws_polly": _generate_aws_polly,
        "elevenlabs": _generate_elevenlabs,
        "deepgram": _generate_deepgram,
    }

    gen_func = generators.get(config.provider)
    if not gen_func:
        return TTSResult(
            model_name=model_name,
            prompt_id=prompt_id,
            audio_path=output_path,
            latency_sec=0.0,
            sample_rate=AUDIO_SAMPLE_RATE,
            success=False,
            error=f"Proveedor '{config.provider}' no implementado",
        )

    try:
        start = time.perf_counter()
        audio_bytes, sample_rate = gen_func(config, text)
        latency = time.perf_counter() - start

        _save_wav(output_path, audio_bytes, sample_rate)

        logger.info(f"[{model_name}] {prompt_id} generado en {latency:.2f}s")
        return TTSResult(
            model_name=model_name,
            prompt_id=prompt_id,
            audio_path=output_path,
            latency_sec=latency,
            sample_rate=sample_rate,
            success=True,
        )

    except Exception as e:
        logger.error(f"[{model_name}] Error en {prompt_id}: {e}")
        return TTSResult(
            model_name=model_name,
            prompt_id=prompt_id,
            audio_path=output_path,
            latency_sec=0.0,
            sample_rate=AUDIO_SAMPLE_RATE,
            success=False,
            error=str(e),
        )


# ── Generadores por proveedor ─────────────────────────────────────────────


def _generate_openai(config: TTSModelConfig, text: str) -> tuple[bytes, int]:
    """Genera audio con OpenAI TTS API."""
    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.audio.speech.create(
        model=config.model_id,
        voice=config.voice,
        input=text,
        response_format="wav",
    )
    audio_bytes = response.content
    return audio_bytes, AUDIO_SAMPLE_RATE


def _generate_google(config: TTSModelConfig, text: str) -> tuple[bytes, int]:
    """Genera audio con Google Cloud TTS API."""
    from google.cloud import texttospeech

    client = texttospeech.TextToSpeechClient()
    synthesis_input = texttospeech.SynthesisInput(text=text)

    voice_params = texttospeech.VoiceSelectionParams(
        language_code=config.extra.get("language_code", "en-US"),
        name=config.voice,
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=AUDIO_SAMPLE_RATE,
    )

    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice_params,
        audio_config=audio_config,
    )
    return response.audio_content, AUDIO_SAMPLE_RATE


def _generate_aws_polly(config: TTSModelConfig, text: str) -> tuple[bytes, int]:
    """Genera audio con AWS Polly."""
    import boto3

    # Polly generative engine only supports 8000, 16000, 22050 Hz
    polly_sample_rate = 16000
    client = boto3.client("polly", region_name=AWS_REGION)
    response = client.synthesize_speech(
        Text=text,
        OutputFormat="pcm",
        VoiceId=config.voice,
        Engine=config.extra.get("engine", "generative"),
        SampleRate=str(polly_sample_rate),
    )
    audio_bytes = response["AudioStream"].read()
    return audio_bytes, polly_sample_rate


def _generate_elevenlabs(config: TTSModelConfig, text: str) -> tuple[bytes, int]:
    """Genera audio con ElevenLabs API."""
    from elevenlabs.client import ElevenLabs

    client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
    audio_generator = client.text_to_speech.convert(
        voice_id=config.voice,
        text=text,
        model_id=config.model_id,
        output_format="pcm_24000",
    )
    # El generador devuelve chunks; los concatenamos
    audio_bytes = b"".join(audio_generator)
    return audio_bytes, AUDIO_SAMPLE_RATE


def _generate_deepgram(config: TTSModelConfig, text: str) -> tuple[bytes, int]:
    """Genera audio con Deepgram Aura TTS."""
    from deepgram import DeepgramClient

    client = DeepgramClient(api_key=DEEPGRAM_API_KEY)
    audio_chunks = client.speak.v1.audio.generate(
        text=text,
        model=config.model_id,
        container="wav",
        encoding="linear16",
        sample_rate=AUDIO_SAMPLE_RATE,
    )
    audio_bytes = b"".join(audio_chunks)
    return audio_bytes, AUDIO_SAMPLE_RATE


# ── Utilidades ─────────────────────────────────────────────────────────────


def _save_wav(path: Path, audio_bytes: bytes, sample_rate: int) -> None:
    """
    Guarda bytes de audio como archivo WAV.
    Si los bytes ya tienen header WAV (RIFF), se guardan tal cual.
    Si son PCM raw, se agrega el header WAV.
    """
    if audio_bytes[:4] == b"RIFF":
        path.write_bytes(audio_bytes)
    else:
        # PCM raw → agregar header WAV (16-bit mono)
        num_samples = len(audio_bytes) // 2
        with open(path, "wb") as f:
            # WAV header
            f.write(b"RIFF")
            data_size = num_samples * 2
            f.write(struct.pack("<I", 36 + data_size))
            f.write(b"WAVE")
            f.write(b"fmt ")
            f.write(struct.pack("<I", 16))       # Subchunk1Size
            f.write(struct.pack("<H", 1))        # AudioFormat (PCM)
            f.write(struct.pack("<H", 1))        # NumChannels (mono)
            f.write(struct.pack("<I", sample_rate))
            f.write(struct.pack("<I", sample_rate * 2))  # ByteRate
            f.write(struct.pack("<H", 2))        # BlockAlign
            f.write(struct.pack("<H", 16))       # BitsPerSample
            f.write(b"data")
            f.write(struct.pack("<I", data_size))
            f.write(audio_bytes)
