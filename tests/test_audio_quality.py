"""
Suite de tests: Calidad de Audio.

Replica la métrica "Noise" del artículo de Labelbox.
Evalúa SNR, clipping, silencios anómalos y calidad general del audio generado.

Referencia de Labelbox (% de audios sin ruido):
  - Cartesia:    93.49%
  - OpenAI TTS:  92.29%
  - Google TTS:  89.46%
  - AWS Polly:   89.39%
  - Deepgram:    88.83%
  - ElevenLabs:  80.27%
"""

import json
import logging

import pytest

from src import tts_client, audio_analyzer
from src.config import THRESHOLDS, RESULTS_DIR

logger = logging.getLogger(__name__)

_quality_results: dict[str, list] = {}


def _store_result(model: str, prompt_id: str, result: audio_analyzer.AudioQualityResult):
    if model not in _quality_results:
        _quality_results[model] = []
    _quality_results[model].append({
        "prompt_id": prompt_id,
        "snr_db": result.snr_db,
        "clipping_ratio": result.clipping_ratio,
        "max_silence_gap_sec": result.max_silence_gap_sec,
        "duration_sec": result.duration_sec,
        "noise_label": result.noise_label,
    })


@pytest.mark.audio_quality
class TestSignalToNoise:
    """Tests de relación señal-ruido (SNR)."""

    def test_snr_acceptable(self, model_name, prompt):
        """
        Verifica que el SNR sea mayor al mínimo aceptable (20 dB).
        Un SNR > 20 dB indica audio limpio con poco ruido de fondo.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        result = audio_analyzer.analyze(tts_result.audio_path)
        _store_result(model_name, prompt["id"], result)

        assert result.has_audio, (
            f"[{model_name}] Archivo sin audio válido: {prompt['id']}"
        )
        assert result.snr_db > THRESHOLDS.snr_min_db, (
            f"[{model_name}] SNR={result.snr_db:.1f}dB < "
            f"mínimo {THRESHOLDS.snr_min_db}dB para {prompt['id']}. "
            f"Nivel de ruido: {result.noise_label}"
        )


@pytest.mark.audio_quality
class TestClipping:
    """Tests de detección de clipping (distorsión por saturación)."""

    def test_no_clipping(self, model_name, prompt):
        """
        Verifica que no haya clipping significativo en el audio.
        Clipping ocurre cuando la señal satura y se recorta.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        result = audio_analyzer.analyze(tts_result.audio_path)

        assert result.clipping_ratio < THRESHOLDS.clipping_max_ratio, (
            f"[{model_name}] Clipping={result.clipping_ratio:.2%} "
            f"excede umbral ({THRESHOLDS.clipping_max_ratio:.0%}) "
            f"para {prompt['id']}. Amplitud pico: {result.peak_amplitude:.3f}"
        )


@pytest.mark.audio_quality
class TestSilenceGaps:
    """Tests de detección de silencios anómalos."""

    def test_no_anomalous_silence(self, model_name, prompt):
        """
        Verifica que no haya silencios inesperadamente largos.
        Silencios > 3 segundos pueden indicar problemas en la generación.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        result = audio_analyzer.analyze(tts_result.audio_path)

        assert result.max_silence_gap_sec < THRESHOLDS.max_silence_gap_sec, (
            f"[{model_name}] Silencio máximo={result.max_silence_gap_sec:.1f}s "
            f"> umbral ({THRESHOLDS.max_silence_gap_sec}s) en {prompt['id']}. "
            f"Duración total: {result.duration_sec:.1f}s"
        )


@pytest.mark.audio_quality
class TestAudioValidity:
    """Tests de validación básica del audio generado."""

    def test_audio_has_content(self, model_name, prompt):
        """Verifica que el archivo de audio contenga contenido válido."""
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        result = audio_analyzer.analyze(tts_result.audio_path)

        assert result.has_audio, (
            f"[{model_name}] Audio vacío o inválido para {prompt['id']}"
        )

    def test_audio_duration_reasonable(self, model_name, prompt):
        """
        Verifica que la duración del audio sea razonable.
        Regla empírica: ~150 palabras/minuto para speech normal.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        result = audio_analyzer.analyze(tts_result.audio_path)
        word_count = len(prompt["text"].split())

        # Duración esperada: entre 0.2s y 1s por palabra
        min_duration = word_count * 0.2
        max_duration = word_count * 1.0

        assert result.duration_sec >= min_duration, (
            f"[{model_name}] Audio demasiado corto: {result.duration_sec:.1f}s "
            f"para {word_count} palabras (mínimo esperado: {min_duration:.1f}s)"
        )
        assert result.duration_sec <= max_duration, (
            f"[{model_name}] Audio demasiado largo: {result.duration_sec:.1f}s "
            f"para {word_count} palabras (máximo esperado: {max_duration:.1f}s)"
        )


@pytest.mark.audio_quality
class TestNoiseClassification:
    """Tests de clasificación de ruido según escala Labelbox."""

    def test_noise_not_high(self, model_name, prompt):
        """
        Verifica que ningún audio tenga nivel de ruido 'High'.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        result = audio_analyzer.analyze(tts_result.audio_path)

        assert result.noise_label != "High", (
            f"[{model_name}] Ruido 'High' en {prompt['id']}: "
            f"SNR={result.snr_db:.1f}dB, Clipping={result.clipping_ratio:.2%}"
        )


# ── Teardown ──────────────────────────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def save_quality_report():
    yield
    if _quality_results:
        report_path = RESULTS_DIR / "reports" / "audio_quality_results.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(_quality_results, f, indent=2)
        logger.info(f"Reporte de calidad guardado en {report_path}")
