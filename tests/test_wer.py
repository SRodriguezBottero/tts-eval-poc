"""
Suite de tests: Word Error Rate (WER).

Replica la métrica principal del artículo de Labelbox.
Pipeline: Texto → TTS API → .wav → Whisper STT → Comparar con original.

Referencia de resultados de Labelbox:
  - ElevenLabs:  2.83%
  - AWS Polly:   3.18%
  - Google TTS:  3.36%
  - Cartesia:    3.87%
  - OpenAI TTS:  4.19%
  - Deepgram:    5.67%
"""

import json
import logging
from pathlib import Path

import pytest

from src import tts_client, stt_transcriber, wer_calculator
from src.config import THRESHOLDS, RESULTS_DIR, load_prompts

logger = logging.getLogger(__name__)


# ── Almacenamiento de resultados para el reporte ──────────────────────────

_wer_results: dict[str, list] = {}


def _store_result(model: str, prompt_id: str, result: wer_calculator.WERResult):
    """Acumula resultados para el reporte final."""
    if model not in _wer_results:
        _wer_results[model] = []
    _wer_results[model].append({
        "prompt_id": prompt_id,
        "wer": result.wer,
        "insertions": result.insertions,
        "deletions": result.deletions,
        "substitutions": result.substitutions,
        "total_errors": result.total_errors,
        "quality_label": result.quality_label,
    })


# ── Tests ──────────────────────────────────────────────────────────────────


@pytest.mark.wer
class TestWordErrorRate:
    """Tests de Word Error Rate por modelo y prompt."""

    def test_wer_below_threshold(self, model_name, prompt):
        """
        Verifica que el WER de cada modelo/prompt no exceda el umbral.
        Umbral POC: 10% (permisivo para primera iteración).
        """
        # 1. Generar audio
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        assert tts_result.success, (
            f"[{model_name}] Falló la generación TTS para {prompt['id']}: "
            f"{tts_result.error}"
        )

        # 2. Transcribir con Whisper
        transcription = stt_transcriber.transcribe(tts_result.audio_path)
        assert len(transcription) > 0, (
            f"[{model_name}] Whisper devolvió transcripción vacía para {prompt['id']}"
        )

        # 3. Calcular WER
        result = wer_calculator.compute(prompt["text"], transcription)
        _store_result(model_name, prompt["id"], result)

        # 4. Assert
        assert result.wer < THRESHOLDS.wer_max, (
            f"[{model_name}] WER={result.wer:.2%} excede umbral "
            f"({THRESHOLDS.wer_max:.0%}) para prompt {prompt['id']}.\n"
            f"  Original:      '{prompt['text'][:80]}...'\n"
            f"  Transcripción: '{transcription[:80]}...'\n"
            f"  Errores: {result.insertions}I / {result.deletions}D / "
            f"{result.substitutions}S = {result.total_errors} total\n"
            f"  Calidad: {result.quality_label}"
        )

    def test_wer_error_classification(self, model_name, prompt):
        """
        Verifica la clasificación de errores según escala de Labelbox:
        High (0-1 errores), Medium (2-3), Low (4+).
        Registra la distribución sin fallar — es informativo.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=prompt["text"],
            prompt_id=prompt["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló para {model_name}/{prompt['id']}")

        transcription = stt_transcriber.transcribe(tts_result.audio_path)
        result = wer_calculator.compute(prompt["text"], transcription)

        # Log informativo (no falla el test)
        logger.info(
            f"[{model_name}] {prompt['id']}: "
            f"WER={result.wer:.2%}, "
            f"Calidad={result.quality_label}, "
            f"Errores={result.total_errors} "
            f"({result.insertions}I/{result.deletions}D/{result.substitutions}S)"
        )

        # Solo falla si calidad es "Low" en prompts simples
        if prompt.get("complexity") == "simple":
            assert result.quality_label != "Low", (
                f"[{model_name}] Calidad 'Low' en prompt simple {prompt['id']} "
                f"({result.total_errors} errores)"
            )


@pytest.mark.wer
class TestWERAggregation:
    """Tests agregados de WER por modelo."""

    def test_average_wer_per_model(self, model_name, all_prompts):
        """
        Calcula el WER promedio por modelo sobre todos los prompts.
        """
        results = []
        for prompt in all_prompts:
            tts_result = tts_client.generate(
                model_name=model_name,
                text=prompt["text"],
                prompt_id=prompt["id"],
            )
            if not tts_result.success:
                continue

            transcription = stt_transcriber.transcribe(tts_result.audio_path)
            wer_result = wer_calculator.compute(prompt["text"], transcription)
            results.append(wer_result)

        assert len(results) > 0, f"[{model_name}] No se pudieron generar resultados"

        aggregated = wer_calculator.aggregate_results(results)
        avg_wer = aggregated["avg_wer"]

        logger.info(
            f"[{model_name}] WER Promedio: {avg_wer:.2%} "
            f"| Distribución: {aggregated['quality_pct']}"
        )

        assert avg_wer < THRESHOLDS.wer_max, (
            f"[{model_name}] WER promedio={avg_wer:.2%} excede umbral. "
            f"Distribución: {aggregated['quality_distribution']}"
        )

    def test_wer_by_complexity(self, model_name):
        """
        Verifica que prompts simples tienen mejor WER que complejos.
        """
        wer_by_cat = {}

        for category in ["simple", "intermediate", "complex"]:
            prompts = load_prompts(category)
            results = []

            for prompt in prompts:
                tts_result = tts_client.generate(
                    model_name=model_name,
                    text=prompt["text"],
                    prompt_id=prompt["id"],
                )
                if not tts_result.success:
                    continue

                transcription = stt_transcriber.transcribe(tts_result.audio_path)
                wer_result = wer_calculator.compute(prompt["text"], transcription)
                results.append(wer_result.wer)

            if results:
                wer_by_cat[category] = sum(results) / len(results)

        logger.info(f"[{model_name}] WER por complejidad: {wer_by_cat}")

        # Los prompts simples deberían tener menor WER que los complejos
        if "simple" in wer_by_cat and "complex" in wer_by_cat:
            assert wer_by_cat["simple"] <= wer_by_cat["complex"] * 1.5, (
                f"[{model_name}] WER simple ({wer_by_cat['simple']:.2%}) "
                f"inesperadamente alto vs complex ({wer_by_cat['complex']:.2%})"
            )


# ── Teardown: guardar resultados ──────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def save_wer_report():
    """Guarda los resultados acumulados de WER al finalizar la sesión."""
    yield
    if _wer_results:
        report_path = RESULTS_DIR / "reports" / "wer_results.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(_wer_results, f, indent=2)
        logger.info(f"Reporte WER guardado en {report_path}")
