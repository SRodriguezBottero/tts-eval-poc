"""
Suite de tests: Latencia de APIs TTS.

Mide el tiempo de respuesta de cada API TTS.
Esta métrica no fue cubierta por Labelbox pero es crítica para
aplicaciones en tiempo real (voice agents, IVR, streaming).
"""

import json
import logging
import time
import statistics

import pytest

from src import tts_client
from src.config import THRESHOLDS, RESULTS_DIR, load_prompts

logger = logging.getLogger(__name__)

_latency_results: dict[str, list] = {}


def _store_result(model: str, prompt_id: str, latency: float, word_count: int):
    if model not in _latency_results:
        _latency_results[model] = []
    _latency_results[model].append({
        "prompt_id": prompt_id,
        "latency_sec": round(latency, 3),
        "word_count": word_count,
        "sec_per_word": round(latency / max(word_count, 1), 4),
    })


@pytest.mark.latency
class TestLatencyShortPrompts:
    """Tests de latencia para prompts cortos (< 50 palabras)."""

    def test_latency_short(self, model_name, simple_prompts):
        """
        Verifica que prompts cortos se generen en < 5 segundos.
        """
        for prompt in simple_prompts:
            word_count = len(prompt["text"].split())
            if word_count > 50:
                continue

            result = tts_client.generate(
                model_name=model_name,
                text=prompt["text"],
                prompt_id=prompt["id"],
            )
            assert result.success, f"TTS falló: {result.error}"

            _store_result(model_name, prompt["id"], result.latency_sec, word_count)

            assert result.latency_sec < THRESHOLDS.latency_short_max_sec, (
                f"[{model_name}] Latencia={result.latency_sec:.2f}s "
                f"excede {THRESHOLDS.latency_short_max_sec}s "
                f"para prompt corto {prompt['id']} ({word_count} palabras)"
            )


@pytest.mark.latency
class TestLatencyLongPrompts:
    """Tests de latencia para prompts largos (> 100 palabras)."""

    def test_latency_long(self, model_name, complex_prompts):
        """
        Verifica que prompts largos se generen en < 15 segundos.
        """
        for prompt in complex_prompts:
            word_count = len(prompt["text"].split())

            result = tts_client.generate(
                model_name=model_name,
                text=prompt["text"],
                prompt_id=prompt["id"],
            )
            assert result.success, f"TTS falló: {result.error}"

            _store_result(model_name, prompt["id"], result.latency_sec, word_count)

            assert result.latency_sec < THRESHOLDS.latency_long_max_sec, (
                f"[{model_name}] Latencia={result.latency_sec:.2f}s "
                f"excede {THRESHOLDS.latency_long_max_sec}s "
                f"para prompt largo {prompt['id']} ({word_count} palabras)"
            )


@pytest.mark.latency
class TestLatencyConsistency:
    """Tests de consistencia de latencia."""

    def test_latency_variance(self, model_name, sample_prompts):
        """
        Verifica que la latencia sea consistente (baja varianza).
        Genera el mismo prompt 3 veces y compara tiempos.
        """
        prompt = sample_prompts[0]  # Usar primer prompt como referencia
        latencies = []

        for i in range(3):
            # Forzar regeneración (no usar cache)
            temp_id = f"{prompt['id']}_latency_run_{i}"
            result = tts_client.generate(
                model_name=model_name,
                text=prompt["text"],
                prompt_id=temp_id,
            )
            if result.success and result.latency_sec > 0:
                latencies.append(result.latency_sec)

        if len(latencies) < 2:
            pytest.skip(f"[{model_name}] Insuficientes ejecuciones exitosas")

        mean_latency = statistics.mean(latencies)
        stdev = statistics.stdev(latencies) if len(latencies) > 1 else 0
        cv = stdev / mean_latency if mean_latency > 0 else 0  # Coef. de variación

        logger.info(
            f"[{model_name}] Latencia: media={mean_latency:.2f}s, "
            f"stdev={stdev:.2f}s, CV={cv:.2%}"
        )

        # Coeficiente de variación < 50% (tolerante para APIs externas)
        assert cv < 0.5, (
            f"[{model_name}] Latencia inconsistente: CV={cv:.2%} "
            f"(media={mean_latency:.2f}s, stdev={stdev:.2f}s). "
            f"Valores: {[f'{l:.2f}' for l in latencies]}"
        )


@pytest.mark.latency
class TestLatencyStatistics:
    """Tests estadísticos de latencia por modelo."""

    def test_average_latency(self, model_name, all_prompts):
        """
        Calcula estadísticas de latencia sobre todos los prompts.
        """
        latencies = []

        for prompt in all_prompts:
            result = tts_client.generate(
                model_name=model_name,
                text=prompt["text"],
                prompt_id=prompt["id"],
            )
            if result.success and result.latency_sec > 0:
                latencies.append(result.latency_sec)

        if not latencies:
            pytest.skip(f"[{model_name}] Sin resultados de latencia")

        avg = statistics.mean(latencies)
        median = statistics.median(latencies)
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]

        logger.info(
            f"[{model_name}] Latencia — "
            f"Avg: {avg:.2f}s | Median: {median:.2f}s | P95: {p95:.2f}s"
        )

        # El P95 no debería exceder 3x el umbral largo
        assert p95 < THRESHOLDS.latency_long_max_sec * 3, (
            f"[{model_name}] P95 latencia={p95:.2f}s excesivo"
        )


# ── Teardown ──────────────────────────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def save_latency_report():
    yield
    if _latency_results:
        report_path = RESULTS_DIR / "reports" / "latency_results.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(_latency_results, f, indent=2)
        logger.info(f"Reporte de latencia guardado en {report_path}")
