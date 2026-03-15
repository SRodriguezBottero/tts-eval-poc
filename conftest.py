"""
Fixtures globales de pytest para el POC de evaluación TTS.
"""

import json
import logging
import sys
from pathlib import Path

import pytest

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import (
    MODELS,
    MODEL_NAMES,
    THRESHOLDS,
    PROMPTS_FILE,
    RESULTS_DIR,
    load_prompts,
)

logger = logging.getLogger(__name__)


# ── Fixtures de configuración ──────────────────────────────────────────────


@pytest.fixture(scope="session")
def thresholds():
    """Umbrales para las pruebas."""
    return THRESHOLDS


@pytest.fixture(scope="session")
def results_dir():
    """Directorio de resultados."""
    return RESULTS_DIR


# ── Fixtures de prompts ────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def all_prompts() -> list[dict]:
    """Todos los prompts de prueba."""
    return load_prompts()


@pytest.fixture(scope="session")
def simple_prompts() -> list[dict]:
    """Prompts simples."""
    return load_prompts("simple")


@pytest.fixture(scope="session")
def intermediate_prompts() -> list[dict]:
    """Prompts intermedios."""
    return load_prompts("intermediate")


@pytest.fixture(scope="session")
def complex_prompts() -> list[dict]:
    """Prompts complejos."""
    return load_prompts("complex")


@pytest.fixture(scope="session")
def sample_prompts() -> list[dict]:
    """Subconjunto representativo: 2 de cada categoría (para tests rápidos)."""
    prompts = []
    for cat in ["simple", "intermediate", "complex"]:
        cat_prompts = load_prompts(cat)
        prompts.extend(cat_prompts[:2])
    return prompts


# ── Fixtures de modelos ────────────────────────────────────────────────────


def _get_enabled_models() -> list[str]:
    """Devuelve solo los modelos habilitados."""
    return [m.name for m in MODELS if m.enabled]


@pytest.fixture(scope="session")
def enabled_models() -> list[str]:
    """Lista de nombres de modelos habilitados."""
    return _get_enabled_models()


# ── Parametrización dinámica ───────────────────────────────────────────────

# Esto permite que los tests se parametricen sobre los modelos habilitados
# y los prompts cargados desde el JSON.


def pytest_generate_tests(metafunc):
    """
    Parametriza dinámicamente los tests según fixtures pedidos.
    """
    # Parametrizar por modelo
    if "model_name" in metafunc.fixturenames:
        models = _get_enabled_models()
        metafunc.parametrize("model_name", models, scope="session")

    # Parametrizar por prompt individual
    if "prompt" in metafunc.fixturenames:
        prompts = load_prompts()
        ids = [p["id"] for p in prompts]
        metafunc.parametrize("prompt", prompts, ids=ids, scope="session")

    # Parametrizar por categoría de complejidad
    if "complexity" in metafunc.fixturenames:
        metafunc.parametrize(
            "complexity",
            ["simple", "intermediate", "complex"],
            scope="session",
        )


# ── Hooks de reporte ──────────────────────────────────────────────────────


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Agrega resumen personalizado al final de la ejecución."""
    terminalreporter.write_sep("=", "TTS Evaluation POC — Resumen")
    terminalreporter.write_line(f"Modelos evaluados: {', '.join(_get_enabled_models())}")
    terminalreporter.write_line(f"Total prompts: {len(load_prompts())}")
    terminalreporter.write_line(f"Resultados en: {RESULTS_DIR}")
