"""
Suite de tests: Pronunciación (Proxy Automatizado).

Aproximación automatizada a la métrica "Pronunciation Accuracy" de Labelbox.
Método: enviar palabras difíciles al TTS, transcribir con Whisper, y verificar
que las palabras clave se transcriban correctamente.

Referencia de Labelbox (% rated "High"):
  - OpenAI TTS:  87.13%
  - AWS Polly:   84.72%
  - ElevenLabs:  81.97%
  - Cartesia:    80.98%
  - Google TTS:  77.30%
  - Deepgram:    64.43%
"""

import json
import logging

import pytest

from src import tts_client, stt_transcriber
from src.config import THRESHOLDS, RESULTS_DIR

logger = logging.getLogger(__name__)

_pronunciation_results: dict[str, list] = {}


# ── Casos de pronunciación ────────────────────────────────────────────────
# Cada caso tiene un texto, las palabras clave que deben aparecer en la
# transcripción, y la categoría de dificultad.

PRONUNCIATION_CASES = [
    # ── Palabras comúnmente mispronunciadas ──
    {
        "id": "P01",
        "text": "The colonel walked along the quay at dawn.",
        "keywords": ["colonel", "quay", "dawn"],
        "category": "tricky_words",
    },
    {
        "id": "P02",
        "text": "She wore a beautiful lingerie set from the boutique.",
        "keywords": ["lingerie", "boutique"],
        "category": "tricky_words",
    },
    {
        "id": "P03",
        "text": "The recipe requires worcestershire sauce and quinoa.",
        "keywords": ["worcestershire", "quinoa"],
        "category": "tricky_words",
    },

    # ── Números y cantidades ──
    {
        "id": "P04",
        "text": "The total cost is $14,782.50 plus tax.",
        "keywords": ["14", "782", "50", "tax"],
        "category": "numbers",
    },
    {
        "id": "P05",
        "text": "Flight UA-2847 departs at 14:35.",
        "keywords": ["2847", "14", "35"],
        "category": "numbers",
    },
    {
        "id": "P06",
        "text": "The temperature dropped to negative 12 degrees Celsius.",
        "keywords": ["negative", "12", "degrees", "celsius"],
        "category": "numbers",
    },

    # ── Nombres propios y lugares ──
    {
        "id": "P07",
        "text": "Dr. Nguyen traveled from Reykjavik to Edinburgh.",
        "keywords": ["nguyen", "reykjavik", "edinburgh"],
        "category": "proper_nouns",
    },
    {
        "id": "P08",
        "text": "The Louvre museum in Paris houses the Mona Lisa.",
        "keywords": ["louvre", "paris", "mona", "lisa"],
        "category": "proper_nouns",
    },

    # ── Jerga técnica ──
    {
        "id": "P09",
        "text": "The API endpoint returns a JSON response with HTTP status 200.",
        "keywords": ["api", "endpoint", "json", "http", "200"],
        "category": "technical",
    },
    {
        "id": "P10",
        "text": "The patient was diagnosed with pneumonia and prescribed amoxicillin.",
        "keywords": ["pneumonia", "amoxicillin"],
        "category": "technical",
    },

    # ── Homógrafos (misma escritura, diferente pronunciación) ──
    {
        "id": "P11",
        "text": "She read the book that she had read before.",
        "keywords": ["read", "book", "before"],
        "category": "homographs",
    },
    {
        "id": "P12",
        "text": "The wind was too strong to wind the kite string.",
        "keywords": ["wind", "kite", "string"],
        "category": "homographs",
    },

    # ── Acrónimos y abreviaturas ──
    {
        "id": "P13",
        "text": "The CEO of NASA held a press conference at 3 PM EST.",
        "keywords": ["ceo", "nasa"],
        "category": "acronyms",
    },
    {
        "id": "P14",
        "text": "Please RSVP by Friday. The dress code is semi-formal.",
        "keywords": ["rsvp", "friday", "dress", "code"],
        "category": "acronyms",
    },

    # ── Puntuación y pausas ──
    {
        "id": "P15",
        "text": "Wait... are you sure? Yes — absolutely sure!",
        "keywords": ["wait", "sure", "absolutely"],
        "category": "punctuation",
    },
]


# ── Tests ──────────────────────────────────────────────────────────────────


@pytest.mark.pronunciation
class TestPronunciationAccuracy:
    """Tests de precisión de pronunciación por modelo."""

    @pytest.mark.parametrize(
        "case",
        PRONUNCIATION_CASES,
        ids=[c["id"] for c in PRONUNCIATION_CASES],
    )
    def test_keywords_recognized(self, model_name, case):
        """
        Verifica que las palabras clave se transcriban correctamente.
        Si Whisper puede reconocer la palabra, el TTS la pronunció bien.
        """
        tts_result = tts_client.generate(
            model_name=model_name,
            text=case["text"],
            prompt_id=case["id"],
        )
        if not tts_result.success:
            pytest.skip(f"TTS falló: {tts_result.error}")

        transcription = stt_transcriber.transcribe(tts_result.audio_path)
        trans_lower = transcription.lower()

        hits = 0
        misses = []
        for keyword in case["keywords"]:
            if keyword.lower() in trans_lower:
                hits += 1
            else:
                misses.append(keyword)

        accuracy = hits / len(case["keywords"]) if case["keywords"] else 1.0

        # Guardar resultado
        _store_pronunciation_result(model_name, case, accuracy, misses, transcription)

        assert accuracy >= THRESHOLDS.pronunciation_min_accuracy, (
            f"[{model_name}] Pronunciación: {accuracy:.0%} "
            f"para {case['id']} ({case['category']})\n"
            f"  Texto:         '{case['text']}'\n"
            f"  Transcripción: '{transcription}'\n"
            f"  Faltaron: {misses}"
        )


@pytest.mark.pronunciation
class TestPronunciationByCategory:
    """Tests de pronunciación agrupados por categoría de dificultad."""

    @pytest.mark.parametrize(
        "category",
        ["tricky_words", "numbers", "proper_nouns", "technical", "homographs", "acronyms"],
    )
    def test_category_accuracy(self, model_name, category):
        """
        Calcula la precisión de pronunciación por categoría.
        """
        cases = [c for c in PRONUNCIATION_CASES if c["category"] == category]
        if not cases:
            pytest.skip(f"No hay casos para categoría '{category}'")

        accuracies = []
        for case in cases:
            tts_result = tts_client.generate(
                model_name=model_name,
                text=case["text"],
                prompt_id=case["id"],
            )
            if not tts_result.success:
                continue

            transcription = stt_transcriber.transcribe(tts_result.audio_path)
            trans_lower = transcription.lower()

            hits = sum(1 for kw in case["keywords"] if kw.lower() in trans_lower)
            accuracy = hits / len(case["keywords"])
            accuracies.append(accuracy)

        if not accuracies:
            pytest.skip(f"[{model_name}] Sin resultados para '{category}'")

        avg_accuracy = sum(accuracies) / len(accuracies)

        logger.info(
            f"[{model_name}] Pronunciación '{category}': "
            f"{avg_accuracy:.0%} ({len(accuracies)} casos)"
        )

        # Las categorías técnicas y de nombres propios son más difíciles
        min_threshold = (
            0.60 if category in ("proper_nouns", "technical", "tricky_words")
            else THRESHOLDS.pronunciation_min_accuracy
        )

        assert avg_accuracy >= min_threshold, (
            f"[{model_name}] Precisión de '{category}': {avg_accuracy:.0%} "
            f"< umbral {min_threshold:.0%}"
        )


# ── Helpers ────────────────────────────────────────────────────────────────


def _store_pronunciation_result(
    model: str, case: dict, accuracy: float, misses: list, transcription: str
):
    if model not in _pronunciation_results:
        _pronunciation_results[model] = []
    _pronunciation_results[model].append({
        "case_id": case["id"],
        "category": case["category"],
        "accuracy": round(accuracy, 2),
        "misses": misses,
        "transcription": transcription[:200],
    })


# ── Teardown ──────────────────────────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def save_pronunciation_report():
    yield
    if _pronunciation_results:
        report_path = RESULTS_DIR / "reports" / "pronunciation_results.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(_pronunciation_results, f, indent=2)
        logger.info(f"Reporte de pronunciación guardado en {report_path}")
