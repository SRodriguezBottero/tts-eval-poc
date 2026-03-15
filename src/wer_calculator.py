"""
Calculador de Word Error Rate (WER).
Implementa la métrica principal del artículo de Labelbox usando jiwer.
"""

import re
from dataclasses import dataclass

from jiwer import wer, mer, wil, process_words, Compose, ToLowerCase, RemovePunctuation, Strip


@dataclass
class WERResult:
    """Resultado detallado del cálculo de WER."""
    wer: float                  # Word Error Rate (0.0 - 1.0)
    mer: float                  # Match Error Rate
    wil: float                  # Word Information Lost
    insertions: int             # Palabras insertadas (no estaban en original)
    deletions: int              # Palabras eliminadas (faltaron en transcripción)
    substitutions: int          # Palabras sustituidas incorrectamente
    total_errors: int           # Total de errores
    reference_length: int       # Cantidad de palabras en el original
    quality_label: str          # "High", "Medium", "Low" (escala Labelbox)


# Transformaciones de normalización para comparación justa
_normalizer = Compose([
    ToLowerCase(),
    RemovePunctuation(),
    Strip(),
])


def compute(reference: str, hypothesis: str) -> WERResult:
    """
    Calcula WER y métricas asociadas entre el texto original y la transcripción.

    Args:
        reference: Texto original enviado al TTS.
        hypothesis: Texto transcrito del audio generado.

    Returns:
        WERResult con todas las métricas detalladas.
    """
    # Normalizar ambos textos
    ref_clean = _normalize_text(reference)
    hyp_clean = _normalize_text(hypothesis)

    # Calcular WER con jiwer
    wer_score = wer(ref_clean, hyp_clean)
    mer_score = mer(ref_clean, hyp_clean)
    wil_score = wil(ref_clean, hyp_clean)

    # Obtener detalle de errores
    output = process_words(ref_clean, hyp_clean)

    insertions = output.insertions
    deletions = output.deletions
    substitutions = output.substitutions
    total_errors = insertions + deletions + substitutions

    # Clasificación según escala de Labelbox
    quality_label = _classify_errors(total_errors)

    ref_words = len(ref_clean.split())

    return WERResult(
        wer=wer_score,
        mer=mer_score,
        wil=wil_score,
        insertions=insertions,
        deletions=deletions,
        substitutions=substitutions,
        total_errors=total_errors,
        reference_length=ref_words,
        quality_label=quality_label,
    )


def compute_batch(
    references: list[str], hypotheses: list[str]
) -> list[WERResult]:
    """
    Calcula WER para múltiples pares de referencia/hipótesis.

    Args:
        references: Lista de textos originales.
        hypotheses: Lista de transcripciones.

    Returns:
        Lista de WERResult.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Longitudes no coinciden: {len(references)} refs vs {len(hypotheses)} hyps"
        )
    return [compute(ref, hyp) for ref, hyp in zip(references, hypotheses)]


def aggregate_results(results: list[WERResult]) -> dict:
    """
    Agrega resultados de múltiples cálculos de WER.

    Returns:
        Dict con promedios y distribución de calidad.
    """
    if not results:
        return {}

    n = len(results)
    avg_wer = sum(r.wer for r in results) / n
    avg_mer = sum(r.mer for r in results) / n
    total_ins = sum(r.insertions for r in results)
    total_del = sum(r.deletions for r in results)
    total_sub = sum(r.substitutions for r in results)

    quality_dist = {"High": 0, "Medium": 0, "Low": 0}
    for r in results:
        quality_dist[r.quality_label] += 1

    return {
        "count": n,
        "avg_wer": avg_wer,
        "avg_mer": avg_mer,
        "total_insertions": total_ins,
        "total_deletions": total_del,
        "total_substitutions": total_sub,
        "quality_distribution": quality_dist,
        "quality_pct": {
            k: v / n * 100 for k, v in quality_dist.items()
        },
    }


# ── Helpers ────────────────────────────────────────────────────────────────


def _normalize_text(text: str) -> str:
    """Normaliza texto para comparación justa."""
    text = text.lower().strip()
    # Eliminar puntuación
    text = re.sub(r"[^\w\s]", "", text)
    # Colapsar espacios múltiples
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _classify_errors(total_errors: int) -> str:
    """
    Clasifica la calidad según la escala de Labelbox.
    - High: 0-1 errores
    - Medium: 2-3 errores
    - Low: 4+ errores
    """
    if total_errors <= 1:
        return "High"
    elif total_errors <= 3:
        return "Medium"
    else:
        return "Low"
