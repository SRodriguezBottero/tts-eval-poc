"""
Analizador de calidad de audio.
Evalúa SNR, clipping, silencios anómalos y duración.
Replica la métrica "Noise" del artículo de Labelbox.
"""

import logging
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import librosa
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass
class AudioQualityResult:
    """Resultado del análisis de calidad de audio."""
    file_path: str
    duration_sec: float
    sample_rate: int
    snr_db: float               # Signal-to-Noise Ratio en dB
    clipping_ratio: float       # Proporción de muestras con clipping (0.0 - 1.0)
    max_silence_gap_sec: float  # Silencio más largo detectado
    rms_energy: float           # Energía RMS promedio
    peak_amplitude: float       # Amplitud pico
    has_audio: bool             # True si el archivo contiene audio válido
    noise_label: str            # "None", "Low", "Medium", "High" (escala Labelbox)


def analyze(audio_path: str | Path) -> AudioQualityResult:
    """
    Analiza la calidad de un archivo de audio.

    Args:
        audio_path: Ruta al archivo .wav.

    Returns:
        AudioQualityResult con todas las métricas.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio no encontrado: {audio_path}")

    # Cargar audio
    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    if len(y) == 0 or duration < 0.1:
        return AudioQualityResult(
            file_path=str(audio_path),
            duration_sec=duration,
            sample_rate=sr,
            snr_db=0.0,
            clipping_ratio=0.0,
            max_silence_gap_sec=0.0,
            rms_energy=0.0,
            peak_amplitude=0.0,
            has_audio=False,
            noise_label="High",
        )

    # Calcular métricas
    snr = _compute_snr(y)
    clipping = _detect_clipping(y)
    max_silence = _find_max_silence_gap(y, sr)
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))

    # Clasificar nivel de ruido
    noise_label = _classify_noise(snr, clipping)

    return AudioQualityResult(
        file_path=str(audio_path),
        duration_sec=round(duration, 2),
        sample_rate=sr,
        snr_db=round(snr, 2),
        clipping_ratio=round(clipping, 4),
        max_silence_gap_sec=round(max_silence, 2),
        rms_energy=round(rms, 4),
        peak_amplitude=round(peak, 4),
        has_audio=True,
        noise_label=noise_label,
    )


def compute_snr(audio_path: str | Path) -> float:
    """Calcula solo el SNR de un archivo de audio. Shortcut para tests."""
    result = analyze(audio_path)
    return result.snr_db


def detect_clipping(audio_path: str | Path) -> float:
    """Calcula solo el ratio de clipping. Shortcut para tests."""
    result = analyze(audio_path)
    return result.clipping_ratio


def find_max_silence(audio_path: str | Path) -> float:
    """Encuentra el silencio más largo. Shortcut para tests."""
    result = analyze(audio_path)
    return result.max_silence_gap_sec


# ── Funciones internas de cálculo ──────────────────────────────────────────


def _compute_snr(y: np.ndarray, frame_length: int = 2048) -> float:
    """
    Estima el Signal-to-Noise Ratio (SNR) en dB.

    Método: Compara la energía de los frames con voz (señal)
    contra los frames de silencio (ruido).
    """
    # Energía por frame
    rms_frames = librosa.feature.rms(y=y, frame_length=frame_length)[0]

    if len(rms_frames) == 0:
        return 0.0

    # Umbral: frames con energía < 20% del promedio se consideran "ruido"
    threshold = np.mean(rms_frames) * 0.2

    signal_frames = rms_frames[rms_frames >= threshold]
    noise_frames = rms_frames[rms_frames < threshold]

    if len(noise_frames) == 0 or len(signal_frames) == 0:
        # Si no hay ruido detectable, SNR es muy alto
        return 60.0

    signal_power = np.mean(signal_frames ** 2)
    noise_power = np.mean(noise_frames ** 2)

    if noise_power < 1e-12:
        return 60.0

    snr = 10 * np.log10(signal_power / noise_power)
    return float(snr)


def _detect_clipping(y: np.ndarray, threshold: float = 0.99) -> float:
    """
    Detecta clipping (saturación de audio).

    Returns:
        Proporción de muestras que exceden el threshold (0.0 - 1.0).
    """
    if len(y) == 0:
        return 0.0
    clipped = np.sum(np.abs(y) >= threshold)
    return float(clipped / len(y))


def _find_max_silence_gap(
    y: np.ndarray, sr: int, top_db: int = 30
) -> float:
    """
    Encuentra el silencio continuo más largo en el audio.

    Args:
        y: Audio signal.
        sr: Sample rate.
        top_db: Threshold en dB para considerar silencio.

    Returns:
        Duración del silencio más largo en segundos.
    """
    # Obtener intervalos de no-silencio
    intervals = librosa.effects.split(y, top_db=top_db)

    if len(intervals) == 0:
        # Todo es silencio
        return librosa.get_duration(y=y, sr=sr)

    max_gap = 0.0

    # Gap antes del primer segmento de audio
    if intervals[0][0] > 0:
        max_gap = intervals[0][0] / sr

    # Gaps entre segmentos
    for i in range(1, len(intervals)):
        gap_samples = intervals[i][0] - intervals[i - 1][1]
        gap_sec = gap_samples / sr
        max_gap = max(max_gap, gap_sec)

    # Gap después del último segmento
    last_end = intervals[-1][1]
    if last_end < len(y):
        trailing_gap = (len(y) - last_end) / sr
        max_gap = max(max_gap, trailing_gap)

    return float(max_gap)


def _classify_noise(snr_db: float, clipping_ratio: float) -> str:
    """
    Clasifica el nivel de ruido según la escala de Labelbox.
    - None: SNR > 35dB y sin clipping
    - Low: SNR > 25dB
    - Medium: SNR > 15dB
    - High: SNR <= 15dB o clipping significativo
    """
    if clipping_ratio > 0.05:
        return "High"
    if snr_db > 35 and clipping_ratio < 0.001:
        return "None"
    elif snr_db > 25:
        return "Low"
    elif snr_db > 15:
        return "Medium"
    else:
        return "High"
