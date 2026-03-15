# TTS Evaluation POC — Automated Testing

Evaluación automatizada de modelos Text-to-Speech basada en la metodología
de [Labelbox](https://labelbox.com/guides/evaluating-leading-text-to-speech-models/).

## Modelos evaluados

| Modelo        | API                          |
|---------------|------------------------------|
| OpenAI TTS    | `tts-1-hd`, voz `alloy`     |
| Google Cloud   | Default, neutral gender      |
| AWS Polly     | Generative, voz `Ruth`       |
| ElevenLabs    | `eleven_multilingual_v2`     |
| Deepgram      | `aura-asteria-en`            |

## Métricas automatizadas

- **WER** (Word Error Rate) — TTS → Whisper STT → comparación
- **Calidad de audio** — SNR, clipping, silencios anómalos
- **Latencia** — Tiempo de respuesta de cada API
- **Pronunciación** — Proxy automatizado con palabras difíciles

## Setup

```bash
# 1. Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar API keys en .env
cp .env.example .env
# Editar .env con tus keys
```

## Configuración de API Keys

Crear un archivo `.env` en la raíz del proyecto:

```env
OPENAI_API_KEY=sk-...
GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
ELEVENLABS_API_KEY=...
DEEPGRAM_API_KEY=...
```

## Ejecución

```bash
# Todas las suites
pytest tests/ -v --html=results/reports/report.html --self-contained-html

# Solo WER
pytest tests/test_wer.py -v

# Solo un modelo
pytest tests/ -v -k "openai"

# Solo prompts simples
pytest tests/ -v -k "simple"

# Con reporte JSON (para CI/CD)
pytest tests/ -v --json-report --json-report-file=results/reports/results.json

# Generar reporte comparativo final
python scripts/generate_report.py
```

## Estructura

```
tts-eval-poc/
├── conftest.py              # Fixtures globales de pytest
├── prompts.json             # 30 prompts de prueba (3 categorías)
├── pytest.ini               # Configuración de pytest
├── requirements.txt         # Dependencias
├── .env.example             # Template de variables de entorno
├── src/
│   ├── __init__.py
│   ├── config.py            # Carga de configuración y constantes
│   ├── tts_client.py        # Wrapper unificado para APIs TTS
│   ├── stt_transcriber.py   # Transcripción con Whisper
│   ├── wer_calculator.py    # Cálculo de WER con jiwer
│   └── audio_analyzer.py    # Análisis de audio con librosa
├── tests/
│   ├── __init__.py
│   ├── test_wer.py          # Suite: Word Error Rate
│   ├── test_audio_quality.py# Suite: Calidad de audio / ruido
│   ├── test_latency.py      # Suite: Latencia de APIs
│   └── test_pronunciation.py# Suite: Pronunciación (proxy)
├── scripts/
│   └── generate_report.py   # Generador de reporte comparativo
└── results/
    ├── audio/               # .wav generados por modelo
    └── reports/             # Reportes HTML/JSON
```
