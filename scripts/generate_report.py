#!/usr/bin/env python3
"""
Generador de reporte comparativo final.
Lee los JSON de resultados de cada suite y genera un reporte HTML consolidado.

Uso:
    python scripts/generate_report.py
"""

import json
import statistics
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path(__file__).parent.parent / "results" / "reports"
OUTPUT_HTML = RESULTS_DIR / "final_report.html"


def load_json(filename: str) -> dict:
    path = RESULTS_DIR / filename
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def compute_model_summary(
    wer_data: dict, quality_data: dict, latency_data: dict, pronunciation_data: dict
) -> list[dict]:
    """Genera resumen por modelo."""
    models = set()
    for d in [wer_data, quality_data, latency_data, pronunciation_data]:
        models.update(d.keys())

    summaries = []
    for model in sorted(models):
        summary = {"model": model}

        # WER
        if model in wer_data:
            wer_values = [r["wer"] for r in wer_data[model]]
            summary["avg_wer"] = statistics.mean(wer_values) if wer_values else None
            quality_counts = {"High": 0, "Medium": 0, "Low": 0}
            for r in wer_data[model]:
                label = r.get("quality_label", "Low")
                quality_counts[label] = quality_counts.get(label, 0) + 1
            total = sum(quality_counts.values())
            summary["wer_quality"] = {
                k: f"{v / total * 100:.1f}%" for k, v in quality_counts.items()
            } if total > 0 else {}
        else:
            summary["avg_wer"] = None
            summary["wer_quality"] = {}

        # Audio Quality
        if model in quality_data:
            snr_values = [r["snr_db"] for r in quality_data[model]]
            summary["avg_snr"] = statistics.mean(snr_values) if snr_values else None
            noise_counts = {}
            for r in quality_data[model]:
                label = r.get("noise_label", "Unknown")
                noise_counts[label] = noise_counts.get(label, 0) + 1
            summary["noise_dist"] = noise_counts
        else:
            summary["avg_snr"] = None
            summary["noise_dist"] = {}

        # Latency
        if model in latency_data:
            lat_values = [r["latency_sec"] for r in latency_data[model]]
            summary["avg_latency"] = statistics.mean(lat_values) if lat_values else None
            summary["p95_latency"] = (
                sorted(lat_values)[int(len(lat_values) * 0.95)]
                if lat_values else None
            )
        else:
            summary["avg_latency"] = None
            summary["p95_latency"] = None

        # Pronunciation
        if model in pronunciation_data:
            acc_values = [r["accuracy"] for r in pronunciation_data[model]]
            summary["avg_pronunciation"] = (
                statistics.mean(acc_values) if acc_values else None
            )
        else:
            summary["avg_pronunciation"] = None

        summaries.append(summary)

    return summaries


def generate_html(summaries: list[dict]) -> str:
    """Genera HTML del reporte."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = ""
    for s in summaries:
        rows += f"""
        <tr>
            <td><strong>{s['model']}</strong></td>
            <td>{f"{s['avg_wer']:.2%}" if s['avg_wer'] is not None else "—"}</td>
            <td>{f"{s['avg_snr']:.1f} dB" if s['avg_snr'] is not None else "—"}</td>
            <td>{f"{s['avg_latency']:.2f}s" if s['avg_latency'] is not None else "—"}</td>
            <td>{f"{s['p95_latency']:.2f}s" if s['p95_latency'] is not None else "—"}</td>
            <td>{f"{s['avg_pronunciation']:.0%}" if s['avg_pronunciation'] is not None else "—"}</td>
        </tr>"""

    # Detail rows for WER quality distribution
    wer_detail_rows = ""
    for s in summaries:
        if s["wer_quality"]:
            wer_detail_rows += f"""
            <tr>
                <td><strong>{s['model']}</strong></td>
                <td>{s['wer_quality'].get('High', '—')}</td>
                <td>{s['wer_quality'].get('Medium', '—')}</td>
                <td>{s['wer_quality'].get('Low', '—')}</td>
            </tr>"""

    # Detail rows for noise distribution
    noise_detail_rows = ""
    for s in summaries:
        if s["noise_dist"]:
            noise_detail_rows += f"""
            <tr>
                <td><strong>{s['model']}</strong></td>
                <td>{s['noise_dist'].get('None', 0)}</td>
                <td>{s['noise_dist'].get('Low', 0)}</td>
                <td>{s['noise_dist'].get('Medium', 0)}</td>
                <td>{s['noise_dist'].get('High', 0)}</td>
            </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>TTS Evaluation POC — Reporte Final</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               max-width: 1100px; margin: 40px auto; padding: 0 20px;
               color: #1a1a1a; background: #fafafa; }}
        h1 {{ font-size: 1.8rem; margin-bottom: 8px; }}
        h2 {{ font-size: 1.3rem; margin: 32px 0 12px; color: #333; }}
        .meta {{ color: #666; font-size: 0.9rem; margin-bottom: 24px; }}
        table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px;
                background: white; border-radius: 8px; overflow: hidden;
                box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
        th {{ background: #2d3748; color: white; padding: 12px 16px;
             text-align: left; font-weight: 600; font-size: 0.85rem;
             text-transform: uppercase; letter-spacing: 0.5px; }}
        td {{ padding: 10px 16px; border-bottom: 1px solid #eee; font-size: 0.95rem; }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover {{ background: #f7fafc; }}
        .note {{ background: #edf2f7; padding: 16px; border-radius: 8px;
                font-size: 0.9rem; color: #4a5568; margin: 16px 0; }}
        .footer {{ margin-top: 40px; padding-top: 16px; border-top: 1px solid #e2e8f0;
                  font-size: 0.8rem; color: #999; }}
    </style>
</head>
<body>
    <h1>TTS Evaluation POC — Reporte Comparativo</h1>
    <p class="meta">Generado: {timestamp} | Basado en metodología de Labelbox</p>

    <h2>Resumen General</h2>
    <table>
        <thead>
            <tr>
                <th>Modelo</th>
                <th>WER (%)</th>
                <th>SNR (dB)</th>
                <th>Latencia Avg</th>
                <th>Latencia P95</th>
                <th>Pronunciación</th>
            </tr>
        </thead>
        <tbody>{rows}
        </tbody>
    </table>

    <h2>Distribución de Calidad WER (Escala Labelbox)</h2>
    <div class="note">
        High = 0-1 errores | Medium = 2-3 errores | Low = 4+ errores
    </div>
    <table>
        <thead>
            <tr><th>Modelo</th><th>High</th><th>Medium</th><th>Low</th></tr>
        </thead>
        <tbody>{wer_detail_rows}
        </tbody>
    </table>

    <h2>Distribución de Ruido (Escala Labelbox)</h2>
    <table>
        <thead>
            <tr><th>Modelo</th><th>None</th><th>Low</th><th>Medium</th><th>High</th></tr>
        </thead>
        <tbody>{noise_detail_rows}
        </tbody>
    </table>

    <div class="footer">
        <p>POC de Evaluación Automatizada de Modelos TTS</p>
        <p>Métricas subjetivas (naturalidad, prosodia, contexto) requieren evaluadores humanos.</p>
    </div>
</body>
</html>"""
    return html


def main():
    print("Cargando resultados...")
    wer_data = load_json("wer_results.json")
    quality_data = load_json("audio_quality_results.json")
    latency_data = load_json("latency_results.json")
    pronunciation_data = load_json("pronunciation_results.json")

    if not any([wer_data, quality_data, latency_data, pronunciation_data]):
        print("No se encontraron resultados. Ejecute los tests primero:")
        print("  pytest tests/ -v --html=results/reports/report.html")
        return

    print("Generando resumen...")
    summaries = compute_model_summary(
        wer_data, quality_data, latency_data, pronunciation_data
    )

    html = generate_html(summaries)
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html, encoding="utf-8")

    # También guardar JSON
    json_path = RESULTS_DIR / "final_summary.json"
    with open(json_path, "w") as f:
        json.dump(summaries, f, indent=2, default=str)

    print(f"Reporte HTML: {OUTPUT_HTML}")
    print(f"Resumen JSON: {json_path}")
    print(f"Modelos: {[s['model'] for s in summaries]}")


if __name__ == "__main__":
    main()
