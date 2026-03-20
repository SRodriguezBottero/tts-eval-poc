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


def _complexity(prompt_id: str) -> str:
    prefix = prompt_id[0].upper()
    return {"S": "Simple", "I": "Intermediate", "C": "Complex"}.get(prefix, "—")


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
            rows = quality_data[model]
            snr_values = [r["snr_db"] for r in rows]
            summary["avg_snr"] = statistics.mean(snr_values) if snr_values else None
            summary["min_snr"] = min(snr_values) if snr_values else None
            summary["max_snr"] = max(snr_values) if snr_values else None
            summary["stdev_snr"] = statistics.stdev(snr_values) if len(snr_values) > 1 else 0.0
            noise_counts = {}
            for r in rows:
                label = r.get("noise_label", "Unknown")
                noise_counts[label] = noise_counts.get(label, 0) + 1
            summary["noise_dist"] = noise_counts
            summary["max_clipping"] = max(r["clipping_ratio"] for r in rows)
            summary["avg_silence"] = statistics.mean(r["max_silence_gap_sec"] for r in rows)
            summary["avg_duration"] = statistics.mean(r["duration_sec"] for r in rows)
        else:
            summary["avg_snr"] = None
            summary["min_snr"] = None
            summary["max_snr"] = None
            summary["stdev_snr"] = None
            summary["noise_dist"] = {}
            summary["max_clipping"] = None
            summary["avg_silence"] = None
            summary["avg_duration"] = None

        # Latency
        if model in latency_data:
            rows = latency_data[model]
            lat_values = [r["latency_sec"] for r in rows]
            nonzero = [v for v in lat_values if v > 0]
            summary["avg_latency"] = statistics.mean(nonzero) if nonzero else None
            summary["min_latency"] = min(nonzero) if nonzero else None
            summary["max_latency"] = max(nonzero) if nonzero else None
            summary["stdev_latency"] = statistics.stdev(nonzero) if len(nonzero) > 1 else 0.0
            summary["p95_latency"] = (
                sorted(nonzero)[int(len(nonzero) * 0.95)] if nonzero else None
            )
            # Breakdown by complexity
            for prefix, label in [("S", "simple"), ("I", "intermediate"), ("C", "complex")]:
                vals = [r["latency_sec"] for r in rows
                        if r["prompt_id"].startswith(prefix) and r["latency_sec"] > 0]
                summary[f"avg_latency_{label}"] = statistics.mean(vals) if vals else None
        else:
            summary["avg_latency"] = None
            summary["min_latency"] = None
            summary["max_latency"] = None
            summary["stdev_latency"] = None
            summary["p95_latency"] = None
            for label in ["simple", "intermediate", "complex"]:
                summary[f"avg_latency_{label}"] = None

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


# ── Chip helpers ────────────────────────────────────────────────────────────

def _chip(text: str, cls: str) -> str:
    return f'<span class="chip {cls}">{text}</span>'


def _wer_chip(wer: float | None) -> str:
    if wer is None:
        return _chip("—", "chip-na")
    pct = wer * 100
    cls = "chip-green" if pct <= 2 else ("chip-yellow" if pct <= 5 else "chip-red")
    return _chip(f"{wer:.2%}", cls)


def _snr_chip(snr: float | None) -> str:
    if snr is None:
        return _chip("—", "chip-na")
    cls = "chip-green" if snr >= 30 else ("chip-yellow" if snr >= 20 else "chip-red")
    return _chip(f"{snr:.1f} dB", cls)


def _latency_chip(lat: float | None) -> str:
    if lat is None:
        return _chip("—", "chip-na")
    cls = "chip-green" if lat <= 2 else ("chip-yellow" if lat <= 5 else "chip-red")
    return _chip(f"{lat:.2f}s", cls)


def _pron_chip(acc: float | None) -> str:
    if acc is None:
        return _chip("—", "chip-na")
    cls = "chip-green" if acc >= 0.90 else ("chip-yellow" if acc >= 0.80 else "chip-red")
    return _chip(f"{acc:.0%}", cls)


def _noise_chip(label: str) -> str:
    cls = {"None": "chip-green", "Low": "chip-yellow",
           "Medium": "chip-orange", "High": "chip-red"}.get(label, "chip-na")
    return _chip(label, cls)


def _bar(value: float, color: str, width: int = 80) -> str:
    pct = min(max(value, 0), 100)
    return (
        f'<span class="bar-wrap" style="width:{width}px">'
        f'<span class="bar-fill" style="width:{pct:.1f}%;background:{color}"></span>'
        f'</span><span class="bar-label">{pct:.0f}%</span>'
    )


def _best_label(summaries: list[dict]) -> dict:
    bests = {}
    for metric, fn in [("avg_wer", min), ("avg_snr", max),
                       ("avg_latency", min), ("avg_pronunciation", max)]:
        candidates = [(s["model"], s[metric]) for s in summaries if s[metric] is not None]
        if candidates:
            bests[metric] = fn(candidates, key=lambda x: x[1])[0]
    return bests


# ── Per-prompt table helpers ─────────────────────────────────────────────────

def _latency_detail_section(latency_data: dict) -> str:
    if not latency_data:
        return ""
    html = ""
    for model, rows in sorted(latency_data.items()):
        rows_html = ""
        for r in rows:
            lat = r["latency_sec"]
            if lat <= 0:
                lat_cell = _chip("cached", "chip-na")
            else:
                lat_cell = _latency_chip(lat)
            spw = r.get("sec_per_word", 0)
            complexity = _complexity(r["prompt_id"])
            rows_html += f"""
            <tr>
                <td class="mono">{r['prompt_id']}</td>
                <td><span class="badge badge-{complexity.lower()}">{complexity}</span></td>
                <td class="num">{r['word_count']}</td>
                <td>{lat_cell}</td>
                <td class="num">{spw:.3f}s</td>
            </tr>"""
        html += f"""
        <div class="model-block">
            <div class="model-label">{model}</div>
            <table>
                <thead><tr>
                    <th>Prompt</th><th>Complejidad</th><th>Palabras</th>
                    <th>Latencia</th><th>s/palabra</th>
                </tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>"""
    return html


def _quality_detail_section(quality_data: dict) -> str:
    if not quality_data:
        return ""
    html = ""
    for model, rows in sorted(quality_data.items()):
        rows_html = ""
        for r in rows:
            complexity = _complexity(r["prompt_id"])
            clip_pct = r["clipping_ratio"] * 100
            clip_cls = "chip-red" if clip_pct > 1 else ("chip-yellow" if clip_pct > 0 else "chip-green")
            silence = r["max_silence_gap_sec"]
            silence_cls = "chip-red" if silence > 3 else ("chip-yellow" if silence > 1.5 else "chip-green")
            rows_html += f"""
            <tr>
                <td class="mono">{r['prompt_id']}</td>
                <td><span class="badge badge-{complexity.lower()}">{complexity}</span></td>
                <td>{_snr_chip(r['snr_db'])}</td>
                <td>{_noise_chip(r['noise_label'])}</td>
                <td>{_chip(f"{clip_pct:.2f}%", clip_cls)}</td>
                <td>{_chip(f"{silence:.2f}s", silence_cls)}</td>
                <td class="num">{r['duration_sec']:.2f}s</td>
            </tr>"""
        html += f"""
        <div class="model-block">
            <div class="model-label">{model}</div>
            <table>
                <thead><tr>
                    <th>Prompt</th><th>Complejidad</th><th>SNR</th><th>Ruido</th>
                    <th>Clipping</th><th>Silencio máx.</th><th>Duración</th>
                </tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>"""
    return html


# ── Main HTML generator ──────────────────────────────────────────────────────

def generate_html(summaries: list[dict], latency_data: dict, quality_data: dict) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bests = _best_label(summaries)
    crown = ' <span title="Mejor en esta categoría">🏆</span>'

    # Summary table rows
    summary_rows = ""
    for s in summaries:
        summary_rows += f"""
        <tr>
            <td><strong>{s['model']}</strong></td>
            <td>{''+crown if bests.get('avg_wer')==s['model'] else ''}{_wer_chip(s['avg_wer'])}</td>
            <td>{''+crown if bests.get('avg_snr')==s['model'] else ''}{_snr_chip(s['avg_snr'])}</td>
            <td>{''+crown if bests.get('avg_latency')==s['model'] else ''}{_latency_chip(s['avg_latency'])}</td>
            <td>{_latency_chip(s['p95_latency'])}</td>
            <td>{''+crown if bests.get('avg_pronunciation')==s['model'] else ''}{_pron_chip(s['avg_pronunciation'])}</td>
        </tr>"""

    # Extended stats rows
    stats_rows = ""
    for s in summaries:
        def _fmt(v, fmt): return fmt % v if v is not None else "—"
        stats_rows += f"""
        <tr>
            <td><strong>{s['model']}</strong></td>
            <td class="num">{_fmt(s['min_latency'], '%.2fs')} / {_fmt(s['avg_latency'], '%.2fs')} / {_fmt(s['max_latency'], '%.2fs')}</td>
            <td class="num">{_fmt(s['stdev_latency'], '%.3fs')}</td>
            <td>{_latency_chip(s['avg_latency_simple'])}</td>
            <td>{_latency_chip(s['avg_latency_intermediate'])}</td>
            <td>{_latency_chip(s['avg_latency_complex'])}</td>
        </tr>"""

    snr_rows = ""
    for s in summaries:
        def _fmt(v, fmt): return fmt % v if v is not None else "—"
        snr_rows += f"""
        <tr>
            <td><strong>{s['model']}</strong></td>
            <td class="num">{_fmt(s['min_snr'], '%.1f dB')} / {_fmt(s['avg_snr'], '%.1f dB')} / {_fmt(s['max_snr'], '%.1f dB')}</td>
            <td class="num">{_fmt(s['stdev_snr'], '%.2f')}</td>
            <td class="num">{_fmt(s['avg_duration'], '%.2fs')}</td>
            <td class="num">{_fmt(s['avg_silence'], '%.2fs')}</td>
            <td class="num">{_fmt(s['max_clipping'], '%.4f')}</td>
        </tr>"""

    # WER quality distribution with bars
    wer_dist_rows = ""
    for s in summaries:
        if s["wer_quality"]:
            high = float(s['wer_quality'].get('High', '0%').rstrip('%'))
            med = float(s['wer_quality'].get('Medium', '0%').rstrip('%'))
            low = float(s['wer_quality'].get('Low', '0%').rstrip('%'))
            wer_dist_rows += f"""
            <tr>
                <td><strong>{s['model']}</strong></td>
                <td>{_bar(high, '#48bb78')}</td>
                <td>{_bar(med, '#ecc94b')}</td>
                <td>{_bar(low, '#fc8181')}</td>
            </tr>"""

    # Noise distribution with bars
    noise_dist_rows = ""
    for s in summaries:
        if s["noise_dist"]:
            total = sum(s["noise_dist"].values()) or 1
            none_pct = s['noise_dist'].get('None', 0) / total * 100
            low_pct = s['noise_dist'].get('Low', 0) / total * 100
            med_pct = s['noise_dist'].get('Medium', 0) / total * 100
            high_pct = s['noise_dist'].get('High', 0) / total * 100
            noise_dist_rows += f"""
            <tr>
                <td><strong>{s['model']}</strong></td>
                <td>{_bar(none_pct, '#48bb78')}</td>
                <td>{_bar(low_pct, '#68d391')}</td>
                <td>{_bar(med_pct, '#ecc94b')}</td>
                <td>{_bar(high_pct, '#fc8181')}</td>
            </tr>"""

    latency_section = _latency_detail_section(latency_data)
    quality_section = _quality_detail_section(quality_data)

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>TTS Evaluation POC — Reporte Final</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            max-width: 1200px; margin: 40px auto; padding: 0 24px;
            color: #1a202c; background: #f7f8fa; font-size: 14px; line-height: 1.5;
        }}
        header {{ margin-bottom: 32px; border-bottom: 2px solid #e2e8f0; padding-bottom: 16px; }}
        h1 {{ font-size: 1.6rem; font-weight: 700; margin-bottom: 4px; }}
        h2 {{
            font-size: 0.75rem; font-weight: 700; margin: 36px 0 10px;
            text-transform: uppercase; letter-spacing: 1px; color: #718096;
        }}
        h3 {{ font-size: 0.9rem; font-weight: 600; margin: 24px 0 8px; color: #4a5568; }}
        .meta {{ color: #718096; font-size: 0.82rem; }}
        .legend {{ display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 10px; font-size: 0.78rem; color: #4a5568; }}
        .legend-item {{ display: flex; align-items: center; gap: 5px; }}
        .legend-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
        table {{
            width: 100%; border-collapse: collapse; margin-bottom: 6px;
            background: white; border-radius: 8px; overflow: hidden;
            box-shadow: 0 1px 3px rgba(0,0,0,0.07);
        }}
        th {{
            background: #2d3748; color: white; padding: 9px 14px;
            text-align: left; font-weight: 600; font-size: 0.72rem;
            text-transform: uppercase; letter-spacing: 0.5px;
        }}
        td {{ padding: 8px 14px; border-bottom: 1px solid #edf2f7; vertical-align: middle; }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover td {{ background: #f7fafc; }}
        .num {{ font-variant-numeric: tabular-nums; color: #4a5568; }}
        .mono {{ font-family: 'SF Mono', monospace; font-size: 0.82rem; }}
        .chip {{
            display: inline-block; padding: 2px 9px; border-radius: 999px;
            font-size: 0.78rem; font-weight: 600;
        }}
        .chip-green  {{ background: #c6f6d5; color: #22543d; }}
        .chip-yellow {{ background: #fefcbf; color: #744210; }}
        .chip-orange {{ background: #feebc8; color: #7b341e; }}
        .chip-red    {{ background: #fed7d7; color: #9b2c2c; }}
        .chip-na     {{ background: #edf2f7; color: #a0aec0; }}
        .bar-wrap {{
            display: inline-block; height: 7px; background: #edf2f7;
            border-radius: 4px; vertical-align: middle; margin-right: 5px; overflow: hidden;
        }}
        .bar-fill {{ height: 100%; border-radius: 4px; display: block; }}
        .bar-label {{ font-size: 0.78rem; color: #4a5568; vertical-align: middle; }}
        .badge {{
            display: inline-block; padding: 1px 7px; border-radius: 4px;
            font-size: 0.72rem; font-weight: 600;
        }}
        .badge-simple       {{ background: #ebf8ff; color: #2b6cb0; }}
        .badge-intermediate {{ background: #f0fff4; color: #276749; }}
        .badge-complex      {{ background: #faf5ff; color: #6b46c1; }}
        .note {{ font-size: 0.78rem; color: #718096; margin-bottom: 8px; }}
        .model-block {{ margin-bottom: 20px; }}
        .model-label {{
            font-weight: 700; font-size: 0.85rem; padding: 6px 0 6px 2px;
            color: #2d3748; border-bottom: 1px solid #e2e8f0; margin-bottom: 4px;
        }}
        .section {{ margin-bottom: 12px; }}
        .footer {{
            margin-top: 48px; padding-top: 14px; border-top: 1px solid #e2e8f0;
            font-size: 0.75rem; color: #a0aec0;
        }}
    </style>
</head>
<body>
<header>
    <h1>TTS Evaluation — Reporte Comparativo</h1>
    <p class="meta">Generado: {timestamp} &nbsp;·&nbsp; Metodología basada en Labelbox</p>
</header>

<!-- ── RESUMEN ──────────────────────────────────────────── -->
<h2>Resumen General</h2>
<div class="legend">
    <span class="legend-item"><span class="legend-dot" style="background:#48bb78"></span>Excelente</span>
    <span class="legend-item"><span class="legend-dot" style="background:#ecc94b"></span>Aceptable</span>
    <span class="legend-item"><span class="legend-dot" style="background:#fc8181"></span>Por mejorar</span>
</div>
<div class="section">
<table>
    <thead><tr>
        <th>Modelo</th><th>WER</th><th>SNR (avg)</th>
        <th>Latencia avg</th><th>Latencia P95</th><th>Pronunciación</th>
    </tr></thead>
    <tbody>{summary_rows}</tbody>
</table>
<p class="note">
    WER ≤2% excelente · ≤5% aceptable · &gt;5% por mejorar &nbsp;|&nbsp;
    SNR ≥30dB excelente · ≥20dB aceptable &nbsp;|&nbsp;
    Latencia ≤2s excelente · ≤5s aceptable
</p>
</div>

<!-- ── LATENCIA DETALLADA ────────────────────────────────── -->
<h2>Estadísticas de Latencia</h2>
<div class="section">
<table>
    <thead><tr>
        <th>Modelo</th><th>Min / Avg / Max</th><th>Stdev</th>
        <th>Avg Simple</th><th>Avg Intermediate</th><th>Avg Complex</th>
    </tr></thead>
    <tbody>{stats_rows}</tbody>
</table>
</div>

<!-- ── SNR DETALLADO ─────────────────────────────────────── -->
<h2>Estadísticas de Calidad de Audio</h2>
<div class="section">
<table>
    <thead><tr>
        <th>Modelo</th><th>SNR Min / Avg / Max</th><th>Stdev SNR</th>
        <th>Duración avg</th><th>Silencio avg</th><th>Clipping máx.</th>
    </tr></thead>
    <tbody>{snr_rows}</tbody>
</table>
</div>

<!-- ── DISTRIBUCIONES ────────────────────────────────────── -->
<h2>Distribución Calidad WER</h2>
<p class="note">High = 0–1 errores &nbsp;·&nbsp; Medium = 2–3 errores &nbsp;·&nbsp; Low = 4+ errores</p>
<div class="section">
<table>
    <thead><tr>
        <th>Modelo</th>
        <th>High <span style="opacity:.6;font-weight:400">(0–1 err)</span></th>
        <th>Medium <span style="opacity:.6;font-weight:400">(2–3 err)</span></th>
        <th>Low <span style="opacity:.6;font-weight:400">(4+ err)</span></th>
    </tr></thead>
    <tbody>{wer_dist_rows if wer_dist_rows else '<tr><td colspan="4" style="color:#a0aec0;padding:12px 14px">Sin datos de WER</td></tr>'}</tbody>
</table>
</div>

<h2>Distribución de Ruido</h2>
<div class="section">
<table>
    <thead><tr>
        <th>Modelo</th><th>Sin ruido</th><th>Ruido bajo</th><th>Ruido medio</th><th>Ruido alto</th>
    </tr></thead>
    <tbody>{noise_dist_rows}</tbody>
</table>
</div>

<!-- ── DETALLE POR PROMPT: LATENCIA ─────────────────────── -->
<h2>Detalle por Prompt — Latencia</h2>
{latency_section if latency_section else '<p class="note">Sin datos</p>'}

<!-- ── DETALLE POR PROMPT: CALIDAD AUDIO ────────────────── -->
<h2>Detalle por Prompt — Calidad de Audio</h2>
{quality_section if quality_section else '<p class="note">Sin datos</p>'}

<div class="footer">
    <p>POC de Evaluación Automatizada de Modelos TTS</p>
    <p>Las métricas subjetivas (naturalidad, prosodia, contexto) requieren evaluadores humanos.</p>
</div>
</body>
</html>"""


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

    html = generate_html(summaries, latency_data, quality_data)
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html, encoding="utf-8")

    json_path = RESULTS_DIR / "final_summary.json"
    with open(json_path, "w") as f:
        json.dump(summaries, f, indent=2, default=str)

    print(f"Reporte HTML: {OUTPUT_HTML}")
    print(f"Resumen JSON: {json_path}")
    print(f"Modelos: {[s['model'] for s in summaries]}")


if __name__ == "__main__":
    main()