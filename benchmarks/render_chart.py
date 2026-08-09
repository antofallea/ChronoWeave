"""Render the benchmark chart from JSON results (requires Pillow)."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ROWS = json.loads((ROOT / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
OUTPUT = ROOT / "results" / "benchmark_chart.png"

SIZES = sorted({row["size"] for row in ROWS})
METHODS = ("ChronoWeave-LSH", "ExactEvidence", "SemanticLSH", "FaissFlatPostFilter")
COLORS = {
    "ChronoWeave-LSH": "#176B87",
    "ExactEvidence": "#64748B",
    "SemanticLSH": "#D97706",
    "FaissFlatPostFilter": "#6D28D9",
}


def font(size: int, bold: bool = False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)


def get(size: int, method: str):
    return next((row for row in ROWS if row["size"] == size and row["method"] == method), None)


def draw_grouped_bars(draw, *, top, bottom, metric, title, formatter):
    left, right = 100, 1150
    draw.text((48, top - 30), title, fill="#102A43", font=font(18, True))
    draw.line((left, bottom, right, bottom), fill="#94A3B8", width=1)
    values = [get(size, method)[metric] for size in SIZES for method in METHODS if get(size, method)]
    maximum = max(values) or 1
    group_width = (right - left) / len(SIZES)
    bar_width = 42
    for group, size in enumerate(SIZES):
        start = left + group * group_width + 70
        for index, method in enumerate(METHODS):
            row = get(size, method)
            if row is None:
                continue
            value = row[metric]
            height = (value / maximum) * (bottom - top)
            x = start + index * (bar_width + 12)
            y = bottom - height
            draw.rectangle((x, y, x + bar_width, bottom), fill=COLORS[method])
            draw.text((x - 3, y - 17), formatter(value), fill="#334155", font=font(11))
        label = f"N={size:,}"
        draw.text((start + 44, bottom + 9), label, fill="#334155", font=font(13))


def main():
    image = Image.new("RGB", (1250, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.text((48, 22), "ChronoWeave v0.2: FAISS post-filter comparison", fill="#0B2545", font=font(24, True))
    x = 585
    for method in METHODS:
        draw.rectangle((x, 64, x + 14, 78), fill=COLORS[method])
        draw.text((x + 20, 63), method, fill="#334155", font=font(11))
        x += 152
    draw_grouped_bars(draw, top=130, bottom=355, metric="p50_ms", title="Query p50 (ms, lower is better)", formatter=lambda v: f"{v:.2f}")
    draw_grouped_bars(draw, top=460, bottom=690, metric="recall_at_10", title="Recall@10 vs ExactEvidence (higher is better)", formatter=lambda v: f"{v:.2f}")
    image.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
