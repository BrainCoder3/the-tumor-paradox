"""Build the application appendix figures from the public aggregate data and example bundle."""

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas


SOURCE = Path(__file__).resolve().parent
ENGINE = SOURCE.parents[2] / "web/public/engine"
ASSETS = SOURCE / "assets"
NAVY, TEAL, GRAY = "#14273d", "#087b78", "#46515b"


def validation_chart():
    results = json.loads((SOURCE.parents[1] / "progressive_results.json").read_text(encoding="utf-8"))
    stages = results["stages"]
    history = stages["head"]["history"] + stages["fine_tuning"]["history"]
    x = lambda epoch: 46 + (epoch-1) * 52
    y = lambda value: 27 + (value - 0.80) * 520
    chart = Canvas(str(ASSETS / "progressive-validation.pdf"), pagesize=(445, 162), invariant=True)
    chart.setStrokeColor(HexColor("#d3dce1"))
    chart.setFillColor(HexColor(GRAY))
    chart.setFont("Helvetica", 9)
    for number in range(80, 101, 5):
        level = y(number / 100)
        chart.line(30, level, 431, level)
        chart.drawRightString(24, level - 3, f"{number}%")
    chart.setStrokeColor(HexColor("#9eacb7"))
    chart.setDash(2, 2)
    chart.line(x(2.5), 24, x(2.5), 152)
    chart.setDash()
    for i, entry in enumerate(history, 1):
        color = HexColor(NAVY if i <= 2 else TEAL)
        chart.setFillColor(color)
        chart.setStrokeColor(color)
        chart.setLineWidth(1.7)
        epoch = i if i <= 2 else i-2
        chart.setFont("Helvetica", 9)
        chart.drawCentredString(x(i), 11, str(epoch))
        if i > 1:
            if i == 3:
                chart.setDash(2, 3)
            chart.line(x(i-1), y(history[i-2]["val_macro_f1"]), x(i), y(entry["val_macro_f1"]))
            chart.setDash()
        previous = y(entry["val_macro_f1"])
        chart.circle(x(i), previous, 3, stroke=0, fill=1)
        if epoch == stages["head" if i <= 2 else "fine_tuning"]["best_epoch"]:
            chart.circle(x(i), previous, 5.1, stroke=1, fill=0)
            chart.setFont("Helvetica-Bold", 9)
            chart.drawCentredString(x(i), previous - 15, f"{100*entry['val_macro_f1']:.2f}%")
    chart.setFont("Helvetica-Bold", 10)
    chart.setFillColor(HexColor(NAVY))
    chart.drawCentredString(x(1.5), 146, "Head only")
    chart.setFillColor(HexColor(TEAL))
    chart.drawCentredString(x(5.5), 146, "Final blocks and head")
    chart.save()


def example_strip():
    # Use the same Grad-CAM implementation as the interactive comparison.
    engine = """
    import fs from 'node:fs';
    import { classify } from './inference.js';
    const metadata = JSON.parse(fs.readFileSync('models.json'));
    const cases = JSON.parse(fs.readFileSync('cases.json'));
    const pos = cases.findIndex(x => x.id === 'case-06');
    const data = new Uint8Array(fs.readFileSync('cases.bin'));
    const size = metadata.size ** 2;
    const crop = data.slice((pos * 4 + 1) * size, (pos * 4 + 2) * size);
    const model = metadata.models.find(x => x.id === 'crop');
    const weights = new Float32Array(new Uint8Array(fs.readFileSync('crop.bin')).buffer);
    const out = classify(crop, model, weights);
    if (out.predicted !== 0) throw new Error('Original case 06 class changed');
    process.stdout.write(out.heatmap);
    """
    scores = subprocess.check_output(["node", "--input-type=module", "-e", engine], cwd=ENGINE)
    cases = json.loads((ENGINE / "cases.json").read_text(encoding="utf8"))
    index = next(i for i,c in enumerate(cases) if c["id"] == "case-06")
    full, crop, _, mask = np.fromfile(ENGINE / "cases.bin", dtype="uint8").reshape(-1, 4, 128, 128)[index]
    maps = np.frombuffer(scores,dtype="uint8").reshape(128,128)
    original = Image.fromarray(crop).convert("RGB")
    covered = Image.fromarray(np.where(mask, 0, crop).astype('uint8')).convert("RGB")
    blue = Image.new("RGB", original.size, "#357be4")
    overlay = Image.composite(blue, original, Image.fromarray(np.rint(0.72 * maps).astype("uint8")))
    strip = Image.new("RGB", (128*4+3*5,128), color="white")
    for i, img in enumerate([Image.fromarray(full).convert("RGB"),original,covered,overlay]):
        strip.paste(img,(i*133,0))
    strip.save(ASSETS / "slice-experiment.png")


if __name__ == "__main__":
    ASSETS.mkdir(parents=True,exist_ok=True)
    validation_chart()
    example_strip()
