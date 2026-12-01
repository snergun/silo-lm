"""Reads Pythia-1.4B + kNN-LM / RIC-LM perplexities out of the SILO paper's datastore-scaling figures.

The paper reports Pythia + kNN-LM only as plots (appendix, Figure "scale-datastore-all": perplexity on
random 128K tokens of val against datastore size). The figures are matplotlib vector PDFs, so every
marker's position is stored exactly; this maps them to data coordinates through the axis ticks
(log10 x: datastore tokens in millions, linear y: perplexity) and writes them to a JSON file that
ensemble/report.py reads.

Inside a job:
    python3 scripts/paper_pythia_knn.py --figs paper/src/figs --out results/paper_pythia_knn.json
"""
import argparse
import glob
import json
import os
import re
import zlib

NUM = r"(-?[\d.]+)"
COLOR = r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+RG"
SERIES = {"+ kNN": "knn", "kNN-LM": "knn", "+ RIC": "ric", "RIC-LM": "ric",
          "Parametric LM": "lm", "Param-only": "lm"}

def page_content(path):
    """The decompressed stream that draws the axes (the one that clips to the axes box)."""
    data = open(path, "rb").read()
    for m in re.finditer(rb"(?<!end)stream\r?\n", data):
        end = data.index(b"endstream", m.end())
        try:
            text = zlib.decompressobj().decompress(data[m.end():end]).decode("latin-1")
        except zlib.error:
            continue
        if "re W n" in text:
            return text
    raise ValueError("no axes stream in " + path)

def tj_text(block):
    """Concatenated strings of every Tj / TJ in a BT..ET block (TJ arrays interleave kerning numbers)."""
    parts = re.findall(r"\(((?:[^()\\]|\\.)*)\)", block)
    return "".join(parts).replace("\\(", "(").replace("\\)", ")").replace("\\-", "-")

def fit(points):
    """Least-squares line value = a + b * coordinate through the tick (coordinate, value) pairs."""
    n = len(points)
    mx = sum(p for p, _ in points) / n
    my = sum(v for _, v in points) / n
    b = sum((p - mx) * (v - my) for p, v in points) / sum((p - mx) ** 2 for p, _ in points)
    a = my - b * mx
    resid = max(abs(a + b * p - v) for p, v in points)
    assert resid < 1e-3, ("ticks are not evenly spaced", points)
    return a, b

def extract(path):
    s = page_content(path)
    # gridlines, each followed by its tick label
    xt, yt = [], []
    # (matplotlib wraps its output at a fixed width, so line breaks can fall anywhere: match \s+)
    for m in re.finditer(r"re W n /A2 gs 1 J 1 j 1 w 0.8 G\s+/DeviceRGB\s+cs\s*" + NUM + " " + NUM +
                         r" m\s*" + NUM + " " + NUM + r" l\s*S\s*Q.*?BT(.*?)ET", s, re.S):
        x0, y0, x1, y1 = map(float, m.group(1, 2, 3, 4))
        label = tj_text(m.group(5))
        if x0 == x1:   # vertical gridline, label "10" with a superscript exponent
            assert label.startswith("10"), label
            xt.append((x0, float(label[2:])))
        elif y0 == y1:
            yt.append((y0, float(label)))
    xa, xb = fit(xt)
    ya, yb = fit(yt)
    to_data = lambda x, y: (round(10 ** (xa + xb * x), 1), round(ya + yb * y, 3))

    # legend: label -> stroke color; it starts at the rounded box drawn with "B"
    legend_at = s.index("\nB\n")
    title = tj_text(re.findall(r"BT(.*?)ET", s[:legend_at], re.S)[-1])
    colors = {}
    for m in re.finditer(r"BT(.*?)ET", s[legend_at:], re.S):
        label = tj_text(m.group(1))
        if label in SERIES:
            colors[tuple(re.findall(COLOR, s[legend_at:legend_at + m.start()])[-1])] = SERIES[label]
    assert sorted(colors.values()) == ["knn", "lm", "ric"], colors

    plot = s[:legend_at]
    out = {"title": title, "file": os.path.basename(path), "knn": [], "ric": []}
    # markers: "1 0 0 1 dx dy cm /Mk Do" translations accumulate inside one q..Q block
    for m in re.finditer(r"q\s*\n((?:1 0 0 1 \S+ \S+ cm /M\d+ Do\s*\n)+)Q", plot):
        series = colors[tuple(re.findall(COLOR, plot[:m.start()])[-1])]
        x = y = 0.0
        for dx, dy in re.findall(r"1 0 0 1 (\S+) (\S+) cm", m.group(1)):
            x, y = x + float(dx), y + float(dy)
            out[series].append(to_data(x, y))
    # the parametric LM is a flat line without markers
    for m in re.finditer(COLOR + r"\s+/DeviceRGB\s+cs\s*" + NUM + " " + NUM + r" m", plot):
        if colors.get(m.group(1, 2, 3)) == "lm":
            out["lm"] = to_data(0, float(m.group(5)))[1]
    return out

def main(args):
    domains = {}
    # baseline_*_Pythia_scale.pdf are restyled copies the paper does not include (no gridlines), skipped
    for path in sorted(glob.glob(os.path.join(args.figs, "baseline_*_scale.pdf"))):
        if path.endswith("_Pythia_scale.pdf"):
            continue
        fig = extract(path)
        print(json.dumps(fig))
        domains[fig["title"].replace(" (Pythia)", "")] = {k: fig[k] for k in ["lm", "knn", "ric"]}
    result = {"source": "SILO paper (arXiv 2308.04430), appendix figure scale-datastore-all, left column "
                        "(paper/src/figs/baseline_*_scale.pdf); Pythia-1.4B, perplexity on random 128K "
                        "tokens of val; datastore size in millions of tokens",
              "domains": domains}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", args.out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", default="paper/src/figs")
    parser.add_argument("--out", default="results/paper_pythia_knn.json")
    main(parser.parse_args())
