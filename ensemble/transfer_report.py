"""Collects ensemble/transfer.py's cross-domain results into one markdown report.

Reads {work}/out/pythia-1.4B/ensemble/{subset}/transfer/*.json and the in-domain */metrics.json of every
domain (through ensemble/report.py's loaders); writes one .md.

    python3 ensemble/transfer_report.py --out results/knn_transfer.md
"""
import argparse
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import DOMAINS, by_config, load_runs   # noqa: E402

ARMS = [("fixed", "Fixed λ (kNN-LM)"), ("drozdov", "Drozdov et al. (min.-distance buckets)"),
        ("he", "He et al. (LM-side features)"), ("dawin", "DAWIN (b, τ_m)"),
        ("dawin_cov", "DAWIN (b, τ_m, c·top-1 score)"), ("adaptive", "Adaptive linear (MLP)"),
        ("adaptive_dist", "Adaptive linear, min. distance only"),
        ("adaptive_top3", "Adaptive linear, top-3 min. distances only"),
        ("adaptive_ent", "Adaptive linear, LM and kNN entropy only"),
        ("adaptive_dist_ent", "Adaptive linear, min. distance and entropies"), ("nonlinear", "Non-linear")]
NO_STATS = ["fixed", "dawin"]
SHORT = {"Enron_Emails": "Enron", "cc-news": "cc-news", "Wikipedia_(en)": "Wikipedia", "Github": "Github"}
MODES = {"source": "source statistics (zero-shot)", "target": "target statistics (unlabelled)"}

def load_transfer():
    """{(source, target, arm, mode): [records over seeds]}; fixed and dawin are filed under both modes."""
    cells = {}
    for subset, work in DOMAINS:
        for path in sorted(glob.glob(os.path.join(work, "out/pythia-1.4B/ensemble", subset, "transfer", "*.json"))):
            with open(path) as f:
                for r in json.load(f):
                    for mode in (MODES if r["arm"] in NO_STATS else [r["mode"]]):
                        cells.setdefault((r["source"], r["target"], r["arm"], mode), []).append(r)
    return cells

def in_domain():
    """{subset: {config: [metrics.json of each seed]}} for the runs without PCT."""
    return {subset: by_config(load_runs(os.path.join(work, "out/pythia-1.4B/ensemble", subset))) for subset, work in DOMAINS}

def ppls(rs, key=lambda r: r["test"]["ppl"]):
    return [key(r) for r in rs]

def fmt(values):
    if not values:
        return "–"
    if len(values) == 1:
        return "{:.3f}".format(values[0])
    return "{:.3f} ± {:.3f}".format(statistics.mean(values), statistics.stdev(values))

def retained(transfer_ppl, fixed_ppl, indomain_ppl):
    """Share of the in-domain arm's NLL reduction over the in-domain fixed kNN-LM that the transferred head keeps."""
    gain = math.log(fixed_ppl) - math.log(indomain_ppl)
    return (math.log(fixed_ppl) - math.log(transfer_ppl)) / gain if gain > 0 else float("nan")

def matrix(cells, ind, arm, mode):
    subsets = [s for s, _ in DOMAINS]
    lines = ["| Train \\ Eval | " + " | ".join(SHORT[s] for s in subsets) + " |",
             "|---|" + "---:|" * len(subsets)]
    for src in subsets:
        row = []
        for tgt in subsets:
            rs = cells.get((src, tgt, arm, mode), [])
            if src == tgt:
                rs = ind[tgt].get(arm, [])   # the in-domain runs (the transfer JSON's diagonal reproduces them)
            if not rs:
                row.append("–")
                continue
            fixed = ind[tgt]["fixed"][0]["test"]["ppl"]
            mean = statistics.mean(ppls(rs))
            cell = "{} ({:+.1f}%)".format(fmt(ppls(rs)), 100 * (mean / fixed - 1))
            row.append("**" + cell + "**" if src == tgt else cell)
        lines.append("| " + SHORT[src] + " | " + " | ".join(row) + " |")
    lines.append("| *eval domain's in-domain fixed λ* | " + " | ".join(
        "{:.3f}".format(ind[t]["fixed"][0]["test"]["ppl"]) for t in subsets) + " |")
    return lines

def summary(cells, ind, mode):
    subsets = [s for s, _ in DOMAINS]
    lines = ["| Method | " + " | ".join(SHORT[s] for s in subsets) + " |", "|---|" + "---:|" * len(subsets)]
    for arm, label in ARMS:
        if arm == "fixed":
            continue
        row = []
        for tgt in subsets:
            fixed = ind[tgt]["fixed"][0]["test"]["ppl"]
            own = ind[tgt].get(arm)
            vals = []
            for src in subsets:
                rs = cells.get((src, tgt, arm, mode))
                if src != tgt and rs and own:
                    vals.append(retained(statistics.mean(ppls(rs)), fixed, statistics.mean(ppls(own))))
            row.append("{:.0f}% ({:.0f}–{:.0f}%)".format(100 * statistics.mean(vals), 100 * min(vals), 100 * max(vals))
                       if len(vals) == len(subsets) - 1 else ("–" if not vals else "{:.0f}% (n={})".format(
                           100 * statistics.mean(vals), len(vals))))
        lines.append("| " + label + " | " + " | ".join(row) + " |")
    lines.append("| *in-domain gain of the adaptive linear MLP over fixed λ* | " + " | ".join(
        "{:+.1f}%".format(100 * (statistics.mean(ppls(ind[t]["adaptive"])) / ind[t]["fixed"][0]["test"]["ppl"] - 1))
        for t in subsets) + " |")
    return lines

def diagonal_check(cells):
    worst = {}
    for (src, tgt, arm, mode), rs in cells.items():
        for r in rs:
            if src == tgt and "in_domain_ppl" in r:
                rel = abs(r["test"]["ppl"] / r["in_domain_ppl"] - 1)
                worst[mode] = max(worst.get(mode, 0.0), rel)
    return worst

def main(args):
    cells, ind = load_transfer(), in_domain()
    out = ["# Cross-domain transfer of the LM + kNN combiners",
           "",
           "Generated by `ensemble/transfer_report.py` from `ensemble/transfer.py` (Slurm: `slurm/ensemble_transfer.slurm`). "
           "Each combiner is trained on one domain's val fit slice, exactly as in `results/pythia_knn_ensemble.md` (no PCT), "
           "and evaluated without retraining on another domain's test set. The kNN-LM member is always the eval domain's own "
           "(its datastore, k and τ); only the head comes from the train domain. Pythia-1.4B is shared.",
           "",
           "Two settings for the head's feature statistics (z-scores, Drozdov et al.'s distance-bucket edges, He et al.'s input "
           "normalisation): **source**, the head as saved (zero-shot), and **target**, the same weights with the statistics "
           "recomputed on the eval domain's val fit slice from features only (no eval-domain tokens). Fixed λ and DAWIN have "
           "no such statistics; their numbers are the same in both. Fixed λ off the diagonal is the train domain's λ.",
           "",
           "Cells: test perplexity, mean ± sample std over seeds 0–4 (fixed λ and Drozdov et al.: one run), and Δ against the "
           "eval domain's in-domain fixed λ. The diagonal (bold) is the in-domain run from `results/pythia_knn_ensemble.md`."]
    worst = diagonal_check(cells)
    if worst:
        out += ["", "Check: re-evaluating the in-domain heads through the transfer code reproduces their test perplexity "
                "to within " + ", ".join("{:.1e} ({})".format(v, m) for m, v in sorted(worst.items())) + " (relative)."]
    for mode, desc in MODES.items():
        out += ["", "## Gain retained, {}".format(desc), "",
                "Share of the in-domain arm's NLL reduction over the eval domain's in-domain fixed λ that the transferred "
                "head keeps: mean over the three train domains (min–max). 100% = as good as training in-domain; 0% = no "
                "better than the in-domain fixed λ; negative = worse. The last row gives the size of the in-domain gain, "
                "for scale (on Wikipedia and Github it is small, so the shares there are noisier)."]
        out += [""] + summary(cells, ind, mode)
    for arm, label in ARMS:
        for mode, desc in MODES.items():
            if arm in NO_STATS and mode == "target":
                continue
            title = label if arm in NO_STATS else "{}, {}".format(label, desc)
            out += ["", "## " + title, ""] + matrix(cells, ind, arm, mode)
    with open(args.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print ("wrote %s (%d transfer cells)" % (args.out, len(cells)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/knn_transfer.md")
    main(parser.parse_args())
