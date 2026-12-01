# login-node-ok: reads prep.json, */metrics.json, overlap_breakdown.json and paper_pythia_knn.json (a few hundred KB), writes one .md and one .tex; ~1 s
"""Collects the ensemble/train.py runs of every domain into one markdown report.

Reads only {work}/out/pythia-1.4B/ensemble/{subset}/prep.json and */metrics.json, and the paper's
Pythia + kNN-LM perplexities in results/paper_pythia_knn.json (scripts/paper_pythia_knn.py).

    python3 ensemble/report.py --out results/pythia_knn_ensemble.md
"""
import argparse
import glob
import json
import os
import re
import statistics

DOMAINS = [("Enron_Emails", "/work/hdd/bcyi/eergun/silo-knn"),
           ("cc-news", "/work/nvme/bcyi/eergun/silo-knn-ccnews"),
           # partial datastore (first 32 shards) and a ~1.1M-token document sample of val/test
           ("Wikipedia_(en)", "/work/hdd/bcyi/eergun/silo-knn-wiki"),
           # full datastore (40 shards) and a ~1.1M-token document sample of val/test
           ("Github", "/work/hdd/bcyi/eergun/silo-knn-github")]
# our subset name -> the title of its Pythia figure in the paper (Enron has none)
PAPER_DOMAINS = {"cc-news": "CC News", "Wikipedia_(en)": "Wikipedia", "Github": "Github"}
PAPER_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "paper_pythia_knn.json")
ARMS = [("lm_pct", "Pythia-1.4B only + PCT (fitted on the LM alone)"),
        ("fixed", "Fixed λ (kNN-LM, refit on fit slice)"), ("pct", "Fixed λ + PCT"),
        ("knn_pct", "Fixed λ + PCT on the kNN only (fitted with λ through the ensemble loss)"),
        ("drozdov", "Drozdov et al. (λ per min.-distance percentile bucket)"),
        ("he", "He et al. (λ network, LM-side features)"),
        ("dawin", "DAWIN (b, τ_m)"), ("dawin_cov", "DAWIN (b, τ_m, c·top-1 score)"),
        ("adaptive", "Adaptive linear (MLP)"),
        ("adaptive_dist", "Adaptive linear, min. distance only"), ("adaptive_top3", "Adaptive linear, top-3 min. distances only"),
        ("adaptive_ent", "Adaptive linear, LM and kNN entropy only"),
        ("adaptive_dist_ent", "Adaptive linear, min. distance and entropies"), ("nonlinear", "Non-linear")]
ABLATIONS = ["adaptive_dist", "adaptive_top3", "adaptive_ent", "adaptive_dist_ent"]   # run without PCT only
N_SEEDS = 5
SEED_SUFFIX = re.compile(r"-seed\d+$")
# configurations without any randomness: run once (drozdov+pct is run once per PCT seed, so it has N_SEEDS)
SINGLE_RUN = ["fixed", "drozdov"]

def load_runs(out_dir):
    runs = {}
    for path in glob.glob(os.path.join(out_dir, "*", "metrics.json")):
        name = os.path.basename(os.path.dirname(path))
        if name.startswith("smoke") or not os.path.exists(os.path.join(os.path.dirname(path), ".done")):
            continue
        with open(path) as f:
            runs[name] = json.load(f)
    return runs

def pct_change(ppl, ref):
    return "{:+.1f}%".format(100 * (ppl / ref - 1))

def by_config(runs):
    """{configuration (arm[+pct]): [metrics of each seed's run]} from load_runs' names (arm[+pct][-seed{s}])."""
    configs = {}
    for name in sorted(runs):
        configs.setdefault(SEED_SUFFIX.sub("", name), []).append(runs[name])
    return configs

def seed_runs(runs):
    """The seed-0 runs only (the plain names), for the per-run detail tables."""
    return {name: r for name, r in runs.items() if not SEED_SUFFIX.search(name)}

def mean_ppl(rs):
    return statistics.mean(r["test"]["ppl"] for r in rs)

def fmt_ppl(config, rs):
    """mean ± sample std of test perplexity over seeds; '(n=k)' when the number of runs is not the planned one."""
    ppls = [r["test"]["ppl"] for r in rs]
    text = "{:.3f}".format(ppls[0]) if len(ppls) == 1 else "{:.3f} ± {:.3f}".format(statistics.mean(ppls), statistics.stdev(ppls))
    if len(ppls) != (1 if config in SINGLE_RUN else N_SEEDS):
        text += " (n={})".format(len(ppls))
    return text

SUMMARY_ROWS = [("fixed", "Fixed λ (kNN-LM)"), ("pct", "Fixed λ + PCT"), ("knn_pct", "Fixed λ + PCT on the kNN only"),
                ("drozdov", "Drozdov et al. (min.-distance buckets)"), ("drozdov+pct", "Drozdov et al. + PCT"),
                ("he", "He et al. (LM-side features)"), ("he+pct", "He et al. + PCT"),
                ("dawin", "DAWIN (b, τ_m)"), ("dawin+pct", "DAWIN (b, τ_m) + PCT"),
                ("dawin_cov", "DAWIN (b, τ_m, c·top-1 score)"), ("dawin_cov+pct", "DAWIN (b, τ_m, c·top-1 score) + PCT"),
                ("adaptive", "Adaptive linear (MLP)"), ("adaptive+pct", "Adaptive linear (MLP) + PCT"),
                ("nonlinear", "Non-linear"), ("nonlinear+pct", "Non-linear + PCT")]

def domain_configs():
    """[(subset, by_config of its runs)] for the domains that have a fixed kNN-LM run."""
    cols = []
    for subset, work in DOMAINS:
        configs = by_config(load_runs(os.path.join(work, "out/pythia-1.4B/ensemble", subset)))
        if "fixed" in configs:
            cols.append((subset, configs))
    return cols

# The paper's two kNN-LM tables (tab:adt_knn_linear_v2, tab:adt_knn_linear), with our runs:
# (group, group in LaTeX, [(config, label, label in LaTeX)]); config None is a heading row without numbers.
CITE_DROZDOV = r"\parencite{drozdovYouCantPick2022b}"
CITE_DAWIN = r"\parencite{ohDaWinTrainingfreeDynamic2025}"
CITE_HE = r"(\citeauthor*{heEfficientNearestNeighbor2021a} \cite*{heEfficientNearestNeighbor2021a})"
BY_FEATURES = [("–", "---", [("fixed", "Static weights", "Static weights")]),
               ("Neighbor distance", "Neighbor distance", [
                   ("drozdov", "Percentiles, min. dist. (Drozdov et al.)", "Percentiles, min. dist. " + CITE_DROZDOV),
                   ("adaptive_dist", "NN, min. dist. (ours)", "NN, min. dist. (Ours)"),
                   ("adaptive_top3", "NN, top-3 min. dist. (ours)", "NN, top-3 min. dist. (Ours)")]),
               ("Entropy", "Entropy", [
                   ("dawin", "Heuristic, kNN and LM (DaWin; b, τ_m fitted)", r"Heuristic, $k$NN and LM\textsuperscript{\dag} " + CITE_DAWIN),
                   ("he", "NN, LM only (He et al.)", "NN, LM only " + CITE_HE),
                   ("adaptive_ent", "NN, kNN and LM (ours)", r"NN, $k$NN and LM (Ours)")]),
               ("Min. dist. and entropy", "Min. dist. and entropy", [
                   ("dawin_cov", "Heuristic + c·min. dist. (DaWin variant)", r"Heuristic + min. dist. (DaWin variant)"),
                   ("adaptive_dist_ent", "NN (ours)", "NN (Ours)")]),
               ("Top-3 min. dist. and entropy", "Top-3 min. dist. and entropy", [("adaptive", "NN (ours)", "NN (Ours)")])]
ALL_METHODS = [("", "", [("fixed", "Static weights", "Static weights"),
                         ("drozdov", "Min. dist. percentiles (Drozdov et al.)", "Min. dist. percentiles"),
                         ("he", "Adaptive linear w/ LM-side features (He et al.)", "Adaptive linear w/ ent. of LM only"),
                         ("dawin", "Heuristic w/ ent. of kNN and LM (DaWin)", r"Heuristic w/ ent of $k$NN and LM\textsuperscript{\dag}")]),
               ("", "", [("pct", "PCT", "PCT"), (None, "Adaptive linear", "Adaptive linear"),
                         ("adaptive_dist", "&nbsp;&nbsp;+ min. dist.", r"\quad + min. dist."),
                         ("adaptive_top3", "&nbsp;&nbsp;+ top-3 min. dist.", r"\quad + top-3 min. dist."),
                         ("adaptive_ent", "&nbsp;&nbsp;+ ent. of kNN and LM", r"\quad + ent. of $k$NN and LM"),
                         ("adaptive_dist_ent", "&nbsp;&nbsp;+ min. dist. and ent.", r"\quad + min. dist. and ent."),
                         ("adaptive", "&nbsp;&nbsp;+ top-3 min. dist. and ent.", r"\quad + top-3 min. dist. and ent."),
                         ("nonlinear", "Non-linear", "Non-linear")])]
TEX_DOMAINS = {"Enron_Emails": "Enron Emails", "cc-news": "CC News", "Wikipedia_(en)": "Wikipedia", "Github": "Github"}

def table_cells(cols, groups, bold_within_groups):
    """Per group, per row: [None (heading row) | (config, runs or None, bold) per domain]. Bold: lowest mean per
    domain within each group of more than one row (bold_within_groups), or over the whole table."""
    def best(rows):
        return [min((mean_ppl(configs[r[0]]) for r in rows if r[0] in configs), default=None) for _, configs in cols]
    table_best = best([r for _, _, rows in groups for r in rows])
    out = []
    for _, _, rows in groups:
        b = best(rows) if bold_within_groups else table_best
        group_cells = []
        for row in rows:
            config = row[0]
            if config is None:
                group_cells.append(None)
                continue
            group_cells.append([(config, configs.get(config), config in configs and mean_ppl(configs[config]) == lo
                                 and (not bold_within_groups or len(rows) > 1)) for (_, configs), lo in zip(cols, b)])
        out.append(group_cells)
    return out

def grouped_table(cols, groups, bold_within_groups, group_column):
    """Markdown rows of mean ± std test perplexity per domain (bold as in table_cells)."""
    lines = ["| " + ("Confidence measure | " if group_column else "") + "Method | " + " | ".join(s for s, _ in cols) + " |",
             "|---|" + ("---|" if group_column else "") + "---:|" * len(cols)]
    for g, ((group, _, rows), group_cells) in enumerate(zip(groups, table_cells(cols, groups, bold_within_groups))):
        if not group_column and g > 0:
            lines.append("| | " + " | ".join("" for _ in cols) + " |")   # the paper's \midrule
        for i, (row, cells) in enumerate(zip(rows, group_cells)):
            text = [""] * len(cols) if cells is None else [
                "–" if rs is None else ("**{}**" if bold else "{}").format(fmt_ppl(config, rs)) for config, rs, bold in cells]
            lines.append("| " + ("{} | ".format(group if i == 0 else "") if group_column else "") + row[1] + " | "
                         + " | ".join(text) + " |")
    return lines

def tex_cell(config, rs, bold):
    """Mean (bold if best) with the sample std as a small ± after it; -- for a missing run."""
    if rs is None:
        return "--"
    ppls = [r["test"]["ppl"] for r in rs]
    mean = "{:.3f}".format(statistics.mean(ppls))
    text = r"\textbf{%s}" % mean if bold else mean
    if len(ppls) > 1:
        text += r"{\scriptsize$\pm$%.3f}" % statistics.stdev(ppls)
    if len(ppls) != (1 if config in SINGLE_RUN else N_SEEDS):
        text += r"{\scriptsize\,(n=%d)}" % len(ppls)
    return text

def tex_table(cols, groups, bold_within_groups, group_column, caption, label):
    head = ([r"\textbf{Confidence Measure}"] if group_column else []) + [r"\textbf{Method}"] + \
           [r"\textbf{%s}" % TEX_DOMAINS.get(s, s) for s, _ in cols]
    lines = [r"\begin{table}[htbp]", r"    \caption{%s}" % caption, r"    \label{%s}" % label, r"    \centering",
             r"    \resizebox{\linewidth}{!}{%",
             r"    \begin{tabular}{%s}" % (("ll" if group_column else "l") + "c" * len(cols)), r"        \toprule",
             "        " + " & ".join(head) + r" \\", r"        \midrule"]
    for g, ((_, tex_group, rows), group_cells) in enumerate(zip(groups, table_cells(cols, groups, bold_within_groups))):
        if g > 0:
            lines.append(r"        \midrule")
        for i, (row, cells) in enumerate(zip(rows, group_cells)):
            text = [""] * len(cols) if cells is None else [tex_cell(*c) for c in cells]
            first = []
            if group_column:
                first = [(r"\multirow{%d}{*}{%s}" % (len(rows), tex_group) if len(rows) > 1 else tex_group) if i == 0 else ""]
            lines.append("        " + " & ".join(first + [row[2]] + text) + r" \\")
    lines += [r"        \bottomrule", r"    \end{tabular}}", r"\end{table}"]
    return lines

def tex_tables():
    """Both paper-style tables as LaTeX (booktabs, multirow; citation keys from the paper's .bib)."""
    cols = domain_configs()
    if not cols:
        return []
    note = (r"Pythia-1.4B + $k$NN-LM, test perplexity, mean{\scriptsize$\pm$}sample std over 5 seeds "
            r"(static weights and min.\ dist.\ percentiles: one deterministic run). "
            r"\textsuperscript{\dag}DaWin with its bias and temperature fitted on held-out data.")
    return ["% Generated by ensemble/report.py from the ensemble/train.py runs; needs \\usepackage{booktabs,multirow,graphicx}.",
            ""] + tex_table(cols, BY_FEATURES, True, True,
                            r"Linear ensembles of Pythia-1.4B and $k$NN. " + note + " Bold: best within each group.",
                            "tab:pythia_knn_linear_v2") + [""] + \
        tex_table(cols, ALL_METHODS, False, False,
                  r"Pythia-1.4B $k$NN-LM ensemble results. " + note + " Adaptive linear and non-linear "
                  r"without PCT. Bold: best per domain.", "tab:pythia_knn_linear") + [""]

def paper_tables_section():
    cols = domain_configs()
    if not cols:
        return []
    return ["## Adaptive linear ensembles by confidence measure", "",
            "As the paper's table of linear ensembles (tab:adt_knn_linear_v2), without PCT: every row predicts the "
            "per-token weights of a linear LM + kNN mixture from the confidence measure on its left. Min. dist. "
            "is the closest neighbor's distance (its score / τ), top-3 the three closest; entropy is that of the "
            "LM's and the kNN's next-token distributions. NN = an MLP over the z-scored measures, as "
            "\"Adaptive linear (MLP)\" below, which is the top-3 + entropy row. He et al.'s network sees the "
            "LM's context vector, datastore n-gram frequency and fertility, and LM entropy and max probability "
            "(LM-side only, as in the paper). Our DaWin fits its bias and temperature on the fit slice; the "
            "DaWin variant adds a fitted coefficient on the min. distance. Test perplexity, mean ± sample std "
            "over seeds 0–4 (static weights and Drozdov et al.: one deterministic run); bold: lowest mean per "
            "domain within a group.", ""] + grouped_table(cols, BY_FEATURES, True, True) + [
            "", "## All methods", "",
            "As the paper's kNN-LM table (tab:adt_knn_linear): baselines, then ours. PCT = static weights with "
            "piecewise temperature; the adaptive linear and non-linear rows are without PCT (with PCT: see the "
            "summary below). Test perplexity, mean ± sample std over seeds 0–4; bold: lowest mean per domain.", ""] + \
        grouped_table(cols, ALL_METHODS, False, False) + [""]

def summary_section():
    """One table of test perplexity across all domains; Δ against each domain's fixed kNN-LM, best per domain in bold."""
    cols = domain_configs()
    if not cols:
        return []
    lines = ["## Summary: all domains", "",
             "Test perplexity, mean ± sample std over seeds 0–4 for trained methods (one run for the fixed kNN-LM "
             "and Drozdov et al., which involve no randomness; Drozdov et al. + PCT: one run per PCT seed), with "
             "Δ of the mean against the domain's fixed kNN-LM; lowest mean per domain in bold. (n=k) marks an "
             "incomplete set of runs. Wikipedia uses a partial datastore (first 32 of 40 shards); Wikipedia and "
             "Github are evaluated on a ~1.1M-token document sample of val/test. Details per domain below.", "",
             "| Method | " + " | ".join(s for s, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    lm_cells = []
    for _, configs in cols:
        lm, ref = configs["fixed"][0]["test_lm_only_ppl"], configs["fixed"][0]["test"]["ppl"]
        lm_cells.append("{:.3f} ({})".format(lm, pct_change(lm, ref)))
    lines.append("| Pythia-1.4B only | " + " | ".join(lm_cells) + " |")
    rows = [("lm_pct", "Pythia-1.4B only + PCT")] + SUMMARY_ROWS
    best = [min(mean_ppl(configs[c]) for c, _ in SUMMARY_ROWS if c in configs) for _, configs in cols]
    for name, label in rows:
        cells = []
        for (_, configs), b in zip(cols, best):
            if name not in configs:
                cells.append("–")
                continue
            ppl, ref = mean_ppl(configs[name]), configs["fixed"][0]["test"]["ppl"]
            cell = fmt_ppl(name, configs[name]) + ("" if name == "fixed" else " ({})".format(pct_change(ppl, ref)))
            cells.append("**{}**".format(cell) if ppl == b else cell)
        if any(c != "–" for c in cells):
            lines.append("| {} | {} |".format(label, " | ".join(cells)))
    return lines + [""]

def datastore_tokens(datastore):
    """Millions of tokens in a datastore named like 1024-512-[0K-400K] (thousands of 512-token strides)."""
    return int(datastore.split("-")[-1].rstrip("K]")) * 512 / 1000

def paper_section():
    """Val kNN-LM gains next to the paper's Pythia + kNN-LM points read from its datastore-scaling figures."""
    if not os.path.exists(PAPER_RESULTS):
        return []
    with open(PAPER_RESULTS) as f:
        paper = json.load(f)["domains"]
    sizes = sorted({size for d in paper.values() for size, _ in d["knn"]})
    lines = ["## Comparison with the paper: Pythia-1.4B + kNN-LM", "",
             "The paper reports Pythia + kNN-LM only in a figure (appendix, datastore scaling: perplexity on "
             "random 128K tokens of val), read here exactly from the figure's vector data by "
             "`scripts/paper_pythia_knn.py`; its LM-only values match the paper's val table. Ours are on val "
             "as well (Wikipedia and Github: the ~1.1M-token document sample), with the kNN-LM configuration "
             "chosen on all of val by scripts/main.py, as in the paper. Where the LM-only perplexities differ, "
             "the two use different val tokens, so compare the Δ against each LM-only perplexity, not the "
             "perplexities (cc-news's LM-only matches the paper's to three decimals, so it is most likely the "
             "same tokens there). Bold: the paper's point "
             "with our datastore size. The paper does not report its Pythia k, τ or λ, and has no Pythia "
             "figure for Enron Emails.", "",
             "| Domain | ours: datastore | LM only | kNN-LM | paper: LM only | " +
             " | ".join("kNN-LM @ {}M".format(s) for s in sizes) + " |",
             "|---|---:|---:|---:|---:|" + "---:|" * len(sizes)]
    for subset, work in DOMAINS:
        prep_path = os.path.join(work, "out/pythia-1.4B/ensemble", subset, "prep.json")
        if not os.path.exists(prep_path):
            continue
        with open(prep_path) as f:
            prep = json.load(f)
        val = prep["parity"]["val"]
        ours_size = datastore_tokens(prep["datastore"])
        cells = ["{:.1f}M".format(ours_size), "{:.3f}".format(val["lm_ppl_main_py"]),
                 "{:.3f} ({})".format(val["knn_lm_ppl_main_py"], pct_change(val["knn_lm_ppl_main_py"], val["lm_ppl_main_py"]))]
        p = paper.get(PAPER_DOMAINS.get(subset))
        if p is None:
            cells += ["–"] * (1 + len(sizes))
        else:
            cells.append("{:.3f}".format(p["lm"]))
            points = dict((size, ppl) for size, ppl in p["knn"])
            for s in sizes:
                cell = "{:.3f} ({})".format(points[s], pct_change(points[s], p["lm"])) if s in points else "–"
                cells.append("**{}**".format(cell) if s == ours_size and s in points else cell)
        lines.append("| {} | {} |".format(subset, " | ".join(cells)))
    return lines + [""]

def domain_section(subset, work):
    out_dir = os.path.join(work, "out/pythia-1.4B/ensemble", subset)
    if not os.path.exists(os.path.join(out_dir, "prep.json")):
        return ["## {}".format(subset), "", "Not prepared yet.", ""]
    with open(os.path.join(out_dir, "prep.json")) as f:
        prep = json.load(f)
    all_runs = load_runs(out_dir)
    configs, runs = by_config(all_runs), seed_runs(all_runs)
    lines = ["## {}".format(subset), ""]
    fx, mb = prep["fixed"], prep["main_py_val_selected"]
    lines += ["Datastore {}; val {} positions, fit slice val[:{}] ({:.1%}), early stopping on the rest. "
              "Members: k={}, τ={} (chosen with λ on the fit slice). Neighbors: approximate (IVFPQ) scores.".format(
                  prep["datastore"], prep["n_val"], prep["cut"], prep["cut"] / prep["n_val"], fx["k"], fx["temperature"]), ""]
    if "fixed" not in runs:
        lines += ["No finished runs yet.", ""]
        return lines
    ref = runs["fixed"]["test"]["ppl"]
    lm_only = runs["fixed"]["test_lm_only_ppl"]
    p = prep["parity"]["test"]
    cell = lambda c: [fmt_ppl(c, configs[c]), pct_change(mean_ppl(configs[c]), ref)] if c in configs else ["–", ""]
    lines += ["Test perplexity, mean ± std over seeds as in the summary (Δ of the mean against the fixed kNN-LM, {:.3f}):".format(ref), "",
              "| Method | test | Δ | +PCT test | Δ |", "|---|---:|---:|---:|---:|",
              "| Pythia-1.4B only (+PCT: fitted on the LM alone) | {:.3f} | {} | {} |".format(
                  lm_only, pct_change(lm_only, ref), " | ".join(cell("lm_pct")) if "lm_pct" in configs else " | "),
              "| kNN-LM as in scripts/main.py (k={}, τ={}, λ={}, all of val) | {:.3f} | {} | | |".format(
                  mb["k"], mb["temperature"], mb["lambda"], p["knn_lm_ppl_main_py"], pct_change(p["knn_lm_ppl_main_py"], ref))]
    for arm, label in ARMS:
        if arm in ["pct", "lm_pct"]:
            continue
        if arm == "knn_pct":   # a PCT variant of the fixed kNN-LM: only the +PCT column
            if arm not in configs:
                continue
            cells = ["–", ""] + cell(arm)
        elif arm in ABLATIONS:
            if arm not in configs:
                continue
            cells = cell(arm) + ["–", ""]
        else:
            cells = cell(arm) + cell("pct" if arm == "fixed" else arm + "+pct")
        lines.append("| {} | {} |".format(label, " | ".join(cells)))
    dz = runs.get("drozdov", {}).get("drozdov")
    if dz:
        lines += ["", "Drozdov et al.: {} buckets chosen on the early-stopping slice, kNN λ per bucket from closest to "
                  "farthest {}. Bucketing test by its own percentiles, as their code does, instead of the fit slice's: "
                  "{:.3f}.".format(dz["buckets"], "[" + ", ".join("{:.1f}".format(l) for l in dz["lambdas"]) + "]",
                                   dz["test_ppl_with_test_percentiles"])]
    lines += ["", "<details><summary>Seed-0 runs: fit / early-stop perplexity, best step, mean kNN weight</summary>", "",
              "| Run | fit | early-stop | test | best step | mean kNN weight (test) |", "|---|---:|---:|---:|---:|---:|"]
    for name in sorted(runs, key=lambda n: ([a for a, _ in ARMS].index(runs[n]["arm"]), n)):
        r = runs[name]
        w = r["test"].get("mean_knn_weight")
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {} | {} |".format(
            name, r["fit"]["ppl"], r["early_stop"]["ppl"], r["test"]["ppl"], r["best_step"],
            "{:.3f}".format(w) if w is not None else "–"))
    lines += ["", "</details>", ""]
    breakdown_path = os.path.join(out_dir, "overlap_breakdown.json")
    if os.path.exists(breakdown_path):
        with open(breakdown_path) as f:
            bd = json.load(f)
        names = [g for g in bd["groups"] if g != "<13 tokens"]
        lines += ["Seed-0 test perplexity by how much of each document is in the datastore (token 13-gram overlap; "
                  "ensemble/overlap_breakdown.py). Δ is against the fixed kNN-LM in the same group; "
                  "share = the group's part of the run's total NLL reduction over the fixed kNN-LM.", "",
                  "| Run | " + " | ".join("{} ({:.0%} of tokens): PPL | Δ | share".format(g, bd["groups"][g]["frac_tokens"])
                                         for g in names) + " |",
                  "|---|" + "---:|---:|---:|" * len(names),
                  "| Pythia-1.4B only | " + " | ".join("{:.3f} | {} | ".format(
                      bd["groups"][g]["lm_only_ppl"], pct_change(bd["groups"][g]["lm_only_ppl"], bd["groups"][g]["fixed_ppl"]))
                      for g in names) + " |"]
        order = lambda n: ([a for a, _ in ARMS].index(runs[n]["arm"]) if n in runs else 99, n)
        for name in sorted((n for n in bd["runs"] if not SEED_SUFFIX.search(n)), key=order):   # seed 0
            cells = []
            for g in names:
                d = bd["runs"][name]["groups"][g]
                cells.append("{:.3f} | {:+.1f}% | {}".format(d["ppl"], 100 * d["change_vs_fixed"],
                             "{:.0%}".format(d["share_of_gain"]) if d["share_of_gain"] is not None else ""))
            lines.append("| {} | {} |".format(name, " | ".join(cells)))
        lines.append("")
    return lines

def main(args):
    lines = ["# Learned LM + kNN combiners: Pythia-1.4B + kNN-LM", "",
             "Generated by `ensemble/report.py`. All combiners are trained on the first ~90% of val (split at a "
             "document boundary), early-stopped on the remaining ~10%, and reported on test. PCT = piecewise "
             "temperature on both members, fitted jointly with λ on the fit slice and then frozen for the "
             "+PCT runs. \"PCT on the kNN only\" fits the kNN's temperature jointly with λ the same way, "
             "leaving the LM untouched. Trained methods are run with seeds 0–4 (the seed sets the initialisation "
             "and the batch order); a +PCT run with seed s uses the PCT fitted with seed s.", "",
             "Baselines from the paper's kNN-LM table: Drozdov et al. (2022) bucket positions by percentile of the "
             "closest neighbor's distance and pick a λ per bucket from a 0.1 grid on the fit slice, choosing the "
             "number of buckets (1–128) on the early-stopping slice; He et al. (2021) train a network that "
             "predicts the weights from LM-side features only (context vector, datastore n-gram frequency and "
             "fertility for n = 1–4, LM entropy and max probability), following the reimplementation used for "
             "the paper (pos_lm_v2).", "",
             "Reference (WikiText-103, ADT + kNN, test): fixed 16.11 → adaptive linear 15.30 (−5.1%); "
             "ADT + MEGA + SF + kNN: fixed 13.75 → +PCT 13.61 → adaptive 12.81 → non-linear 12.74.", ""]
    lines += paper_tables_section()
    lines += summary_section()
    lines += paper_section()
    for subset, work in DOMAINS:
        lines += domain_section(subset, work)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print ("\n".join(lines))
    if args.tex:
        with open(args.tex, "w") as f:
            f.write("\n".join(tex_tables()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/pythia_knn_ensemble.md")
    parser.add_argument("--tex", default="results/pythia_knn_tables.tex", help="the paper-style tables as LaTeX ('' to skip)")
    main(parser.parse_args())
