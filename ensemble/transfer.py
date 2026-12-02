"""Cross-domain transfer of trained LM + kNN combiners: heads trained on a source domain's val, evaluated
unchanged on a target domain's test.

The kNN-LM member is always the target's own: the target's datastore, with the k and tau chosen in the
target's prep.json. Only the combiner (head) comes from the source. Pythia is the same model everywhere.
The target's test split is loaded once and the members run once per batch; every source head is applied
to the same member outputs, and nothing is retrained.

Two ways to set a head's feature statistics (--modes):

- source: the head exactly as saved, with its z-score statistics, Drozdov et al.'s distance edges and
  He et al.'s input normalisation all from the source's fit slice. Pure zero-shot transfer.
- target: the same trained weights, with those statistics recomputed on the target's val fit slice. This
  is unsupervised adaptation: it uses the target's features (entropies, neighbor scores, context vectors,
  n-gram counts) but none of its tokens. The z-score sample is the one ensemble/train.py draws for the
  run's seed (randperm of the fit slice under that seed, first 65536), and Drozdov's edges are the
  percentiles of the whole fit slice with the source's bucket count, so on the diagonal (source ==
  target) both modes reproduce the in-domain run.

fixed and dawin use no feature statistics, so they are evaluated in source mode only (the same number in
both). +PCT runs are not transferred: a PCT is fitted to the domain's own LM logits and neighbor scores,
which is a separate question.

Writes one JSON list of records to --out (atomically, so its existence means the job finished). On the
diagonal each record also holds the run's own test perplexity from its metrics.json (in_domain_ppl), as
a check of this code path.

    PYTHONPATH=$REPO:$REPO/scripts python3 -m ensemble.transfer --target cc-news \\
        --arms fixed drozdov dawin adaptive --out $WORK/out/pythia-1.4B/ensemble/cc-news/transfer/light.json
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from ensemble.combiners import HeEtAl, Members, Normalizer, build_head, head_forward
from ensemble.data import Paths, Split, load_embed, load_prep

# subset -> (work directory, last datastore shard index), as in slurm/submit_seeds.sh and ensemble/report.py
DOMAINS = {"Enron_Emails": ("/work/hdd/bcyi/eergun/silo-knn", 8),
           "cc-news": ("/work/nvme/bcyi/eergun/silo-knn-ccnews", 9),
           "Wikipedia_(en)": ("/work/hdd/bcyi/eergun/silo-knn-wiki", 31),
           "Github": ("/work/hdd/bcyi/eergun/silo-knn-github", 39)}
ARMS = ["fixed", "drozdov", "he", "dawin", "dawin_cov", "adaptive",
        "adaptive_dist", "adaptive_top3", "adaptive_ent", "adaptive_dist_ent", "nonlinear"]
SINGLE_RUN = ["fixed", "drozdov"]       # no randomness: seed 0 only
NO_STATS = ["fixed", "dawin"]           # nothing for the target mode to change
NORM_SAMPLE = 65536                     # ensemble/train.py's z-score sample size
LM_TOPK = 1024                          # ensemble/train.py's --lm_topk default (not stored in metrics.json)

def paths_for(subset):
    work, last_idx = DOMAINS[subset]
    return Paths(work, subset, last_idx)

def run_name(arm, seed):
    return arm + ("-seed%d" % seed if seed else "")

def load_head(paths, arm, seed, d_ctx):
    """The trained head of {paths.out}/{arm}[-seed{s}] on the CPU, and its metrics.json."""
    run_dir = os.path.join(paths.out, run_name(arm, seed))
    assert os.path.exists(os.path.join(run_dir, ".done")), "unfinished run: " + run_dir
    with open(os.path.join(run_dir, "metrics.json")) as f:
        metrics = json.load(f)
    assert metrics["arm"] == arm and not metrics["pct"], run_dir
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    assert not state["members"], "a run without PCT has no member parameters: " + run_dir
    head = build_head(arm, Normalizer(), metrics["lambda_init"], lm_topk=LM_TOPK, d_ctx=d_ctx)
    if arm == "drozdov":   # its buffers' sizes depend on the bucket count it chose
        head.edges, head.lambdas = state["head"]["edges"], state["head"]["lambdas"]
    else:
        head.load_state_dict(state["head"])
    head.eval()   # He et al.'s network has dropout
    return head, metrics

def fit_sample(cut, seed):
    """ensemble/train.py's z-score sample for this seed: the first draws of the run's RNG."""
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(cut, generator=g)[:NORM_SAMPLE].sort().values

@torch.no_grad()
def target_stats(paths, members, k, cut, seeds, need_he, batch_size=2048):
    """Per seed: the target's token-feature z-score statistics (Normalizer) and, if needed, He et al.'s
    input statistics, from that seed's sample of the target's val fit slice. Reads only the sampled rows."""
    h = load_embed(paths.embed("val"))
    vals = np.load(paths.cached("val", "knn_vals"), mmap_mode="r")
    scores = np.load(paths.cached("val", "knn_scores"), mmap_mode="r")
    ngram = {name: np.load(paths.cached("val", name), mmap_mode="r") for name in ["ngram_freq", "ngram_fert"]} if need_he else {}
    he_inputs = HeEtAl(members.embed_out.size(1)).cuda() if need_he else None
    out = {}
    for seed in seeds:
        idx = fit_sample(cut, seed).numpy()
        feats, x = [], []
        for s in range(0, len(idx), batch_size):
            i = idx[s:s + batch_size]
            batch = {"h": torch.from_numpy(np.array(h[i])).cuda(),
                     "knn_vals": torch.from_numpy(np.array(vals[i, :k])).cuda(),
                     "knn_scores": torch.from_numpy(np.array(scores[i, :k])).cuda()}
            for name, arr in ngram.items():
                batch[name] = torch.from_numpy(np.array(arr[i])).cuda()
            lm_logp, _, f = members(batch)
            feats.append(f)
            if need_he:
                x.append(he_inputs.inputs(lm_logp, f, batch))
        norm = Normalizer().cuda()
        norm.fit(torch.cat(feats))
        he_norm = None
        if need_he:
            he_norm = Normalizer(he_inputs.n_inputs).cuda()
            he_norm.fit(torch.cat(x))
        out[seed] = (norm, he_norm)
    return out

def target_distances(paths, tau, cut):
    """Drozdov et al.'s distance (-top-1 neighbor score / tau) on the whole target val fit slice, computed on
    the GPU as Members does (so the percentile edges match ensemble/train.py's bit for bit)."""
    top1 = np.array(np.load(paths.cached("val", "knn_scores"), mmap_mode="r")[:cut, 0])
    return (-(torch.from_numpy(top1).cuda() / tau)).cpu()

def drozdov_edges(d, buckets):
    edges = np.percentile(d.double().numpy(), [100.0 * i / buckets for i in range(1, buckets)])
    return torch.from_numpy(edges).to(d.dtype)

def main(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    tgt = paths_for(args.target)
    prep = load_prep(tgt)
    k, tau, cut = prep["fixed"]["k"], prep["fixed"]["temperature"], prep["cut"]
    embed_out = torch.load(tgt.embed_out)
    members = Members(embed_out, tau).cuda()
    d_ctx = embed_out.size(1)
    sources = args.sources or list(DOMAINS)
    need_target = "target" in args.modes
    need_he = "he" in args.arms

    # every (source, arm, seed, mode) head, built on the CPU
    jobs = []
    for src in sources:
        sp = paths_for(src)
        for arm in args.arms:
            for seed in ([0] if arm in SINGLE_RUN else args.seeds):
                head, metrics = load_head(sp, arm, seed, d_ctx)
                for mode in (["source"] if arm in NO_STATS else args.modes):
                    jobs.append({"source": src, "arm": arm, "seed": seed, "mode": mode,
                                 "run": run_name(arm, seed), "metrics": metrics,
                                 "head": copy.deepcopy(head) if mode == "target" else head})
    print ("target %s (k=%d, tau=%s, lambda=%s): %d heads from %s, modes %s; built in %ds" % (
        args.target, k, tau, prep["fixed"]["lambda"], len(jobs), sources, args.modes, time.time() - t0), flush=True)

    if need_target:
        stats = target_stats(tgt, members, k, cut, sorted({j["seed"] for j in jobs}), need_he)
        dist = target_distances(tgt, tau, cut) if "drozdov" in args.arms else None
        for j in jobs:
            if j["mode"] != "target":
                continue
            head, (norm, he_norm) = j["head"], stats[j["seed"]]
            if j["arm"] == "drozdov":
                head.edges = drozdov_edges(dist, len(head.lambdas))
            elif j["arm"] == "he":
                head.input_norm.load_state_dict(he_norm.state_dict())
            else:
                head.normalizer.load_state_dict(norm.state_dict())
        print ("target statistics fitted in %ds" % (time.time() - t0), flush=True)

    for j in jobs:
        j["head"] = j["head"].cuda()
        j["nll"] = torch.zeros((), dtype=torch.float64, device="cuda")
        j["w"] = torch.zeros((), dtype=torch.float64, device="cuda")
        j["has_w"] = False

    test = Split(tgt, "test", k, ngram=need_he)
    n = len(test)
    print ("loaded test (%d positions) in %ds" % (n, time.time() - t0), flush=True)
    with torch.no_grad():
        for b, start in enumerate(range(0, n, args.batch_size)):
            batch = test.batch(torch.arange(start, min(start + args.batch_size, n)), "cuda")
            lm_logp, knn_p, feats = members(batch)
            for j in jobs:
                t_logp, w = head_forward(j["head"], lm_logp, knn_p, feats, batch)
                j["nll"] -= t_logp.double().sum()
                if w is not None:
                    j["w"] += w.double().sum()
                    j["has_w"] = True
            if b % 100 == 0:
                print ("  %d / %d positions (%ds)" % (start, n, time.time() - t0), flush=True)

    records = []
    for j in jobs:
        nll = float(j["nll"]) / n
        rec = {"source": j["source"], "target": args.target, "arm": j["arm"], "seed": j["seed"], "mode": j["mode"],
               "run": j["run"], "n_tokens": n, "target_k": k, "target_tau": tau,
               "source_k": j["metrics"]["k"], "source_tau": j["metrics"]["tau"],
               "test": {"nll": nll, "ppl": float(np.exp(nll))}}
        if j["has_w"]:
            rec["test"]["mean_knn_weight"] = float(j["w"]) / n
        if j["source"] == args.target:
            rec["in_domain_ppl"] = j["metrics"]["test"]["ppl"]
            rel = rec["test"]["ppl"] / rec["in_domain_ppl"] - 1
            print ("diagonal check %-22s %-6s %.5f vs in-domain %.5f (%+.2e)" % (
                j["run"], j["mode"], rec["test"]["ppl"], rec["in_domain_ppl"], rel))
        records.append(rec)
    out = os.path.abspath(args.out)   # normalised: open() cannot resolve ".." through a directory that does not exist
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(records, f, indent=1)
    os.replace(tmp, out)
    print ("wrote %d records to %s in %ds" % (len(records), out, time.time() - t0))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, choices=list(DOMAINS))
    parser.add_argument("--sources", nargs="*", default=None, choices=list(DOMAINS), help="default: all four")
    parser.add_argument("--arms", nargs="+", default=[a for a in ARMS if a != "nonlinear"], choices=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--modes", nargs="+", default=["source", "target"], choices=["source", "target"])
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--out", required=True)
    main(parser.parse_args())
