"""Ways of combining Pythia's next-token distribution with the kNN-LM's.

Ported from pos_lm_v2 (pos_lm/models/pw_ensemble.py; the learnable DAWIN from the pile-diverse-ensemble
worktree), specialised to one LM plus kNN:

- fixed: p = (1-lambda) p_LM + lambda p_kNN, the kNN-LM itself (also the head of the pct and knn_pct arms)
- lm_pct: p = p_LM alone (the kNN is ignored), for a PCT fitted on the LM by itself
- dawin: per-token mixture weights softmax_m(b_m - H_m / tau_m [+ c_m . covariates]), H_m = member entropy
- adaptive: per-token mixture weights from an MLP over the token features
- nonlinear: an MLP scores every token in (LM top-n union kNN support) from both members' log-probs and
  the token features; the mass left outside the union is spread in proportion to p_LM

Baselines from the kNN-LM literature (the paper's Table "kNN-LM Ensemble results"):

- drozdov: Drozdov et al. (2022), one lambda per percentile bucket of the closest neighbor's distance,
  each chosen from a 0.1 grid; fitted by search, not by gradient (Drozdov.fit)
- he: He et al. (2021)'s adaptive-retrieval network, which predicts the mixture weights from LM-side
  features only (context vector, n-gram frequency and fertility in the datastore, LM entropy and max prob)

Members (Members below) can each be recalibrated with a piecewise temperature (PCT, ensemble/temperature.py):
on the LM's logits, and on the kNN-LM's neighbor scores / tau before their softmax.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ensemble.temperature import MLP, TemperatureScaler

N_FEATURES = 5   # LM entropy, kNN entropy, top-3 neighbor scores / tau
# the adaptive linear ensemble and its ablations: arm -> indices of the token features its MLP sees
# (a neighbor score is minus the distance over tau, so "min. dist." is the top-1 score)
ADAPTIVE_FEATURES = {"adaptive": [0, 1, 2, 3, 4],      # entropies + top-3 min. distances
                     "adaptive_dist": [2],              # min. distance
                     "adaptive_top3": [2, 3, 4],        # top-3 min. distances
                     "adaptive_ent": [0, 1],            # LM and kNN entropies
                     "adaptive_dist_ent": [0, 1, 2]}    # entropies + min. distance
NGRAM_ORDERS = 4   # He et al.'s n-gram features use n = 1..4

def log1mexp(x):
    # log(1 - exp(x)) for x <= 0 (from pos_lm_v2's pos_lm/utils.py)
    return torch.where(x > -0.693, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))

def make_pct(pieces, lo, hi):
    """Piecewise temperature with `pieces` slopes, knots evenly spaced and frozen inside [lo, hi] (the
    best-transferring configuration in pos_lm_v2's results/pct_consistency_report.md); starts as the identity."""
    return TemperatureScaler(mode="absolute", pieces=pieces, init_temp="ones", init_thresholds="linspace",
                             threshold_min=lo, threshold_max=hi, fixed_thresholds=True)

def apply_pct(pct, x):
    # plotting=True only skips caching a copy of every batch for plots; no option used here depends on it
    return x if pct is None else pct(x, plotting=True)

class Members(nn.Module):
    """Full-vocabulary log-probs of the LM and the kNN-LM for a batch of evaluated positions."""

    def __init__(self, embed_out, tau, pct_lm=None, pct_knn=None):
        super().__init__()
        # (V, d), frozen; kept out of state_dict so checkpoints hold only the temperatures
        self.register_buffer("embed_out", embed_out.float(), persistent=False)
        self.tau = tau
        self.pct_lm, self.pct_knn = pct_lm, pct_knn

    @property
    def vocab_size(self):
        return self.embed_out.size(0)

    def forward(self, batch):
        logits = apply_pct(self.pct_lm, batch["h"].float() @ self.embed_out.t())
        lm_logp = torch.log_softmax(logits, dim=-1)                                  # (B, V)

        vals, scores = batch["knn_vals"].long(), batch["knn_scores"]                 # (B, k)
        s = apply_pct(self.pct_knn, scores / self.tau).masked_fill(vals < 0, float("-inf"))
        knn_w = torch.softmax(s, dim=-1)
        knn_p = lm_logp.new_zeros(lm_logp.shape).scatter_add(1, vals.clamp_min(0), knn_w)   # (B, V), sums to 1

        h_lm = -(lm_logp.exp() * lm_logp).sum(-1)
        h_knn = -(knn_p * knn_p.clamp_min(1e-30).log()).sum(-1)
        feats = torch.cat([h_lm.unsqueeze(1), h_knn.unsqueeze(1), scores[:, :3] / self.tau], dim=1)  # (B, 5)
        return lm_logp, knn_p, feats

def target_logps(lm_logp, knn_p, targets):
    lm_t = lm_logp.gather(1, targets.unsqueeze(1)).squeeze(1)
    # clamped rather than -inf when no neighbor has the target, so gradients stay finite
    knn_t = knn_p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-30).log()
    return lm_t, knn_t

def mix(log_weights, lm_t, knn_t):
    """log sum_m w_m p_m(target), with log_weights (B, 2) or (2,) over (LM, kNN)."""
    return torch.logsumexp(torch.log_softmax(log_weights, dim=-1) + torch.stack([lm_t, knn_t], dim=1), dim=1)

class Normalizer(nn.Module):
    """z-scores the token features with statistics of the fit slice (neighbor scores are in the hundreds)."""

    def __init__(self, n=N_FEATURES):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))

    def fit(self, feats):
        self.mean.copy_(feats.mean(0))
        self.std.copy_(feats.std(0).clamp_min(1e-6))

    def forward(self, feats):
        return (feats - self.mean) / self.std

class Fixed(nn.Module):

    def __init__(self, lambda_):
        super().__init__()
        lambda_ = min(max(lambda_, 1e-4), 1 - 1e-4)
        self.w = nn.Parameter(torch.tensor([0.0, float(torch.logit(torch.tensor(lambda_)))]))

    def forward(self, lm_logp, knn_p, feats, targets):
        return mix(self.w, *target_logps(lm_logp, knn_p, targets)), torch.softmax(self.w, -1)[1].expand(len(targets))

class LMOnly(nn.Module):
    """The LM's own distribution, ignoring the kNN (with Members.pct_lm: a PCT-calibrated LM alone)."""

    def forward(self, lm_logp, knn_p, feats, targets):
        return lm_logp.gather(1, targets.unsqueeze(1)).squeeze(1), None

class Dawin(nn.Module):
    """softmax_m(b_m - H_m / tau_m [+ c_m . z(top-1 score)]); b_0 and c_0 are pinned to 0 (softmax shift
    invariance). At initialisation (tau = 1, b = c = 0) this is plain DAWIN, softmax(-H)."""

    def __init__(self, normalizer, covariate=False):
        super().__init__()
        self.normalizer = normalizer
        self.log_tau = nn.Parameter(torch.zeros(2))
        self.bias = nn.Parameter(torch.zeros(1))
        self.cov = nn.Parameter(torch.zeros(1)) if covariate else None

    def forward(self, lm_logp, knn_p, feats, targets):
        w = -feats[:, :2] / self.log_tau.exp()
        w = w + torch.cat([self.bias.new_zeros(1), self.bias])
        if self.cov is not None:
            top1 = self.normalizer(feats)[:, 2:3]
            w = w + top1 * torch.cat([self.cov.new_zeros(1), self.cov]).unsqueeze(0)
        return mix(w, *target_logps(lm_logp, knn_p, targets)), torch.softmax(w, -1)[:, 1]

class Adaptive(nn.Module):
    """Mixture weights from an MLP over the z-scored token features. The output layer starts at zero
    weights with the fixed lambda as bias, so training starts from the kNN-LM. `features` picks which of
    the N_FEATURES token features the MLP sees (default all; see ADAPTIVE_FEATURES)."""

    def __init__(self, normalizer, lambda_, d_inner=256, n_layer=3, features=None):
        super().__init__()
        self.normalizer = normalizer
        self.features = list(range(N_FEATURES)) if features is None else list(features)   # not a buffer: keeps old checkpoints loadable
        self.mlp = MLP(len(self.features), 2, d_inner, n_layer, dropout=0.0)
        self.mlp.out_proj.weight.data.zero_()
        lambda_ = min(max(lambda_, 1e-4), 1 - 1e-4)
        self.mlp.out_proj.bias.data.copy_(torch.tensor([0.0, float(torch.logit(torch.tensor(lambda_)))]))

    def forward(self, lm_logp, knn_p, feats, targets):
        x = self.normalizer(feats)
        if len(self.features) != N_FEATURES:
            x = x[:, self.features]
        w = self.mlp(x)
        return mix(w, *target_logps(lm_logp, knn_p, targets)), torch.softmax(w, -1)[:, 1]

class Drozdov(nn.Module):
    """Drozdov et al. (2022), "You can't pick your neighbors, or can you?": positions are bucketed by
    percentile of the closest neighbor's distance, and each bucket gets its own lambda from {0, 0.1, ..., 1}.
    As in their rq/knnlm_func.py (validation_split): bucket edges and lambdas are fitted on one part of
    dev (here the fit slice) and the number of buckets, from {1, 2, 4, ..., 128}, is chosen on the other
    (the early-stopping slice). Distance is -(top-1 neighbor score), so bucket 0 holds the closest.
    Unlike their code, test positions are bucketed with the edges from the fit slice rather than with test's
    own percentiles; ensemble/train.py also records the latter (metrics["drozdov"])."""

    BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128]
    GRID = [i / 10 for i in range(11)]

    def __init__(self):
        super().__init__()
        self.register_buffer("edges", torch.zeros(0))                 # b - 1 interior percentile edges
        self.register_buffer("lambdas", torch.full((1,), 0.5))         # kNN weight per bucket

    @staticmethod
    def distance(feats):
        return -feats[:, 2]   # feats[:, 2] is the top-1 neighbor score / tau (higher = closer)

    def bucket(self, d):
        # edges[i-1] <= d < edges[i] -> i, as their find_bins (the last bucket also takes the maximum)
        return torch.bucketize(d, self.edges.to(device=d.device, dtype=d.dtype), right=True)

    @staticmethod
    def nll_grid(lm_t, knn_t):
        """(N, len(GRID)) per-position NLL of (1 - lambda) p_LM + lambda p_kNN for every lambda on the grid."""
        lam = torch.tensor(Drozdov.GRID, dtype=torch.float64)
        return -torch.logaddexp(torch.log1p(-lam) + lm_t.double().unsqueeze(1), torch.log(lam) + knn_t.double().unsqueeze(1))

    def fit(self, d_fit, lm_fit, knn_fit, d_es, lm_es, knn_es):
        """Fits edges and lambdas on the fit slice for every bucket count, keeps the count with the lowest
        early-stopping NLL; returns the per-count table. Inputs are 1-D CPU tensors."""
        m_fit, m_es = self.nll_grid(lm_fit, knn_fit), self.nll_grid(lm_es, knn_es)
        table, best = [], None
        for b in self.BUCKETS:
            edges = torch.from_numpy(np.percentile(d_fit.double().numpy(), [100.0 * i / b for i in range(1, b)])).to(d_fit.dtype)
            self.edges = edges
            bf = self.bucket(d_fit)
            sums = torch.zeros(b, len(self.GRID), dtype=torch.float64).index_add_(0, bf, m_fit)
            # the first minimum (smallest lambda) on ties, as their strict '<' over the ascending grid;
            # an empty bucket (only possible with tied distances) gets their default of 0.5
            idx = torch.where(torch.bincount(bf, minlength=b) > 0, sums.argmin(1), torch.tensor(self.GRID.index(0.5)))
            fit_nll = float(m_fit.gather(1, idx[bf].unsqueeze(1)).mean())
            es_nll = float(m_es.gather(1, idx[self.bucket(d_es)].unsqueeze(1)).mean())
            table.append({"buckets": b, "fit_ppl": float(np.exp(fit_nll)), "es_ppl": float(np.exp(es_nll))})
            if best is None or es_nll < best[0]:
                best = (es_nll, edges, torch.tensor([self.GRID[i] for i in idx.tolist()]))
        self.edges, self.lambdas = best[1], best[2]
        return table

    def forward(self, lm_logp, knn_p, feats, targets):
        lam = self.lambdas.to(feats.device)[self.bucket(self.distance(feats))]
        w = torch.stack([torch.log1p(-lam), torch.log(lam)], dim=1)   # log 0 = -inf is fine for lambda in {0, 1}
        return mix(w, *target_logps(lm_logp, knn_p, targets)), lam

class HeEtAl(nn.Module):
    """He, Neubig and Berg-Kirkpatrick (2021), "Efficient Nearest Neighbor Language Models", adaptive
    retrieval: an MLP predicts the (LM, kNN) mixture weights from features of the LM and the corpus only --
    no kNN-derived input. Follows the reimplementation used for the paper (pos_lm_v2's
    pos_lm/models/adaptive_retrieval.py with pod_scripts/train_ar.sh): inputs are the context vector (here
    the hidden state that is both the kNN query and the LM's softmax input), log n-gram frequency and log
    fertility of the context's last n tokens in the datastore (n = 1..4, zero counts clamped to 1e-6), the
    LM's entropy and its max probability; each scalar group is first mapped to d_ctx / 4 dims by a
    Linear-LeakyReLU-Linear net (--transform-scalars), then [context; projections] goes through
    in_proj + n_layer hidden layers of d_inner with ReLU and dropout, to 2 logits. Also as there, no
    retrieval-pruning penalty enters the loss. One difference: all inputs are z-scored with fit-slice
    statistics (input_norm), an affine change the first layers could absorb, for optimisation only."""

    def __init__(self, d_ctx, d_inner=128, n_layer=4, dropout=0.2):
        super().__init__()
        self.d_ctx = d_ctx
        self.groups = [("freq", NGRAM_ORDERS), ("fert", NGRAM_ORDERS), ("ent", 1), ("conf", 1)]
        self.input_norm = Normalizer(self.n_inputs)
        d_proj = d_ctx // len(self.groups)
        self.proj = nn.ModuleDict({name: nn.Sequential(nn.Linear(n, d_proj), nn.LeakyReLU(), nn.Linear(d_proj, d_proj))
                                   for name, n in self.groups})
        self.in_proj = nn.Linear(d_ctx + d_proj * len(self.groups), d_inner)
        self.layers = nn.ModuleList([nn.Linear(d_inner, d_inner) for _ in range(n_layer)])
        self.out_proj = nn.Linear(d_inner, 2)
        self.dropout = nn.Dropout(dropout)

    @property
    def n_inputs(self):
        return self.d_ctx + sum(n for _, n in self.groups)

    def inputs(self, lm_logp, feats, batch):
        """(B, n_inputs) raw inputs: context vector, log freq (n=1..4), log fert (n=1..4), LM entropy, LM max prob."""
        log_count = lambda x: x.float().clamp_min(1e-6).log()
        return torch.cat([batch["h"].float(), log_count(batch["ngram_freq"]), log_count(batch["ngram_fert"]),
                          feats[:, :1], lm_logp.max(-1).values.exp().unsqueeze(1)], dim=1)

    def forward(self, lm_logp, knn_p, feats, batch):
        x = self.input_norm(self.inputs(lm_logp, feats, batch))
        parts, start = [x[:, :self.d_ctx]], self.d_ctx
        for name, n in self.groups:
            parts.append(self.proj[name](x[:, start:start + n]))
            start += n
        z = F.relu(self.dropout(self.in_proj(torch.cat(parts, dim=1))))
        for layer in self.layers:
            z = F.relu(self.dropout(layer(z)))
        w = self.out_proj(z)
        return mix(w, *target_logps(lm_logp, knn_p, batch["targets"])), torch.softmax(w, -1)[:, 1]

class NonLinear(nn.Module):
    """Scores each token in the union of the LM's top-`lm_topk` tokens and the kNN support with an MLP,
    one MLP for kNN-supported tokens (input: LM log-prob, kNN log-prob, token features) and another for
    LM-only tokens (LM log-prob, token features) -- pos_lm_v2's `separate_groups`. A learnt score for the
    rest of the vocabulary, log p_LM(outside union) + bias, is normalised together with them, and that
    mass is spread over the outside tokens in proportion to p_LM, so the output is a full distribution."""

    def __init__(self, normalizer, lm_topk=1024, d_inner=256, n_layer=3):
        super().__init__()
        self.normalizer = normalizer
        self.lm_topk = lm_topk
        self.mlp_knn = MLP(2 + N_FEATURES, 1, d_inner, n_layer, dropout=0.0)
        self.mlp_lm = MLP(1 + N_FEATURES, 1, d_inner, n_layer, dropout=0.0)
        self.out_bias = nn.Parameter(torch.zeros(1))

    def candidates(self, lm_logp, knn_vals):
        """(B, C) candidate token ids, sorted, with `valid` marking the first copy of each real id."""
        cand = torch.cat([knn_vals.long(), lm_logp.topk(self.lm_topk, dim=-1).indices], dim=1)
        cand, _ = cand.sort(dim=1)
        valid = cand >= 0
        valid[:, 1:] &= cand[:, 1:] != cand[:, :-1]
        return cand, valid

    def forward(self, lm_logp, knn_p, feats, targets, knn_vals, return_full=False):
        cand, valid = self.candidates(lm_logp, knn_vals)
        safe = cand.clamp_min(0)
        lm_c = lm_logp.gather(1, safe)                                     # (B, C)
        kp = knn_p.gather(1, safe)
        in_knn = (kp > 0) & valid
        knn_c = torch.where(in_knn, kp.clamp_min(1e-30).log(), torch.full_like(kp, -100.0))

        tok = self.normalizer(feats).unsqueeze(1).expand(-1, cand.size(1), -1)
        s_knn = self.mlp_knn(torch.cat([lm_c.unsqueeze(-1), knn_c.unsqueeze(-1), tok], dim=-1)).squeeze(-1)
        s_lm = self.mlp_lm(torch.cat([lm_c.unsqueeze(-1), tok], dim=-1)).squeeze(-1)
        s = torch.where(in_knn, s_knn, s_lm).masked_fill(~valid, float("-inf"))

        lm_p_in = torch.logsumexp(lm_c.masked_fill(~valid, float("-inf")), dim=1).clamp_max(-1e-7)
        lm_p_out = log1mexp(lm_p_in)                                       # log p_LM(outside union)
        logp = torch.log_softmax(torch.cat([s, (lm_p_out + self.out_bias).unsqueeze(1)], dim=1), dim=1)
        out_logp = logp[:, -1]

        hit = (cand == targets.unsqueeze(1)) & valid
        in_union = hit.any(1)
        t_in = logp.gather(1, hit.float().argmax(1, keepdim=True)).squeeze(1)
        lm_t = lm_logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        t_logp = torch.where(in_union, t_in, lm_t - lm_p_out + out_logp)
        if not return_full:
            return t_logp, None
        full = lm_logp - lm_p_out.unsqueeze(1) + out_logp.unsqueeze(1)
        rows, cols = valid.nonzero(as_tuple=True)   # valid ids are unique within a row
        full[rows, cand[rows, cols]] = logp[rows, cols]
        return t_logp, full

def build_head(arm, normalizer, lambda_, lm_topk=1024, d_ctx=None):
    if arm == "drozdov":
        return Drozdov()
    if arm == "he":
        return HeEtAl(d_ctx)
    if arm in ["fixed", "pct", "knn_pct"]:
        return Fixed(lambda_)
    if arm == "lm_pct":
        return LMOnly()
    if arm == "dawin":
        return Dawin(normalizer)
    if arm == "dawin_cov":
        return Dawin(normalizer, covariate=True)
    if arm in ADAPTIVE_FEATURES:
        return Adaptive(normalizer, lambda_, features=ADAPTIVE_FEATURES[arm])
    if arm == "nonlinear":
        return NonLinear(normalizer, lm_topk=lm_topk)
    raise ValueError(arm)

def head_forward(head, lm_logp, knn_p, feats, batch):
    """(target log-prob, per-token kNN weight or None) for any head."""
    if isinstance(head, NonLinear):
        return head(lm_logp, knn_p, feats, batch["targets"], batch["knn_vals"])
    if isinstance(head, HeEtAl):
        return head(lm_logp, knn_p, feats, batch)
    return head(lm_logp, knn_p, feats, batch["targets"])
