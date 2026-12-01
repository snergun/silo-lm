"""Synthetic checks for ensemble/combiners.py: every head's output is a normalised distribution over the
vocabulary, gradients are finite, and the degenerate cases reduce to the members.

    PYTHONPATH=$REPO python3 -m ensemble.test_combiners
"""
import torch
import torch.nn as nn

from ensemble.combiners import N_FEATURES, NGRAM_ORDERS, Drozdov, Members, Normalizer, build_head, head_forward, make_pct

V, D, B, K = 60, 8, 5, 6

def make_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    vals = torch.randint(0, V, (B, K), generator=g, dtype=torch.int32)
    vals[0, :3] = 7          # repeated neighbor values
    vals[1, -1] = -1         # a missing neighbor
    scores = -torch.rand(B, K, generator=g).sort(dim=1, descending=True).values * 200
    freq = torch.randint(0, 50, (B, NGRAM_ORDERS), generator=g)
    freq[2] = 0              # an unseen context
    return {"h": torch.randn(B, D, generator=g).half(), "knn_vals": vals, "knn_scores": scores,
            "targets": torch.randint(0, V, (B,), generator=g),
            "ngram_freq": freq, "ngram_fert": torch.minimum(freq, torch.randint(0, 10, (B, NGRAM_ORDERS), generator=g))}

def all_targets(batch):
    """The batch repeated once per vocabulary entry as target: row v * B + b scores target v at position b."""
    return {key: (torch.arange(V).repeat_interleave(B) if key == "targets" else x.repeat(V, *[1] * (x.dim() - 1)))
            for key, x in batch.items()}

def check(members, arm, lambda_=0.3):
    batch = make_batch()
    normalizer = Normalizer()
    normalizer.fit(members(make_batch(1))[2])
    head = build_head(arm, normalizer, lambda_, lm_topk=10, d_ctx=D)
    for p in head.parameters():   # move off the initialisation so every term is exercised
        p.data.add_(0.1 * torch.randn_like(p))
    if arm == "he":
        b1 = make_batch(1)
        lm_logp, _, feats = members(b1)
        head.input_norm.fit(head.inputs(lm_logp, feats, b1))
        head.eval()   # no dropout, so the per-target rows below see the same weights
    if arm == "drozdov":   # three buckets, including both ends of the grid
        head.edges = torch.tensor([0.6, 0.8]) * -members(batch)[2][:, 2].min()
        head.lambdas = torch.tensor([1.0, 0.3, 0.0])

    rep = all_targets(batch)
    t_logp, _ = head_forward(head, *members(rep), rep)
    total = t_logp.view(V, B).exp().sum(0)
    assert torch.allclose(total, torch.ones(B), atol=1e-4), (arm, total)

    if arm == "nonlinear":
        lm_logp, knn_p, feats = members(batch)
        t, full = head(lm_logp, knn_p, feats, batch["targets"], batch["knn_vals"], return_full=True)
        assert torch.allclose(full.exp().sum(1), torch.ones(B), atol=1e-4)
        assert torch.allclose(full.gather(1, batch["targets"].unsqueeze(1)).squeeze(1), t, atol=1e-5)

    loss = -head_forward(head, *members(batch), batch)[0].mean()
    if loss.requires_grad:   # drozdov has no parameters; without PCT nothing here is trainable
        loss.backward()
    for name, p in list(head.named_parameters()) + list(members.named_parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), (arm, name)
    print ("ok: %s%s" % (arm, " +pct" if members.pct_lm is not None else ""))

def check_drozdov_fit():
    """Synthetic data where the kNN is reliable only when the closest neighbor is near: the fit must pick
    more than one bucket, give the near buckets a high lambda and the far ones a low one, and every
    chosen lambda must be on the grid."""
    g = torch.Generator().manual_seed(0)
    n = 20000
    d = torch.rand(n, generator=g)
    near = d < 0.3
    lm_t = torch.full((n,), -3.0, dtype=torch.float64)
    knn_t = torch.where(near, torch.full((n,), -0.2), torch.full((n,), -12.0)).double()
    head = Drozdov()
    table = head.fit(d[:15000], lm_t[:15000], knn_t[:15000], d[15000:], lm_t[15000:], knn_t[15000:])
    assert len(table) == len(Drozdov.BUCKETS) and len(head.lambdas) > 1, (table, head.lambdas)
    assert all(round(l, 1) in Drozdov.GRID for l in head.lambdas.tolist())
    assert head.lambdas[0] >= 0.8 and head.lambdas[-1] <= 0.1, head.lambdas
    single = next(r for r in table if r["buckets"] == 1)["es_ppl"]
    assert min(r["es_ppl"] for r in table) < single - 1.0, table   # the buckets must actually help here
    # forward, given feats whose top-1 score is -d, reproduces the fitted mixture
    feats = torch.zeros(n, 5)
    feats[:, 2] = -d
    lam = head.lambdas[head.bucket(d)].double()
    expected = torch.logaddexp(torch.log1p(-lam) + lm_t, torch.log(lam) + knn_t)
    lm_logp = torch.full((n, 2), -50.0)
    lm_logp[:, 0] = lm_t.float()
    knn_p = torch.zeros(n, 2)
    knn_p[:, 0] = knn_t.exp().float()
    t, _ = head(lm_logp, knn_p, feats, torch.zeros(n, dtype=torch.long))
    assert torch.allclose(t.double(), expected, atol=1e-4)
    print ("ok: drozdov fit (%d buckets, lambdas %s)" % (len(head.lambdas), head.lambdas.tolist()))

def main():
    torch.manual_seed(0)
    embed_out = torch.randn(V, D)
    members = Members(embed_out, tau=40.0)

    batch = make_batch()
    lm_logp, knn_p, _ = members(batch)
    assert torch.allclose(knn_p.sum(1), torch.ones(B), atol=1e-5)
    assert (knn_p[1].nonzero().squeeze(1) == batch["knn_vals"][1, :-1].long().unique()).all()

    # the fixed head is (1 - lambda) p_LM + lambda p_kNN
    fixed = build_head("fixed", Normalizer(), 0.25)
    t, _ = head_forward(fixed, lm_logp, knn_p, None, batch)
    tgt = batch["targets"].unsqueeze(1)
    expected = (0.75 * lm_logp.gather(1, tgt).exp() + 0.25 * knn_p.gather(1, tgt)).log().squeeze(1)
    assert torch.allclose(t, expected, atol=1e-5)

    for arm in ["fixed", "dawin", "dawin_cov", "adaptive", "nonlinear", "he", "drozdov",
                "adaptive_dist", "adaptive_top3", "adaptive_ent", "adaptive_dist_ent"]:
        check(members, arm)
    # an ablation sees only its features: changing the others leaves its weights unchanged
    torch.manual_seed(0)
    norm = Normalizer()
    norm.fit(torch.randn(64, N_FEATURES))
    head = build_head("adaptive_ent", norm, 0.3)
    nn.init.normal_(head.mlp.out_proj.weight)
    feats = torch.randn(B, N_FEATURES)
    other = feats.clone()
    other[:, 2:] = torch.randn(B, N_FEATURES - 2)
    assert torch.allclose(head(lm_logp, knn_p, feats, batch["targets"])[1], head(lm_logp, knn_p, other, batch["targets"])[1])
    assert not torch.allclose(head(lm_logp, knn_p, feats, batch["targets"])[1],
                              head(lm_logp, knn_p, feats + 1, batch["targets"])[1])
    check_drozdov_fit()

    # PCT starts as the identity, and stays a valid distribution once its slopes move
    pct_members = Members(embed_out, tau=40.0, pct_lm=make_pct(20, -5.0, 5.0), pct_knn=make_pct(10, -5.0, 0.0))
    a, b = members(batch), pct_members(batch)
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a, b))
    for p in pct_members.parameters():
        if p.requires_grad:   # the slopes; the knots are frozen
            p.data.mul_(1 + 0.3 * torch.rand_like(p))
    for arm in ["pct", "adaptive", "nonlinear", "he", "drozdov"]:
        check(pct_members, arm)
    print ("all checks passed")

if __name__ == "__main__":
    main()
