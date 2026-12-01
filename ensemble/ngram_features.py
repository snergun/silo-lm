"""He et al. (2021)'s corpus features for ensemble/train.py --arm he: for every val/test position, the
datastore count of the context's last n tokens (frequency) and the number of distinct tokens that follow
them in the datastore (fertility), n = 1..4.

As pos_lm_v2's scripts/cache_freq.py and cache_fert.py, but counted with sorted packed keys instead of
Python dicts. Both sides are main.py's flattened target streams with the pad (= EOS) tokens removed: the
datastore's targets (the same shards as the datastore, so Wikipedia's partial one) and the cached val/test
targets, so the context of position i is targets[i-n:i]. Positions with fewer than n preceding targets get
count 0 (pos_lm_v2 pads with EOS instead). Writes {cache}/{split}_ngram_freq.npy and
{split}_ngram_fert.npy, int64 (n_positions, 4) with column j for n = j + 1, then ngram.done.

Inside a job (a few GB of RAM per 100M datastore tokens):
    PYTHONPATH=$REPO python3 -m ensemble.ngram_features --work $WORK --subset Enron_Emails --last_idx 8
"""
import argparse
import os
import time

import numpy as np

from ensemble.combiners import NGRAM_ORDERS
from ensemble.data import Paths

BITS = 16   # Pythia's vocabulary (50k) fits in 16 bits, so a 4-gram packs into one uint64
NONE = np.uint64(0xFFFF)   # in the lowest field of a key that cannot occur (no token id is 0xFFFF)

def pack(tokens, n, ends):
    """uint64 key of tokens[end-n+1 .. end] for each end (all ends >= n - 1)."""
    key = np.zeros(len(ends), dtype=np.uint64)
    for j in range(n):
        key |= tokens[ends - j].astype(np.uint64) << np.uint64(BITS * j)
    return key

def context_keys(tokens, n):
    """Key of the n tokens before each position; NONE where there are fewer than n."""
    key = np.full(len(tokens), NONE, dtype=np.uint64)
    pos = np.arange(n, len(tokens))
    key[pos] = pack(tokens, n, pos - 1)
    return key

def lookup(uniq, counts, keys):
    pos = np.minimum(np.searchsorted(uniq, keys), len(uniq) - 1)
    return np.where(uniq[pos] == keys, counts[pos], 0)

def main(args):
    paths = Paths(args.work, args.subset, args.last_idx, n=args.n)
    t0 = time.time()
    train = np.concatenate([np.load(p) for p in paths.dstore_target_paths]).astype(np.int64)
    assert train.min() >= 0 and train.max() < 0xFFFF, (train.min(), train.max())
    evals = {split: np.load(paths.cached(split, "targets")).astype(np.int64) for split in ["val", "test"]}
    print ("datastore: %d tokens (%d shards); val %d, test %d positions; loaded in %ds" % (
        len(train), len(paths.dstore_target_paths), len(evals["val"]), len(evals["test"]), time.time() - t0), flush=True)

    out = {split: {name: np.zeros((len(t), NGRAM_ORDERS), dtype=np.int64) for name in ["freq", "fert"]}
           for split, t in evals.items()}
    for n in range(1, NGRAM_ORDERS + 1):
        ends = np.arange(n - 1, len(train))
        key = pack(train, n, ends)
        uniq, freq = np.unique(key, return_counts=True)
        # fertility: distinct (n-gram, next token) pairs per n-gram, over n-grams that have a next token
        k, nxt = key[:-1], train[ends[:-1] + 1]
        order = np.lexsort((nxt, k))
        k, nxt = k[order], nxt[order]
        first = np.ones(len(k), dtype=bool)
        first[1:] = (k[1:] != k[:-1]) | (nxt[1:] != nxt[:-1])
        uniq_f, fert = np.unique(k[first], return_counts=True)
        del key, k, nxt, order, first
        for split, tokens in evals.items():
            q = context_keys(tokens, n)
            out[split]["freq"][:, n - 1] = lookup(uniq, freq, q)
            out[split]["fert"][:, n - 1] = lookup(uniq_f, fert, q)
            print ("  n=%d %s: %.1f%% of contexts seen in the datastore; median freq %d, median fert %d" % (
                n, split, 100 * (out[split]["freq"][:, n - 1] > 0).mean(), np.median(out[split]["freq"][:, n - 1]),
                np.median(out[split]["fert"][:, n - 1])), flush=True)
        print ("n=%d: %d distinct n-grams (%ds)" % (n, len(uniq), time.time() - t0), flush=True)

    for split in out:
        freq, fert = out[split]["freq"], out[split]["fert"]
        assert (fert <= freq).all(), "an n-gram has at most as many distinct successors as occurrences"
        for name, x in out[split].items():
            np.save(paths.cached(split, "ngram_" + name), x)
    open(paths.ngram_done, "w").close()
    print ("wrote %s (%ds)" % (paths.ngram_done, time.time() - t0))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--last_idx", type=int, required=True)
    parser.add_argument("--n", type=int, default=10)
    main(parser.parse_args())
