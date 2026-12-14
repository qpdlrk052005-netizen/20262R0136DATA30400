"""Step 8. Matching: queries compete for items.

All 20,000 training queries have different gold items, and the test queries are assumed to be built the same way.
When one review set fits an item very well, that item is then a worse answer for every other review set. The rerankers
score each query on its own and cannot see this, so sum-product belief propagation runs on the query-item graph, where
each query owns one item and each item is owned by at most one query:

  a(q -> i) = w(q, i) / sum_{j != i} w(q, j) b(j -> q)    odds that q claims i, given its other options
  b(i -> q) = 1 / (1 + sum_{q' != q} a(q' -> i))          chance that no other query owns i

with w = exp(score / tau). The final score of (q, i) is log w(q, i) + log b(i -> q).

Messages only use model scores of the queries being ranked, never a gold label, and every catalog item stays available.
Temperature tau is the one fitted value: it calibrates the scores by minimizing the log loss of the gold item.

Fold 0 alone gives each query 4,000 rivals at most, far fewer than the 19,858 test queries, so it understates the gain.
--simulate therefore also matches all 20,000 training queries, using the cross-fitted scores of step 4. That has the
density of the test set; gold labels only measure the result.

Usage: python scripts/step8_matching.py --name best --scores cross_electra_64 --simulate network_best
"""
import argparse

import numpy as np

from common import CACHE_DIR, OUTPUT_DIR, TOP_K, log_result, recall_curve, write_submission
from step6_ensemble import ranked_rows


def shortlist(scores, candidates, top_k):
    """The top_k scores of each query and their catalog rows."""
    order = np.argsort(-scores, axis=1, kind='stable')[:, :top_k]
    return np.take_along_axis(scores, order, axis=1).astype(np.float64), np.take_along_axis(candidates, order, axis=1)


def temperature(scores, items, gold):
    """Calibration over the queries whose gold item is in the list."""
    hits = items == gold[:, None]
    answerable = hits.any(axis=1)
    scores, positions = scores[answerable], hits[answerable].argmax(axis=1)

    def log_loss(tau):
        x = scores / tau
        x = x - x.max(axis=1, keepdims=True)
        return (np.log(np.exp(x).sum(axis=1)) - x[np.arange(len(x)), positions]).mean()

    return float(min(np.geomspace(0.1, 10, 47), key=log_loss))


def matched(scores, items, n_items, tau, rounds, damping=0.5):
    """Belief propagation over [n_queries, K] scores. Without damping the messages oscillate."""
    base = scores / tau
    log_free = np.zeros_like(base)
    for _ in range(rounds):
        logits = base + log_free
        top = logits.max(axis=1, keepdims=True)
        weights = np.exp(logits - top)
        odds = np.exp(base - top) / np.maximum(weights.sum(axis=1, keepdims=True) - weights, 1e-30)
        rivals = np.bincount(items.ravel(), weights=odds.ravel(), minlength=n_items)[items] - odds
        log_free = damping * log_free - (1 - damping) * np.log1p(np.maximum(rivals, 0))
    return base + log_free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--scores', default='cross_electra_64', help='scores of the previous stage')
    parser.add_argument('--top_k', type=int, default=50, help='candidates per query in the graph')
    parser.add_argument('--rounds', type=int, default=32)
    parser.add_argument('--simulate', help='run with cross-fitted scores from step 4, to measure the test-like gain')
    parser.add_argument('--output', default='2025150422_final.csv')
    parser.add_argument('--temperature', type=float,
                        help='use this temperature instead of fitting it on fold 0 (the fitted value matches the fold 0 scores, which can be less spread than the test scores)')
    args = parser.parse_args()

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    catalog_ids = meta['catalog_ids']
    n_items = len(catalog_ids)
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')

    def recall(scores, items, rows):
        return recall_curve(ranked_rows(scores, items), gold[rows], ks=(10,))['R@10']

    val = np.flatnonzero(folds == 0)
    scores, items = shortlist(np.load(CACHE_DIR / f'scores_{args.scores}_val.npy'), candidates[val], args.top_k)
    tau = args.temperature if args.temperature else temperature(scores, items, gold[val])
    metrics = {'temperature': round(tau, 3), 'top_k': args.top_k, 'rounds': args.rounds, 'fold0_before': recall(scores, items, val),
               'fold0_after': recall(matched(scores, items, n_items, tau, args.rounds), items, val)}
    if args.simulate:
        train = np.arange(n_train)
        scores, items = shortlist(np.load(CACHE_DIR / f'scores_{args.simulate}_oof.npy'), candidates[train], args.top_k)
        adjusted = matched(scores, items, n_items, temperature(scores, items, gold), args.rounds)
        metrics.update({'simulation_before': recall(scores, items, train), 'simulation_after': recall(adjusted, items, train)})
    log_result(f'matching_{args.scores}', metrics)

    scores, items = shortlist(np.load(CACHE_DIR / f'scores_{args.scores}_test.npy'), candidates[n_train:], args.top_k)
    ranked = ranked_rows(matched(scores, items, n_items, tau, args.rounds), items)[:, :TOP_K]
    write_submission(OUTPUT_DIR / args.output, meta['query_ids'][n_train:].tolist(), catalog_ids[ranked].tolist(),
                     catalog_ids.tolist())


if __name__ == '__main__':
    main()
