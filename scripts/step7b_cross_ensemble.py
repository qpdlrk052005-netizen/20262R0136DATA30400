"""Step 7b (optional). Blends several cross-encoders that rescored the same shortlist.

Every run listed must come from step 7 with the same --base and --top_k, so that all of them scored the same top
candidates of the base. Their standardized scores are added to the standardized base scores with weights chosen on the
validation fold (a grid with step 0.1; the weights sum to at most 1 and the base keeps the rest). The test scores get
the same per-query standardization and the same weights. Writes scores_<run_name>_val/test.npy, which step 8 reads like
any other stage, and a submission file. No model is run, so this takes seconds.

Usage: python scripts/step7b_cross_ensemble.py --runs cross_electra_64 cross_l12_64 --run_name cross_ens_l12
"""
import argparse
import itertools

import numpy as np

from common import CACHE_DIR, OUTPUT_DIR, TOP_K, log_result, recall_curve, write_submission
from step6_ensemble import ranked_rows, standardized
from step7_cross_encoder import spread


def stage(base, runs, top_k, candidates, rows, part):
    """Shortlist of the base and the standardized scores [base, run 1, ...] on it, for 'val' or 'test'."""
    base_scores = np.load(CACHE_DIR / f'scores_{base}_{part}.npy')
    order = np.argsort(-base_scores, axis=1, kind='stable')[:, :top_k]
    scores = [standardized(np.take_along_axis(base_scores, order, axis=1))]
    for run in runs:
        raw = np.load(CACHE_DIR / f'scores_{run}_raw_{part}.npy')
        if raw.shape != order.shape:
            raise SystemExit(f'{run} scored {raw.shape} candidates, but the top {top_k} of {base} are {order.shape}')
        scores.append(standardized(raw))   # raw_val is already standardized; doing it again changes nothing
    return order, np.take_along_axis(candidates[rows], order, axis=1), scores


def combine(scores, weights):
    return (1 - sum(weights)) * scores[0] + sum(w * s for w, s in zip(weights, scores[1:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--base', default='blend_best', help='the --base the runs were blended on in step 7')
    parser.add_argument('--runs', nargs='+', required=True, help='step 7 runs to blend')
    parser.add_argument('--run_name', required=True)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--no_test', action='store_true', help='stop after validation')
    parser.add_argument('--output', help='submission file name (default <run_name>_submission.csv)')
    args = parser.parse_args()

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    val = np.flatnonzero(folds == 0)

    order, items, scores = stage(args.base, args.runs, args.top_k, candidates, val, 'val')
    grid = [w for w in itertools.product(np.round(np.arange(0, 1.01, 0.1), 1), repeat=len(args.runs)) if sum(w) <= 1 + 1e-9]
    best_recall, best = -1.0, None
    for weights in grid:
        recall = recall_curve(ranked_rows(combine(scores, weights), items), gold[val], ks=(10,))['R@10']
        if recall > best_recall:
            best_recall, best = recall, weights
    blended = combine(scores, best)
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', spread(blended, order, candidates.shape[1]))
    log_result(args.run_name, {**recall_curve(ranked_rows(blended, items), gold[val], ks=(1, 5, 10, 50)), 'base': args.base,
                               'top_k': args.top_k, 'weights': {run: float(w) for run, w in zip(args.runs, best)},
                               'combinations_tried': len(grid)})
    if args.no_test:
        return

    test = np.arange(n_train, len(candidates))
    order, items, scores = stage(args.base, args.runs, args.top_k, candidates, test, 'test')
    blended = combine(scores, best)
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', spread(blended, order, candidates.shape[1]))
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / (args.output or f'{args.run_name}_submission.csv'), meta['query_ids'][test].tolist(),
                     catalog_ids[ranked_rows(blended, items)[:, :TOP_K]].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
