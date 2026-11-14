"""Step 7c. Era prior: an item whose predicted era (step 2c) is far from the dates of the query's reviews ranks lower.

The rerankers and cross-encoders read only text, and a short or vague review set leaves many items possible. The
review dates still narrow it down: the reviews of one item lie close in time, and an item from another period is
unlikely. On the top_k shortlist of a previous stage, this adds

  -w * |median review year of the query - predicted era of the item|

to the standardized scores, with w chosen on the validation fold from a grid (ties go to the smaller weight). The era
comes from item text only and was cross-fitted by item in step 2c, so it carries no gold label of the item scored.
Writes scores_<run_name>_val/test.npy, which step 8 reads like any other stage, and a submission file.

Usage: python scripts/step7c_era_prior.py --scores cross_ens_electra_i256 --run_name era_ens_electra_i256
"""
import argparse

import numpy as np

from common import CACHE_DIR, OUTPUT_DIR, log_result, recall_curve, write_submission, TOP_K
from step6_ensemble import ranked_rows, standardized
from step7_cross_encoder import spread


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--scores', required=True, help='scores of the previous stage')
    parser.add_argument('--run_name', required=True)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--no_test', action='store_true', help='stop after validation')
    parser.add_argument('--output', help='submission file name (default <run_name>_submission.csv)')
    args = parser.parse_args()

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    era = np.load(CACHE_DIR / 'era_items.npy')
    query_year = np.median(np.load(CACHE_DIR / 'era_queries.npy'), axis=1)

    def stage(rows, part):
        scores = np.load(CACHE_DIR / f'scores_{args.scores}_{part}.npy')
        order = np.argsort(-scores, axis=1, kind='stable')[:, :args.top_k]
        items = np.take_along_axis(candidates[rows], order, axis=1)
        gap = np.abs(era[items] - query_year[rows, None])
        return order, items, standardized(np.take_along_axis(scores, order, axis=1)), gap

    val = np.flatnonzero(folds == 0)
    order, items, z, gap = stage(val, 'val')
    curve = {w: recall_curve(ranked_rows(z - w * gap, items), gold[val], ks=(10,))['R@10']
             for w in np.round(np.arange(0, 1.001, 0.05), 2)}
    weight = max(curve, key=curve.get)
    print('val R@10 by era weight:', ' '.join(f'{w:.2f}:{r:.4f}' for w, r in curve.items()), flush=True)
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', spread(z - weight * gap, order, candidates.shape[1]))
    log_result(args.run_name, {'R@10': curve[weight], 'without_era': curve[0.0], 'era_weight': float(weight),
                               'base': args.scores, 'top_k': args.top_k})
    if args.no_test:
        return

    test = np.arange(n_train, len(candidates))
    order, items, z, gap = stage(test, 'test')
    adjusted = z - weight * gap
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', spread(adjusted, order, candidates.shape[1]))
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / (args.output or f'{args.run_name}_submission.csv'), meta['query_ids'][test].tolist(),
                     catalog_ids[ranked_rows(adjusted, items)[:, :TOP_K]].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
