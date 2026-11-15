"""Step 7d. Date memory: real review dates for candidates that already have training reviews.

Each training query's gold item comes with the dates of its five training reviews, and training gold items can also
be correct answers for test queries (the TA confirmed this, and about 40% of test gold items are training gold items,
estimated without labels). For such a candidate the era no longer has to be predicted from item text (step 2c, mean
error 1.76 years): the median date of its training reviews is known. On the top_k shortlist of a previous stage, a
candidate with training reviews gets

  -w * (|median review year of the query - median year of the item's training reviews| - c)

added to its standardized score; other candidates are unchanged.

Fold 0 cannot measure this directly: fold 0 gold items are never the gold item of another training query, so on fold 0
the memory only ever covers wrong items. w and c are therefore chosen by simulation: the five review dates of each
fold 0 query are split, two become the gold item's training reviews and three the query (noisier than five against
five at test time), and the result is weighted as test is: --share of queries with a gold item that has training
reviews, the rest without. Only dates are used, no review text, and no gold label of a test query.

Writes scores_<run_name>_val/test.npy for step 8 (val: fold 0 as it is, gold without memory) and a submission file.
Usage: python scripts/step7d_date_memory.py --scores era_ens_electra_i256 --run_name date_ens_electra_i256
"""
import argparse

import numpy as np

from common import CACHE_DIR, OUTPUT_DIR, TOP_K, log_result, recall_curve, write_submission
from step6_ensemble import ranked_rows, standardized
from step7_cross_encoder import spread

WEIGHTS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
OFFSETS = (0.0, 0.5, 1.0, 1.5, 2.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--scores', required=True, help='scores of the previous stage')
    parser.add_argument('--run_name', required=True)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--share', type=float, default=0.4, help='share of test queries whose gold item has training reviews')
    parser.add_argument('--splits', type=int, default=3, help='random date splits averaged in the simulation')
    parser.add_argument('--no_test', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    years = np.load(CACHE_DIR / 'era_queries.npy')                  # the five review years of every query (step 2c)
    owner = np.full(len(meta['catalog_ids']), -1)
    owner[gold] = np.arange(n_train)                               # the training query whose gold item it is
    memory_year = np.median(years[:n_train], axis=1)

    def stage(rows, part):
        scores = np.load(CACHE_DIR / f'scores_{args.scores}_{part}.npy')
        order = np.argsort(-scores, axis=1, kind='stable')[:, :args.top_k]
        items = np.take_along_axis(candidates[rows], order, axis=1)
        return order, items, standardized(np.take_along_axis(scores, order, axis=1))

    val = np.flatnonzero(folds == 0)
    order, items, z = stage(val, 'val')
    g = gold[val]
    is_gold = items == g[:, None]
    others = (owner[items] >= 0) & ~is_gold                         # wrong candidates with training reviews
    mem = np.where(others, memory_year[np.maximum(owner[items], 0)], np.nan)

    def recall(adjusted):
        return recall_curve(ranked_rows(adjusted, items), g, ks=(10,))['R@10']

    grid = {}
    for split in range(args.splits):
        perm = np.argsort(np.random.default_rng(split).random((len(val), 5)), axis=1)
        q_year = np.median(np.take_along_axis(years[val], perm[:, 2:], axis=1), axis=1)
        g_year = np.median(np.take_along_axis(years[val], perm[:, :2], axis=1), axis=1)
        gap_others = np.nan_to_num(np.abs(q_year[:, None] - mem))
        gap_gold = np.abs(q_year - g_year)[:, None]
        for w in WEIGHTS:
            for c in OFFSETS:
                penalty = np.where(others, w * (gap_others - c), 0.0)
                with_memory = recall(z - penalty - np.where(is_gold, w * (gap_gold - c), 0.0))
                without = recall(z - penalty)
                grid.setdefault((w, c), []).append((with_memory, without))
    expected = {k: np.mean([args.share * a + (1 - args.share) * b for a, b in v]) for k, v in grid.items()}
    w, c = max(expected, key=expected.get)
    with_memory, without = np.mean(grid[w, c], axis=0)
    base = recall(z)

    q_year = np.median(years[val], axis=1)                          # fold 0 as it is: the gold item has no memory
    adjusted = z - np.where(others, w * (np.nan_to_num(np.abs(q_year[:, None] - mem)) - c), 0.0)
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', spread(adjusted, order, candidates.shape[1]))
    log_result(args.run_name, {'R@10': round(float(args.share * with_memory + (1 - args.share) * without), 4),
                               'R@10_gold_with_memory': round(float(with_memory), 4),
                               'R@10_gold_without_memory': round(float(without), 4), 'R@10_fold0_as_is': recall(adjusted),
                               'without_date_memory': base, 'weight': w, 'offset': c, 'share': args.share,
                               'base': args.scores, 'top_k': args.top_k})
    if args.no_test:
        return

    test = np.arange(n_train, len(candidates))
    order, items, z = stage(test, 'test')
    has = owner[items] >= 0                                         # every training gold item may be a test answer
    gap = np.abs(np.median(years[test], axis=1)[:, None] - memory_year[np.maximum(owner[items], 0)])
    adjusted = z - np.where(has, w * (gap - c), 0.0)
    print(f'test: {has.mean():.3f} of shortlisted candidates have training reviews; top-1 changed for '
          f'{np.mean(ranked_rows(adjusted, items)[:, 0] != ranked_rows(z, items)[:, 0]):.3f} of queries')
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', spread(adjusted, order, candidates.shape[1]))
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / (args.output or f'{args.run_name}_submission.csv'), meta['query_ids'][test].tolist(),
                     catalog_ids[ranked_rows(adjusted, items)[:, :TOP_K]].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
