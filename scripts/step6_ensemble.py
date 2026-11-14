"""Step 6. Blends the reranker scores with a weight chosen by Recall@10 on the validation fold.

Scores are standardized within each query first, because the two models use different scales.

Usage:
  python scripts/step6_ensemble.py --name best --models lightgbm_best network_best --run_name blend_best
  python scripts/step6_ensemble.py --name best --models lightgbm_best network_best --exclude_train_items --output excluded.csv  # opt-in experiment
"""
import argparse

import numpy as np

from common import CACHE_DIR, OUTPUT_DIR, TOP_K, log_result, recall_curve, write_submission


def standardized(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-6)


def ranked_rows(scores, candidates):
    return np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind='stable'), axis=1)


def drop_excluded(ranked, excluded):
    """First TOP_K ranked rows that are not excluded."""
    allowed = ~np.isin(ranked, excluded)
    return np.take_along_axis(ranked, np.argsort(~allowed, axis=1, kind='stable'), axis=1)[:, :TOP_K]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--models', nargs=2, default=['lightgbm_best', 'network_best'])
    parser.add_argument('--run_name', default='blend_best')
    parser.add_argument('--exclude_train_items', action='store_true',
                        help='never predict items that are gold for a training query; off by default because the '
                             'task asks for items from the full catalog')
    parser.add_argument('--output', default='blend_best_submission.csv')
    args = parser.parse_args()

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    val = np.flatnonzero(folds == 0)
    first, second = (standardized(np.load(CACHE_DIR / f'scores_{m}_val.npy')) for m in args.models)

    best_recall, best_weight = -1.0, 0.0
    for weight in np.arange(0.0, 1.01, 0.1):
        recall = recall_curve(ranked_rows((1 - weight) * first + weight * second, candidates[val]), gold[val], ks=(10,))['R@10']
        print(f'weight of {args.models[1]} {weight:.1f}: val R@10 {recall}', flush=True)
        if recall > best_recall:
            best_recall, best_weight = recall, float(weight)

    blended = (1 - best_weight) * first + best_weight * second
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', blended)
    ranked = ranked_rows(blended, candidates[val])
    log_result(args.run_name, {**recall_curve(ranked, gold[val], ks=(1, 5, 10, 50, 100)), 'weight': round(best_weight, 1),
                               'R@10_excluding_train_items': recall_curve(drop_excluded(ranked, gold[folds != 0]), gold[val], ks=(10,))['R@10']})

    first, second = (standardized(np.load(CACHE_DIR / f'scores_{m}_test.npy')) for m in args.models)
    blended = (1 - best_weight) * first + best_weight * second
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', blended)
    ranked = ranked_rows(blended, candidates[n_train:])
    ranked = drop_excluded(ranked, gold) if args.exclude_train_items else ranked[:, :TOP_K]
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / args.output, meta['query_ids'][n_train:].tolist(), catalog_ids[ranked].tolist(),
                     catalog_ids.tolist())


if __name__ == '__main__':
    main()
