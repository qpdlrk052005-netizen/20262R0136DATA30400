"""Step 5. LightGBM LambdaMART reranking over all retrievers and engineered features.

LightGBM is only a training algorithm here: every tree is learned from the provided training pairs, so no external
weights are involved. Models are selected by Recall@10 on fold 0, not by the NDCG that LambdaMART optimizes, and the
chosen setting is then retrained on all 20,000 training queries for the test predictions.

Usage:
  python scripts/step5_lightgbm.py --name best --run_name lightgbm_best
  python scripts/step5_lightgbm.py --name best --drop dense category --no_final --run_name no_dense    # feature-group ablation
"""
import argparse
import json

import lightgbm as lgb
import numpy as np

from common import CACHE_DIR, OUTPUT_DIR, TOP_K, log_result, recall_curve, write_submission
from set_seed import seed_everything
from step6_ensemble import ranked_rows

GROUPS = {
    'bm25': ('bm25_',),
    'tfidf': ('tfidf_',),
    'dense': ('dense_', 'lsa_'),
    'category': ('category_',),
    'review': ('review_',),
    'exact': ('brand_match', 'title_coverage', 'model_number', 'title_model_number', 'number_overlap'),
    'hub': ('bm25_item_z', 'bm25_reverse_rank', 'dense_item_z', 'dense_reverse_rank', 'item_hubness'),
    'embedding': ('minilm_', 'mpnet_'),
    'rank': ('log_rank_', 'rrf_score'),
    'item': ('description_missing', 'log_title_length', 'log_document_length', 'item_hubness'),
}


def training_data(features, candidates, gold, rows, n_candidates, columns, names):
    """Queries whose gold item is among their top candidates. The gold item is never inserted, so candidates look
    the same as at test time; queries it did not reach carry no ranking signal and are left out."""
    hits = candidates[rows, :n_candidates] == gold[rows, None]
    answerable = hits.any(axis=1)
    x = features[rows[answerable], :n_candidates]
    if len(columns) < features.shape[2]:
        x = x[:, :, columns]
    return lgb.Dataset(x.reshape(-1, len(columns)), label=hits[answerable].ravel().astype(np.int32),
                       group=np.full(answerable.sum(), n_candidates), feature_name=names, free_raw_data=True)


def predict(booster, features, rows, columns, start=0, count=None, chunk=2000):
    """Scores [len(rows), n_candidates] from trees [start, start + count)."""
    out = np.empty((len(rows), features.shape[1]), dtype=np.float32)
    for i in range(0, len(rows), chunk):
        x = features[rows[i:i + chunk]][:, :, columns]
        scores = booster.predict(x.reshape(-1, len(columns)), start_iteration=start, num_iteration=count)
        out[i:i + chunk] = scores.reshape(len(x), -1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--run_name', default='lightgbm_best')
    parser.add_argument('--train_candidates', type=int, default=500)
    parser.add_argument('--trees', type=int, default=500)
    parser.add_argument('--step', type=int, default=100, help='evaluate Recall@10 every this many trees')
    parser.add_argument('--learning_rate', type=float, default=0.03)
    parser.add_argument('--num_leaves', type=int, default=31)
    parser.add_argument('--min_child_samples', type=int, default=50)
    parser.add_argument('--truncation', type=int, default=30)
    parser.add_argument('--objective', default='lambdarank', choices=['lambdarank', 'rank_xendcg'])
    parser.add_argument('--drop', nargs='*', default=[], choices=list(GROUPS))
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--no_final', action='store_true', help='stop after validation')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    names = [str(n) for n in np.load(CACHE_DIR / f'names_{args.name}.npy')]
    dropped = tuple(p for g in args.drop for p in GROUPS[g])
    columns = np.array([i for i, n in enumerate(names) if not (dropped and n.startswith(dropped))])
    used = [names[i] for i in columns]
    features = np.load(CACHE_DIR / f'feat_{args.name}.npy', mmap_mode='r')
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')

    params = {'objective': args.objective, 'metric': 'None', 'learning_rate': args.learning_rate,
              'num_leaves': args.num_leaves, 'max_depth': -1, 'min_data_in_leaf': args.min_child_samples,
              'lambdarank_truncation_level': args.truncation, 'feature_fraction': 0.8, 'verbosity': -1,
              'deterministic': True, 'force_row_wise': True, 'num_threads': args.threads, 'seed': args.seed}

    def train(rows, trees):
        data = training_data(features, candidates, gold, rows, args.train_candidates, columns, used)
        return lgb.train(params, data, num_boost_round=trees)

    val = np.flatnonzero(folds == 0)
    booster = train(np.flatnonzero(folds != 0), args.trees)
    scores = np.zeros((len(val), features.shape[1]), dtype=np.float32)
    best_recall, best_trees, best_scores = -1.0, 0, None
    for start in range(0, args.trees, args.step):
        scores += predict(booster, features, val, columns, start, args.step)
        recall = recall_curve(ranked_rows(scores, candidates[val]), gold[val], ks=(10,))['R@10']
        print(f'{start + args.step} trees: val R@10 {recall}', flush=True)
        if recall > best_recall:
            best_recall, best_trees, best_scores = recall, start + args.step, scores.copy()

    log_result(args.run_name, {**recall_curve(ranked_rows(best_scores, candidates[val]), gold[val], ks=(1, 5, 10, 50, 100)),
                               'trees': best_trees, 'dropped': args.drop, 'train_candidates': args.train_candidates,
                               'truncation': args.truncation, 'objective': args.objective})
    importance = sorted(zip(used, booster.feature_importance('gain').tolist()), key=lambda p: -p[1])
    total = sum(v for _, v in importance)
    with (OUTPUT_DIR / f'{args.run_name}_importance.json').open('w', encoding='utf-8') as f:
        json.dump({n: round(v / total, 4) for n, v in importance}, f, indent=1)
    print('top features:', [n for n, _ in importance[:12]])
    if args.no_final:
        return
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', best_scores)
    del booster, scores, best_scores

    test_rows = np.arange(n_train, len(candidates))
    final = train(np.arange(n_train), best_trees)
    test_scores = predict(final, features, test_rows, columns)
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', test_scores)
    ranked = ranked_rows(test_scores, candidates[test_rows])[:, :TOP_K]
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / f'{args.run_name}_submission.csv', meta['query_ids'][test_rows].tolist(),
                     catalog_ids[ranked].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
