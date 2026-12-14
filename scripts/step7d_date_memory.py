"""Step 7d. Review memory: the training reviews of candidates that are gold items of training queries.

Each training query's gold item comes with five training reviews, and training gold items can also be correct answers
for test queries (the TA confirmed this, and about 40% of test gold items are training gold items, estimated without
labels). For such a candidate the era no longer has to be predicted from item text (step 2c, mean error 1.76 years):
the dates of its training reviews are known, and so are their helpful votes, ratings and verified flags, which also
differ between items. Only this review metadata is used, never review text.

--model rule (the Kaggle 0.83241 run): on the top_k shortlist of a previous stage, a candidate with training reviews gets
  -w * (|median review year of the query - median year of the item's training reviews| - c)
added to its standardized score; other candidates are unchanged.

--model hgb: distances between the query's reviews and the item's training reviews in four channels (review year,
log helpful votes, rating, verified purchase; gaps of medians and means, mean pairwise gap, kernel density fit) go
into a gradient-boosted classifier, trained to tell the gold item from other candidates with training reviews. A
candidate with training reviews gets a * (score - b) added; b is a quantile of the scores of those candidates, so that
it adapts to five against five reviews at test time.

Fold 0 cannot measure this directly: fold 0 gold items are never the gold item of another training query, so on fold 0
the memory only ever covers wrong items. The settings are therefore chosen by simulation: the five reviews of each
fold 0 query are split, two become the gold item's training reviews and three the query (noisier than five against
five at test time), and the result is weighted as test is: --share of queries with a gold item that has training
reviews, the rest without. For --model hgb, every other candidate with training reviews also keeps two of its five, so
both sides have the same amount of memory as at test time, and the logged R@10 comes from two halves of fold 0, each
scored by a model fitted and tuned on the other half. No gold label of a test query is used.

Writes scores_<run_name>_val/test.npy for step 8 (val: fold 0 as it is, gold without memory) and a submission file.
Usage: python scripts/step7d_date_memory.py --scores era_ens_electra_i256 --run_name date_ens_electra_i256
"""
import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from common import CACHE_DIR, DEFAULT_DATA_DIR, OUTPUT_DIR, TOP_K, load_json, log_result, recall_curve, write_submission
from step6_ensemble import ranked_rows, standardized
from step7_cross_encoder import spread

WEIGHTS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
OFFSETS = (0.0, 0.5, 1.0, 1.5, 2.0)
SCALES = (0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
QUANTILES = (0.5, 0.7, 0.8, 0.9, 0.95)
CHANNELS = {'year': ('median', 'mean', 'pair', 'kde'), 'helpful': ('median', 'mean', 'pair', 'kde'),
            'rating': ('mean', 'pair'), 'verified': ('mean',)}


def review_metadata(data_dir):
    """[queries, 5] per channel, training queries first: review year, log(1 + helpful votes), rating, verified flag,
    and log(1 + words) of the review (only its length is used, never its words)."""
    rows = [[(r['timestamp'], r['helpful_vote'], r['rating'], float(bool(r['verified_purchase'])),
              len((r.get('text') or '').split())) for r in q['reviews']]
            for name in ('train_gold.json', 'test_queries.json') for q in load_json(f'{data_dir}/{name}')]
    m = np.array(rows, dtype=np.float64)
    return {'year': m[..., 0] / 1000 / 86400 / 365.25 + 1970, 'helpful': np.log1p(m[..., 1]), 'rating': m[..., 2],
            'verified': m[..., 3], 'length': np.log1p(m[..., 4])}


def distances(query, memory):
    """Distance features between query values [..., q] and memory values [..., k]. None of them is a minimum over
    pairs, so their scale depends little on how many reviews each side has."""
    pair = np.abs(query[..., :, None] - memory[..., None, :])
    return {'median': np.abs(np.median(query, -1) - np.median(memory, -1)), 'mean': np.abs(query.mean(-1) - memory.mean(-1)),
            'pair': pair.mean((-2, -1)), 'kde': -np.log(np.exp(-0.5 * (pair / 0.25) ** 2).mean(-1) + 1e-4).mean(-1)}


def memory_features(meta, query_rows, query_cols, memory_rows, memory_cols):
    """[n, m, features] for query reviews query_cols [n, q] of query_rows [n] against the reviews memory_cols [n, m, k]
    of the training queries memory_rows [n, m] that hold each candidate's memory."""
    out = []
    for channel, names in CHANNELS.items():
        values = meta[channel]
        query = np.take_along_axis(values[query_rows], query_cols, axis=1)[:, None, :]
        memory = np.take_along_axis(values[memory_rows], memory_cols, axis=2)
        d = distances(query, memory)
        out += [d[k] for k in names]
    return np.stack(out, -1)


def extra_features(meta, query_rows, query_cols, memory_rows, memory_cols):
    """--features v2: seven more [n, m] features. Review length (the four distances above), the gap between the sample
    standard deviations of the review years, and the agreement of order between two channels over all query x memory
    review pairs: mean sign((T_i - T_j)(H_i - H_j)) for year and helpful votes (older reviews collect more votes) and
    the same for verified flag and length. None of them is a minimum or a range, so their scale depends little on how
    many reviews each side has."""
    def take(channel):
        values = meta[channel]
        return (np.take_along_axis(values[query_rows], query_cols, axis=1)[:, None, :],
                np.take_along_axis(values[memory_rows], memory_cols, axis=2))
    out = []
    query, memory = take('length')
    d = distances(query, memory)
    out += [d['median'], d['mean'], d['pair'], d['kde']]
    query, memory = take('year')
    out.append(np.abs(query.std(-1, ddof=1) - memory.std(-1, ddof=1)))
    for a, b in (('year', 'helpful'), ('verified', 'length')):
        (qa, ma), (qb, mb) = take(a), take(b)
        out.append(np.sign((qa[..., :, None] - ma[..., None, :]) * (qb[..., :, None] - mb[..., None, :])).mean((-2, -1)))
    return out


def features(kind, meta, query_rows, query_cols, memory_rows, memory_cols):
    base = memory_features(meta, query_rows, query_cols, memory_rows, memory_cols)
    if kind == 'base':
        return base
    extra = [np.broadcast_to(e, base.shape[:2]) for e in extra_features(meta, query_rows, query_cols, memory_rows, memory_cols)]
    return np.concatenate([base, np.stack(extra, -1)], -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--scores', required=True, help='scores of the previous stage')
    parser.add_argument('--run_name', required=True)
    parser.add_argument('--model', default='rule', choices=('rule', 'hgb'))
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--share', type=float, default=0.4, help='share of test queries whose gold item has training reviews')
    parser.add_argument('--splits', type=int, default=3, help='random review splits averaged in the simulation')
    parser.add_argument('--no_test', action='store_true')
    parser.add_argument('--output')
    parser.add_argument('--data_dir', default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--features', default='base', choices=('base', 'v2'), help='--model hgb: memory features')
    parser.add_argument('--test_scale', type=float,
                        help='--model hgb: scale a on the test set (default: the a of the simulation). The simulation gives the '
                             'memory two reviews against three, the test set five against five, so it can be trusted more')
    parser.add_argument('--category_prior', type=float, default=0.0,
                        help='--model hgb: add this times log(category_rate / n) to candidates with training reviews, n being '
                             'the number of training gold items in the category of the candidate')
    parser.add_argument('--category_rate', type=float, default=40.0,
                        help='test queries per category (19,858 test queries over 500 categories, about 40)')
    args = parser.parse_args()

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    owner = np.full(len(meta['catalog_ids']), -1)
    owner[gold] = np.arange(n_train)                               # the training query whose gold item it is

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

    def recall(adjusted, rows=slice(None)):
        return recall_curve(ranked_rows(adjusted[rows], items[rows]), g[rows], ks=(10,))['R@10']

    if args.model == 'rule':
        years = np.load(CACHE_DIR / 'era_queries.npy')              # the five review years of every query (step 2c)
        memory_year = np.median(years[:n_train], axis=1)
        mem = np.where(others, memory_year[np.maximum(owner[items], 0)], np.nan)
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
        settings = {'weight': w, 'offset': c}
        q_year = np.median(years[val], axis=1)                      # fold 0 as it is: the gold item has no memory
        adjusted = z - np.where(others, w * (np.nan_to_num(np.abs(q_year[:, None] - mem)) - c), 0.0)
    else:
        reviews = review_metadata(args.data_dir)
        own = np.maximum(owner[items], 0)
        has_gold = is_gold.any(axis=1)
        draws = []
        for split in range(args.splits):
            rng = np.random.default_rng(split)
            perm = np.argsort(rng.random((len(val), 5)), axis=1)
            keep2 = np.argsort(rng.random((n_train, 5)), axis=1)[:, :2]   # two reviews of every other memory item
            gold_f = features(args.features, reviews, val, perm[:, 2:], val[:, None], perm[:, None, :2])[:, 0]
            other_f = features(args.features, reviews, val, perm[:, 2:], own, keep2[own])
            draws.append((gold_f, other_f))

        def fit(rows):
            x = np.concatenate([np.concatenate([gf[rows][has_gold[rows]], of[rows][others[rows]]]) for gf, of in draws])
            y = np.concatenate([np.r_[np.ones(has_gold[rows].sum()), np.zeros(others[rows].sum())] for _ in draws])
            return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                                                  random_state=0).fit(x, y)

        def results(model, rows, a, q):
            out = []
            for gf, of in draws:
                lg, lo = model.decision_function(gf), model.decision_function(of.reshape(-1, of.shape[-1])).reshape(of.shape[:2])
                b = np.quantile(lo[rows][others[rows]], q)
                term = np.where(others, a * (lo - b), 0.0)
                out.append((recall(z + term + np.where(is_gold, a * (lg - b)[:, None], 0.0), rows), recall(z + term, rows)))
            return np.mean(out, axis=0)

        def tune(model, rows):
            mix = {(a, q): args.share * r[0] + (1 - args.share) * r[1]
                   for a in SCALES for q in QUANTILES for r in [results(model, rows, a, q)]}
            return max(mix, key=mix.get)

        halves = np.random.default_rng(5).permutation(len(val)) % 2
        held_out = []
        for h in (0, 1):
            fit_rows, eval_rows = np.flatnonzero(halves != h), np.flatnonzero(halves == h)
            model = fit(fit_rows)
            held_out.append(results(model, eval_rows, *tune(model, fit_rows)))
        with_memory, without = np.mean(held_out, axis=0)
        all_rows = np.arange(len(val))
        model = fit(all_rows)
        a, q = tune(model, all_rows)
        settings = {'scale': a, 'quantile': q, 'features': args.features, 'test_scale': args.test_scale,
                    'category_prior': args.category_prior}
        paths = [x['category_path'] for x in load_json(f'{args.data_dir}/train_gold.json')]
        size = {c: paths.count(c) for c in set(paths)}
        log_ratio = np.log(args.category_rate / np.array([size[c] for c in paths], dtype=float))   # per training query
        five = np.tile(np.arange(5), (len(val), 1))                 # fold 0 as it is: five reviews on both sides
        f = features(args.features, reviews, val, five, own, np.broadcast_to(five[:, None], own.shape + (5,)))
        lo = model.decision_function(f.reshape(-1, f.shape[-1])).reshape(own.shape)
        adjusted = (z + np.where(others, a * (lo - np.quantile(lo[others], q)), 0.0)
                    + args.category_prior * np.where(others, log_ratio[own], 0.0))

    base = recall(z)
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', spread(adjusted, order, candidates.shape[1]))
    log_result(args.run_name, {'R@10': round(float(args.share * with_memory + (1 - args.share) * without), 4),
                               'R@10_gold_with_memory': round(float(with_memory), 4),
                               'R@10_gold_without_memory': round(float(without), 4), 'R@10_fold0_as_is': recall(adjusted),
                               'without_date_memory': base, 'model': args.model, **settings, 'share': args.share,
                               'base': args.scores, 'top_k': args.top_k})
    if args.no_test:
        return

    test = np.arange(n_train, len(candidates))
    order, items, z = stage(test, 'test')
    has = owner[items] >= 0                                         # every training gold item may be a test answer
    if args.model == 'rule':
        gap = np.abs(np.median(years[test], axis=1)[:, None] - memory_year[np.maximum(owner[items], 0)])
        adjusted = z - np.where(has, w * (gap - c), 0.0)
    else:
        own = np.maximum(owner[items], 0)
        score = np.zeros(items.shape)
        for start in range(0, len(test), 2000):
            part = slice(start, start + 2000)
            five = np.tile(np.arange(5), (len(test[part]), 1))
            f = features(args.features, reviews, test[part], five, own[part], np.broadcast_to(five[:, None], own[part].shape + (5,)))
            score[part] = model.decision_function(f.reshape(-1, f.shape[-1])).reshape(own[part].shape)
        b = np.quantile(score[has], q)
        a_test = args.test_scale if args.test_scale is not None else a
        adjusted = z + a_test * np.where(has, score - b, 0.0) + args.category_prior * np.where(has, log_ratio[own], 0.0)
        first = ranked_rows(z, items)[:, 0]
        print(f'memory score, median: fold 0 simulation gold {np.median(model.decision_function(draws[0][0][has_gold])):.2f}, '
              f'fold 0 other memory items (5 vs 5) {np.median(lo[others]):.2f}; test memory items ranked first before this step '
              f'{np.median(score[(items == first[:, None]) & has]):.2f}, all test memory items {np.median(score[has]):.2f}')
    print(f'test: {has.mean():.3f} of shortlisted candidates have training reviews; top-1 changed for '
          f'{np.mean(ranked_rows(adjusted, items)[:, 0] != ranked_rows(z, items)[:, 0]):.3f} of queries')
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', spread(adjusted, order, candidates.shape[1]))
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / (args.output or f'{args.run_name}_submission.csv'), meta['query_ids'][test].tolist(),
                     catalog_ids[ranked_rows(adjusted, items)[:, :TOP_K]].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
