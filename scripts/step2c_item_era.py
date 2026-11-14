"""Step 2c. Item era: when an item is reviewed, predicted from its text alone.

Every query carries the timestamps of its five reviews, even when the review text says little, and the reviews of one
item lie close in time: between the first two and the last three reviews of a training query the median gap is about
half a year. The rerankers never see these timestamps. Items have no date, so a ridge regression on the item TF-IDF
(title, store, features and description, each field in its own columns) predicts the median review year of an item. It learns
from the training pairs: the target of a gold item is the median year of its query's reviews.

Cross-fitting by item: the catalog is split into 5 random groups, and the era of an item in group k comes from a model
trained only on the gold items outside group k. No item's era comes from a model that saw that item, whether it was
the gold item of a training query or not, so the era cannot reveal which items were gold for training queries.
Gold items of different training queries are different items, so this also keeps every training query's own gold
item out of the model that predicts it.

Outputs: era_items.npy (predicted year of every catalog row) and era_queries.npy (the five review years of every query).
Usage: python scripts/step2c_item_era.py
"""
import argparse

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from common import CACHE_DIR, DEFAULT_DATA_DIR, load_data, log_result

DOC_FIELD_WEIGHTS = {'title': 3.0, 'store': 1.0, 'features': 1.0, 'description': 1.0}   # as in step 2
YEAR_MS = 1000 * 3600 * 24 * 365.25


def review_years(queries):
    return np.array([[1970 + r['timestamp'] / YEAR_MS for r in q['reviews']] for q in queries], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--groups', type=int, default=5, help='item groups for cross-fitting')
    parser.add_argument('--alpha', type=float, default=1.0, help='ridge penalty')
    parser.add_argument('--data_dir', default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    _, train, test, _ = load_data(args.data_dir)
    meta = np.load(CACHE_DIR / 'meta.npz')
    gold = meta['gold']
    years = review_years(train + test)
    target = np.median(years[:len(train)], axis=1)
    docs = sp.hstack([w * sp.load_npz(CACHE_DIR / f'doc_{f}.npz') for f, w in DOC_FIELD_WEIGHTS.items()]).tocsr()
    docs.data = np.log1p(docs.data)
    docs = normalize(docs)

    group = np.random.default_rng(args.seed).integers(0, args.groups, docs.shape[0])
    era = np.zeros(docs.shape[0], dtype=np.float32)
    for k in range(args.groups):
        rows = np.flatnonzero(group[gold] != k)          # training queries whose gold item is outside group k
        offset = target[rows].mean()
        model = Ridge(alpha=args.alpha, solver='sag', max_iter=200, random_state=args.seed)
        model.fit(docs[gold[rows]], target[rows] - offset)
        era[group == k] = model.predict(docs[group == k]) + offset

    era = np.clip(era, target.min(), target.max())        # a linear model can extrapolate past the data
    error = np.abs(era[gold] - target)
    constant = np.abs(np.median(target) - target)
    log_result('item_era', {'MAE_years': round(float(error.mean()), 3), 'constant_MAE_years': round(float(constant.mean()), 3),
                            'within_1_year': round(float((error < 1).mean()), 4), 'alpha': args.alpha, 'groups': args.groups})
    np.save(CACHE_DIR / 'era_items.npy', era)
    np.save(CACHE_DIR / 'era_queries.npy', years)


if __name__ == '__main__':
    main()
