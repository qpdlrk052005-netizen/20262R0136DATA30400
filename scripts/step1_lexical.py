"""Step 1. Lexical retrieval (lecture 9): plain BM25, field-weighted BM25, word and character TF-IDF.
Writes the first two submissions: tfidf_submission.csv (baseline) and bm25_submission.csv.

Reads the raw data once and caches numeric matrices in outputs/cache, so that later steps never touch review text.
BM25 settings are tuned on training queries only; fold 0 (the validation set) is not used for tuning.

Usage:
  python scripts/step1_lexical.py          # uses the tuned settings in lexical.BM25_PARAMS
  python scripts/step1_lexical.py --tune   # also reruns the coordinate search and prints the best settings
"""
import argparse
import json

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from common import (CACHE_DIR, DEFAULT_DATA_DIR, OUTPUT_DIR, TOP_K, clean_text, load_data, log_result, make_folds,
                    recall_curve, write_submission)
from lexical import (BM25_PARAMS, FIELDS, SparseScorer, WordTfidf, binary_tf, bm25_idf, bm25_matrix, build_counts,
                     chunk_size, field_bm25, review_query, sum_reviews, top_k)
from set_seed import seed_everything

TOP = 1000


def tune_bm25(doc_counts, q_concat, review_idf, gold, folds, seed):
    """Coordinate search over field weights, k1 and b on 3,000 training queries."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(np.flatnonzero(folds != 0), 3000, replace=False)
    q = review_query(q_concat[rows], review_idf)
    params = {'title': (2.5, 1.2, 0.75), 'store': (1.0, 1.2, 0.75),
              'features': (1.0, 1.2, 0.75), 'description': (0.5, 1.2, 0.75)}
    cache = {}

    def recall(cfg):
        weights = 0
        for f, (w, k1, b) in cfg.items():
            if w > 0:
                if (f, k1, b) not in cache:
                    cache[f, k1, b] = bm25_matrix(doc_counts[f], k1, b)
                weights = weights + w * cache[f, k1, b]
        top, _ = top_k(SparseScorer(weights), q, 10, chunk_size(q.shape[1]))
        return recall_curve(top, gold[rows], ks=(10,))['R@10']

    grids = {'title': (1, 2.5, 4, 6, 9), 'store': (0, 0.5, 1, 2, 4), 'features': (0.25, 0.5, 1, 1.5, 2),
             'description': (0, 0.25, 0.5, 1)}
    best = recall(params)
    for _ in range(2):
        for f, grid in grids.items():
            for position, values in ((0, grid), (1, (0.6, 1.2, 2.0)), (2, (0.0, 0.25, 0.5, 0.75, 1.0))):
                for value in values:
                    cfg = dict(params)
                    cfg[f] = tuple(value if i == position else v for i, v in enumerate(params[f]))
                    score = recall(cfg)
                    if score > best:
                        best, params = score, cfg
    print('tuned BM25 settings:', json.dumps(params), 'R@10 on the tuning sample:', round(best, 4))


def char_tfidf(catalog, queries):
    """Character 4-5-grams of title + store: model names, sizes, spelling variants and partial matches."""
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(4, 5), sublinear_tf=True, min_df=2, max_df=0.2,
                                 dtype=np.float32)
    docs = vectorizer.fit_transform(clean_text(it.get('title')) + ' ' + clean_text(it.get('store')) for it in catalog)
    q = vectorizer.transform(' '.join(clean_text(r.get('text')) for r in x['reviews']) for x in queries)
    return docs.tocsr(), q.tocsr()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--tune', action='store_true', help='rerun the BM25 coordinate search')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    catalog, train, test, taxonomy = load_data(args.data_dir)
    queries = train + test
    row_of = {it['item_id']: i for i, it in enumerate(catalog)}
    gold = np.array([row_of[x['item_id']] for x in train])
    folds = make_folds(len(train), seed=args.seed)
    category = {path: i for i, path in enumerate(taxonomy)}
    np.savez(CACHE_DIR / 'meta.npz', gold=gold, folds=folds, n_train=len(train),
             catalog_ids=np.array([it['item_id'] for it in catalog]),
             query_ids=np.array([x['query_id'] for x in queries]),
             category=np.array([category[x['category_path']] for x in train]),
             no_description=np.array([not clean_text(it.get('description')).strip() for it in catalog]),
             taxonomy=np.array(taxonomy))

    if (CACHE_DIR / 'q_review.npz').exists():
        doc_counts = {f: sp.load_npz(CACHE_DIR / f'doc_{f}.npz') for f in FIELDS}
        q_review = sp.load_npz(CACHE_DIR / 'q_review.npz')
    else:
        doc_counts, q_review, terms = build_counts(catalog, queries)
        print(f'vocabulary: {len(terms):,} terms')
        np.save(CACHE_DIR / 'terms.npy', terms.astype(str))
        for f, counts in doc_counts.items():
            sp.save_npz(CACHE_DIR / f'doc_{f}.npz', counts)
        sp.save_npz(CACHE_DIR / 'q_review.npz', q_review)
    q_concat = sum_reviews(q_review)
    sp.save_npz(CACHE_DIR / 'q_concat.npz', q_concat)
    review_idf = sp.diags(bm25_idf(q_concat))

    if args.tune:
        tune_bm25(doc_counts, q_concat, review_idf, gold, folds, args.seed)

    val = np.flatnonzero(folds == 0)
    n_terms = q_concat.shape[1]

    def retrieve(name, scorer, q, chunk, group=1):
        rows, _ = top_k(scorer, q, TOP, chunk, group)
        np.save(CACHE_DIR / f'top_{name}.npy', rows)
        log_result(name, recall_curve(rows[val], gold[val]))
        return rows

    catalog_ids = np.array([it['item_id'] for it in catalog])

    def submit(name, rows):
        write_submission(OUTPUT_DIR / f'{name}_submission.csv', [x['query_id'] for x in test],
                         catalog_ids[rows[len(train):, :TOP_K]].tolist(), catalog_ids.tolist())

    all_fields = sum(doc_counts[f] for f in FIELDS).tocsr()
    retrieve('bm25_plain', SparseScorer(bm25_matrix(all_fields)), binary_tf(q_concat), chunk_size(n_terms))

    scorer = SparseScorer(field_bm25(doc_counts))
    submit('bm25', retrieve('bm25', scorer, review_query(q_concat, review_idf), chunk_size(n_terms)))

    # Each review is searched on its own, then the five score lists are summed.
    q_each = review_query(q_review, review_idf)

    def per_review(chunk):
        scores = scorer(chunk)
        return scores.view(-1, 5, scores.shape[1]).sum(dim=1)

    retrieve('bm25_review', per_review, q_each, 64, group=5)
    del scorer
    torch.cuda.empty_cache()

    tfidf = WordTfidf(all_fields)
    submit('tfidf', retrieve('tfidf_word', SparseScorer(tfidf.doc_matrix), tfidf.encode_queries(q_concat),
                             chunk_size(n_terms)))

    char_docs, char_q = char_tfidf(catalog, queries)
    sp.save_npz(CACHE_DIR / 'doc_char.npz', char_docs)
    sp.save_npz(CACHE_DIR / 'q_char.npz', char_q)
    retrieve('tfidf_char', SparseScorer(char_docs), char_q, chunk_size(char_docs.shape[1]))


if __name__ == '__main__':
    main()
