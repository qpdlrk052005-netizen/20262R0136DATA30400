"""Step 1b (optional). GPT-4o mini item expansions (llm_expand.py) as an extra item field.

The expansions were written from catalog metadata only and are read from outputs/llm/expansions.jsonl; this step makes
no API call. Items without an answer get empty text. Term counts use the vocabulary of step 1. Every generated word
also occurs somewhere in the catalog, so the gain is not new vocabulary but new links: buyer words, product types and
compatible devices attached to items whose own text does not use them.

Fold 0 (PC, rerankers with --era): BM25 0.5272 -> 0.5397 with the generated text as a field; blend 0.7462 -> 0.7520
(+0.57 +- 0.61 paired, 95%), +2.0 points on queries where neither BM25 nor the bi-encoder finds the gold item in its top
10, no gain on accessory-like items. Optional: run_all.sh does not use it.

Outputs in outputs/cache: doc_llm.npz (all generated text), doc_llm_type.npz (what the item is), doc_llm_for.npz (what
it is used with), llm_role.npy (one-hot role, all zero when the item has no answer), and two retriever lists for step 3:
top_bm25_llm.npy (BM25 on the generated text alone) and top_bm25_plus.npy (field-weighted BM25 of step 1 plus the
generated text, with its weight tuned on 3,000 training queries outside fold 0, as in step 1).

Usage: python scripts/step1b_llm_field.py
"""
import argparse
import json

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from common import CACHE_DIR, DEFAULT_DATA_DIR, OUTPUT_DIR, load_json, log_result, recall_curve, tokenize
from lexical import FIELDS, SparseScorer, bm25_idf, bm25_matrix, chunk_size, field_bm25, review_query, top_k
from set_seed import seed_everything

ROLES = ('standalone', 'accessory', 'part', 'consumable')
TOP = 1000


def load_expansions(path=OUTPUT_DIR / 'llm' / 'expansions.jsonl'):
    with open(path, encoding='utf-8') as f:
        return {e['id']: e for e in map(json.loads, f)}


def llm_texts(catalog, expansions):
    """(all generated text, item type, used-with names) per catalog row; empty strings without an answer."""
    rows = []
    for item in catalog:
        e = expansions.get(item['item_id'])
        if e is None:
            rows.append(('', '', ''))
            continue
        used_with = ' '.join(e['used_with'])
        rows.append((' '.join([e['type'], used_with, ' '.join(e['terms']), e['review']]), e['type'], used_with))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)

    catalog = load_json(f'{args.data_dir}/catalog.json')
    expansions = load_expansions()
    texts = llm_texts(catalog, expansions)
    terms = np.load(CACHE_DIR / 'terms.npy')
    vectorizer = CountVectorizer(analyzer=tokenize, vocabulary={t: i for i, t in enumerate(terms)}, dtype=np.float32)
    counts = {}
    for k, name in enumerate(('llm', 'llm_type', 'llm_for')):
        counts[name] = vectorizer.transform([t[k] for t in texts]).tocsr()
        counts[name].sort_indices()
        sp.save_npz(CACHE_DIR / f'doc_{name}.npz', counts[name])
    role = np.zeros((len(catalog), len(ROLES)), dtype=np.float32)
    for i, item in enumerate(catalog):
        e = expansions.get(item['item_id'])
        if e is not None:
            role[i, ROLES.index(e['role'])] = 1
    np.save(CACHE_DIR / 'llm_role.npy', role)

    tokens = sum(len(tokenize(t[0])) for t in texts)
    catalog_terms = np.zeros(len(terms), bool)
    for f in FIELDS:
        catalog_terms[np.unique(sp.load_npz(CACHE_DIR / f'doc_{f}.npz').indices)] = True
    llm_cols = counts['llm'].indices
    print(f'{len(expansions)} of {len(catalog)} items have an expansion; {counts["llm"].sum() / max(tokens, 1):.1%} of '
          f'generated tokens are in the vocabulary, {np.mean(~catalog_terms[llm_cols]):.1%} of them review-only words')

    meta = np.load(CACHE_DIR / 'meta.npz')
    gold, folds = meta['gold'], meta['folds']
    q_concat = sp.load_npz(CACHE_DIR / 'q_concat.npz')
    q = review_query(q_concat, sp.diags(bm25_idf(q_concat)))
    n_terms = q.shape[1]
    val = np.flatnonzero(folds == 0)

    def retrieve(name, weights):
        rows, _ = top_k(SparseScorer(weights), q, TOP, chunk_size(n_terms))
        np.save(CACHE_DIR / f'top_{name}.npy', rows)
        log_result(name, recall_curve(rows[val], gold[val]))

    llm_weights = bm25_matrix(counts['llm'])
    retrieve('bm25_llm', llm_weights)

    doc = {f: sp.load_npz(CACHE_DIR / f'doc_{f}.npz') for f in FIELDS}
    base = field_bm25(doc)
    tune = np.random.default_rng(args.seed).choice(np.flatnonzero(folds != 0), 3000, replace=False)
    recall = {}
    for w in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
        rows, _ = top_k(SparseScorer((base + w * llm_weights).tocsr()), q[tune], 10, chunk_size(n_terms))
        recall[w] = recall_curve(rows, gold[tune], ks=(10,))['R@10']
    best = max(recall, key=recall.get)
    print('BM25 R@10 on the tuning sample by weight of the generated text:', recall, '-> weight', best)
    retrieve('bm25_plus', (base + best * llm_weights).tocsr())


if __name__ == '__main__':
    main()
