"""Step 3. Candidate fusion and query-item features for the rerankers of steps 4-5.

Candidates are the top items by Reciprocal Rank Fusion of the retrievers in --lists. The gold item is never added:
a query whose gold item was not retrieved simply cannot be answered, in training as well as at test time.

Every feature comes from an unsupervised score or from a cross-fitted model (step 2), so features of training
queries behave like features of test queries. --era adds the review dates of the query against the era of each
candidate predicted from its text (step 2c, cross-fitted by item). --llm adds matches between the reviews and the item
text that GPT-4o mini wrote from the catalog metadata (llm_expand.py, step 1b): what the item is, what it is used with,
buyer words, and its role (standalone, accessory, part, consumable).

Usage:
  python scripts/step3_features.py --name best --lists bm25 bm25_review tfidf_word tfidf_char dense_best     --weights 2 1 1 0.5 3 --dense_run dense_best --embeddings minilm mpnet
"""
import argparse

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from common import CACHE_DIR, N_FOLDS, log_result, recall_curve
from lexical import (BM25_PARAMS, DEVICE, FIELDS, SparseScorer, WordTfidf, binary_tf, bm25_idf, bm25_matrix,
                     field_bm25, review_query, sum_reviews)
from set_seed import seed_everything

TOP = 1000
RRF_K = 60
CHUNK = 128
HUB_DEPTH = 100
SCORES = ('bm25_title', 'bm25_store', 'bm25_features', 'bm25_description', 'bm25_total', 'bm25_item_z',
          'bm25_reverse_rank', 'tfidf_word', 'tfidf_char', 'dense_similarity', 'dense_item_z', 'dense_reverse_rank',
          'lsa_similarity', 'category_agreement', 'review_mean_score', 'review_max_score', 'review_min_score',
          'review_score_std', 'review_title_hits', 'brand_match', 'title_coverage', 'model_number_match',
          'title_model_number', 'number_overlap', 'rrf_score')
PER_QUERY = ('bm25_title', 'bm25_total', 'bm25_item_z', 'tfidf_word', 'tfidf_char', 'dense_similarity', 'dense_item_z',
             'lsa_similarity', 'category_agreement', 'review_mean_score', 'review_max_score', 'title_coverage')
ITEM = ('description_missing', 'log_title_length', 'log_document_length', 'item_hubness')
EMBEDDING_SCORES = ('similarity', 'title_similarity', 'review_max', 'review_mean')
ERA = ('era_gap', 'era_signed', 'era_before', 'era_item', 'review_span')   # --era, from step 2c
LLM = ('bm25_llm', 'bm25_llm_review_max', 'llm_type_coverage', 'llm_for_coverage', 'llm_mpnet_similarity',
       'llm_mpnet_review_max', 'bm25_llm_query_z', 'llm_type_coverage_query_z', 'llm_mpnet_similarity_query_z',
       'role_standalone', 'role_accessory', 'role_part', 'role_consumable', 'llm_missing')   # --llm, from step 1b


def score_names(embeddings):
    return list(SCORES) + [f'{e}_{s}' for e in embeddings for s in EMBEDDING_SCORES]


def per_query_names(embeddings):
    return list(PER_QUERY) + [f'{e}_{s}' for e in embeddings for s in ('similarity', 'title_similarity', 'review_max')]


def feature_names(lists, embeddings, era=False, llm=False):
    return (score_names(embeddings) + [f'{n}_query_z' for n in per_query_names(embeddings)]
            + [f'log_rank_{n}' for n in lists] + list(ITEM) + (list(ERA) if era else []) + (list(LLM) if llm else []))


def era_features(cand, review_years, era_items):
    """[n, candidates, 5] in the order of ERA: review dates of each query against the predicted era of each candidate.
    review_years [n, 5] are the query's own review years; era_items comes from item text only (step 2c)."""
    median = review_years.median(dim=1).values[:, None]
    first = review_years.min(dim=1).values[:, None]
    era = era_items[cand]
    span = (review_years.max(dim=1).values[:, None] - first).expand_as(era)
    return torch.stack([(median - era).abs(), median - era, (era - first).clamp(min=0), era, span], dim=2)


def row_normalized(matrix):
    """Rows sum to one, so a query's dot product is the covered share of the row."""
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    return (sp.diags(1.0 / np.maximum(sums, 1e-9)).astype(np.float32) @ matrix).tocsr()


class Hub:
    """Hubness correction: how a score looks from the item's side, over many queries. Some items score well for
    almost any review; a high score means more when the item rarely gets one. Uses text similarity only, no labels.

    query_chunks yields [n, n_items] scores and item_chunks yields [n, n_queries] scores of the same matrix.
    """

    def __init__(self, query_chunks, item_chunks, n_items):
        total = torch.zeros(n_items, dtype=torch.float64, device=DEVICE)
        squares = torch.zeros_like(total)
        count = 0
        for scores in query_chunks:
            total += scores.double().sum(dim=0)
            squares += scores.double().square().sum(dim=0)
            count += len(scores)
        mean = total / count
        self.mean = mean.float()
        self.std = (squares / count - mean.square()).clamp_min(1e-9).sqrt().float()
        self.top = torch.cat([scores.topk(HUB_DEPTH, dim=1).values for scores in item_chunks])

    def __call__(self, scores, candidates):
        """z-score of each score within its item, and the log rank of this query among the item's best queries."""
        z = (scores - self.mean[candidates]) / self.std[candidates]
        return z, torch.log1p((self.top[candidates] > scores[:, :, None]).sum(dim=2).float())


class Builder:
    def __init__(self, lists, weights, n_candidates, n_train, svd_dim, dense_run, embeddings, era=False, llm=False):
        self.lists, self.weights, self.n_candidates, self.n_train = lists, weights, n_candidates, n_train
        self.era, self.llm = era, llm
        if era:
            self.era_items = torch.from_numpy(np.load(CACHE_DIR / 'era_items.npy')).to(DEVICE)
            self.review_years = torch.from_numpy(np.load(CACHE_DIR / 'era_queries.npy')).to(DEVICE)
        self.embedding_names = embeddings
        self.embeddings = {e: (torch.from_numpy(np.load(CACHE_DIR / f'emb_{e}_items.npy')).to(DEVICE),
                               torch.from_numpy(np.load(CACHE_DIR / f'emb_{e}_titles.npy')).to(DEVICE),
                               np.load(CACHE_DIR / f'emb_{e}_reviews.npy', mmap_mode='r')) for e in embeddings}
        doc = {f: sp.load_npz(CACHE_DIR / f'doc_{f}.npz') for f in FIELDS}
        q_review = sp.load_npz(CACHE_DIR / 'q_review.npz')
        q_concat = sum_reviews(q_review)
        review_idf = sp.diags(bm25_idf(q_concat))
        self.q_review = review_query(q_review, review_idf)
        self.q_concat = review_query(q_concat, review_idf)
        self.q_binary = binary_tf(q_concat)
        self.field = {f: SparseScorer(bm25_matrix(doc[f], k1, b)) for f, (_, k1, b) in BM25_PARAMS.items()}
        bm25_weights = field_bm25(doc)
        self.total = SparseScorer(bm25_weights)
        n_items, n_queries = bm25_weights.shape[0], self.q_concat.shape[0]
        all_queries = SparseScorer(self.q_concat)
        self.bm25_hub = Hub((self.total(self.q_concat[i:i + 512]) for i in range(0, n_queries, 512)),
                            (all_queries(bm25_weights[i:i + 256]) for i in range(0, n_items, 256)), n_items)
        del all_queries

        all_fields = sum(doc[f] for f in FIELDS).tocsr()
        tfidf = WordTfidf(all_fields)
        self.word, self.q_word = SparseScorer(tfidf.doc_matrix), tfidf.encode_queries(q_concat)
        self.char, self.q_char = SparseScorer(sp.load_npz(CACHE_DIR / 'doc_char.npz')), sp.load_npz(CACHE_DIR / 'q_char.npz')

        terms = np.load(CACHE_DIR / 'terms.npy')
        has_digit = np.array([any(c.isdigit() for c in t) for t in terms])
        has_alpha = np.array([any(c.isalpha() for c in t) for t in terms])
        idf = sp.diags(bm25_idf(all_fields))
        code, number = sp.diags((has_digit & has_alpha).astype(np.float32)), sp.diags((has_digit & ~has_alpha).astype(np.float32))
        title, title_features = binary_tf(doc['title']), binary_tf(doc['title'] + doc['features'])
        self.title_coverage = SparseScorer(row_normalized(title @ idf))
        self.brand = SparseScorer(row_normalized(binary_tf(doc['store'])))
        self.code = SparseScorer((title_features @ code @ idf).tocsr())
        self.title_code = SparseScorer((title @ code @ idf).tocsr())
        self.number = SparseScorer((title_features @ number).tocsr())
        if llm:
            llm_doc = {f: sp.load_npz(CACHE_DIR / f'doc_{f}.npz') for f in ('llm', 'llm_type', 'llm_for')}
            llm_idf = sp.diags(bm25_idf(all_fields + llm_doc['llm']))
            self.llm_bm25 = SparseScorer(bm25_matrix(llm_doc['llm']))
            self.llm_type = SparseScorer(row_normalized(binary_tf(llm_doc['llm_type']) @ llm_idf))
            self.llm_for = SparseScorer(row_normalized(binary_tf(llm_doc['llm_for']) @ llm_idf))
            role = np.load(CACHE_DIR / 'llm_role.npy')
            self.llm_item = torch.tensor(np.concatenate([role, (role.sum(axis=1, keepdims=True) == 0)], axis=1),
                                         dtype=torch.float32, device=DEVICE)
            self.llm_emb = torch.from_numpy(np.load(CACHE_DIR / 'emb_mpnet_llm.npy')).to(DEVICE)

        lsa = np.load(CACHE_DIR / f'lsa_{svd_dim}.npz')
        self.lsa_items = torch.from_numpy(lsa['items']).to(DEVICE)
        self.lsa_queries = torch.from_numpy(lsa['queries']).to(DEVICE)
        self.dense_items = torch.from_numpy(np.load(CACHE_DIR / f'{dense_run}_items.npy')).to(DEVICE)
        self.dense_train = np.load(CACHE_DIR / f'{dense_run}_train.npy')
        self.dense_test = np.load(CACHE_DIR / f'{dense_run}_test.npy')
        self.cat_items = torch.from_numpy(np.load(CACHE_DIR / 'cat_items.npy')).to(DEVICE).float()
        self.cat_train = np.load(CACHE_DIR / 'cat_train.npy')
        self.cat_test = np.load(CACHE_DIR / 'cat_test.npy')

        meta = np.load(CACHE_DIR / 'meta.npz')
        # Encoder f is only compared against queries it never trained on; seen queries would mark their gold items.
        self.dense_hubs = []
        for f in range(N_FOLDS):
            unseen = np.concatenate([self.dense_train[meta['folds'] == f], self.dense_test[f]])
            unseen, items = torch.from_numpy(unseen).to(DEVICE), self.dense_items[f]
            self.dense_hubs.append(Hub((unseen[i:i + 2048] @ items.T for i in range(0, len(unseen), 2048)),
                                       (items[i:i + 2048] @ unseen.T for i in range(0, n_items, 2048)), n_items))

        self.tops = {n: np.load(CACHE_DIR / f'top_{n}.npy', mmap_mode='r') for n in lists}
        hits = sum(np.bincount(np.asarray(t[:, :100]).ravel(), minlength=n_items) for t in self.tops.values())
        lengths = np.asarray(all_fields.sum(axis=1)).ravel()
        self.item = torch.tensor(np.stack([meta['no_description'].astype(np.float32),
                                           np.log1p(np.asarray(doc['title'].sum(axis=1)).ravel()),
                                           np.log1p(lengths), np.log1p(hits)], axis=1), dtype=torch.float32, device=DEVICE)
        self.n_items = n_items

    def chunk(self, q_rows, fold):
        """Features of one chunk. fold is the encoder that may score these queries, or None for test queries."""
        n = len(q_rows)
        fused = torch.zeros(n, self.n_items, device=DEVICE)
        positions = torch.arange(1, TOP + 1, device=DEVICE, dtype=torch.float32).expand(n, -1)
        ranks = []
        for name, weight in zip(self.lists, self.weights):
            rows = torch.as_tensor(np.asarray(self.tops[name][q_rows]).astype(np.int64), device=DEVICE)
            fused.scatter_add_(1, rows, weight / (RRF_K + positions))
            ranks.append(torch.full((n, self.n_items), float(TOP + 1), device=DEVICE).scatter_(1, rows, positions))
        rrf, cand = fused.topk(self.n_candidates, dim=1)
        take = lambda scores: scores.gather(1, cand)

        q = self.q_concat[q_rows]
        col = {'rrf_score': rrf}
        total = 0
        for f, (w, _, _) in BM25_PARAMS.items():
            col[f'bm25_{f}'] = take(self.field[f](q))
            total = total + w * col[f'bm25_{f}']
        col['bm25_total'] = total
        col['bm25_item_z'], col['bm25_reverse_rank'] = self.bm25_hub(total, cand)
        col['tfidf_word'] = take(self.word(self.q_word[q_rows]))
        col['tfidf_char'] = take(self.char(self.q_char[q_rows]))

        each = self.q_review[(q_rows[:, None] * 5 + np.arange(5)).ravel()]
        expanded = cand[:, None, :].expand(n, 5, -1)
        per_review = self.total(each).view(n, 5, -1).gather(2, expanded)
        col['review_mean_score'] = per_review.mean(dim=1)
        col['review_max_score'] = per_review.max(dim=1).values
        col['review_min_score'] = per_review.min(dim=1).values
        col['review_score_std'] = per_review.std(dim=1)
        col['review_title_hits'] = (self.field['title'](each).view(n, 5, -1).gather(2, expanded) > 0).float().sum(dim=1)

        binary = self.q_binary[q_rows]
        col['brand_match'] = take(self.brand(binary))
        col['title_coverage'] = take(self.title_coverage(binary))
        col['model_number_match'] = take(self.code(binary))
        col['title_model_number'] = take(self.title_code(binary))
        col['number_overlap'] = take(self.number(binary))

        col['lsa_similarity'] = take(self.lsa_queries[torch.as_tensor(q_rows, device=DEVICE)] @ self.lsa_items.T)
        if fold is None:
            test_rows = q_rows - self.n_train
            encoders = range(N_FOLDS)
            h_q = [torch.from_numpy(self.dense_test[f][test_rows]).to(DEVICE) for f in encoders]
            c_q = [torch.from_numpy(self.cat_test[f][test_rows]).to(DEVICE).float() for f in encoders]
        else:
            encoders = [fold]
            h_q = [torch.from_numpy(self.dense_train[q_rows]).to(DEVICE)]
            c_q = [torch.from_numpy(self.cat_train[q_rows]).to(DEVICE).float()]
        similarities = [take(h @ self.dense_items[f].T) for h, f in zip(h_q, encoders)]
        corrected = [self.dense_hubs[f](s, cand) for s, f in zip(similarities, encoders)]
        col['dense_similarity'] = sum(similarities) / len(h_q)
        col['dense_item_z'] = sum(z for z, _ in corrected) / len(h_q)
        col['dense_reverse_rank'] = sum(rank for _, rank in corrected) / len(h_q)
        col['category_agreement'] = sum(take(c @ self.cat_items[f].T) for c, f in zip(c_q, encoders)) / len(c_q)

        review_rows = (q_rows[:, None] * 5 + np.arange(5)).ravel()
        for name, (items, titles, reviews) in self.embeddings.items():
            r = torch.from_numpy(np.asarray(reviews[review_rows])).to(DEVICE)
            per_review = (r @ items.T).view(n, 5, -1).gather(2, expanded).float()
            col[f'{name}_review_max'] = per_review.max(dim=1).values
            col[f'{name}_review_mean'] = per_review.mean(dim=1)
            mean_query = F.normalize(r.view(n, 5, -1).float().mean(dim=1), dim=-1).half()
            col[f'{name}_similarity'] = take(mean_query @ items.T).float()
            col[f'{name}_title_similarity'] = take(mean_query @ titles.T).float()

        if self.llm:
            col['bm25_llm'] = take(self.llm_bm25(q))
            col['bm25_llm_review_max'] = self.llm_bm25(each).view(n, 5, -1).gather(2, expanded).max(dim=1).values
            col['llm_type_coverage'] = take(self.llm_type(binary))
            col['llm_for_coverage'] = take(self.llm_for(binary))
            r = torch.from_numpy(np.asarray(self.embeddings['mpnet'][2][review_rows])).to(DEVICE)
            col['llm_mpnet_review_max'] = (r @ self.llm_emb.T).view(n, 5, -1).gather(2, expanded).float().max(dim=1).values
            mean_query = F.normalize(r.view(n, 5, -1).float().mean(dim=1), dim=-1).half()
            col['llm_mpnet_similarity'] = take(mean_query @ self.llm_emb.T).float()
            for name in ('bm25_llm', 'llm_type_coverage', 'llm_mpnet_similarity'):
                x = col[name]
                col[f'{name}_query_z'] = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6)

        columns = [col[name] for name in score_names(self.embedding_names)]
        for name in per_query_names(self.embedding_names):
            x = col[name]
            columns.append((x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-6))
        columns += [torch.log(take(rank)) for rank in ranks]
        features = torch.stack(columns, dim=2)
        features = torch.cat([features, self.item[cand]], dim=2)
        if self.era:
            years = self.review_years[torch.as_tensor(q_rows, device=DEVICE)]
            features = torch.cat([features, era_features(cand, years, self.era_items)], dim=2)
        if self.llm:
            features = torch.cat([features, torch.stack([col[name] for name in LLM[:9]], dim=2), self.llm_item[cand]], dim=2)
        return cand.cpu().numpy().astype(np.int32), features.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--lists', nargs='+', required=True)
    parser.add_argument('--weights', nargs='+', type=float, help='RRF weight per list; 1 for all lists by default')
    parser.add_argument('--candidates', type=int, default=500)
    parser.add_argument('--svd_dim', type=int, default=256)
    parser.add_argument('--dense_run', default='dense', help='cached bi-encoder of step 2')
    parser.add_argument('--embeddings', nargs='*', default=[], help='frozen encoders of encode_text.py')
    parser.add_argument('--era', action='store_true', help='add review-date features (needs step 2c)')
    parser.add_argument('--llm', action='store_true', help='add features of the generated item text (needs step 1b '
                        'and encode_text.py --parts llm for mpnet)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    n_queries = len(meta['query_ids'])
    builder = Builder(args.lists, args.weights or [1.0] * len(args.lists), args.candidates, n_train, args.svd_dim,
                      args.dense_run, args.embeddings, args.era, args.llm)
    names = feature_names(args.lists, args.embeddings, args.era, args.llm)
    features = np.lib.format.open_memmap(CACHE_DIR / f'feat_{args.name}.npy', mode='w+', dtype=np.float32,
                                         shape=(n_queries, args.candidates, len(names)))
    candidates = np.zeros((n_queries, args.candidates), dtype=np.int32)

    groups = [(np.flatnonzero(folds == f), f) for f in range(N_FOLDS)] + [(np.arange(n_train, n_queries), None)]
    with torch.no_grad():
        for rows, fold in groups:
            for start in range(0, len(rows), CHUNK):
                part = rows[start:start + CHUNK]
                candidates[part], features[part] = builder.chunk(part, fold)
            print(f'features done for {"test" if fold is None else f"fold {fold}"}', flush=True)
    features.flush()
    np.save(CACHE_DIR / f'cand_{args.name}.npy', candidates)
    np.save(CACHE_DIR / f'names_{args.name}.npy', np.array(names))
    val = np.flatnonzero(folds == 0)
    log_result(f'rrf_{args.name}', recall_curve(candidates[val], gold[val], ks=(10, 50, 100, 200, 500)))


if __name__ == '__main__':
    main()
