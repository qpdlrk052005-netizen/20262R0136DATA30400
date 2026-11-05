"""Lexical retrieval building blocks (lecture 9): BM25, TF-IDF and exact scoring of the full catalog.

A lexical score is a dot product between a query term vector and a document term vector, so scoring all
50k items is one sparse matrix product. It is exact (no pruning); the GPU is used only for speed.
"""
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from common import clean_text, tokenize

FIELDS = ('title', 'store', 'features', 'description')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# field: (weight, k1, b). Starts from the plan's 2.5 / 1.0 / 0.5; tuned with step1_lexical.py --tune.
BM25_PARAMS = {'title': (4.0, 1.2, 1.0), 'store': (1.0, 1.2, 0.75),
               'features': (1.0, 1.2, 1.0), 'description': (0.25, 0.6, 0.75)}


def build_counts(catalog, queries, min_review_df=5):
    """Term counts over one vocabulary: every catalog term, plus review-only terms with df >= min_review_df.

    Every catalog term is kept: a model number with df = 1 identifies its product exactly. Review-only terms
    can never match lexically, so BM25 ignores them; they only feed the dense model.
    Returns (field name -> [n_items, V] counts, [5 * n_queries, V] per-review counts, list of V terms).
    """
    n = len(catalog)
    texts = [clean_text(item.get(f)) for f in FIELDS for item in catalog]
    texts += [clean_text(r.get('text')) for q in queries for r in q['reviews']]
    vectorizer = CountVectorizer(analyzer=tokenize, dtype=np.float32)
    counts = vectorizer.fit_transform(texts).tocsr()
    n_fields = len(FIELDS) * n
    keep = np.flatnonzero((doc_freq(counts[:n_fields]) > 0) | (doc_freq(counts[n_fields:]) >= min_review_df))
    counts = counts[:, keep].tocsr()
    counts.sort_indices()
    doc_counts = {f: counts[i * n:(i + 1) * n] for i, f in enumerate(FIELDS)}
    return doc_counts, counts[n_fields:], vectorizer.get_feature_names_out()[keep]


def sum_reviews(review_matrix, n_reviews=5):
    """Counts of the five concatenated reviews of each query."""
    n_queries = review_matrix.shape[0] // n_reviews
    block = sp.kron(sp.eye(n_queries, format='csr', dtype=np.float32), np.ones((1, n_reviews), dtype=np.float32),
                    format='csr')
    return (block @ review_matrix).tocsr()


def doc_freq(counts):
    """Documents containing each term. Reads the sparsity pattern only: 'counts > 0' would sort counts in place."""
    return np.bincount(counts.indices, minlength=counts.shape[1]).astype(np.float32)


def bm25_idf(counts):
    """IDF(t) = log((N - n(t) + 0.5) / (n(t) + 0.5) + 1)."""
    df = doc_freq(counts)
    return np.log((counts.shape[0] - df + 0.5) / (df + 0.5) + 1.0)


def bm25_matrix(counts, k1=1.2, b=0.75):
    """Per-document BM25 term weights IDF(t) * f (k1 + 1) / (f + k1 (1 - b + b |d| / avgdl))."""
    counts = counts.tocsr()
    length = np.asarray(counts.sum(axis=1)).ravel()
    norm = k1 * (1.0 - b + b * length / max(length.mean(), 1e-9))
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    weights = counts.copy()
    weights.data = bm25_idf(counts)[counts.indices] * counts.data * (k1 + 1.0) / (counts.data + norm[rows])
    return weights.astype(np.float32)


def field_bm25(doc_counts, params=BM25_PARAMS):
    """Field-weighted BM25: a weighted sum of per-field BM25 scores is one term-weight matrix."""
    return sum(w * bm25_matrix(doc_counts[f], k1, b) for f, (w, k1, b) in params.items() if w > 0).tocsr()


def log_tf(counts):
    """tf = 1 + log10(count) on non-zero entries (lecture 2)."""
    tf = counts.astype(np.float32).tocsr(copy=True)
    tf.data = 1.0 + np.log10(tf.data)
    return tf


def binary_tf(counts):
    """1 for every term in the query: the plain sum over t in q of the BM25 formula."""
    binary = counts.astype(np.float32).tocsr(copy=True)
    binary.data = np.ones_like(binary.data)
    return binary


def review_query(counts, review_idf):
    """Query vector for long review text: dampened tf times rarity among review sets, so that words every
    review uses ('great', 'love') stop dominating. review_idf is sp.diags(bm25_idf(all review sets))."""
    return (log_tf(counts) @ review_idf).tocsr()


class WordTfidf:
    """TF-IDF cosine (lecture 9). IDF is also applied to queries: our queries are long review sets, where the
    usual short-query convention lets generic words dominate."""

    def __init__(self, doc_counts):
        self.idf = sp.diags(np.log10(doc_counts.shape[0] / np.maximum(doc_freq(doc_counts), 1)).astype(np.float32))
        self.doc_matrix = normalize(log_tf(doc_counts) @ self.idf).tocsr()

    def encode_queries(self, counts):
        return normalize(log_tf(counts) @ self.idf).tocsr()


class SparseScorer:
    """All-catalog scores for a chunk of sparse query vectors: q @ doc_matrix.T as a [n, n_docs] tensor."""

    def __init__(self, doc_matrix, device=DEVICE):
        self.device = device
        self.n_terms = doc_matrix.shape[1]
        doc_matrix = doc_matrix.tocsr().astype(np.float32)
        if device == 'cuda':
            self.docs = torch.sparse_csr_tensor(torch.from_numpy(doc_matrix.indptr.astype(np.int32)),
                                                torch.from_numpy(doc_matrix.indices.astype(np.int32)),
                                                torch.from_numpy(doc_matrix.data), size=doc_matrix.shape,
                                                device=device)
        else:
            self.docs = doc_matrix.T.tocsr()

    def __call__(self, q):
        if self.device != 'cuda':
            return torch.from_numpy((q @ self.docs).toarray())
        q = q.tocoo()
        dense = torch.zeros(self.n_terms, q.shape[0], device=self.device)
        rows = torch.from_numpy(q.col.astype(np.int64)).to(self.device)
        cols = torch.from_numpy(q.row.astype(np.int64)).to(self.device)
        dense[rows, cols] = torch.from_numpy(q.data.astype(np.float32)).to(self.device)
        return (self.docs @ dense).T


def chunk_size(n_terms, budget=8e7):
    """Query rows per chunk so that the dense [n_terms, chunk] float32 block stays near 320 MB."""
    return int(max(16, min(512, budget // n_terms)))


def top_k(score_fn, q_matrix, k, chunk, group=1):
    """Top-k catalog rows and scores per query. score_fn maps `group` sparse rows per query to [n, n_docs] scores."""
    n = q_matrix.shape[0] // group
    top_rows = np.empty((n, k), dtype=np.int32)
    top_scores = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        scores, rows = torch.topk(score_fn(q_matrix[start * group:(start + chunk) * group]), k, dim=1)
        top_rows[start:start + chunk] = rows.cpu().numpy()
        top_scores[start:start + chunk] = scores.cpu().numpy()
    return top_rows, top_scores
