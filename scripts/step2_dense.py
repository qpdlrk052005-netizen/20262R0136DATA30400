"""Step 2. Dense retrieval: TF-IDF -> truncated SVD -> self-trained bi-encoder, optionally with frozen embeddings.

  z = SVD(TF-IDF(text)), fitted on the provided items and reviews only (no labels). With --embeddings, z also holds
  the frozen sentence embeddings of encode_text.py; without it no external weights are involved.
  h_q = normalize(f(z_q)), h_d = normalize(g(z_d)), trained from scratch on the 20,000 query-item pairs with
  list-wise contrastive loss over in-batch and BM25 hard negatives (lecture 10).

Multi-task learning with a category head on both towers, L_rank + lambda * L_CE (lecture 11), is available through
--cat_weight. It lowered Recall@10 here, so category information comes from two separate softmax classifiers on
sparse TF-IDF instead, one for reviews and one for items, which are far more accurate than a head on the towers.

Cross-fitting: encoder f is trained without fold f, and only encoder f embeds the queries of fold f. Every score a
training query gets therefore comes from a model that never saw that query or its gold item, which is the same
situation as a test query. Otherwise the rerankers of steps 4-5 would learn to trust an overfitted dense score.
The classifiers are cross-fitted the same way. Fold 0 is the validation set. Test queries use the average over the
five encoders.

Usage: python scripts/step2_dense.py --embeddings mpnet --epochs 30 --run_name dense_best
"""
import argparse

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize

from common import CACHE_DIR, N_FOLDS, OUTPUT_DIR, log_result, recall_curve, write_submission
from lexical import DEVICE, doc_freq, log_tf
from set_seed import seed_everything

TOP = 1000
DOC_FIELD_WEIGHTS = {'title': 3.0, 'store': 1.0, 'features': 1.0, 'description': 1.0}


def tfidf_inputs():
    """L2-normalized TF-IDF rows of items and review sets, sharing one IDF."""
    docs = sum(w * sp.load_npz(CACHE_DIR / f'doc_{f}.npz') for f, w in DOC_FIELD_WEIGHTS.items())
    corpus = sp.vstack([docs, sp.load_npz(CACHE_DIR / 'q_concat.npz')]).tocsr()
    idf = sp.diags(np.log10(corpus.shape[0] / np.maximum(doc_freq(corpus), 1)).astype(np.float32))
    x = normalize(log_tf(corpus) @ idf).tocsr()
    return x[:docs.shape[0]], x[docs.shape[0]:]


def sparse_tensor(x):
    x = x.tocoo()
    indices = torch.from_numpy(np.vstack([x.row, x.col]).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(x.data), x.shape, device=DEVICE).coalesce()


def lsa_inputs(dim, seed):
    """Randomized truncated SVD of the TF-IDF matrix: X ~ U S V^T (lecture 3)."""
    path = CACHE_DIR / f'lsa_{dim}.npz'
    if path.exists():
        data = np.load(path)
        return data['items'], data['queries']
    items, queries = tfidf_inputs()
    torch.manual_seed(seed)
    u, s, _ = torch.svd_lowrank(sparse_tensor(sp.vstack([items, queries])), q=dim + 16, niter=4)
    z = F.normalize(u[:, :dim] * s[:dim], dim=1).cpu().numpy()
    items, queries = z[:items.shape[0]], z[items.shape[0]:]
    np.savez(path, items=items, queries=queries)
    return items, queries


def embedding_inputs(names):
    """Frozen sentence embeddings (encode_text.py): items, and the mean of the five reviews of each query."""
    items, queries = [], []
    for name in names:
        items.append(np.load(CACHE_DIR / f'emb_{name}_items.npy').astype(np.float32))
        reviews = np.load(CACHE_DIR / f'emb_{name}_reviews.npy').astype(np.float32)
        queries.append(normalize(reviews.reshape(-1, 5, reviews.shape[1]).mean(axis=1)))
    return items, queries


def train_classifier(x, labels, n_classes, steps=150, lr=0.5, weight_decay=1e-6):
    """Multinomial logistic regression (lecture 5) on sparse TF-IDF rows, trained on the full batch."""
    weights = torch.zeros(x.shape[1], n_classes, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        loss = F.cross_entropy(torch.sparse.mm(x, weights), labels) + weight_decay * (weights * weights).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return weights.detach()


@torch.no_grad()
def class_probs(x, weights):
    return torch.sparse.mm(x, weights).softmax(dim=1).half().cpu().numpy()


class Tower(nn.Module):
    """Small MLP with a linear skip path, so training starts close to plain LSA similarity."""

    def __init__(self, dim, hidden, out, dropout):
        super().__init__()
        self.skip = nn.Linear(dim, out, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out))

    def forward(self, z):
        return F.normalize(self.skip(z) + self.mlp(z), dim=-1)


class BiEncoder(nn.Module):
    def __init__(self, dim, hidden, out, n_categories, dropout):
        super().__init__()
        self.query = Tower(dim, hidden, out, dropout)
        self.item = Tower(dim, hidden, out, dropout)
        self.category = nn.Linear(out, n_categories)


def train_encoder(z_items, z_queries, gold, hard, category, rows, args, seed):
    """Train on the query rows given. hard is [n_queries, H] BM25 negatives; the gold item is masked out of the loss."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    torch.manual_seed(seed)
    model = BiEncoder(z_items.shape[1], args.hidden, args.out_dim, args.n_categories, args.dropout).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * ((len(rows) + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    rows = torch.as_tensor(rows, device=DEVICE)
    model.train()
    for _ in range(args.epochs):
        for batch in rows[torch.randperm(len(rows), generator=generator, device=DEVICE)].split(args.batch_size):
            positives = gold[batch]
            picks = torch.randint(hard.shape[1], (len(batch), args.hard_negs), generator=generator, device=DEVICE)
            negatives = hard[batch].gather(1, picks).flatten()
            h_q = model.query(z_queries[batch])
            h_pos = model.item(z_items[positives])
            h_neg = model.item(z_items[negatives])
            logits = h_q @ torch.cat([h_pos, h_neg]).T / args.temperature
            is_own_gold = negatives[None, :] == positives[:, None]
            logits[:, len(batch):] = logits[:, len(batch):].masked_fill(is_own_gold, float('-inf'))
            targets = torch.arange(len(batch), device=DEVICE)
            loss = F.cross_entropy(logits, targets)
            if args.cat_weight > 0:
                labels = category[batch]
                loss = loss + args.cat_weight * (F.cross_entropy(model.category(h_q), labels)
                                                 + F.cross_entropy(model.category(h_pos), labels))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
    return model.eval()


@torch.no_grad()
def embed(tower, z, chunk=8192):
    return torch.cat([tower(z[i:i + chunk]) for i in range(0, len(z), chunk)])


def top_dense(h_q, h_items, k=TOP, chunk=2048):
    """Top-k catalog rows by the summed similarity over encoders. h_q and h_items are lists with one tensor per encoder."""
    rows = np.empty((len(h_q[0]), k), dtype=np.int32)
    for i in range(0, len(h_q[0]), chunk):
        scores = sum(q[i:i + chunk] @ d.T for q, d in zip(h_q, h_items))
        rows[i:i + chunk] = scores.topk(k, dim=1).indices.cpu().numpy()
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--svd_dim', type=int, default=256)
    parser.add_argument('--embeddings', nargs='*', default=[], help='frozen encoders to add to the SVD input')
    parser.add_argument('--run_name', default='dense')
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--out_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--hard_negs', type=int, default=1)
    parser.add_argument('--hard_pool', type=int, default=200, help='BM25 ranks that hard negatives are drawn from')
    parser.add_argument('--cat_weight', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args(argv)


def load_inputs(args):
    meta = np.load(CACHE_DIR / 'meta.npz')
    z_items, z_queries = lsa_inputs(args.svd_dim, args.seed)
    extra_items, extra_queries = embedding_inputs(args.embeddings)
    z_items = np.concatenate([z_items] + extra_items, axis=1)
    z_queries = np.concatenate([z_queries] + extra_queries, axis=1)
    args.n_categories = len(meta['taxonomy'])
    n_train = int(meta['n_train'])
    return {'meta': meta, 'n_train': n_train, 'folds': meta['folds'], 'gold_np': meta['gold'],
            'z_items': torch.from_numpy(z_items).to(DEVICE), 'z_queries': torch.from_numpy(z_queries).to(DEVICE),
            'gold': torch.as_tensor(meta['gold'], device=DEVICE),
            'category': torch.as_tensor(meta['category'], device=DEVICE),
            'hard': torch.as_tensor(np.load(CACHE_DIR / 'top_bm25.npy', mmap_mode='r')[:n_train, :args.hard_pool].astype(np.int64),
                                    device=DEVICE)}


def main():
    args = parse_args()
    seed_everything(args.seed)
    data = load_inputs(args)
    n_train, folds, gold = data['n_train'], data['folds'], data['gold_np']
    z_items, z_queries, categories = data['z_items'], data['z_queries'], data['category']
    n_test = z_queries.shape[0] - n_train
    x_items, x_queries = tfidf_inputs()
    all_items, test_queries = sparse_tensor(x_items), sparse_tensor(x_queries[n_train:])

    q_train = np.zeros((n_train, args.out_dim), dtype=np.float32)
    q_test, h_items = [], []
    cat_train = np.zeros((n_train, args.n_categories), dtype=np.float16)
    cat_test = np.zeros((N_FOLDS, n_test, args.n_categories), dtype=np.float16)
    cat_items = np.zeros((N_FOLDS, z_items.shape[0], args.n_categories), dtype=np.float16)
    top = np.zeros((n_train + n_test, TOP), dtype=np.int32)

    for f in range(N_FOLDS):
        train_rows, held_out = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        model = train_encoder(z_items, z_queries, data['gold'], data['hard'], categories, train_rows, args, args.seed + f)
        items = embed(model.item, z_items)
        queries = embed(model.query, z_queries[torch.as_tensor(held_out, device=DEVICE)])
        q_train[held_out] = queries.cpu().numpy()
        top[held_out] = top_dense([queries], [items])
        q_test.append(embed(model.query, z_queries[n_train:]))
        h_items.append(items)
        log_result(f'dense_fold{f}', recall_curve(top[held_out], gold[held_out]))
        del model

        labels = categories[torch.as_tensor(train_rows, device=DEVICE)]
        item_weights = train_classifier(sparse_tensor(x_items[gold[train_rows]]), labels, args.n_categories)
        cat_items[f] = class_probs(all_items, item_weights)
        del item_weights
        query_weights = train_classifier(sparse_tensor(x_queries[train_rows]), labels, args.n_categories)
        cat_train[held_out] = class_probs(sparse_tensor(x_queries[held_out]), query_weights)
        cat_test[f] = class_probs(test_queries, query_weights)
        del query_weights, labels
        truth = data['meta']['category'][held_out]
        log_result(f'category_fold{f}', {'query_top1': round(float((cat_train[held_out].argmax(1) == truth).mean()), 4),
                                         'item_top1': round(float((cat_items[f][gold[held_out]].argmax(1) == truth).mean()), 4)})

    val = np.flatnonzero(folds == 0)
    log_result(args.run_name, recall_curve(top[val], gold[val]))
    top[n_train:] = top_dense(q_test, h_items)
    np.save(CACHE_DIR / f'top_{args.run_name}.npy', top)
    np.save(CACHE_DIR / f'{args.run_name}_train.npy', q_train)
    np.save(CACHE_DIR / f'{args.run_name}_test.npy', torch.stack(q_test).cpu().numpy())
    np.save(CACHE_DIR / f'{args.run_name}_items.npy', torch.stack(h_items).cpu().numpy())
    np.save(CACHE_DIR / 'cat_train.npy', cat_train)
    np.save(CACHE_DIR / 'cat_test.npy', cat_test)
    np.save(CACHE_DIR / 'cat_items.npy', cat_items)

    catalog_ids = data['meta']['catalog_ids']
    write_submission(OUTPUT_DIR / f'{args.run_name}_submission.csv', data['meta']['query_ids'][n_train:].tolist(),
                     catalog_ids[top[n_train:, :10]].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
