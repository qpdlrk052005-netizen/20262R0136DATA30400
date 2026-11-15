"""Step 4. Neural reranking with the learning-to-rank losses of lecture 10.

A small network s(q, d) rescores the fused candidates. All candidates were ranked highly by some retriever, so they
are hard negatives by construction, and the gold item is only a positive when retrieval actually found it.

  pair-wise  L = -log sigma(s(q, d+) - s(q, d-))
  list-wise  L = -log softmax(s(q, candidates))[d+]

The number of epochs is selected by Recall@10 on fold 0; the models are then retrained on all training queries.

Usage: python scripts/step4_rerank.py --name best --loss list --all_features --run_name network_best --cross_fit
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CACHE_DIR, N_FOLDS, OUTPUT_DIR, TOP_K, log_result, recall_curve, write_submission
from lexical import DEVICE
from set_seed import seed_everything
from step6_ensemble import ranked_rows, standardized

SEARCH_FEATURES = ('bm25_', 'dense_', 'rrf_score', 'log_rank_')
LOG_SCALED = ('bm25_title', 'bm25_store', 'bm25_features', 'bm25_description', 'bm25_total', 'bm25_llm', 'review_',
              'model_number',
              'title_model', 'number_')


class Scorer(nn.Module):
    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict(model, x, chunk=512):
    model.eval()
    return torch.cat([model(x[i:i + chunk]) for i in range(0, len(x), chunk)]).cpu().numpy()


def train_scorer(x, labels, args, seed, val=None, stop_epoch=None):
    """x is [n_queries, C, F] on the GPU and labels [n_queries] is the gold position.
    With val = (x, candidates, gold) the weights of the best epoch are kept. Returns (model, best epoch)."""
    torch.manual_seed(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    model = Scorer(x.shape[2], args.hidden, args.dropout).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * ((len(x) + args.batch_size - 1) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best_recall, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, (stop_epoch or args.epochs) + 1):
        model.train()
        for batch in torch.randperm(len(x), generator=generator, device=DEVICE).split(args.batch_size):
            if args.loss == 'list':
                loss = F.cross_entropy(model(x[batch]), labels[batch])
            else:
                picks = torch.randint(x.shape[1], (len(batch), args.negatives), generator=generator, device=DEVICE)
                positive = model(x[batch, labels[batch]])
                negative = model(x[batch[:, None], picks])
                valid = picks != labels[batch, None]
                loss = (F.softplus(negative - positive[:, None]) * valid).sum() / valid.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        if val is not None:
            recall = recall_curve(ranked_rows(predict(model, val[0]), val[1]), val[2], ks=(10,))['R@10']
            if recall > best_recall:
                best_recall, best_epoch, best_state = recall, epoch, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='best')
    parser.add_argument('--run_name', default='network_best')
    parser.add_argument('--loss', default='list', choices=['pair', 'list'])
    parser.add_argument('--all_features', action='store_true', help='use every feature, not only BM25 and dense ones')
    parser.add_argument('--train_candidates', type=int, default=200)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--negatives', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seeds', type=int, default=3, help='average this many models')
    parser.add_argument('--cross_fit', action='store_true', help='also score every training query with a model that never saw it')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    names = [str(n) for n in np.load(CACHE_DIR / f'names_{args.name}.npy')]
    columns = np.array([i for i, n in enumerate(names) if args.all_features or n.startswith(SEARCH_FEATURES)])
    log_scaled = [i for i, c in enumerate(columns) if names[c].startswith(LOG_SCALED) and not names[c].endswith('_z')]
    features = np.load(CACHE_DIR / f'feat_{args.name}.npy', mmap_mode='r')
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    n_candidates = features.shape[1]

    def load(rows, depth):
        x = np.asarray(features[rows, :depth])[:, :, columns]
        x[..., log_scaled] = np.log1p(np.maximum(x[..., log_scaled], 0))
        return x

    # Scales come from the training folds; candidates of every query go through the same transform.
    sample = load(np.flatnonzero(folds != 0)[::8], args.train_candidates).reshape(-1, len(columns))
    mean = torch.tensor(sample.mean(axis=0), device=DEVICE)
    std = torch.tensor(sample.std(axis=0) + 1e-6, device=DEVICE)
    del sample

    def tensor(rows, depth):
        return (torch.from_numpy(load(rows, depth)).to(DEVICE) - mean) / std

    def training_set(rows):
        hits = candidates[rows, :args.train_candidates] == gold[rows, None]
        answerable = hits.any(axis=1)
        return tensor(rows[answerable], args.train_candidates), torch.as_tensor(hits[answerable].argmax(axis=1), device=DEVICE)

    val = np.flatnonzero(folds == 0)
    x_val = tensor(val, n_candidates)
    x, labels = training_set(np.flatnonzero(folds != 0))
    val_scores, best_epochs = 0, []
    for i in range(args.seeds):
        model, best_epoch = train_scorer(x, labels, args, args.seed + i, val=(x_val, candidates[val], gold[val]))
        val_scores = val_scores + standardized(predict(model, x_val))
        best_epochs.append(best_epoch)
    stop_epoch = int(np.median(best_epochs))
    log_result(args.run_name, {**recall_curve(ranked_rows(val_scores, candidates[val]), gold[val], ks=(1, 5, 10, 50, 100)),
                               'loss': args.loss, 'features': len(columns), 'seeds': args.seeds, 'epochs': stop_epoch})
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', val_scores)
    del x, labels, x_val

    if args.cross_fit:
        out_of_fold = np.zeros((n_train, n_candidates), dtype=np.float32)
        for f in range(N_FOLDS):
            x, labels = training_set(np.flatnonzero(folds != f))
            model = train_scorer(x, labels, args, args.seed + f, stop_epoch=stop_epoch)[0]
            del x, labels
            held_out = np.flatnonzero(folds == f)
            out_of_fold[held_out] = predict(model, tensor(held_out, n_candidates))
        np.save(CACHE_DIR / f'scores_{args.run_name}_oof.npy', out_of_fold)

    x, labels = training_set(np.arange(n_train))
    models = [train_scorer(x, labels, args, args.seed + i, stop_epoch=stop_epoch)[0] for i in range(args.seeds)]
    del x, labels
    test_rows = np.arange(n_train, len(candidates))
    test_scores = np.zeros((len(test_rows), n_candidates), dtype=np.float32)
    for i in range(0, len(test_rows), 2000):
        x = tensor(test_rows[i:i + 2000], n_candidates)
        test_scores[i:i + 2000] = sum(standardized(predict(model, x)) for model in models)
        del x
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', test_scores)
    ranked = ranked_rows(test_scores, candidates[test_rows])[:, :TOP_K]
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / f'{args.run_name}_submission.csv', meta['query_ids'][test_rows].tolist(),
                     catalog_ids[ranked].tolist(), catalog_ids.tolist())


if __name__ == '__main__':
    main()
