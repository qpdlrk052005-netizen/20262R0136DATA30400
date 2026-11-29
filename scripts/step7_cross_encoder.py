"""Step 7. Cross-encoder reranking of the top candidates (lecture 11, multi-stage ranking pipeline).

Reviews and item text go through one transformer together, so individual review words can attend to individual item
words, which a bi-encoder cannot do. It is too slow for the whole catalog, so it only rescores the top candidates of
the previous stage, and its score is blended with that stage using a weight chosen on the validation fold.

Training uses the list-wise softmax loss of lecture 10 over the gold item and hard negatives from the retrieved
candidates. The gold item is added to training groups only; validation and test rescore what retrieval found.

--decoys trains a second, specialised model. In almost every miss, items ranked above the gold item match the reviews
literally better (model number, brand, title words) without being the product, so that many negatives of each group
are such literal decoys. It is blended on top of the first model with --base cross_best.

The default is ELECTRA-base with reviews cut at 64 tokens, which needs a 24 GB GPU. On fold 0 it beat MiniLM-L6
(0.7300; 0.7278 with 64 tokens, so length alone did not help) and MiniLM-L12 (0.7375) with R@10 0.7412.

--per_review reads every review on its own: the five (review, item) pairs go through the same cross-encoder, and their
scores are combined into one item score, on which the list-wise loss acts. mean, max and lse (log-sum-exp) combine the
scores; attn weights them by attention over the reviews' [CLS] vectors; mlp adds a small network over mean, max and
attention pooled [CLS] vectors. attn and mlp start out equal to mean (zero-initialised), so one decisive review can win
without every review having to match. Reviews are not ordered, and there is no loss on single reviews.

--checkpoint with --reuse loads another run's model, e.g. to rescore more candidates or to blend a second model on top.
A saved <checkpoint>_all.pt is then reused for the test set instead of retraining.

The starting checkpoint was trained on MS MARCO passage ranking only. See "Pretrained models" in README.md.

Usage: python scripts/step7_cross_encoder.py --name best --base blend_best --retrain_all
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (CACHE_DIR, DEFAULT_DATA_DIR, OUTPUT_DIR, TOP_K, clean_text, load_data, log_result, recall_curve,
                    write_submission)
from lexical import DEVICE
from set_seed import seed_everything
from step6_ensemble import ranked_rows, standardized

MODEL = 'cross-encoder/ms-marco-electra-base'


def pack(encoded, width):
    """Token lists as a right-padded array, with their lengths."""
    ids = np.zeros((len(encoded), width), dtype=np.int32)
    lengths = np.zeros(len(encoded), dtype=np.int32)
    for i, tokens in enumerate(encoded):
        tokens = tokens[:width]
        ids[i, :len(tokens)] = tokens
        lengths[i] = len(tokens)
    return ids, lengths


def build_tokens(tokenizer, args):
    """Every review keeps its first tokens, so all five reviews reach the model within the length limit. One file per
    model, because tokenizers differ."""
    path = CACHE_DIR / f'cross_tokens_{args.model.split("/")[-1]}_{args.review_tokens}_{args.item_tokens}.npz'
    if path.exists():
        data = np.load(path)
        return data['q_ids'], data['q_len'], data['d_ids'], data['d_len']
    catalog, train, test, _ = load_data(args.data_dir)
    fields = (' '.join(p for p in (clean_text(it.get(f)).strip() for f in ('title', 'store', 'features', 'description')) if p)
              for it in catalog)
    d_ids, d_len = pack(tokenizer(list(fields), add_special_tokens=False, truncation=True, max_length=args.item_tokens)['input_ids'],
                        args.item_tokens)
    reviews = tokenizer([clean_text(r.get('text')) for q in train + test for r in q['reviews']], add_special_tokens=False,
                        truncation=True, max_length=args.review_tokens)['input_ids']
    queries = [sum(reviews[i:i + 5], []) for i in range(0, len(reviews), 5)]
    q_ids, q_len = pack(queries, 5 * args.review_tokens)
    np.savez(path, q_ids=q_ids, q_len=q_len, d_ids=d_ids, d_len=d_len)
    return q_ids, q_len, d_ids, d_len


def build_review_tokens(tokenizer, args):
    """For --per_review: each review on its own, ids [queries, 5, review_tokens] and lengths [queries, 5]."""
    path = CACHE_DIR / f'cross_review_tokens_{args.model.split("/")[-1]}_{args.review_tokens}.npz'
    if path.exists():
        data = np.load(path)
        return data['r_ids'], data['r_len']
    _, train, test, _ = load_data(args.data_dir)
    reviews = tokenizer([clean_text(r.get('text')) for q in train + test for r in q['reviews']], add_special_tokens=False,
                        truncation=True, max_length=args.review_tokens)['input_ids']
    r_ids, r_len = pack(reviews, args.review_tokens)
    r_ids, r_len = r_ids.reshape(-1, 5, args.review_tokens), r_len.reshape(-1, 5)
    np.savez(path, r_ids=r_ids, r_len=r_len)
    return r_ids, r_len


class Pairs:
    """Builds [CLS] reviews [SEP] item [SEP] batches from the token arrays, or with reviews given, one
    [CLS] review [SEP] item [SEP] sequence per review."""

    def __init__(self, tokens, tokenizer, reviews=None):
        self.q_ids, self.q_len, self.d_ids, self.d_len = tokens
        self.r_ids, self.r_len = reviews if reviews is not None else (None, None)
        self.cls, self.sep = tokenizer.cls_token_id, tokenizer.sep_token_id
        self.q_key = self.q_len if reviews is None else self.r_len.max(axis=1)   # query length used to batch by size

    def review_batch(self, q_rows, d_rows):
        """Five sequences per (query, item) pair, review-major within each pair, and a mask of the non-empty reviews."""
        n_reviews, width_r = self.r_ids.shape[1], self.r_ids.shape[2]
        a_ids, a_len = self.r_ids[q_rows].reshape(-1, width_r), self.r_len[q_rows].reshape(-1)
        d_rows = np.repeat(d_rows, n_reviews)
        b_len = self.d_len[d_rows]
        n = len(a_len)
        width = int((a_len + b_len).max()) + 3
        ids = np.zeros((n, width), dtype=np.int64)
        types = np.zeros((n, width), dtype=np.int64)
        mask = np.zeros((n, width), dtype=np.int64)
        for i in range(n):
            a, b = a_len[i], b_len[i]
            ids[i, 0] = self.cls
            ids[i, 1:a + 1] = a_ids[i, :a]
            ids[i, a + 1] = self.sep
            ids[i, a + 2:a + b + 2] = self.d_ids[d_rows[i], :b]
            ids[i, a + b + 2] = self.sep
            types[i, a + 2:a + b + 3] = 1
            mask[i, :a + b + 3] = 1
        batch = {'input_ids': torch.from_numpy(ids).to(DEVICE), 'token_type_ids': torch.from_numpy(types).to(DEVICE),
                 'attention_mask': torch.from_numpy(mask).to(DEVICE)}
        return batch, torch.from_numpy(self.r_len[q_rows] > 0).to(DEVICE)

    def batch(self, q_rows, d_rows):
        n = len(q_rows)
        q_len, d_len = self.q_len[q_rows], self.d_len[d_rows]
        width = int((q_len + d_len).max()) + 3
        ids = np.zeros((n, width), dtype=np.int64)
        types = np.zeros((n, width), dtype=np.int64)
        mask = np.zeros((n, width), dtype=np.int64)
        for i in range(n):
            a, b = q_len[i], d_len[i]
            ids[i, 0] = self.cls
            ids[i, 1:a + 1] = self.q_ids[q_rows[i], :a]
            ids[i, a + 1] = self.sep
            ids[i, a + 2:a + b + 2] = self.d_ids[d_rows[i], :b]
            ids[i, a + b + 2] = self.sep
            types[i, a + 2:a + b + 3] = 1
            mask[i, :a + b + 3] = 1
        return {'input_ids': torch.from_numpy(ids).to(DEVICE), 'token_type_ids': torch.from_numpy(types).to(DEVICE),
                'attention_mask': torch.from_numpy(mask).to(DEVICE)}


class ReviewPooling(torch.nn.Module):
    """One item score from the five (review, item) pairs, all read by the same cross-encoder."""

    def __init__(self, encoder, mode):
        super().__init__()
        self.encoder, self.mode = encoder, mode
        hidden = encoder.config.hidden_size
        if mode in ('attn', 'mlp'):
            self.attention = torch.nn.Linear(hidden, 1)
            torch.nn.init.zeros_(self.attention.weight)
            torch.nn.init.zeros_(self.attention.bias)
        if mode == 'mlp':
            self.mlp = torch.nn.Sequential(torch.nn.Linear(3 * hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))
            torch.nn.init.zeros_(self.mlp[2].weight)
            torch.nn.init.zeros_(self.mlp[2].bias)

    def head_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith('encoder.')]

    def forward(self, batch, present):
        """present: [pairs, 5] bool, False for empty reviews, which are left out of every pooling."""
        out = self.encoder(**batch, output_hidden_states=self.mode in ('attn', 'mlp'))
        logits = out.logits.float().view(present.shape)
        hidden_off = -1e4
        if self.mode == 'mean':
            return (logits * present).sum(1) / present.sum(1).clamp(min=1)
        if self.mode == 'max':
            return logits.masked_fill(~present, hidden_off).max(1).values
        if self.mode == 'lse':
            return torch.logsumexp(logits.masked_fill(~present, hidden_off), 1) - torch.log(present.sum(1).clamp(min=1).float())
        cls = out.hidden_states[-1][:, 0].float().view(*present.shape, -1)
        weights = torch.softmax(self.attention(cls).squeeze(-1).masked_fill(~present, hidden_off), 1)
        score = (weights * logits).sum(1)
        if self.mode == 'mlp':
            keep = present.unsqueeze(-1)
            pooled = torch.cat([(weights.unsqueeze(-1) * cls).sum(1), (cls * keep).sum(1) / keep.sum(1).clamp(min=1),
                                cls.masked_fill(~keep, hidden_off).max(1).values], dim=-1)
            score = score + self.mlp(pooled).squeeze(-1)
        return score


def pair_scores(model, pairs, q_rows, d_rows):
    """One score per (query row, catalog row) pair."""
    if isinstance(model, ReviewPooling):
        return model(*pairs.review_batch(q_rows, d_rows))
    return model(**pairs.batch(q_rows, d_rows)).logits.squeeze(-1)


def literal_decoys(name, candidates, gold, n_train, depth, keep=20):
    """For each training query, the non-gold candidates whose literal match with the reviews beats the gold item's,
    strongest first, padded with -1. Queries whose gold item was not retrieved get none."""
    names = [str(n) for n in np.load(CACHE_DIR / f'names_{name}.npy')]
    columns = [names.index(n) for n in ('model_number_match', 'brand_match', 'title_coverage')]
    features = np.load(CACHE_DIR / f'feat_{name}.npy', mmap_mode='r')
    out = np.full((n_train, keep), -1, dtype=np.int64)
    for start in range(0, n_train, 1000):
        rows = np.arange(start, min(start + 1000, n_train))
        literal = np.asarray(features[rows, :depth])[:, :, columns].sum(axis=2)
        is_gold = candidates[rows, :depth] == gold[rows, None]
        gold_literal = np.where(is_gold.any(axis=1), (literal * is_gold).sum(axis=1), np.inf)
        literal = np.where(~is_gold & (literal > gold_literal[:, None] + 1e-6), literal, -np.inf)
        order = np.argsort(-literal, axis=1, kind='stable')[:, :keep]
        found = np.take_along_axis(literal, order, axis=1) > -np.inf
        out[rows] = np.where(found, np.take_along_axis(candidates[rows, :depth], order, axis=1), -1)
    return out


def train(model, pairs, rows, gold, candidates, args, decoys=None):
    """List-wise training: one group is the gold item and args.negatives hard negatives, args.decoys of them decoys."""
    rng = np.random.default_rng(args.seed)
    groups_per_step = args.batch_groups
    steps = args.epochs * (len(rows) // groups_per_step)
    if isinstance(model, ReviewPooling) and model.head_parameters():
        # The pooling head starts from zero, so it gets a larger learning rate than the pretrained encoder.
        groups = [{'params': list(model.encoder.parameters()), 'lr': args.lr},
                  {'params': model.head_parameters(), 'lr': args.head_lr}]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[args.lr, args.head_lr], total_steps=steps,
                                                        pct_start=0.05)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=DEVICE == 'cuda')
    model.train()
    start, step, running = time.time(), 0, 0.0
    for _ in range(args.epochs):
        order = rng.permutation(rows)
        for i in range(0, len(order) - groups_per_step + 1, groups_per_step):
            part = order[i:i + groups_per_step]
            docs = np.empty((len(part), args.negatives + 1), dtype=np.int64)
            docs[:, 0] = gold[part]
            for j, q in enumerate(part):
                pool = candidates[q, :args.negative_pool]
                pool = pool[pool != gold[q]]
                if decoys is None:
                    docs[j, 1:] = rng.choice(pool, args.negatives, replace=False)
                    continue
                options = decoys[q][decoys[q] >= 0]
                picked = rng.choice(options, min(args.decoys, len(options)), replace=False)
                rest = rng.choice(pool[~np.isin(pool, picked)], args.negatives - len(picked), replace=False)
                docs[j, 1:] = np.concatenate([picked, rest])
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == 'cuda'):
                logits = pair_scores(model, pairs, np.repeat(part, args.negatives + 1), docs.ravel()).view(len(part), -1)
                loss = F.cross_entropy(logits.float(), torch.zeros(len(part), dtype=torch.long, device=DEVICE))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % 200 == 0:
                print(f'step {step}/{steps} loss {running / 200:.3f} {time.time() - start:.0f}s', flush=True)
                running = 0.0


@torch.no_grad()
def score(model, pairs, q_rows, doc_rows, batch_size):
    """Scores [n_queries, K] for the catalog rows doc_rows of each query. Similar lengths are batched together, longest
    first: every later batch then fits in GPU memory blocks already reserved. Shortest first would reserve new blocks
    all the time, overflow 4 GB of GPU memory and run about 8 times slower."""
    model.eval()
    flat_q, flat_d = np.repeat(q_rows, doc_rows.shape[1]), doc_rows.ravel().astype(np.int64)
    order = np.argsort(-(pairs.q_key[flat_q] + pairs.d_len[flat_d]), kind='stable')
    out = np.empty(len(flat_q), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        part = order[i:i + batch_size]
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == 'cuda'):
            out[part] = pair_scores(model, pairs, flat_q[part], flat_d[part]).float().cpu().numpy()
    return out.reshape(doc_rows.shape)


def spread(scores, order, n_candidates):
    """Shortlist scores back in candidate order, so step 8 reads them like any other stage. The rest ranks below."""
    out = np.full((len(order), n_candidates), scores.min() - 1, dtype=np.float32)
    np.put_along_axis(out, order, scores.astype(np.float32), axis=1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--revision', default=None, help='model commit, to pin the exact weights')
    parser.add_argument('--name', default='best')
    parser.add_argument('--base', default='blend_best', help='scores of the previous stage')
    parser.add_argument('--run_name', default='cross_electra_64')
    parser.add_argument('--top_k', type=int, default=50, help='candidates to rescore')
    parser.add_argument('--review_tokens', type=int, default=64)
    parser.add_argument('--item_tokens', type=int, default=128)
    parser.add_argument('--train_queries', type=int, default=0, help='limit training queries, 0 uses all')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--negatives', type=int, default=7)
    parser.add_argument('--negative_pool', type=int, default=50)
    parser.add_argument('--decoys', type=int, default=0, help='negatives per group taken from literal decoys')
    parser.add_argument('--decoy_pool', type=int, default=100, help='candidates searched for decoys')
    parser.add_argument('--batch_groups', type=int, default=4, help='8 no longer fits in 4 GB of GPU memory')
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--score_batch', type=int, default=128)
    parser.add_argument('--no_test', action='store_true', help='stop after validation')
    parser.add_argument('--reuse', action='store_true', help='load the model of an earlier run instead of training it')
    parser.add_argument('--checkpoint', help='with --reuse: the run whose saved model is loaded (default --run_name)')
    parser.add_argument('--per_review', default='none', choices=('none', 'mean', 'max', 'lse', 'attn', 'mlp'),
                        help='read each review separately and combine the five scores this way')
    parser.add_argument('--head_lr', type=float, default=1e-3, help='learning rate of the --per_review attn/mlp head')
    parser.add_argument('--retrain_all', action='store_true', help='retrain on all queries before scoring the test set')
    parser.add_argument('--pseudo', help='self-training: outputs/cache/<name>.npz with test query rows and catalog rows, '
                                         'added to the training queries as if they were gold labels')
    parser.add_argument('--pseudo_keep_val_items', action='store_true',
                        help='keep pseudo labels whose item is a fold 0 gold item (left out by default, so that fold 0 '
                             'measures what the extra queries teach about other items)')
    parser.add_argument('--output', default='cross_electra_64_submission.csv')
    parser.add_argument('--data_dir', default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    per_review = args.per_review != 'none'
    if (args.review_tokens if per_review else 5 * args.review_tokens) + args.item_tokens + 3 > 512:
        parser.error('the reviews (5 x --review_tokens, or one review with --per_review), --item_tokens and 3 special '
                     'tokens must fit in 512 positions')
    seed_everything(args.seed)
    source = args.checkpoint or args.run_name

    meta = np.load(CACHE_DIR / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    candidates = np.load(CACHE_DIR / f'cand_{args.name}.npy')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    pairs = Pairs(build_tokens(tokenizer, args), tokenizer, build_review_tokens(tokenizer, args) if per_review else None)

    def new_model():
        model = AutoModelForSequenceClassification.from_pretrained(args.model, revision=args.revision, num_labels=1)
        return (ReviewPooling(model, args.per_review) if per_review else model).to(DEVICE)

    decoys = literal_decoys(args.name, candidates, gold, n_train, args.decoy_pool) if args.decoys else None

    val = np.flatnonzero(folds == 0)
    rows = np.flatnonzero(folds != 0)
    if args.train_queries:
        rows = np.random.default_rng(args.seed).choice(rows, args.train_queries, replace=False)
    labels, pseudo_rows = gold, np.zeros(0, dtype=np.int64)
    if args.pseudo:
        if args.decoys:
            parser.error('--decoys works only with training queries, not with --pseudo')
        pseudo = np.load(CACHE_DIR / f'{args.pseudo}.npz')
        labels = np.full(len(candidates), -1, dtype=np.int64)
        labels[:n_train] = gold
        labels[pseudo['rows']] = pseudo['items']
        pseudo_rows = pseudo['rows']                                    # all of them for --retrain_all
        keep = np.ones(len(pseudo_rows), bool) if args.pseudo_keep_val_items else ~np.isin(pseudo['items'], gold[val])
        rows = np.concatenate([rows, pseudo_rows[keep]])
        print(f'self-training: {keep.sum()} of {len(pseudo_rows)} pseudo-labelled test queries added for validation',
              flush=True)
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model = new_model()
    train_minutes = None
    if args.reuse:
        model.load_state_dict(torch.load(CACHE_DIR / f'{source}.pt', map_location=DEVICE))
    else:
        start = time.time()
        train(model, pairs, rows, labels, candidates, args, decoys)
        train_minutes = round((time.time() - start) / 60, 1)
        torch.save(model.state_dict(), CACHE_DIR / f'{args.run_name}.pt')

    # Rescore the top candidates of the previous stage, then blend inside that shortlist.
    base = np.load(CACHE_DIR / f'scores_{args.base}_val.npy')
    order = np.argsort(-base, axis=1, kind='stable')[:, :args.top_k]
    shortlist = np.take_along_axis(candidates[val], order, axis=1)
    base_top = standardized(np.take_along_axis(base, order, axis=1))
    path = CACHE_DIR / f'scores_{args.run_name}_raw_val.npy'
    score_seconds = None
    if args.reuse and path.exists():
        cross_top = np.load(path)
    else:
        start = time.time()
        cross_top = standardized(score(model, pairs, val, shortlist, args.score_batch))
        score_seconds = round(time.time() - start)
        print(f'scored {shortlist.size:,} pairs in {score_seconds}s', flush=True)
        np.save(path, cross_top)

    best_recall, best_weight = -1.0, 0.0
    for weight in np.arange(0.0, 1.01, 0.1):
        recall = recall_curve(ranked_rows((1 - weight) * base_top + weight * cross_top, shortlist), gold[val], ks=(10,))['R@10']
        print(f'weight of cross-encoder {weight:.1f}: val R@10 {recall}', flush=True)
        if recall > best_recall:
            best_recall, best_weight = recall, float(weight)
    blended = (1 - best_weight) * base_top + best_weight * cross_top
    np.save(CACHE_DIR / f'scores_{args.run_name}_val.npy', spread(blended, order, candidates.shape[1]))
    log_result(args.run_name, {**recall_curve(ranked_rows(blended, shortlist), gold[val], ks=(1, 5, 10, 50)),
                               'weight': round(best_weight, 1), 'top_k': args.top_k, 'train_queries': len(rows), 'epochs': args.epochs,
                               'base': args.base, 'decoys': args.decoys, 'model': args.model.split('/')[-1],
                               'review_tokens': args.review_tokens, 'item_tokens': args.item_tokens,
                               'per_review': args.per_review, 'negatives': args.negatives, 'lr': args.lr, 'seed': args.seed,
                               'checkpoint': source, 'train_minutes': train_minutes, 'val_score_seconds': score_seconds,
                               'pseudo': args.pseudo, 'pseudo_queries': len(rows) - int(np.sum(rows < n_train)),
                               'max_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == 'cuda' else None,
                               'alone': recall_curve(ranked_rows(cross_top, shortlist), gold[val], ks=(10,))['R@10']})
    if args.no_test:
        return

    if args.retrain_all:
        del model
        torch.cuda.empty_cache()
        seed_everything(args.seed)
        model = new_model()
        saved = CACHE_DIR / f'{source}_all.pt'
        if args.reuse and saved.exists():
            model.load_state_dict(torch.load(saved, map_location=DEVICE))
            print(f'loaded {saved.name} instead of retraining', flush=True)
        else:
            train(model, pairs, np.concatenate([np.arange(n_train), pseudo_rows]), labels, candidates, args, decoys)
            torch.save(model.state_dict(), CACHE_DIR / f'{args.run_name}_all.pt')
    test_rows = np.arange(n_train, len(candidates))
    base = np.load(CACHE_DIR / f'scores_{args.base}_test.npy')
    order = np.argsort(-base, axis=1, kind='stable')[:, :args.top_k]
    shortlist = np.take_along_axis(candidates[test_rows], order, axis=1)
    base_top = standardized(np.take_along_axis(base, order, axis=1))
    cross_top = np.zeros(shortlist.shape, dtype=np.float32)
    for i in range(0, len(test_rows), 2000):
        cross_top[i:i + 2000] = score(model, pairs, test_rows[i:i + 2000], shortlist[i:i + 2000], args.score_batch)
        print(f'test queries scored: {min(i + 2000, len(test_rows)):,}', flush=True)
    np.save(CACHE_DIR / f'scores_{args.run_name}_raw_test.npy', cross_top)
    blended = (1 - best_weight) * base_top + best_weight * standardized(cross_top)
    np.save(CACHE_DIR / f'scores_{args.run_name}_test.npy', spread(blended, order, candidates.shape[1]))
    ranked = ranked_rows(blended, shortlist)[:, :TOP_K]
    catalog_ids = meta['catalog_ids']
    write_submission(OUTPUT_DIR / args.output, meta['query_ids'][test_rows].tolist(), catalog_ids[ranked].tolist(),
                     catalog_ids.tolist())


if __name__ == '__main__':
    main()
