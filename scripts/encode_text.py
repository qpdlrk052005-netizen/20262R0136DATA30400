"""Embeds every item and every single review with a frozen pretrained sentence encoder, locally.

Only models whose published training data has been checked are allowed here: the project forbids models fine-tuned on
Amazon product data, and for example the multi-qa-* family lists Amazon-QA. See "Pretrained models" in README.md.

Usage: python scripts/encode_text.py --model sentence-transformers/all-MiniLM-L6-v2 --name minilm
"""
import argparse
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from common import CACHE_DIR, DEFAULT_DATA_DIR, clean_text, load_data
from lexical import DEVICE
from set_seed import seed_everything


def item_text(item):
    """Title first: a long features field must not push the most specific words past the length limit."""
    return ' '.join(p for p in (clean_text(item.get(f)).strip() for f in ('title', 'store', 'features', 'description')) if p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', default=None, help='model commit, to pin the exact weights')
    parser.add_argument('--name', required=True)
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--parts', nargs='+', default=['items', 'titles', 'reviews'], help='also: llm')
    parser.add_argument('--data_dir', default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_everything(args.seed)

    catalog, train, test, _ = load_data(args.data_dir)
    model = SentenceTransformer(args.model, revision=args.revision, device=DEVICE)
    model.max_seq_length = args.max_length
    if DEVICE == 'cuda':
        model.half()

    def encode(texts, name):
        start = time.time()
        embeddings = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False,
                                  convert_to_numpy=True).astype(np.float16)
        np.save(CACHE_DIR / f'emb_{args.name}_{name}.npy', embeddings)
        print(f'{name}: {embeddings.shape} in {time.time() - start:.0f}s', flush=True)

    with torch.no_grad():
        if 'items' in args.parts:
            encode([item_text(it) for it in catalog], 'items')
        if 'titles' in args.parts:
            encode([clean_text(it.get('title')) for it in catalog], 'titles')
        if 'llm' in args.parts:                      # optional: generated item text of llm_expand.py (step 1b)
            from step1b_llm_field import llm_texts, load_expansions
            encode([t[0] for t in llm_texts(catalog, load_expansions())], 'llm')
        del catalog
        if 'reviews' in args.parts:
            encode([clean_text(r.get('text')) for q in train + test for r in q['reviews']], 'reviews')


if __name__ == '__main__':
    main()
