"""Optional self-training experiment (not used by run_all.sh): pseudo labels for step7_cross_encoder.py --pseudo.

The first candidate of a stage is kept as a pseudo label for a test query when it is confident: its standardized
margin over the second candidate is at least the given quantile of the fold 0 margins, and matching (the final
file) kept the same first item. Fold 0 measures the precision of each margin threshold. Writes
<out_dir>/pseudo_<name>.npz with rows (test query rows), items (catalog rows) and margin.

Usage (the report's experiment: date-memory stage of the Kaggle 0.83241 pipeline and its matched submission,
quantile 0.7, about 76% precision on fold 0, 5,641 pseudo labels):
  python scripts/make_pseudo_labels.py --scores date_ens_electra_i256 --final <that 2025150422_final.csv> --name m70
  python scripts/step7_cross_encoder.py --name era --base blend_era --model cross-encoder/ms-marco-MiniLM-L6-v2 \
    --review_tokens 48 --item_tokens 128 --run_name st_l6_m70 --no_test --pseudo pseudo_m70
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from common import CACHE_DIR
from step6_ensemble import standardized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='m70', help='output name: pseudo_<name>.npz')
    parser.add_argument('--candidates', default='best', help='cand_<candidates>.npy')
    parser.add_argument('--scores', required=True, help='stage whose first candidate becomes the pseudo label')
    parser.add_argument('--final', required=True, help='submission after matching, to require the same first item')
    parser.add_argument('--quantile', type=float, default=0.7, help='fold 0 margin quantile used as the threshold')
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--cache_dir', default=str(CACHE_DIR))
    parser.add_argument('--out_dir', default=str(CACHE_DIR))
    args = parser.parse_args()

    cache = Path(args.cache_dir)
    meta = np.load(cache / 'meta.npz')
    n_train, folds, gold = int(meta['n_train']), meta['folds'], meta['gold']
    cand = np.load(cache / f'cand_{args.candidates}.npy')

    def first_and_margin(part, rows):
        s = np.load(cache / f'scores_{args.scores}_{part}.npy')
        order = np.argsort(-s, axis=1, kind='stable')[:, :args.top_k]
        z = standardized(np.take_along_axis(s, order, axis=1))
        items = np.take_along_axis(cand[rows], order, axis=1)
        o = np.argsort(-z, axis=1, kind='stable')
        zs = np.take_along_axis(z, o[:, :2], axis=1)
        return np.take_along_axis(items, o[:, :1], axis=1)[:, 0], zs[:, 0] - zs[:, 1]

    val = np.flatnonzero(folds == 0)
    first, margin = first_and_margin('val', val)
    threshold = np.quantile(margin, args.quantile)
    right = first == gold[val]
    print(f'fold 0: top-1 precision {right.mean():.3f}; margin >= {threshold:.2f}: precision '
          f'{right[margin >= threshold].mean():.3f}')

    test = np.arange(n_train, len(cand))
    first_t, margin_t = first_and_margin('test', test)
    position = {c: i for i, c in enumerate(meta['catalog_ids'].tolist())}
    with open(args.final, newline='') as f:
        final_first = np.array([position[r[1]] for r in list(csv.reader(f))[1:]])
    assert len(final_first) == len(test), 'the final file must list every test query in order'
    keep = (final_first == first_t) & (margin_t >= threshold)
    out = Path(args.out_dir) / f'pseudo_{args.name}.npz'
    np.savez(out, rows=test[keep], items=final_first[keep], margin=margin_t[keep])
    print(f'{out.name}: {keep.sum()} pseudo-labelled test queries '
          f'({np.isin(final_first[keep], gold[val]).mean():.3f} of their items are fold 0 gold items)')


if __name__ == '__main__':
    main()
