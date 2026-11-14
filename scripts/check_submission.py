"""Checks a Kaggle submission file against the task rules without using the code that wrote it.

Usage: python scripts/check_submission.py outputs/2025150422_final.csv [more files]
"""
import csv
import sys

from common import DEFAULT_DATA_DIR, TOP_K, load_json


def check(path, query_order, item_ids):
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    expected = ['query_id'] + [f'item_id_{r}' for r in range(1, TOP_K + 1)]
    problems = []
    if header != expected:
        problems.append(f'unexpected header {header[:3]}...')
    seen = [row[0] for row in rows]
    query_ids = set(query_order)
    if len(seen) != len(set(seen)):
        problems.append(f'{len(seen) - len(set(seen))} repeated query ids')
    if set(seen) != query_ids:
        problems.append(f'{len(query_ids - set(seen))} test queries missing, {len(set(seen) - query_ids)} unknown ids')
    if seen != query_order:
        problems.append('rows are not in the original test order')
    if any(len(row) != TOP_K + 1 for row in rows):
        problems.append('rows without exactly 10 predictions')
    if any(len(set(row[1:])) != len(row) - 1 for row in rows):
        problems.append('rows with repeated item ids')
    if any(item not in item_ids for row in rows for item in row[1:]):
        problems.append('item ids outside the catalog')
    print(f'{path}: {len(rows):,} rows,', 'OK' if not problems else 'FAILED: ' + '; '.join(problems))
    return not problems


def main():
    query_order = [x['query_id'] for x in load_json(DEFAULT_DATA_DIR / 'test_queries.json')]
    item_ids = {x['item_id'] for x in load_json(DEFAULT_DATA_DIR / 'catalog.json')}
    results = [check(path, query_order, item_ids) for path in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
