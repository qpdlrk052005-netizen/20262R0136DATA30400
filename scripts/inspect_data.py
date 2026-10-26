"""Inspect ONLY course-provided files on the local machine. Never prints review text."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'data'
files = {'catalog.json': 50000, 'train_gold.json': 20000, 'test_queries.json': 19858}
for name, expected in files.items():
    path = root / name
    if not path.is_file():
        print(f'MISSING: {path} (download from course-provided link)')
        continue
    try:
        with path.open('r', encoding='utf-8') as handle:
            data = json.load(handle)
    except Exception as exc:
        print(f'ERROR: {name}: {type(exc).__name__}: {exc}')
        continue
    print(f'\n{name}: valid JSON, top-level {type(data).__name__}')
    records = None
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        print('  top-level keys:', sorted(map(str, data.keys()))[:20])
        for key in ('data', 'items', 'instances', 'queries', 'products', 'catalog', 'train', 'test'):
            if isinstance(data.get(key), list):
                records = data[key]
                print('  detected record container:', key)
                break
        if records is None and len(data) == expected:
            print('  top-level dictionary has expected number of entries:', expected)
    if records is not None:
        count = len(records)
        print('  count:', count, '| expected:', expected, '| match:', count == expected)
        if records and isinstance(records[0], dict):
            print('  example field names (no values):', sorted(map(str, records[0].keys())))
    else:
        print('  count unavailable for this JSON structure; inspect locally if necessary')
path = root / 'category_taxonomy.txt'
if path.is_file():
    with path.open('r', encoding='utf-8') as handle:
        n = sum(bool(line.strip()) for line in handle)
    print(f'\ncategory_taxonomy.txt: {n} nonempty lines | expected: 500 | match: {n == 500}')
else:
    print('\nMISSING: category_taxonomy.txt')
print('\nIMPORTANT: No data was transmitted or uploaded by this script.')
