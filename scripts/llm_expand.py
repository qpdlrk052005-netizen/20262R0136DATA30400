"""Item expansion with GPT-4o mini, from catalog metadata only (run once, outside run_all.sh).

Why: on fold 0 most misses come from queries whose reviews use other words than the item text (neither BM25 nor the
bi-encoder has the gold item in its top 10 for 30% of queries, and they hold 80% of the misses). In misses the wrong
winner usually shares more title words with the reviews than the gold item does, and gold and winner often differ in
kind: one is an accessory or part made for a product, the other is a product of its own (37% of misses against 15% of
hits). Empty descriptions (40% of items) also cost about 4.5 points. For every item the model therefore writes what
the item is, its role (standalone, accessory, part, consumable), what it is used with, words a buyer might use in a
review, and one plausible buyer sentence. The course rules allow this: the input is product metadata only, inferred
expressions and usage scenarios are allowed, and one request counts as one call however many items it holds.

Rules enforced here:
- Only catalog.json is read. Review files are never opened, so no review text can reach the API.
- Every call is written to the ledger (calls.jsonl) before it is sent, failed calls included, and the script refuses
  to go past MAX_CALLS in total (the course limit is 1,000). There are no automatic retries.
- Each request body is saved before it is sent and each response right after, so a rerun never repeats a call.
- The only model is gpt-4o-mini. The API key is read from OPENAI_API_KEY and never printed or saved.

Usage:
  python scripts/llm_expand.py                 # dry run: write all requests, print sizes and cost, send nothing
  python scripts/llm_expand.py --send 3        # send at most 3 calls (batches without a response, in order)
  python scripts/llm_expand.py --send 500 --workers 4   # the same with 4 calls in flight at a time
  python scripts/llm_expand.py --parse         # parse responses into expansions.jsonl and report coverage
  python scripts/llm_expand.py --fill_missing  # write extra requests for items missing after --parse (then --send)
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np

from common import DEFAULT_DATA_DIR, OUTPUT_DIR, clean_text, load_json

MODEL = 'gpt-4o-mini'
MAX_CALLS = 900                       # hard cap for the whole project, below the course limit of 1,000
URL = 'https://api.openai.com/v1/chat/completions'
LLM_DIR = OUTPUT_DIR / 'llm'
LEDGER = LLM_DIR / 'calls.jsonl'
PRICE_INPUT, PRICE_OUTPUT = 0.15, 0.60   # USD per million tokens, list price of gpt-4o-mini when written; check it
FIELD_CHARS = {'title': 300, 'store': 60, 'features': 300, 'description': 300}

INSTRUCTIONS = """You write search metadata for an online store catalog. The user message starts with the number of \
products, then lists them one per line with a number n, an id, title, store, features and description (long fields are \
cut). Return exactly one entry for every product, in the given order, from n = 1 to the last number. Never skip a \
product and never stop before the last one; keep every entry short instead. Each entry has:
- n: the product number as given.
- id: the product id exactly as given.
- type: what the product physically is, as a short generic noun phrase of 1 to 4 words (for example "phone case", \
"replacement filter", "yoga mat").
- role: "standalone" if it is used on its own, "accessory" if it is made for another product (case, mount, charger, \
cover, strap), "part" if it is a replacement or spare part, "consumable" if it gets used up (refill, cartridge, ink, food).
- used_with: the products, devices or models it is made for or fits, as short names; an empty list if none.
- terms: 6 short words or phrases a buyer might use when describing this product in a review: everyday names, \
synonyms, materials, parts, typical uses, problems it solves. Do not repeat the title.
- review: one plausible sentence of at most 15 words, in the voice of a buyer who used it.
Use only what the metadata states or clearly implies."""

SCHEMA = {
    'type': 'json_schema',
    'json_schema': {
        'name': 'catalog_expansions',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {'items': {'type': 'array', 'items': {
                'type': 'object',
                'properties': {
                    'n': {'type': 'integer'},
                    'id': {'type': 'string'},
                    'type': {'type': 'string'},
                    'role': {'type': 'string', 'enum': ['standalone', 'accessory', 'part', 'consumable']},
                    'used_with': {'type': 'array', 'items': {'type': 'string'}},
                    'terms': {'type': 'array', 'items': {'type': 'string'}},
                    'review': {'type': 'string'},
                },
                'required': ['n', 'id', 'type', 'role', 'used_with', 'terms', 'review'],
                'additionalProperties': False,
            }}},
            'required': ['items'],
            'additionalProperties': False,
        },
    },
}


def item_line(n, item):
    fields = {'n': n, 'id': item['item_id']}
    for field, limit in FIELD_CHARS.items():
        text = ' '.join(clean_text(item.get(field) or '').split())
        fields[field] = text[:limit]
    return json.dumps(fields, ensure_ascii=False)


def request_body(items):
    lines = [f'{len(items)} products:'] + [item_line(n, it) for n, it in enumerate(items, 1)]
    return {'model': MODEL, 'temperature': 0.2, 'max_tokens': 9000, 'response_format': SCHEMA,
            'messages': [{'role': 'system', 'content': INSTRUCTIONS}, {'role': 'user', 'content': '\n'.join(lines)}]}


def asked_ids(body):
    return {json.loads(line)['id'] for line in body['messages'][1]['content'].splitlines() if line.startswith('{')}


def ledger_entries():
    if not LEDGER.exists():
        return []
    with LEDGER.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]   # a broken line raises, and nothing is sent


def calls_made():
    return sum(1 for e in ledger_entries() if e['status'] == 'sent')


def append_ledger(entry):
    with LEDGER.open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')
        f.flush()
        os.fsync(f.fileno())


def write_requests(groups, prefix):
    """Requests already sent are kept as they were sent; unsent ones are (re)written with the current prompt."""
    (LLM_DIR / 'requests').mkdir(parents=True, exist_ok=True)
    sent = {e['request'] for e in ledger_entries() if e['status'] == 'sent'}
    chars, kept = 0, 0
    for k, items in enumerate(groups):
        path = LLM_DIR / 'requests' / f'{prefix}_{k:04d}.json'
        if path.stem in sent:
            kept += 1
            continue
        body = request_body(items)
        path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        chars += sum(len(m['content']) for m in body['messages'])
    if kept:
        print(f'{kept} requests were sent already and stay as sent')
    return chars


def estimate(n_requests, n_items, chars):
    tokens_in = chars / 4                       # about 4 characters per token for English text
    tokens_out = n_items * 55                   # about 55 tokens per entry with the short prompt (65 with the first)
    cost = (tokens_in * PRICE_INPUT + tokens_out * PRICE_OUTPUT) / 1e6
    print(f'{n_requests} requests, {n_items} items, about {tokens_in / 1e6:.1f}M input and {tokens_out / 1e6:.1f}M '
          f'output tokens, about ${cost:.2f} at ${PRICE_INPUT}/${PRICE_OUTPUT} per million')


def pending_requests():
    done = {p.stem for p in (LLM_DIR / 'responses').glob('*.json')} if (LLM_DIR / 'responses').exists() else set()
    sent = {e['request'] for e in ledger_entries() if e['status'] == 'sent'}
    paths = sorted((LLM_DIR / 'requests').glob('*.json'), key=lambda p: (p.stem.startswith('fill'), p.stem))
    return [p for p in paths if p.stem not in done and p.stem not in sent]


def send(n, workers):
    key = os.environ.get('OPENAI_API_KEY', '')
    if not key:
        sys.exit('OPENAI_API_KEY is not set')
    (LLM_DIR / 'responses').mkdir(parents=True, exist_ok=True)
    lock, stop, problems = threading.Lock(), threading.Event(), []

    def one(path):
        if stop.is_set():
            return
        raw = path.read_bytes()
        body = json.loads(raw)
        with lock:                                   # the cap is checked and the call written before it is sent
            made = calls_made()
            if body['model'] != MODEL or made >= MAX_CALLS:
                stop.set()
                problems.append(f'{path.stem}: other model' if body['model'] != MODEL else f'cap of {MAX_CALLS} reached')
                return
            call = made + 1
            append_ledger({'call': call, 'request': path.stem, 'status': 'sent', 'model': MODEL,
                           'time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                           'request_sha256': hashlib.sha256(raw).hexdigest()})
        req = urllib.request.Request(URL, data=json.dumps(body).encode('utf-8'), method='POST',
                                     headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
        start = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                reply = json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            detail = e.read().decode('utf-8', 'replace')[:300]
            with lock:
                append_ledger({'call': call, 'request': path.stem, 'status': 'error', 'http': e.code, 'detail': detail})
                problems.append(f'call {call} ({path.stem}) failed with HTTP {e.code}: {detail}')
            stop.set()
            return
        except Exception as e:                       # network errors: the call may still have counted
            with lock:
                append_ledger({'call': call, 'request': path.stem, 'status': 'error', 'detail': type(e).__name__})
                problems.append(f'call {call} ({path.stem}) failed: {type(e).__name__}')
            stop.set()
            return
        (LLM_DIR / 'responses' / f'{path.stem}.json').write_text(json.dumps(reply, ensure_ascii=False, indent=1),
                                                                  encoding='utf-8')
        usage = reply.get('usage', {})
        finish = reply['choices'][0].get('finish_reason')
        with lock:
            append_ledger({'call': call, 'request': path.stem, 'status': 'ok', 'finish_reason': finish,
                           'prompt_tokens': usage.get('prompt_tokens'),
                           'completion_tokens': usage.get('completion_tokens'), 'seconds': round(time.time() - start, 1)})
            print(f'call {call}: {path.stem} {finish}, {usage.get("prompt_tokens")} in / '
                  f'{usage.get("completion_tokens")} out tokens, {time.time() - start:.0f} s', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, pending_requests()[:n]))
    print(f'{calls_made()} calls made in total (cap {MAX_CALLS}), {len(pending_requests())} requests still unsent')
    if problems:
        sys.exit('Stopped, no retry:\n' + '\n'.join(problems))


def parse(catalog):
    ids = {it['item_id'] for it in catalog}
    found, bad_ids, broken, tokens_in, tokens_out = {}, 0, [], 0, 0
    for path in sorted((LLM_DIR / 'responses').glob('*.json')):
        reply = json.loads(path.read_text(encoding='utf-8'))
        tokens_in += reply.get('usage', {}).get('prompt_tokens', 0)
        tokens_out += reply.get('usage', {}).get('completion_tokens', 0)
        try:
            entries = json.loads(reply['choices'][0]['message']['content'])['items']
        except (KeyError, TypeError, json.JSONDecodeError):
            broken.append(path.stem)
            continue
        asked = asked_ids(json.loads((LLM_DIR / 'requests' / path.name).read_text(encoding='utf-8')))
        for e in entries:
            if e['id'] in asked and e['id'] in ids:
                found.setdefault(e['id'], e)                      # the first answer for an item is kept
            else:
                bad_ids += 1
    with (LLM_DIR / 'expansions.jsonl').open('w', encoding='utf-8') as f:
        for it in catalog:
            if it['item_id'] in found:
                f.write(json.dumps(found[it['item_id']], ensure_ascii=False) + '\n')
    roles = {}
    for e in found.values():
        roles[e['role']] = roles.get(e['role'], 0) + 1
    n_terms = np.array([len(e['terms']) for e in found.values()]) if found else np.zeros(1)
    print(f'{len(found)} of {len(ids)} items expanded ({len(found) / len(ids):.1%}); {bad_ids} entries with unknown '
          f'or unasked ids; broken responses: {broken or "none"}')
    print(f'roles {roles}; terms per item median {np.median(n_terms):.0f}; tokens so far {tokens_in} in, {tokens_out} out, '
          f'about ${(tokens_in * PRICE_INPUT + tokens_out * PRICE_OUTPUT) / 1e6:.2f}')
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--items_per_call', type=int, default=100)
    parser.add_argument('--send', type=int, default=0, help='calls to send now (0 = dry run)')
    parser.add_argument('--workers', type=int, default=1, help='calls in flight at the same time')
    parser.add_argument('--parse', action='store_true')
    parser.add_argument('--fill_missing', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    LLM_DIR.mkdir(parents=True, exist_ok=True)
    catalog = load_json(DEFAULT_DATA_DIR / 'catalog.json')        # the only data file this script reads
    print(f'{calls_made()} calls made so far (cap {MAX_CALLS})')

    if args.send:
        send(args.send, args.workers)
    elif args.parse:
        parse(catalog)
    elif args.fill_missing:
        found = parse(catalog)
        missing = [it for it in catalog if it['item_id'] not in found]
        old = list((LLM_DIR / 'requests').glob('fill_*.json'))
        if old:
            sys.exit(f'{len(old)} fill requests exist already; send or remove them first')
        groups = [missing[i:i + args.items_per_call] for i in range(0, len(missing), args.items_per_call)]
        chars = write_requests(groups, 'fill')
        estimate(len(groups), len(missing), chars)
    else:
        order = np.random.default_rng(args.seed).permutation(len(catalog))   # batches mix all kinds of items
        groups = [[catalog[i] for i in order[s:s + args.items_per_call]] for s in range(0, len(order), args.items_per_call)]
        chars = write_requests(groups, 'batch')
        estimate(len(groups), len(catalog), chars)
        print(f'requests written to {LLM_DIR / "requests"}; nothing was sent')


if __name__ == '__main__':
    main()
