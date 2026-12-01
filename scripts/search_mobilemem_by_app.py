"""Add App-scoped lexical retrieval to a saved v1 MobileMem Search run."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'MemBase'))
from hgp_original_layer import working_tokens
from mobilemem_source import mobilemem_source_app


APP_MENTIONS = {
    'Bill': re.compile(r'账单|账本|记账|\bbills?\b', re.IGNORECASE),
    'Calendar': re.compile(r'日历|日程|\bcalendar\b', re.IGNORECASE),
    'Document': re.compile(r'文档|\bdocuments?\b', re.IGNORECASE),
    'Note': re.compile(r'便签|备忘录|\bnotes?\b', re.IGNORECASE),
    'Screen Memo': re.compile(r'屏幕备忘|截图备忘|\bscreen memo\b', re.IGNORECASE),
    'Todo': re.compile(r'待办|提醒事项|\bto[- ]?do\b', re.IGNORECASE),
    'Voice Memo': re.compile(r'语音备忘(?:录)?|录音(?:机)?|\bvoice (?:memo|recorder)\b', re.IGNORECASE),
}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_app_records(user_dir):
    records = defaultdict(dict)

    def add(kind, text, timestamp, metadata, **identity):
        app = metadata.get('source_app') or mobilemem_source_app(metadata.get('role'), metadata.get('name'))
        source_id = metadata.get('source_message_id')
        if app and source_id and text:
            # An event and a Working state can hold the same source message.
            records[app].setdefault(source_id, {
                'content': f'[{timestamp}] {text}' if kind == 'episodic' else text,
                'formatted_content': None,
                'metadata': dict(kind=kind, kinds=[kind], source_id=source_id, timestamp=timestamp,
                                 source_app=app, retrieval_channel='app_bm25', **identity),
            })

    with (user_dir / 'episodes.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            episode = json.loads(line)
            add('episodic', episode['content'], episode['timestamp'], episode['metadata'], episode_id=episode['id'])
    for trajectory in load_json(user_dir / 'working/state_trajectory.json').values():
        for state in trajectory['nodes']:
            content = state['content']
            add('working', content.get('text'), state['timestamp'], content, state_id=state['node_id'])
    return records


def build_indexes(records):
    indexes = {}
    for app, by_id in records.items():
        entries = list(by_id.values())
        tokens = [working_tokens(f"{entry['metadata']['timestamp']} {entry['content']}") for entry in entries]
        indexes[app] = (entries, [set(row) for row in tokens], BM25Okapi(tokens))
    return indexes


def app_candidates(query, baseline, indexes, per_app):
    apps = [app for app, pattern in APP_MENTIONS.items() if pattern.search(query)]
    for app in apps:
        query = APP_MENTIONS[app].sub(' ', query)
    tokens = list(dict.fromkeys(working_tokens(query)))
    vocabulary = set(tokens)
    seen = {entry['metadata'].get('source_id') for entry in baseline
            if entry['metadata'].get('kind') in ('episodic', 'working')}
    additions = []
    for app in apps:
        if app not in indexes or not tokens:
            continue
        entries, documents, index = indexes[app]
        scores = index.get_scores(tokens)
        candidates = [(entry, float(score)) for entry, document, score in zip(entries, documents, scores, strict=True)
                      if entry['metadata']['source_id'] not in seen and not vocabulary.isdisjoint(document)]
        candidates.sort(key=lambda pair: (pair[1], pair[0]['metadata']['timestamp']), reverse=True)
        for entry, score in candidates[:per_app]:
            metadata = {**entry['metadata'], 'score': score}
            additions.append({**entry, 'metadata': metadata})
            seen.add(metadata['source_id'])
    return apps, additions


def evidence_ids(entries):
    return {source_id for entry in entries for source_id in
            [entry['metadata'].get('source_id'), *entry['metadata'].get('evidence_ids', [])] if source_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path, help='Saved v1 Search JSON beside the constructed user directories')
    parser.add_argument('output', type=Path, help='New Search JSON')
    parser.add_argument('--per-app', type=int, default=2)
    args = parser.parse_args()
    if args.per_app < 1:
        parser.error('--per-app must be positive')
    if args.output.resolve() == args.baseline.resolve():
        parser.error('Choose a different output path from the baseline')

    rows = load_json(args.baseline)
    indexes = {user: build_indexes(load_app_records(args.baseline.parent / user))
               for user in {row['user_id'] for row in rows}}
    stats = dict(questions=len(rows), app_mentions=0, augmented_questions=0, added_candidates=0,
                 baseline_any=0, augmented_any=0, baseline_all=0, augmented_all=0,
                 app_questions_baseline_any=0, app_questions_augmented_any=0,
                 app_questions_baseline_all=0, app_questions_augmented_all=0)
    for row in rows:
        baseline = row['retrieved_memories']
        qa = row['qa_pair']
        apps, additions = app_candidates(qa['question'], baseline, indexes[row['user_id']], args.per_app)
        row['retrieved_memories'] = baseline + additions
        stats['app_mentions'] += bool(apps)
        stats['augmented_questions'] += bool(additions)
        stats['added_candidates'] += len(additions)
        # Gold IDs are used only to score the already selected candidates.
        gold = set(qa['metadata'].get('evidence', []))
        before, after = (evidence_ids(entries) for entries in (baseline, row['retrieved_memories']))
        for label, sources in (('baseline', before), ('augmented', after)):
            hits = {'any': bool(gold & sources), 'all': bool(gold) and gold <= sources}
            for key, hit in hits.items():
                stats[f'{label}_{key}'] += hit
                stats[f'app_questions_{label}_{key}'] += bool(apps) and hit
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    args.output.with_name('search-summary.json').write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
