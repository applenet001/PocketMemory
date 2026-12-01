"""Invoke the HGP evaluator's retrieval for one existing experiment user."""
from collections import Counter
from pathlib import Path
import sys
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 5
_lock = Lock()


def answer_sources(memories):
    sources = []
    numbers = Counter()
    for entry in memories:
        meta = entry.metadata
        kind = 'fragmented' if meta['kind'] == 'none' else meta['kind']
        content = entry.content
        timestamp = meta.get('timestamp')
        if kind == 'episodic':
            prefix, separator, excerpt = content.partition('] ')
            if separator and prefix.startswith('['):
                timestamp, content = prefix[1:], excerpt
        if kind == 'procedural':
            content = entry.formatted_content.removeprefix('[procedural] ')
        elif kind == 'semantic':
            relation, separator, entity = content.partition(': ')
            content = (relation.replace('_', ' ') + separator + entity)[:100]
        else:
            content = content[:200]
        if not content.strip():
            continue
        source_ids = meta.get('evidence_ids') or ([meta['source_id']] if meta.get('source_id') else [])
        numbers[kind] += 1
        sources.append({'id': f'{kind} {numbers[kind]}', 'kind': kind, 'text': content,
                        'timestamp': timestamp, 'source_app': meta.get('source_app'),
                        'source_ids': list(dict.fromkeys(source_ids))})
    return sources


def search_run(config, folder, user, question, *, scope=None):
    with _lock:
        for module_path in (ROOT / 'scripts', ROOT / 'MemBase'):
            if str(module_path) not in sys.path:
                sys.path.append(str(module_path))
        from hgp_original_layer import OriginalHGPConfig, OriginalHGPLayer, build_hgp_qa_context

        settings = OriginalHGPConfig(**{**config, 'user_id': user, 'save_dir': str(folder)})
        layer = OriginalHGPLayer.open_for_search(settings, scope=scope)
        try:
            result, working = layer.search_matches(question, TOP_K)
            memories = layer.entries_for_matches(result, working)
            context = build_hgp_qa_context(memories) if memories else None
            return result, working, layer.query_extraction, context, answer_sources(memories)
        finally:
            layer.close()
