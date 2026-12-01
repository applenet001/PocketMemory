"""Shared scoring and training for the independent HGP memory heads."""

LABELS = ['episodic', 'semantic', 'procedural', 'none']


def load_head(directory):
    import json
    import torch

    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    if config['labels'] != LABELS:
        raise ValueError('Unexpected four-head label order')
    weights = torch.load(directory / 'head.pt', map_location='cpu', weights_only=True)
    head = torch.nn.Linear(config['embedding_dimension'], len(LABELS))
    head.load_state_dict(weights)
    return config, head


def memory_scores(logits, thresholds):
    scores = dict(zip(LABELS, logits.sigmoid().tolist(), strict=True))
    hits = [label for label in LABELS if scores[label] >= thresholds[label]]
    if 'none' in hits and len(hits) > 1:
        hits = ['none'] if max(hits, key=scores.get) == 'none' else [label for label in hits if label != 'none']
    return hits, scores


def fit_head(head, features, targets):
    import torch

    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    for _ in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(features), targets)
        loss.backward()
        optimizer.step()
