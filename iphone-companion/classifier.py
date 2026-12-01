"""Classify the iPhone inbox and learn from account-scoped corrections."""
import logging
import json
from copy import deepcopy
from pathlib import Path
import sys
from threading import Lock
from deepseek_client import complete, MODEL
from memory_draft import MEMORY_LABELS, memory_evidence, memory_labels

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / 'outputs/hgp3-train-2200/classifier'
MEMORY_HEAD = ROOT / 'outputs/four-head-500'
ENCODER = ROOT / 'models/qwen3-embedding-0.6b'
FEEDBACK_BATCH_SIZE = 50

for directory in (ROOT / 'scripts', ROOT / 'HGP-'):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))

from hgp_four_head import LABELS, fit_head, load_head, memory_scores
from train.adaptive_threshold import classifier_threshold


def review_uncertain(text, local):
    prompt = (ROOT / 'scripts/hgp-message-label-prompt.txt').read_text(encoding='utf-8')
    prompt += '\n这是个人记忆库：只将用户本人表达的信息作为用户事实。引用、教程或助手建议不代表用户已采纳。Working 只在仍有待办、等待、阻碍或后续跟进时为 true；已彻底完成的历史事件和单纯时间信息为 false。无法确定归属或是否仍需跟进时，标 uncertain=true。'
    try:
        answer = complete([{'role': 'system', 'content': prompt},
                           {'role': 'user', 'content': json.dumps([{'id': '0', 'role': 'user', 'target': text}], ensure_ascii=False)}])
        if answer.startswith('```'):
            answer = '\n'.join(answer.splitlines()[1:-1])
        entries = json.loads(answer)['items']
        if not isinstance(entries, list) or len(entries) != 1:
            raise ValueError('Expected one annotation')
        reviewed = entries[0]
        if (str(reviewed.get('id')) != '0' or 'label' not in reviewed
                or reviewed['label'] not in (*MEMORY_LABELS, None)
                or type(reviewed.get('working_state')) is not bool
                or type(reviewed.get('uncertain')) is not bool
                or not isinstance(reviewed.get('reason'), str) or not reviewed['reason'].strip()):
            raise ValueError('Invalid annotation')
        labels = reviewed.get('labels', memory_labels({'label': reviewed['label']}))
        if (not isinstance(labels, list) or any(label not in MEMORY_LABELS for label in labels)
                or len(set(labels)) != len(labels) or (reviewed['label'] not in labels if labels else reviewed['label'] is not None)):
            raise ValueError('Invalid annotation labels')
        return {**local, **{key: reviewed[key] for key in ('label', 'working_state', 'uncertain', 'reason')},
                'labels': labels, 'source': 'deepseek', 'review_model': MODEL, 'fallback_status': 'reviewed',
                'local_prediction': {key: local.get(key) for key in ('label', 'working_state', 'confidence', 'threshold')}}
    except Exception as error:
        logging.warning('DeepSeek classification unavailable (%s)', type(error).__name__)
        return {**local, 'uncertain': True, 'fallback_status': 'failed'}


class PersonalHead:
    identity = 'hgp-v2/four-head-500'

    def __init__(self):
        import torch

        config, memory = load_head(MEMORY_HEAD)
        working = torch.load(HEAD / 'head.pt', map_location='cpu', weights_only=True)
        working_config = json.loads((HEAD / 'config.json').read_text(encoding='utf-8'))
        self.thresholds = config['thresholds']
        self.working_threshold = working_config['working_threshold']
        self.base = torch.nn.Linear(config['embedding_dimension'], len(LABELS) + 1)
        with torch.no_grad():
            self.base.weight.copy_(torch.cat((memory.weight, working['working.weight'])))
            self.base.bias.copy_(torch.cat((memory.bias, working['working.bias'])))

    @staticmethod
    def encode(texts):
        import torch
        from hgp3_router import local_encoder

        encoder, lock = local_encoder(str(ENCODER))
        with lock:
            vectors = encoder.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
        return torch.as_tensor(vectors, dtype=torch.float32)

    def route(self, message, *, state=None):
        import torch

        weights = state['weights'] if state else self.base.state_dict()
        with torch.no_grad():
            logits = torch.nn.functional.linear(self.encode([message['text']])[0],
                                                weights['weight'], weights['bias'])
            hits, scores = memory_scores(logits[:-1], self.thresholds)
            working = logits[-1].sigmoid().item() >= self.working_threshold
        confidence = max(scores.values())
        threshold = classifier_threshold(state['round'] if state else 0)
        labels = [label for label in hits if label != 'none']
        return dict(label=labels[0] if labels else None, labels=labels, working_state=working,
                    source='classifier', confidence=confidence, threshold=threshold,
                    uncertain=not hits or confidence < threshold), None

    def train(self, examples):
        import torch

        head = deepcopy(self.base)
        features = self.encode([text for _, text, _, _ in examples])
        targets = torch.tensor(
            [[*(int(label in labels or (label == 'none' and not labels)) for label in LABELS), int(working)]
             for _, _, labels, working in examples], dtype=torch.float32)
        fit_head(head, features, targets)
        return head.state_dict()


class InboxClassifier:
    def __init__(self):
        self.router = None
        self.lock = Lock()

    @staticmethod
    def load_state(path):
        if path.is_file():
            import torch

            return torch.load(path, map_location='cpu', weights_only=True)
        return None

    def retrain(self, path, examples):
        with self.lock:
            state = self.load_state(path)
            trained = set(state['trained_ids']) if state else set()
            pending = [row[0] for row in examples if row[0] not in trained]
            for start in range(0, len(pending) - FEEDBACK_BATCH_SIZE + 1, FEEDBACK_BATCH_SIZE):
                import torch

                if self.router is None:
                    self.router = PersonalHead()
                trained.update(pending[start:start + FEEDBACK_BATCH_SIZE])
                weights = self.router.train([row for row in examples if row[0] in trained])
                state = {'round': (state['round'] if state else 0) + 1,
                         'trained_ids': sorted(trained), 'weights': weights}
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(path)

    def __call__(self, item, path=None):
        text = memory_evidence(item).strip()
        if not text:
            return {'status': 'skipped'}

        previous = item.get('classification') or {}
        if previous.get('status') == 'classified' and previous.get('uncertain') and previous.get('source') != 'deepseek':
            return review_uncertain(text, previous)

        try:
            with self.lock:
                if self.router is None:
                    self.router = PersonalHead()
                options = {'state': self.load_state(path)} if path is not None else {}
                result, _ = self.router.route({'text': text}, **options)
                result = {'status': 'classified', 'model': self.router.identity, **result}
            return review_uncertain(text, result) if result.get('uncertain') else result
        except Exception as error:
            logging.warning('Local HGP3 classification unavailable (%s)', type(error).__name__)
            return {'status': 'failed'}
