"""Data loading, query parsing, balanced sampling and runtime utilities."""
import hashlib
from collections import Counter
import json
import pickle
import random
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
from .metrics import argsort_metrics_at_ks

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_ARTIFACT = 'nshcar_beta_kg_evidence.npz'
GRAPH_ARTIFACT = 'nshcar_projection_edges.npz'
GRAPH_MANIFEST = 'nshcar_projection_edges_manifest.json'

BASE_1 = ('e', ('r',))
BASE_2 = (('e', ('r',)), ('e', ('r',)))
BASE_3 = (('e', ('r',)), ('e', ('r',)), ('e', ('r',)))
SC_1 = (('e', ('r',)), ('e', ('r', 'n')))
SC_2 = ((('e', ('r',)), ('e', ('r',))),
        (('e', ('r', 'n')), ('e', ('r', 'n'))))
SC_3 = ((('e', ('r',)), ('e', ('r',)), ('e', ('r',))),
        (('e', ('r', 'n')), ('e', ('r', 'n')), ('e', ('r', 'n'))))
SUPPORTED_QUERY_STRUCTURES = {BASE_1, BASE_2, BASE_3, SC_1, SC_2, SC_3}


def _collect_entity_ids(query, query_structure, output):
    if query_structure[0] == 'e':
        output.append(int(query[0]))
        return
    if len(query) != len(query_structure):
        raise ValueError('Query does not match query_structure: {} vs {}'.format(query, query_structure))
    for sub_query, sub_structure in zip(query, query_structure):
        _collect_entity_ids(sub_query, sub_structure, output)


def extract_query_api_ids(query, query_structure):
    """Return unique query API IDs in first-occurrence order and the task type."""
    if query_structure not in SUPPORTED_QUERY_STRUCTURES:
        raise ValueError('Unsupported query_structure: {}'.format(query_structure))

    entity_ids = []
    _collect_entity_ids(query, query_structure, entity_ids)
    unique_ids = []
    seen = set()
    for entity_id in entity_ids:
        if entity_id not in seen:
            seen.add(entity_id)
            unique_ids.append(entity_id)

    if query_structure == BASE_1:
        relation_id = int(query[1][0])
        if relation_id == 0:
            task_type = 'cc_single'
        elif relation_id == 1:
            task_type = 'sc_single'
        else:
            raise ValueError('Unsupported single-relation ID: {}'.format(relation_id))
    elif query_structure in (BASE_2, BASE_3):
        task_type = 'cc_set'
    else:
        task_type = 'full_quantifier'

    expected_size = {
        BASE_1: 1,
        BASE_2: 2,
        BASE_3: 3,
        SC_1: 1,
        SC_2: 2,
        SC_3: 3,
    }[query_structure]
    if len(unique_ids) != expected_size:
        raise ValueError(
            'Expected {} unique query APIs for {}, got {} from {}'.format(
                expected_size, query_structure, unique_ids, query
            )
        )
    return unique_ids, task_type

def _flatten_queries(query_dict):
    rows = []
    for structure in sorted(query_dict, key=repr):
        for query in sorted(query_dict[structure], key=repr):
            query_ids, task_type = extract_query_api_ids(query, structure)
            if task_type != 'sc_single':
                rows.append((query, structure, tuple(int(v) for v in query_ids)))
    return rows

def _load_pickle(path):
    with open(path, 'rb') as handle:
        return pickle.load(handle)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        value, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _data_path(config, dataset):
    return (PROJECT_ROOT / config['data_root'] / dataset / 'qa-split' / '1')


def _output_path(config, dataset):
    return PROJECT_ROOT / config['output_root'] / dataset


def _pad(queries):
    width = max(len(query) for query in queries)
    ids = np.zeros((len(queries), width), dtype=np.int64)
    mask = np.zeros((len(queries), width), dtype=np.bool_)
    for row, query in enumerate(queries):
        ids[row, :len(query)] = query
        mask[row, :len(query)] = True
    return ids, mask


def _archive_existing(paths):
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    root = existing[0].parent
    archive = root / 'archive' / datetime.utcnow().strftime(
        '%Y%m%dT%H%M%SZ')
    archive.mkdir(parents=True, exist_ok=False)
    for path in existing:
        shutil.move(str(path), str(archive / path.name))
    return archive


def load_complementary_rows(data_path, split):
    queries = _load_pickle(data_path / (split + '-queries.pkl'))
    answers = _load_pickle(data_path / (split + '-answers.pkl'))
    rows = []
    dropped = 0
    for query, structure, ids in _flatten_queries(queries):
        values = answers.get(query)
        if not values:
            continue
        if structure not in (SC_1, SC_2, SC_3):
            dropped += 1
            continue
        rows.append((tuple(map(int, ids)), tuple(sorted(map(int, values)))))
    rows.sort()
    if not rows:
        raise ValueError('no complementary QA rows in ' + split)
    return rows, {'split': split, 'scope': 'complementary_only', 'retained_rows': len(rows),
                  'dropped_co_call_rows': dropped,
                  'rows_by_order': dict(sorted(Counter(len(q) for q, a in rows).items()))}


class OrderBalancedBatchSampler:
    """Rotate remainder quotas; sample rows/answers uniformly inside each order."""
    def __init__(self, rows, nentity, negative_size, seed):
        self.rows = rows
        self.nentity = int(nentity)
        self.negative_size = int(negative_size)
        self.rng = random.Random(seed)
        self.groups = {order: [] for order in (1, 2, 3)}
        self.offset = 0
        self.order_counts = {1: 0, 2: 0, 3: 0}
        if self.negative_size < 1:
            raise ValueError('negative_size must be positive')
        for query, answers in rows:
            if len(query) not in self.groups or not answers:
                raise ValueError('expected nonempty QA with order 1, 2 or 3')
            excluded = set(query) | set(answers)
            if any(x < 0 or x >= self.nentity for x in excluded):
                raise ValueError('QA entity ID out of range')
            if self.nentity-len(excluded) < self.negative_size:
                raise ValueError('not enough negative candidates')
            self.groups[len(query)].append((query, answers))
        if any(not group for group in self.groups.values()):
            raise ValueError('balanced_123 requires training rows for all three query orders')

    def sample_rows(self, batch_size):
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        quotas = [batch_size//3]*3
        for i in range(batch_size % 3):
            quotas[(self.offset+i) % 3] += 1
        self.offset = (self.offset + batch_size % 3) % 3
        selected = []
        for order, count in zip((1, 2, 3), quotas):
            selected.extend(self.rng.choice(self.groups[order]) for _ in range(count))
            self.order_counts[order] += count
        self.rng.shuffle(selected)
        result = []
        for query, answers in selected:
            excluded = set(query) | set(answers)
            negatives = []
            seen = set()
            while len(negatives) < self.negative_size:
                value = self.rng.randrange(self.nentity)
                if value not in excluded and value not in seen:
                    negatives.append(value)
                    seen.add(value)
            result.append((query, [self.rng.choice(answers)] + negatives))
        return result

    def batch(self, batch_size, device):
        import torch
        sampled = self.sample_rows(batch_size)
        width = max(len(query) for query, _ in sampled)
        ids = [list(query)+[0]*(width-len(query)) for query, _ in sampled]
        masks = [[True]*len(query)+[False]*(width-len(query)) for query, _ in sampled]
        return (torch.tensor(ids, dtype=torch.long, device=device),
                torch.tensor(masks, dtype=torch.bool, device=device),
                torch.tensor([c for _, c in sampled], dtype=torch.long, device=device))
