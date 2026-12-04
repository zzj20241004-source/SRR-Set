"""Final Beta projection + FM neural logic with binary relation selection."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from srr_set import qa
common = qa
vrunner = common
MODEL_NAME = 'SRR-Set'
PROTOCOL = 'beta_fm_rules_30k_anneal15k_v1'
# SHA-256 of the canonical source manifest from the original training release.
ORIGINAL_SOURCE_MANIFEST = '0f07cfaa75bd0977292cfdf2e27e64dddfead8c2da9ad3c3f9450b97c1dbeee2'

# Source manifest of the unmodified SRR-Set.zip used for this cleanup.
PRE_CLEANUP_SOURCE_MANIFEST = '4d15ac428d1fb8116292587db8f8640c218c19bb72526540fa63471142a127bd'

def code_fingerprints():
    files = sorted(Path(__file__).resolve().parent.glob('*.py'))
    return {str(p.relative_to(ROOT)).replace(chr(92), "/"): common._sha256(p) for p in files}



def validate_training_config(config):
    settings = config['training']
    if settings.get('steps') != 30000 or settings.get('temperature_anneal_steps') != 15000 or settings.get('patience', 0) != 0:
        raise ValueError('Rules sensitivity requires 30000 steps, 15000-step anneal, no early stopping')
    if config.get('model', {}).get('logic_output_mode') != 'residual':
        raise ValueError('loss ablation fixes the operator to residual output')
    if settings.get('main_query_scope') != 'complementary_only' or settings.get('order_sampling') != 'balanced_123':
        raise ValueError('use the new config: main_query_scope=complementary_only, order_sampling=balanced_123')


def build_model(config, dataset):
    from srr_set import SRRSet
    path = common._data_path(config, dataset)
    files = [path / name for name in [vrunner.METADATA_ARTIFACT,
             vrunner.GRAPH_ARTIFACT, vrunner.GRAPH_MANIFEST]]
    for file in files:
        if not file.exists():
            raise ValueError('missing existing data artifact: {}'.format(file))
    model = SRRSet(files[0], files[1], config, files[2])
    if model.store.manifest['dataset'] != dataset:
        raise ValueError('dataset differs from graph manifest')
    return model


def fingerprints(config, dataset):
    path = common._data_path(config, dataset)
    names = [vrunner.METADATA_ARTIFACT, vrunner.GRAPH_ARTIFACT,
             vrunner.GRAPH_MANIFEST, 'api_tag.pkl']
    for split in ['train', 'valid']:
        names += [split + '-queries.pkl', split + '-answers.pkl']
    return {name: common._sha256(path / name) for name in names}


class RelationSampler:
    """Observed binary train edges versus unobserved edges, not verified negatives."""
    def __init__(self, store, seed):
        import numpy as np
        self.rng = np.random.RandomState(seed)
        self.nentity = store.nentity
        self.edges, self.neighbors, self.eligible = [], {}, []
        for relation in range(len(store.relation_names)):
            source, target = [t.cpu().numpy() for t in store.edges(relation)]
            for h, t in zip(source, target):
                self.neighbors.setdefault((relation, int(h)), set()).add(int(t))
            for h, t in zip(source, target):
                if len(self.neighbors[(relation, int(h))]) < self.nentity - 1:
                    self.edges.append((int(h), relation, int(t)))
        if not self.edges:
            raise ValueError('no relation edge has an eligible unobserved tail')
        self.edges = np.asarray(self.edges, dtype=np.int64)
        # Uniformly choose a nonempty relation, then an edge in that relation.
        self.by_relation = [np.flatnonzero(self.edges[:, 1] == r)
                            for r in range(len(store.relation_names))]
        self.eligible = [r for r, indices in enumerate(self.by_relation) if len(indices)]

    def batch(self, size, device):
        import torch
        rows = []
        for _ in range(size):
            relation = int(self.rng.choice(self.eligible))
            h, r, t = self.edges[int(self.rng.choice(self.by_relation[relation]))]
            while True:
                other = int(self.rng.randint(self.nentity))
                if other != h and other not in self.neighbors[(int(r), int(h))]:
                    break
            rows.append((h, r, t, other))
        return tuple(torch.tensor(rows, dtype=torch.long, device=device).unbind(-1))


def checkpoint_paths(config, dataset, *, for_evaluation=False):
    folder = common._output_path(config, dataset)
    stem = 'srr_set_seed{}'.format(config['seed'])
    checkpoint, metadata = folder / (stem + '.pt'), folder / (stem + '.json')
    if for_evaluation and not (checkpoint.exists() or metadata.exists()):
        original = folder / 'beta_fm_rule_sensitivity_seed{}.json'.format(config['seed'])
        if original.exists() or original.with_suffix('.pt').exists():
            return original.with_suffix('.pt'), original
    return checkpoint, metadata


def evaluate_rows(rows, model, config, device, tags, dataset, limit=None):
    import numpy as np
    import torch
    from srr_set.beta import beta_kl
    settings = config['training']
    k = int(settings['eval_k'])
    batch_size = int(settings.get('eval_batch_size', 16))
    chunk = int(settings.get('candidate_chunk_size', 512))
    if batch_size < 1 or chunk < 1 or k < 1:
        raise ValueError('evaluation batch/chunk/k must be positive')
    selected = rows if limit is None else rows[:int(limit)]
    if not selected:
        raise ValueError('empty evaluation split/subset')
    model.eval()
    per_order = {}
    keys = ['HIT@'+str(k), 'MRR@'+str(k), 'NDCG@'+str(k), 'SD@'+str(k)]
    with torch.no_grad():
        entity = model.encode_entities()
        concentration = (entity[0]+entity[1]).float().flatten()
        concentration_stats = {
            'mean': float(concentration.mean().cpu()),
            'median': float(concentration.median().cpu()),
            'p95': float(torch.quantile(concentration, .95).cpu()),
            'max': float(concentration.max().cpu()),
            'fraction_ge_99p9': float((concentration >= 99.9).float().mean().cpu())}
        for begin in range(0, len(selected), batch_size):
            batch = selected[begin:begin+batch_size]
            q, mask = common._pad([row[0] for row in batch])
            q = torch.as_tensor(q, device=device)
            mask = torch.as_tensor(mask, device=device)
            query, _ = model.encode_query(q, mask, entity)
            parts = []
            for offset in range(0, model.nentity, chunk):
                ca, cb = (p[offset:offset+chunk] for p in entity)
                score = model.gamma - beta_kl(
                    ca[None], cb[None], query[0][:, None], query[1][:, None]).sum(-1)
                parts.append(score.cpu().numpy())
            scores = np.concatenate(parts, axis=1)
            for index, (ids, answers) in enumerate(batch):
                eligible = np.setdiff1d(np.arange(model.nentity), ids)
                values = common.argsort_metrics_at_ks(
                    answers, eligible, scores[index, eligible], (k,), ids, tags, dataset)[k]
                per_order.setdefault(len(ids), []).append([values[key] for key in keys])
    by_order = {str(order): {'queries': len(values),
                **dict(zip(keys, np.asarray(values).mean(0).tolist()))}
                for order, values in sorted(per_order.items())}
    overall = np.asarray([[row[key] for key in keys] for row in by_order.values()]).mean(0)
    return {'queries': len(selected), 'k': k, 'by_order': by_order,
            'entity_concentration': concentration_stats,
            **dict(zip(keys, overall.tolist()))}


def train(config, dataset, device, restart=False, steps_override=None):
    import torch
    common._seed(int(config['seed']))
    model = build_model(config, dataset).to(device)
    path = common._data_path(config, dataset)
    data_hashes = fingerprints(config, dataset)
    validate_training_config(config)
    train_rows, train_audit = qa.load_complementary_rows(path, 'train')
    valid_rows, valid_audit = qa.load_complementary_rows(path, 'valid')
    if not train_rows or not valid_rows:
        raise ValueError('empty train/valid QA split')
    tags = common._load_pickle(path / 'api_tag.pkl')
    checkpoint, metadata = checkpoint_paths(config, dataset)
    if restart:
        common._archive_existing([checkpoint, metadata])
    elif checkpoint.exists() or metadata.exists():
        raise ValueError('checkpoint exists; --restart archives before replacement')
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    settings = config['training']
    sampler = qa.OrderBalancedBatchSampler(train_rows, model.nentity,
              int(settings['negative_size']), int(config['seed']))
    edges = RelationSampler(model.store, int(config['seed']) + 1)
    optimizer = torch.optim.AdamW(model.parameters(),
                lr=float(settings['learning_rate']),
                weight_decay=float(settings.get('weight_decay', 1e-5)))
    steps = int(steps_override if steps_override is not None else settings['steps'])
    if steps < 1:
        raise ValueError('steps must be positive')
    interval = int(settings.get('dev_steps', 500))
    patience = int(settings.get('patience', 0))  # default: full budget, no early stop
    import time
    started_at = time.perf_counter()
    best, best_step, stale, history = -1., None, 0, []
    for step in range(1, steps + 1):
        model.train()
        schedule = model.set_progress(step - 1, int(settings['temperature_anneal_steps']))
        optimizer.zero_grad(set_to_none=True)
        batch = sampler.batch(int(settings['batch_size']), device)
        link_batch = edges.batch(int(settings.get('relation_batch_size', 128)), device)
        loss, parts = model.losses(*batch, relation_batch=link_batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite Beta FM objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % interval == 0 or step == steps:
            metrics = evaluate_rows(valid_rows, model, config, device, tags, dataset)
            states = model.export_rules()
            record = {**metrics, 'step': step,
                      'losses': {k: float(t.detach().cpu()) for k, t in parts.items()},
                      'selection_temperature': schedule['temperature'],
                      'selection_rules': states,
                      'unique_rule_count': len({(r['operator'], tuple(sorted(r['mask'].items()))) for r in states}),
                      'training_order_counts': dict(sampler.order_counts)}
            history.append(record)
            key = 'NDCG@{}'.format(settings['eval_k'])
            print('[Beta-FM] {} step={}/{} loss={:.5f} {}={:.6f}'.format(
                dataset, step, steps, float(loss.detach()), key, metrics[key]), flush=True)
            if metrics[key] > best:
                best, best_step, stale = metrics[key], step, 0
                torch.save(model.state_dict(), checkpoint)
            else:
                stale += 1
                if patience > 0 and stale >= patience:
                    break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    best_rules = model.export_rules()
    selection_key = 'NDCG@{}'.format(settings['eval_k'])
    selected_metrics = next(row for row in history if row['step'] == best_step)
    selected = model.selection.probabilities().detach().cpu()
    result = {'model': MODEL_NAME, 'protocol': PROTOCOL, 'dataset': dataset,
              'config': copy.deepcopy(config), 'seed': config['seed'],
              'training_data_audit': train_audit, 'validation_data_audit': valid_audit,
              'training_order_counts': dict(sampler.order_counts),
              'best_step': best_step,
              'training_wall_seconds': time.perf_counter()-started_at,
              'temperature_anneal_steps': int(settings['temperature_anneal_steps']),
              'selection_metric': selection_key,
              'best_valid_ndcg': best,
              'best_valid_mrr': selected_metrics['MRR@{}'.format(settings['eval_k'])],
              'best_valid_metrics': {name: selected_metrics[name] for name in (
                  'HIT@{}'.format(settings['eval_k']), 'MRR@{}'.format(settings['eval_k']),
                  selection_key, 'SD@{}'.format(settings['eval_k']))},
              'completed_steps': step, 'requested_steps': steps,
              'partial_training': steps < int(settings['steps']),
              'best_entity_concentration': selected_metrics['entity_concentration'],
              'source_relations': list(model.source_relation_names),
              'logical_relations': list(model.relation_names),
              'parameter_count': sum(p.numel() for p in model.parameters()),
              'checkpoint_sha256': common._sha256(checkpoint),
              'data_fingerprints': data_hashes,
              'code_fingerprints': code_fingerprints(),
              'selection_rules': best_rules,
              'selection_changed_cells': sum(
                  int(rule['mask'][name] != int(model.selection.initial_states[k, r] == 0))
                  for k, rule in enumerate(best_rules)
                  for r, name in enumerate(model.relation_names)),
              'selection_probabilities': selected.tolist(),
              'selection_logit_margin': (model.selection.literal_logits[..., 0]
                                          - model.selection.literal_logits[..., 1]).detach().cpu().tolist(),
              'history': history}
    common._write_json(metadata, result)
    return result


def evaluate(config, dataset, split, device, limit=None):
    import torch
    checkpoint, metadata = checkpoint_paths(config, dataset, for_evaluation=True)
    record = common._load_json(metadata)
    validate_training_config(config)
    if any(record['config'].get('training', {}).get(k) != config['training'].get(k)
           for k in ['main_query_scope', 'order_sampling']):
        raise ValueError('evaluation training protocol differs from saved configuration')
    saved_sources = record.get('code_fingerprints')
    manifest = json.dumps(saved_sources, sort_keys=True, separators=(',', ':')).encode('utf-8')
    compatible_sources = (saved_sources == code_fingerprints()
                          or hashlib.sha256(manifest).hexdigest() in (ORIGINAL_SOURCE_MANIFEST, PRE_CLEANUP_SOURCE_MANIFEST))
    if record.get('protocol') != PROTOCOL or not compatible_sources:
        raise ValueError('checkpoint protocol/source code changed since training')
    if record['checkpoint_sha256'] != common._sha256(checkpoint):
        raise ValueError('checkpoint checksum mismatch')
    if any(record['config'].get(k) != config.get(k) for k in ['model', 'selection', 'loss']):
        raise ValueError('evaluation architecture differs from saved configuration')
    if record['data_fingerprints'] != fingerprints(config, dataset):
        raise ValueError('train/valid/metadata/graph data changed since training')
    model = build_model(config, dataset).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    path = common._data_path(config, dataset)
    rows, evaluation_audit = qa.load_complementary_rows(path, split)
    metrics = evaluate_rows(rows, model, config, device,
                            common._load_pickle(path / 'api_tag.pkl'), dataset, limit)
    metrics.update({'model': MODEL_NAME, 'protocol': PROTOCOL, 'dataset': dataset,
                    'split': split, 'seed': config['seed'],
                    'checkpoint_sha256': record['checkpoint_sha256'],
                    'selection_metric': record.get('selection_metric', 'MRR@{}'.format(config['training']['eval_k'])),
                    'checkpoint_step': record['best_step'],
                    'selection_rules': model.export_rules(),
                    'logical_relations': list(model.relation_names),
                    'evaluation_data_audit': evaluation_audit,
                    'partial_evaluation': limit is not None and limit < len(rows),
                    'split_fingerprints': {name: common._sha256(path / name)
                        for name in [split + '-queries.pkl', split + '-answers.pkl']}})
    common._write_json(common._output_path(config, dataset) / (split + '_metrics.json'), metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return metrics


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dataset', required=True, choices=['PWA', 'HGA'])
    parser.add_argument('--phase', choices=['check', 'train', 'valid', 'test', 'all'], default='train')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output-root')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--max-eval-queries', type=int)
    parser.add_argument('--restart', action='store_true')
    args = parser.parse_args(argv)
    config = common._load_json(args.config)
    if args.seed is not None:
        config['seed'] = args.seed
    if args.output_root:
        config['output_root'] = args.output_root
    device = torch.device(args.device)
    validate_training_config(config)
    if args.phase == 'check':
        model = build_model(config, args.dataset)
        _, training_audit = qa.load_complementary_rows(common._data_path(config, args.dataset), 'train')
        print(json.dumps({'training_data_audit': training_audit, 'protocol': PROTOCOL, 'dataset': args.dataset,
              'entities': model.nentity, 'relations': list(model.source_relation_names),
              'data_fingerprints': fingerprints(config, args.dataset)}, indent=2))
        return
    if args.phase in ['all', 'train']:
        train(config, args.dataset, device, args.restart, args.steps)
    for split in ['valid', 'test']:
        if args.phase in ['all', split]:
            evaluate(config, args.dataset, split, device, args.max_eval_queries)


if __name__ == '__main__':
    main()
