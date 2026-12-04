"""Candidate-independent Beta projection + selected FM neural logic.

Logical operators are learned embedding operators, not calibrated Boolean
probabilities. No Predicate Grounding, evidence feature E, GNN or anchor rule.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .components import A1GraphStore, MetadataDenseEncoder
from .selection import BinarySelectionMatrix
from .beta import beta_kl

LIMIT = math.log(1000.)


def negate(alpha, beta):
    """LR4HCAR/BetaE reciprocal-parameter negation (not truth 1-p)."""
    return alpha.reciprocal(), beta.reciprocal()


def distribution_gap(left, right):
    """Symmetric KL averaged over coordinates; no cosine surrogate."""
    a, b = left
    c, d = right
    return .5 * (beta_kl(a, b, c, d) + beta_kl(c, d, a, b)).mean(-1)


class BetaProjection(nn.Module):
    """Shared MLP on entity Beta parameters and ordinary relation vectors."""

    def __init__(self, dim, nrelation, hidden=256, relation_dim=32):
        super().__init__()
        self.relations = nn.Embedding(nrelation, relation_dim)
        self.network = nn.Sequential(
            nn.Linear(2 * dim + relation_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2 * dim))

    def forward(self, alpha, beta):
        shape = alpha.shape[:-1]
        r = self.relations.weight.expand(*shape, -1, -1)
        x = torch.cat([alpha, beta], -1).unsqueeze(-2).expand(
            *shape, self.relations.num_embeddings, -1)
        raw = self.network(torch.cat([x, r], -1))
        return (F.softplus(raw) + 1e-3).clamp(max=1000.).chunk(2, -1)


class BetaFMOperator(nn.Module):
    """Permutation-invariant FM correction to pooled log-shape parameters.

    A bounded residual, scaled by input log-parameter dispersion, preserves
    singleton and identical-input identities. AND and OR use distinct modules.
    Shapes: [..., number_of_terms, dim], mask broadcastable to [...,terms].
    """

    def __init__(self, dim, hidden=128, residual_scale=2.):
        super().__init__()
        self.dim = dim
        self.residual_scale = float(residual_scale)
        self.feature = nn.Sequential(nn.Linear(2 * dim, hidden), nn.Tanh())
        self.output = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 2 * dim))
        nn.init.normal_(self.output[-1].weight, std=.01)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, alpha, beta, mask=None):
        logs = torch.cat([alpha.log(), beta.log()], -1)
        if mask is None:
            mask = torch.ones_like(alpha[..., 0])
        mask = torch.broadcast_to(mask.to(logs), logs.shape[:-1])
        count = mask.sum(-1, keepdim=True)
        if bool((count.detach() < .5).any()):
            raise ValueError('Beta FM cannot execute an empty rule/query')
        weight = mask / count.clamp_min(1.)
        mean = (logs * weight.unsqueeze(-1)).sum(-2)
        variance = ((logs - mean.unsqueeze(-2)).square()
                    * weight.unsqueeze(-1)).sum(-2)
        dispersion = variance.mean(-1, keepdim=True)
        features = self.feature(logs) * mask.unsqueeze(-1)
        summed = features.sum(-2)
        first = summed / count
        second = .5 * (summed.square() - features.square().sum(-2)) / count.square()
        correction = self.residual_scale * torch.tanh(
            self.output(torch.cat([first, second], -1)))
        output = mean + dispersion / (1. + dispersion) * correction
        return output.clamp(-LIMIT, LIMIT).exp().chunk(2, -1)


class SRRSet(nn.Module):
    def __init__(self, metadata_path, graph_path, config, graph_manifest_path=None):
        super().__init__()
        m = config['model']
        self.store = A1GraphStore(metadata_path, graph_path, graph_manifest_path)
        self.nentity = self.store.nentity
        self.source_relation_names = self.store.relation_names
        expected = {'CI', 'FC', 'SUB', 'SEM'}
        dataset = self.store.manifest.get('dataset')
        if dataset == 'PWA':
            expected.add('PC')
        elif dataset != 'HGA':
            raise ValueError('Beta FM requires a PWA/HGA graph manifest')
        if set(self.source_relation_names) != expected:
            raise ValueError('expected PWA=5/HGA=4 relations, got {}'.format(
                self.source_relation_names))
        self.relation_names = tuple('NOT_SUB' if r == 'SUB' else r
                                    for r in self.source_relation_names)
        dim = int(m.get('embedding_dim', 96))
        self.dim = dim
        self.encoder = MetadataDenseEncoder(
            self.store, dim, int(m.get('text_dim', 64)),
            int(m.get('category_dim', 16)), int(m.get('tag_dim', 16)),
            float(m.get('dropout', .1)))
        self.entity_head = nn.Linear(dim, 2 * dim)
        self.projection = BetaProjection(
            dim, len(expected), int(m.get('projection_hidden', 256)),
            int(m.get('relation_dim', 32)))
        s = config.get('selection', {})
        self.selection = BinarySelectionMatrix(
            num_rules=int(s.get('num_rules', 4)), nrelation=len(expected),
            tau_start=float(s.get('tau_start', 2.)),
            tau_end=float(s.get('tau_end', .2)),
            initialization_logit_gap=float(s.get('initialization_logit_gap', .2)),
            min_active_relations=1., max_active_relations=float(s.get('max_active_relations', 3.)),
            empty_weight=float(s.get('empty_weight', .1)),
            complexity_weight=float(s.get('complexity_weight', .1)),
            diversity_weight=float(s.get('diversity_weight', .5)),
            entropy_weight=float(s.get('entropy_weight', .01)))
        hidden = int(m.get('logic_hidden', 128))
        residual = float(m.get('logic_residual_scale', 2.))
        self.and_logic = BetaFMOperator(dim, hidden, residual)
        self.or_logic = BetaFMOperator(dim, hidden, residual)
        self.rule_attention = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.rule_attention_temperature = float(m.get('rule_attention_temperature', 1.))
        self.rule_uniform_mix = float(m.get('rule_uniform_mix', 0.))
        if self.rule_attention_temperature <= 0 or not 0. <= self.rule_uniform_mix <= 1.:
            raise ValueError('invalid rule attention temperature/uniform mixing')
        self.num_and = self.selection.num_rules // 2
        self.operator_names = (('AND',) * self.num_and
                               + ('OR',) * self.num_and)
        self.gamma = float(m.get('gamma', 60.))
        self.register_buffer('selection_temperature', torch.tensor(self.selection.tau_start))
        self.loss_config = config.get('loss', {})
        self.register_buffer('sub_channel', torch.tensor([
            r == 'SUB' for r in self.source_relation_names]), persistent=False)

    def set_progress(self, step, total):
        schedule = self.selection.set_progress(step, total)
        self.selection_temperature.fill_(schedule['temperature'])
        return schedule

    def encode_entities(self):
        mean_raw, concentration_raw = self.entity_head(self.encoder()).chunk(2, -1)
        mean = mean_raw.sigmoid().clamp(.001, .999)
        concentration = (2. + F.softplus(concentration_raw)).clamp(max=100.)
        return ((mean * concentration).clamp_min(.001),
                ((1. - mean) * concentration).clamp_min(.001))

    def encode_query(self, query_ids, query_mask, entity_embeddings=None):
        entity = self.encode_entities() if entity_embeddings is None else entity_embeddings
        a, b = self.projection(entity[0][query_ids], entity[1][query_ids])
        a = torch.where(self.sub_channel[:, None], a.reciprocal(), a)
        b = torch.where(self.sub_channel[:, None], b.reciprocal(), b)
        self.selection.temperature = float(self.selection_temperature)
        gate, _, _ = self.selection()
        # [B,L,R,D] -> [B,L,K,R,D]; global rule templates shared by every API.
        aa = a.unsqueeze(-3).expand(-1, -1, self.selection.num_rules, -1, -1)
        bb = b.unsqueeze(-3).expand_as(aa)
        and_a, and_b = self.and_logic(aa[:, :, :self.num_and], bb[:, :, :self.num_and], gate[:self.num_and])
        or_a, or_b = self.or_logic(aa[:, :, self.num_and:], bb[:, :, self.num_and:], gate[self.num_and:])
        rule_a, rule_b = torch.cat([and_a, or_a], -2), torch.cat([and_b, or_b], -2)
        logits = self.rule_attention(torch.cat([rule_a.log(), rule_b.log()], -1)).squeeze(-1)
        weights = (logits / self.rule_attention_temperature).softmax(-1)
        weights = (1. - self.rule_uniform_mix) * weights + self.rule_uniform_mix / weights.size(-1)
        # Normalized weighted product of Beta densities: shape-parameter average.
        local_a = (weights.unsqueeze(-1) * rule_a).sum(-2)
        local_b = (weights.unsqueeze(-1) * rule_b).sum(-2)
        final = self.and_logic(local_a, local_b, query_mask)
        return final, {'literal_alpha': a, 'literal_beta': b,
                       'selection_gate': gate, 'rule_weights': weights,
                       'local_alpha': local_a, 'local_beta': local_b}

    def forward(self, query_ids, query_mask, candidate_ids, entity_embeddings=None):
        entity = self.encode_entities() if entity_embeddings is None else entity_embeddings
        query, _ = self.encode_query(query_ids, query_mask, entity)
        # Same KL direction as original LR4HCAR: candidate || query.
        return self.gamma - beta_kl(
            entity[0][candidate_ids], entity[1][candidate_ids],
            query[0][:, None], query[1][:, None]).sum(-1)

    def export_rules(self):
        self.selection.temperature = float(self.selection_temperature)
        return self.selection.export(self.relation_names, self.operator_names)

    def logic_loss(self, details, query_mask):
        # All positions are real API positions; no learned True/False constants.
        a = details['literal_alpha'][query_mask.bool()]
        b = details['literal_beta'][query_mask.bool()]
        # Sample only literals selected by the current repaired rule masks.
        gates = details['selection_gate'].detach()
        p, r, d = a.shape
        k = gates.shape[0]
        a = a[:, None].expand(p, k, r, d).reshape(p * k, r, d)
        b = b[:, None].expand(p, k, r, d).reshape(p * k, r, d)
        probabilities = gates[None].expand(p, k, r).reshape(p * k, r)
        pairs = torch.multinomial(probabilities, 2, replacement=True)
        rows = torch.arange(a.size(0), device=a.device)
        A = (a[rows, pairs[:, 0]], b[rows, pairs[:, 0]])
        B = (a[rows, pairs[:, 1]], b[rows, pairs[:, 1]])
        def combine(op, X, Y):
            return op(torch.stack([X[0], Y[0]], -2), torch.stack([X[1], Y[1]], -2))
        demorgan = distribution_gap(
            negate(*combine(self.and_logic, A, B)),
            combine(self.or_logic, negate(*A), negate(*B))).mean()
        absorb_and = distribution_gap(
            combine(self.and_logic, A, combine(self.or_logic, A, B)), A).mean()
        absorb_or = distribution_gap(
            combine(self.or_logic, A, combine(self.and_logic, A, B)), A).mean()
        return (demorgan + absorb_and + absorb_or) / 3., {
            'logic_demorgan': demorgan, 'logic_absorb_and': absorb_and,
            'logic_absorb_or': absorb_or}

    def losses(self, query_ids, query_mask, candidate_ids, entity_embeddings=None,
               relation_batch=None):
        entity = self.encode_entities() if entity_embeddings is None else entity_embeddings
        query, details = self.encode_query(query_ids, query_mask, entity)
        scores = self.gamma - beta_kl(
            entity[0][candidate_ids], entity[1][candidate_ids],
            query[0][:, None], query[1][:, None]).sum(-1)
        if scores.shape[1] < 2:
            raise ValueError('BPR requires one positive and at least one negative')
        rank = F.softplus(scores[:, 1:] - scores[:, :1]).mean()
        select, _ = self.selection.regularization()
        logic, laws = self.logic_loss(details, query_mask)
        link = rank * 0.
        if relation_batch is not None:
            heads, rels, positive, unobserved = relation_batch
            pa, pb = self.projection(entity[0][heads], entity[1][heads])
            row = torch.arange(len(heads), device=heads.device)
            pa, pb = pa[row, rels], pb[row, rels]
            pos = beta_kl(entity[0][positive], entity[1][positive], pa, pb).sum(-1)
            neg = beta_kl(entity[0][unobserved], entity[1][unobserved], pa, pb).sum(-1)
            link = F.softplus(pos - neg + float(self.loss_config.get('link_margin', .5))).mean()
        elif float(self.loss_config.get('lambda_link', .1)) > 0:
            raise ValueError('nonzero lambda_link requires a train-graph edge batch')
        kappa = torch.log1p(entity[0] + entity[1]).square().mean()
        terms = {'rank': rank, 'selection': select, 'logic': logic,
                 'link': link, 'concentration': kappa}
        total = (rank + float(self.loss_config.get('lambda_selection', .01)) * select
                 + float(self.loss_config.get('lambda_logic', .001)) * logic
                 + float(self.loss_config.get('lambda_link', .1)) * link
                 + float(self.loss_config.get('lambda_concentration', .0001)) * kappa)
        return total, {**terms, **laws, 'total': total}
