"""Original weak-initialized, full-run straight-through Gumbel selector."""
import torch
from torch import nn
from torch.nn import functional as F
SELECTED = 0
UNUSED = 1
STATE_NAMES = ('1', '0')

class BinarySelectionMatrix(nn.Module):
    """Global K x R categorical selector with states {selected, unused}."""

    def __init__(self, num_rules, nrelation, tau_start=2.0, tau_end=0.2,
                 initialization_logit_gap=0.2,
                 min_active_relations=1.0, max_active_relations=3.0,
                 empty_weight=0.1, complexity_weight=0.1,
                 diversity_weight=0.5, entropy_weight=0.01,
                 maximum_rule_similarity=0.8):
        super().__init__()
        self.num_rules = int(num_rules)
        self.nrelation = int(nrelation)
        if self.num_rules < 2 or self.num_rules % 2:
            raise ValueError(
                'binary AND/OR selection requires an even num_rules >= 2')
        if self.nrelation < 1:
            raise ValueError('selection matrix requires at least one relation')
        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        if self.tau_start <= 0.0 or self.tau_end <= 0.0:
            raise ValueError('selection temperatures must be positive')
        if self.tau_end > self.tau_start:
            raise ValueError(
                'selection tau_end must not exceed tau_start')
        self.initialization_logit_gap = float(initialization_logit_gap)
        self.min_active_relations = float(min_active_relations)
        self.max_active_relations = float(max_active_relations)
        if not 0.0 <= self.min_active_relations <= self.max_active_relations:
            raise ValueError('invalid active-relation interval')
        self.empty_weight = float(empty_weight)
        self.complexity_weight = float(complexity_weight)
        self.diversity_weight = float(diversity_weight)
        self.entropy_weight = float(entropy_weight)
        self.maximum_rule_similarity = float(maximum_rule_similarity)
        if not -1.0 <= self.maximum_rule_similarity <= 1.0:
            raise ValueError('maximum_rule_similarity must be in [-1, 1]')

        self.literal_logits = nn.Parameter(torch.empty(
            self.num_rules, self.nrelation, 2))
        self.register_buffer(
            'initial_states', self._initial_states(), persistent=True)
        self.temperature = self.tau_start
        # Training always uses discrete straight-through Gumbel samples.
        # Evaluation/export use deterministic argmax.
        self.hard = True
        self.reset_parameters()

    def _initial_states(self):
        """Create distinct trainable binary seeds without an anchor rule."""
        states = torch.full(
            (self.num_rules, self.nrelation), UNUSED, dtype=torch.long)
        for rule_id in range(self.num_rules):
            first = rule_id % self.nrelation
            states[rule_id, first] = SELECTED
            if self.nrelation > 1:
                second = (rule_id * 2 + 1) % self.nrelation
                if second == first:
                    second = (second + 1) % self.nrelation
                states[rule_id, second] = SELECTED
        return states

    def reset_parameters(self):
        nn.init.normal_(self.literal_logits, mean=0.0, std=0.02)
        with torch.no_grad():
            bonus = torch.full(
                (*self.initial_states.shape, 1),
                self.initialization_logit_gap,
                device=self.literal_logits.device,
                dtype=self.literal_logits.dtype)
            self.literal_logits.scatter_add_(
                -1, self.initial_states.unsqueeze(-1), bonus)

    def set_progress(self, step, total_steps):
        total_steps = max(int(total_steps), 1)
        progress = min(
            max(float(step) / float(max(total_steps - 1, 1)), 0.0), 1.0)
        self.temperature = (
            self.tau_start
            + progress * (self.tau_end - self.tau_start))
        return {
            'temperature': float(self.temperature),
            'hard': True,
            'sampling': 'hard_gumbel_st',
            'progress': progress,
        }

    def probabilities(self):
        return F.softmax(
            self.literal_logits / max(float(self.temperature), 1e-6), dim=-1)

    @staticmethod
    def _repair_empty_hard_rules(indices, probabilities):
        """Force every discrete rule to retain at least one literal.

        The repair is deterministic: an empty rule activates the relation with
        the largest selected-state probability.  This is applied both during
        straight-through training and evaluation/export, so a rule used by the
        model can never differ from the rule reported in the metadata.
        """
        empty = (indices != SELECTED).all(dim=-1)
        if not bool(empty.any()):
            return indices
        repaired = indices.clone()
        best = probabilities[..., SELECTED].argmax(dim=-1)
        rows = torch.arange(
            repaired.size(0), device=repaired.device)[empty]
        repaired[rows, best[empty]] = SELECTED
        return repaired

    def forward(self):
        probabilities = self.probabilities()
        if not self.training:
            indices = probabilities.argmax(dim=-1)
            indices = self._repair_empty_hard_rules(indices, probabilities)
            weights = F.one_hot(indices, num_classes=2).to(
                probabilities.dtype)
        else:
            # Keep Gumbel exploration throughout training while exposing a
            # genuinely discrete rule to the forward computation. PyTorch's
            # hard=True path uses the straight-through estimator, so gradients
            # still flow through the corresponding soft sample.
            weights = F.gumbel_softmax(
                self.literal_logits,
                tau=max(float(self.temperature), 1e-6),
                hard=True, dim=-1)
            indices = weights.argmax(dim=-1)
            indices = self._repair_empty_hard_rules(indices, probabilities)
            hard = F.one_hot(indices, num_classes=2).to(
                probabilities.dtype)
            # A Gumbel draw can make every relation UNUSED. Repair the forward
            # rule without discarding the gradient of the sampled soft path.
            weights = hard - weights.detach() + weights
        gate = weights[..., SELECTED]
        return gate, weights, probabilities

    def regularization(self):
        probabilities = self.probabilities()
        active = probabilities[..., SELECTED]
        active_count = active.sum(dim=-1)
        empty = F.relu(
            self.min_active_relations - active_count).mean()
        complexity = F.relu(
            active_count - self.max_active_relations).mean()

        signature = F.normalize(active, dim=-1, eps=1e-8)
        similarity = signature @ signature.transpose(0, 1)
        upper = torch.triu(torch.ones_like(
            similarity, dtype=torch.bool), diagonal=1)
        diversity = (
            F.relu(similarity[upper] - self.maximum_rule_similarity).mean()
            if bool(upper.any()) else probabilities.sum() * 0.0)
        entropy = -(
            probabilities
            * probabilities.clamp_min(1e-8).log()).sum(dim=-1).mean()
        total = (
            self.empty_weight * empty
            + self.complexity_weight * complexity
            + self.diversity_weight * diversity
            + self.entropy_weight * entropy)
        return total, {
            'selection_empty': empty,
            'selection_complexity': complexity,
            'selection_diversity': diversity,
            'selection_entropy': entropy,
            'selection_active_count': active_count.detach(),
            'selection_similarity': similarity.detach(),
        }

    def export(self, relation_names, operator_names):
        if len(relation_names) != self.nrelation:
            raise ValueError('relation registry does not match selection matrix')
        if len(operator_names) != self.num_rules:
            raise ValueError('operator registry does not match rule slots')
        probabilities = self.probabilities()
        states = self._repair_empty_hard_rules(
            probabilities.argmax(dim=-1), probabilities).detach().cpu()
        return [{
            'rule_id': int(rule_id),
            'operator': str(operator_names[rule_id]),
            'mask': {
                str(name): int(states[rule_id, relation_id] == SELECTED)
                for relation_id, name in enumerate(relation_names)
            },
            'states': {
                str(name): STATE_NAMES[int(states[rule_id, relation_id])]
                for relation_id, name in enumerate(relation_names)
            },
            'active_relation_count': int(
                (states[rule_id] == SELECTED).sum().item()),
        } for rule_id in range(self.num_rules)]
