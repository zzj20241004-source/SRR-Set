"""Frozen copies of the original metadata encoder and graph store; no GNN."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class A1GraphStore(nn.Module):
    """Metadata tensors and immutable train-only relation edges."""

    def __init__(self, metadata_path, graph_path, graph_manifest_path=None):
        super().__init__()
        metadata_path = Path(metadata_path)
        graph_path = Path(graph_path)
        graph_manifest_path = Path(
            graph_manifest_path
            or graph_path.with_name('nshcar_projection_edges_manifest.json'))
        self.manifest = json.loads(
            graph_manifest_path.read_text(encoding='utf-8'))
        expected = self.manifest.get('artifact_checksums', {}).get(
            graph_path.name)
        if expected and expected != _sha256(graph_path):
            raise ValueError('A1 relation graph checksum mismatch')
        if self.manifest.get('split_mode') != 'qa':
            raise ValueError('A1 requires the official QA split graph')

        with np.load(metadata_path, allow_pickle=False) as stored:
            metadata = {name: stored[name].copy() for name in stored.files}
        with np.load(graph_path, allow_pickle=False) as stored:
            graph = {name: stored[name].copy() for name in stored.files}

        self.relation_names = tuple(str(value) for value in graph['relation_names'])
        self.relation_to_id = {
            name: index for index, name in enumerate(self.relation_names)}
        required = {'CI', 'FC', 'SUB'}
        missing = required - set(self.relation_names)
        if missing:
            raise ValueError('A1 graph is missing core relations: {}'.format(
                ', '.join(sorted(missing))))
        self.nentity = int(self.manifest['nentity'])
        positive = np.asarray(graph['positive_mask'], dtype=np.bool_)
        expected_shape = (
            len(self.relation_names), self.nentity, self.nentity)
        if positive.shape != expected_shape:
            raise ValueError('A1 positive_mask has shape {}, expected {}'.format(
                positive.shape, expected_shape))
        if np.any(positive != positive.transpose(0, 2, 1)):
            raise ValueError('A1 requires undirected relation graphs')
        if np.any(np.diagonal(positive, axis1=1, axis2=2)):
            raise ValueError('A1 relation graphs must not contain self loops')

        integer_buffers = (
            'text_token_ids', 'text_offsets', 'primary_ids', 'api_tag_ids')
        boolean_buffers = (
            'metadata_missing', 'description_available',
            'secondary_available')
        for name in integer_buffers:
            if name not in metadata:
                raise ValueError('metadata artifact is missing {}'.format(name))
            self.register_buffer(name, torch.as_tensor(
                metadata[name], dtype=torch.long), persistent=False)
        for name in boolean_buffers:
            if name not in metadata:
                raise ValueError('metadata artifact is missing {}'.format(name))
            self.register_buffer(name, torch.as_tensor(
                metadata[name], dtype=torch.bool), persistent=False)
        if self.primary_ids.shape != (self.nentity,):
            raise ValueError('metadata entity count differs from A1 graph')

        valid_primary = metadata['primary_ids'][metadata['primary_ids'] >= 0]
        self.ncategory = int(valid_primary.max()) + 1 if valid_primary.size else 1
        valid_tags = metadata['api_tag_ids'][metadata['api_tag_ids'] >= 0]
        self.ntag = int(valid_tags.max()) + 1 if valid_tags.size else 0
        for relation_id in range(len(self.relation_names)):
            source, target = np.nonzero(positive[relation_id])
            self.register_buffer(
                'edge_source_{}'.format(relation_id),
                torch.as_tensor(source, dtype=torch.long), persistent=False)
            self.register_buffer(
                'edge_target_{}'.format(relation_id),
                torch.as_tensor(target, dtype=torch.long), persistent=False)

    def edges(self, relation_id):
        return (
            getattr(self, 'edge_source_{}'.format(int(relation_id))),
            getattr(self, 'edge_target_{}'.format(int(relation_id))),
        )


class MetadataDenseEncoder(nn.Module):
    """Encode API metadata directly into one ordinary dense vector."""

    def __init__(self, store, embedding_dim=96, text_dim=64,
                 category_dim=16, tag_dim=16, dropout=0.1):
        super().__init__()
        self.store = store
        self.embedding_dim = int(embedding_dim)
        self.text_embedding = nn.EmbeddingBag(
            262144, int(text_dim), mode='mean', include_last_offset=True,
            padding_idx=0)
        # Category id -1 receives its own padding/unknown row as well.
        self.category_embedding = nn.Embedding(
            max(int(store.ncategory), 1) + 1, int(category_dim), padding_idx=0)
        # Tag id -1 is mapped to padding index 0; valid ids are shifted by 1.
        self.tag_embedding = nn.Embedding(
            int(store.ntag) + 1, int(tag_dim), padding_idx=0)
        input_dim = int(text_dim) + int(category_dim) + int(tag_dim) + 3
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim), nn.GELU(),
            nn.Dropout(float(dropout)))

    def forward(self):
        text = self.text_embedding(
            self.store.text_token_ids, self.store.text_offsets)
        category_ids = (self.store.primary_ids + 1).clamp_min(0)
        category = self.category_embedding(category_ids)
        tag_ids = self.store.api_tag_ids + 1
        tag_mask = tag_ids > 0
        tag = self.tag_embedding(tag_ids.clamp_min(0))
        tag = (tag * tag_mask.unsqueeze(-1)).sum(dim=1) / (
            tag_mask.sum(dim=1, keepdim=True).clamp_min(1))
        flags = torch.stack((
            ~self.store.metadata_missing,
            self.store.description_available,
            self.store.secondary_available,
        ), dim=-1).to(text.dtype)
        return self.fusion(torch.cat((text, category, tag, flags), dim=-1))
