# SRR-Set

Learning Shared Relational Rules with Member-Level Fusion for Set-Aware Complementary Recommendation.

This package contains the SRR-Set model and the code for training, validation, and testing. 

## Environment

The original experiments were conducted using Python 3.8.20, PyTorch 2.4.1, and NumPy 1.23.5. Install the PyTorch version compatible with your CUDA environment, then install the project dependencies:

```bash
pip install -r requirements.txt
```

## Input

The model takes an unordered set of selected API IDs as input. Training uses positive candidates, unobserved candidates, and relation graph supervision samples. During testing, the model ranks all APIs outside the query set.

Use `--config` to specify an existing experiment configuration file in JSON format. The `data_root` field in the configuration specifies the root directory of the preprocessed data. Prepare the following files under `data_root/<dataset>/qa-split/1/`:

- `nshcar_beta_kg_evidence.npz`
- `nshcar_projection_edges.npz`, `nshcar_projection_edges_manifest.json`
- `api_tag.pkl`
- `train-queries.pkl`, `train-answers.pkl`
- `valid-queries.pkl`, `valid-answers.pkl`
- `test-queries.pkl`, `test-answers.pkl` (required for testing)

The `data_root` field accepts either an absolute path or a path relative to the project root. Load pickle files only from trusted sources.

## Training and Testing

Run the following commands from the project root. Replace `/path/to/config.json` with the actual path to the external experiment configuration file.

```bash
# Training
python -m srr_set.train --config /path/to/config.json --dataset PWA --phase train

# Testing
python -m srr_set.train --config /path/to/config.json --dataset PWA --phase test
```

For HGA, use the corresponding external configuration file and replace `PWA` with `HGA`. Use `--phase all` to run training, validation, and testing, or `--phase check` to check the input data. Specify the computing device using `--device cuda` or `--device cpu`.

Testing requires the same configuration and data used for training, along with the corresponding checkpoint and training record. Use `--output-root` to specify the root directory of the original training outputs.

## Source Code

| File            | Description                                                  |
| --------------- | ------------------------------------------------------------ |
| `model.py`      | Beta encoding, relation projection, logical operators, rule fusion, set aggregation, candidate scoring, and loss functions |
| `selection.py`  | Learnable binary relation masks and rule export              |
| `components.py` | Metadata encoding and relation graph loading                 |
| `beta.py`       | KL divergence between Beta distributions                     |
| `qa.py`         | Query loading, negative sampling, balanced sampling, and utility functions |
| `metrics.py`    | Evaluation metrics                                           |
| `train.py`      | Training, validation, relation graph sampling, checkpoint management, and testing |
| `__init__.py`   | Model package initialization                                 |
