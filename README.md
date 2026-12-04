# SRR-Set

Shared Relational Rules for Set-Aware Complementary Recommendation.

本包提供 SRR-Set 主模型及训练、验证和测试代码，不包含数据集、实验配置文件或预训练权重。

## 环境

原实验环境：Python 3.8.20、PyTorch 2.4.1、NumPy 1.23.5。先安装适配实际 CUDA 环境的 PyTorch，再安装项目依赖：

```bash
pip install -r requirements.txt
```

## 输入

模型输入为已选 API ID 的无序集合；训练使用正候选、未观测候选及关系图监督样本，测试对查询集合之外的全部 API 排序。

运行时使用 `--config` 指向已有的原实验 JSON 配置（本包不提供该文件）。配置中的 `data_root` 指向预处理数据根目录。在 `data_root/<dataset>/qa-split/1/` 中准备：

- `nshcar_beta_kg_evidence.npz`
- `nshcar_projection_edges.npz`、`nshcar_projection_edges_manifest.json`
- `api_tag.pkl`
- `train-queries.pkl`、`train-answers.pkl`
- `valid-queries.pkl`、`valid-answers.pkl`
- `test-queries.pkl`、`test-answers.pkl`（测试时使用）

`data_root` 可使用绝对路径或相对于工程根目录的路径。仅加载可信来源的 pickle 文件。

## 训练与测试

在工程根目录执行，以下 `/path/to/config.json` 为外部原实验配置的路径占位符，需替换为实际路径：

```bash
# 训练
python -m srr_set.train --config /path/to/config.json --dataset PWA --phase train

# 测试
python -m srr_set.train --config /path/to/config.json --dataset PWA --phase test
```

HGA 使用对应的外部配置并将 `PWA` 替换为 `HGA`。`--phase all` 可完成训练、验证和测试；`--phase check` 可检查输入。设备可通过 `--device cuda` 或 `--device cpu` 指定。测试须使用与训练一致的配置、数据、检查点及其训练记录；可通过 `--output-root` 指向原训练结果根目录。

## 源码

| 文件 | 功能 |
| --- | --- |
| `model.py` | Beta 编码、关系投影、逻辑算子、规则融合、集合聚合、评分及损失 |
| `selection.py` | 可学习二值关系掩码与规则导出 |
| `components.py` | 元数据编码与关系图读取 |
| `beta.py` | Beta KL 散度 |
| `qa.py` | 查询读取、负样本采样、均衡采样及辅助函数 |
| `metrics.py` | 评价指标 |
| `train.py` | 训练、验证、关系图采样、检查点与测试 |
| `__init__.py` | 模型包入口 |
