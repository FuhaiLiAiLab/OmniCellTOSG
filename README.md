# OmniCellTOSG: The First Text–Omic Dataset and Foundation Model for Single-Cell Signaling Graph Modeling and Analysis

<div align="center">
  <img src="./Figures/OmniCell-logo.png" width="40%" alt="OmniCellTOSG" />
</div>

<div align="center" style="line-height: 1;">
  <!-- GitHub -->
  <a href="https://github.com/FuhaiLiAiLab/OmniCellTOSG" target="_blank" style="margin: 2px;">
    <img alt="GitHub" src="https://img.shields.io/badge/GitHub-OmniCellTOSG%20Code-181717?logo=github&logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>

  <!-- Hugging Face Dataset -->
  <a href="https://huggingface.co/datasets/FuhaiLiAiLab/OmniCellTOSG_Dataset" target="_blank" style="margin: 2px;">
    <img alt="Hugging Face Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-OmniCellTOSG%20Dataset-ff6f61?color=ffc107&logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>
</div>

<div align="center" style="line-height: 1;">
  <!-- arXiv -->
  <a href="https://arxiv.org/abs/2504.02148" target="_blank" style="margin: 2px;">
    <img alt="arXiv" src="https://img.shields.io/badge/arXiv-OmniCellTOSG%20Paper-b31b1b?logo=arxiv&logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>
  
  <!-- License (update if not MIT) -->
  <a href="LICENSE" style="margin: 2px;">
    <img alt="License" src="https://img.shields.io/badge/License-MIT-0a4d92?logo=open-source-initiative&logoColor=white" style="display: inline-block; vertical-align: middle;"/>
  </a>
</div>

---

OmniCellTOSG is, to our knowledge, the first **cell-level Text–Omic dataset** and companion resources for **signaling-graph modeling and analysis** from single-cell data. It integrates quantitative omics with curated textual/semantic annotations to enable graph-language foundation model training, retrieval, and explainable analysis across organs, tissues, cell types, and disease contexts.

<div align="center">
  <img src="./Figures/Figure1.png" alt="OmniCellTOSG Overview" />
</div>

The human body contains ~37.2 trillion cells that share the same genomic blueprint yet manifest diverse phenotypes through signaling programs governed by protein abundance and interactions. These programs shift with age, sex, diet, environmental exposures, and disease, complicating the decoding of multi-gene and multi-protein effects.

Large-scale foundation models show that pretraining on vast corpora yields transferable representations; in cellular biology, this motivates fusing numerical omic signals with biological priors expressed in text (transcription start sites, functions, mechanisms, etc.), where LLMs can augment graph representation learning by injecting structured prior knowledge.

Here, we introduce a data format, **Text–Omic Signaling Graphs (TOSGs)**, which unifies textual biological priors with numerical omic evidence to enable graph-based interpretation of cell signaling.

We then construct **OmniCellTOSG**, a biomedical AI infrastructure integrating ~80M sc/snRNA-seq cells. To streamline pretraining, we develop **CellTOSG_Loader**, a query–loading–balancing pipeline that yields stratified, unbiased cohorts in Numpy-ready format.

Using these resources, we pretrain a multi-modal graph–language foundation model (**CellTOSG-FM**) that integrates textual priors with omic signals on TOSGs and supports downstream tasks — cell-type annotation, disease classification, and signaling inference with interpretable graph rationales.

---

## ⬇️ Download the OmniCellTOSG Dataset
Get the full dataset on HuggingFace: **[OmniCellTOSG_Dataset](https://huggingface.co/datasets/FuhaiLiAiLab/OmniCellTOSG_Dataset)**



With an environment with HF CLI,
```
huggingface-cli download FuhaiLiAiLab/OmniCellTOSG_Dataset --repo-type dataset --local-dir ./OmniCellTOSG_Dataset_localloader --local-dir-use-symlinks False
```
---

## 🗂️ Dataset Structure
```
OmniCellTOSG_dataset/
├── expression_matrix/
│   ├── Brain_Cell_Atlas_cf90d4de6d/
│   │   └── Brain_Cell_Atlas_cf90d4de6d_Brain_part_000096_20261027_001.npy
│   ├── CellxGene/
│   │   └── CellxGene_heart_part_000081_20261027_001.npy
│   ├── GEO/
│   │   └── GEO_blood_part_000002_20261027_001.npy
│   └── Human_Cell_Atlas_ea2c0995bf/
│       └── Human_Cell_Atlas_ea2c0995bf_pancreas_part_000003_20261027_001.npy
├── bmg_gene_index.csv
├── cell_metadata_with_mappings.csv
├── cell_metadata_with_mappings.parquet
├── edge_index.npy
├── internal_edge_index.npy
├── ppi_edge_index.npy
├── s_bio.csv
├── s_desc.csv
├── s_name.csv
├── x_bio_emb.npy
├── x_desc_emb.npy
└── x_name_emb.csv
```

> **Notes:**
> - Files in `expression_matrix/*.npy` are **sharded partitions** of single-cell expression matrices; merge shards (concatenate/stack) to reconstruct the full matrix for a given source/organ.
> - `cell_metadata_with_mappings.csv` contains **standardized per-cell annotations** (e.g., tissue, disease, sex, cell type, ontology mappings) used by the loaders.
> - `edge_index.npy`, `s_bio.csv`, `s_name.csv`, and `s_desc.csv` provide the **graph topology** (COO `[2, E]`) and **entity metadata** (biological sequences, entity names, and entity descriptions) consumed during training/evaluation.
> - `x_bio_emb.npy`, `x_desc_emb.npy`, and `x_name_emb.csv` are **precomputed entity embeddings** aligned row-wise to `s_bio.csv`, `s_desc.csv`, and `s_name.csv`, respectively. Load these directly (`[#entities × D]`, encoder-dependent) to **skip on-the-fly embedding** of the CSVs.

---

## ⚙️ Use the Dataset Loader Only

If you only need dataset loading/extraction, download the standalone loader package from the [Releases](https://github.com/FuhaiLiAiLab/OmniCellTOSG/releases/tag/v2.1.0) page.

---

## 🐍 Loading Data in Python

```python
from CellTOSG_Loader import CellTOSGDataLoader

# --- Build loader (uses your argparse `args`) ---
conditions = {
    "tissue_general": args.tissue_general,
    "disease_name": args.disease_name,   # or: "disease": args.disease_name
    # "suspension_type": args.suspension_type,
    # "cell_type": args.cell_type,
    # "sex": args.sex,
}

dataset = CellTOSGDataLoader(
    root=args.dataset_root,
    conditions=conditions,
    task=args.task,                          # "disease" | "sex" | "cell_type"
    label_column=args.label_column,          # "disease" | "sex" | "cell_type"
    sample_ratio=args.sample_ratio,          # mutually exclusive with sample_size
    sample_size=args.sample_size,
    shuffle=args.shuffle,
    stratified_balancing=args.stratified_balancing,
    extract_mode=args.extract_mode,          # "inference" | "train"
    random_state=args.random_state,
    train_text=args.train_text,
    train_bio=args.train_bio,
    correction_method=args.correction_method, # None | "combat_seq"
    output_dir=args.output_dir,
)

# --- Access outputs ---
X = dataset.data
Y = dataset.labels
metadata = dataset.metadata

if args.extract_mode == "inference":
    # X, Y, and metadata are pandas.DataFrame objects containing all selected samples
    print("X shape:", X.shape)
    print("X first 5 rows x 5 columns:\n", X.iloc[:5, :5])

    print("Y shape:", Y.shape)
    print("Y first 5 rows:\n", Y.iloc[:5])

    print("metadata shape:", metadata.shape)
    print("metadata first 5 rows x 5 columns:\n", metadata.iloc[:5, :5])
else:  # args.extract_mode == "train"
    # X, Y, and metadata are dictionaries containing train/test splits
    X_train = X["train"]
    X_test = X["test"]

    Y_train = Y["train"]
    Y_test = Y["test"]

    metadata_train = metadata["train"]
    metadata_test = metadata["test"]

    print("X_train shape:", X_train.shape)
    print("X_train first 5 rows x 5 columns:\n", X_train[:5, :5])
    print("X_test shape:", X_test.shape)
    print("X_test first 5 rows x 5 columns:\n", X_test[:5, :5])

    print("Y_train shape:", Y_train.shape)
    print("Y_train first 5 values:\n", Y_train[:5])
    print("Y_test shape:", Y_test.shape)
    print("Y_test first 5 values:\n", Y_test[:5])

    print("metadata_train shape:", metadata_train.shape)
    print("metadata_train first 5 rows x 5 columns:\n", metadata_train.iloc[:5, :5])
    print("metadata_test shape:", metadata_test.shape)
    print("metadata_test first 5 rows x 5 columns:\n", metadata_test.iloc[:5, :5])

all_edge_index = dataset.edge_index                   # full graph (COO [2, E])
internal_edge_index = dataset.internal_edge_index     # optional transcript–protein edges
ppi_edge_index = dataset.ppi_edge_index               # optional PPI edges     
x_name_emb, x_desc_emb, x_bio_emb = pre_embed_text(args, dataset, pretrain_model, device) # Prepare text and seq embeddings
```

### 🔧 Parameters (`CellTOSGDataLoader`)
- **root** *(str, required)* — Filesystem path to the dataset root (e.g., `../OmniCellTOSG/CellTOSG_dataset`).
- **conditions** *(dict, required)* — Metadata filters used to subset rows  
  (e.g., `{"tissue_general": "brain", "disease": "Alzheimer's disease"}`).
- **task** *(str, required)* — Downstream task type: `"disease"` | `"sex"` | `"cell_type"`.
- **label_column** *(str, required)* — Target label column (e.g., `"disease"`, `"sex"`, `"cell_type"`).
- **extract_mode** *(str, required)* — Extraction mode:  
  - `"inference"`: extract a single dataset for inference/analysis (no train/test split)  
  - `"train"`: extract a training-ready dataset and generate splits (e.g., train/test)
- **sample_ratio** *(float, optional)* — Fraction of rows to sample (0–1). Mutually exclusive with `sample_size`.
- **sample_size** *(int, optional)* — Absolute number of rows to sample. Mutually exclusive with `sample_ratio`.
- **shuffle** *(bool, default: `False`)* — Shuffle rows during sampling/composition.
- **stratified_balancing** *(bool, default: `False`)* — Enable stratified sampling / class balancing based on `label_column`.
- **random_state** *(int, default: `2025`)* — Random seed for reproducibility (sampling, shuffling, splitting).
- **train_text** *(bool, default: `False`)* — Controls text feature output:  
  - `False`: return precomputed text embeddings (if available)  
  - `True`: return raw text fields for custom embedding
- **train_bio** *(bool, default: `False`)* — Controls biological sequence feature output:  
  - `False`: return precomputed sequence embeddings (if available)  
  - `True`: return raw sequences for custom embedding
- **correction_method** *(str or None, default: `None`)* — Correction method:  
  - `None`: no correction  
  - `"combat_seq"`: apply ComBat-Seq
- **output_dir** *(str, optional)* — Directory for loader outputs (extracted expression matrix, label，splits).

> **Returns:**
>
> In `inference` mode, each attribute contains all selected samples. In `train` mode, each attribute is a dictionary with keys `"train"` and `"test"`.
>
> | Attribute | `inference` | `train` (value for each key) |
> | --- | --- | --- |
> | `dataset.data` (`X`) | `pandas.DataFrame` | 2D array-like expression matrix, e.g. `X["train"][:5, :5]` |
> | `dataset.labels` (`Y`) | `pandas.DataFrame` | Array-like labels, e.g. `Y["train"][:5]` |
> | `dataset.metadata` (`metadata`) | `pandas.DataFrame` | `pandas.DataFrame`, e.g. `metadata["train"].iloc[:5, :5]` |
>
> In both modes, `dataset.edge_index` holds the full graph. Internal and PPI edges are available through `dataset.internal_edge_index` and `dataset.ppi_edge_index`.
> The `train_text` and `train_bio` flags independently control whether the loader provides raw text and sequences or precomputed embeddings. The example calls `pre_embed_text(...)` to prepare the three embedding outputs.

---

## 🌐 Pretrain the Graph Foundation Model
### 🔗 Edge Prediction (Topology Modeling)
Learn topological patterns and interaction mechanisms:
```bash
python pretrain.py
```

---

## 🚀 Downstream Tasks
### 1) Disease Status Classification
Specify the downstream task and data-loading parameters using the **`CellTOSG_Loader`** package (as invoked in **`train.py`**). Then configure the model hyperparameters to tune performance for your experiment.

```bash
# Alzheimer's Disease (Take AD as an example)
python train.py \
  --downstream_task disease \
  --label_column disease \
  --tissue_general brain \
  --disease_name "Alzheimer's Disease" \
  --sample_ratio 0.1 \
  --train_base_layer gat \
  --train_lr 0.0005 \
  --train_batch_size 3 \
  --random_state 42 \
  --dataset_output_dir ./Data/train_ad_disease_0.1_42
```



### 2) sex Classification
```bash
# Alzheimer's Disease (Take AD as an example)
python train.py \
  --downstream_task sex \
  --label_column sex \
  --tissue_general brain \
  --disease_name "Alzheimer's Disease" \
  --sample_ratio 0.1 \
  --train_base_layer gat \
  --train_lr 0.0005 \
  --train_batch_size 2 \
  --random_state 42 \
  --dataset_output_dir ./Data/train_ad_sex_0.1_42
```


### 3) Cell Type Annotation
```bash
# Lung (LUAD) (Take LUAD as an example)
python train.py \
  --downstream_task cell_type \
  --label_column cell_type \
  --tissue_general "lung" \
  --disease_name "Lung Adenocarcinoma" \
  --sample_ratio 0.2 \
  --train_base_layer gat \
  --train_lr 0.0001 \
  --train_batch_size 3 \
  --random_state 42 \
  --dataset_output_dir ./Data/train_luad_celltype_0.2_42
```


### 4) Signaling Inference
```bash
python analysis.py
```

## 📜 Citation
If you use this dataset or codebase, please cite:

```bibtex
@article{zhang2025omnicelltosg,
  title     = {OmniCellTOSG: The First Cell Text-Omic Signaling Graphs Dataset for Joint LLM and GNN Modeling},
  author    = {Zhang, Heming and Xu, Tim and Cao, Dekang and Liang, Shunning and Schimmelpfennig, Lars and Kaster, Levi and Huang, Di and Cruchaga, Carlos and Li, Guangfu and Province, Michael and others},
  journal   = {arXiv preprint arXiv:2504.02148},
  year      = {2025}
}
```

---

## 📋 License and Contributions
This project is licensed under the **[MIT License](LICENSE)**, which permits reuse, modification, and distribution for both commercial and non-commercial purposes, provided that the original license is included with any copies of the code.

Contributions are welcome! Please open an issue or submit a pull request following the repository’s contribution guidelines.

