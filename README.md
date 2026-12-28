# scPRIME

**scPRIME** (single-cell Path-based Regulatory Inference and Multi-entity Embedding) models single-cell chromatin accessibility (`scATAC-seq`) data on a heterogeneous regulatory graph connecting cells, peaks and transcription factor (TF) motifs. Given a cell-by-peak accessibility matrix and peak motif annotations, `scPRIME` outputs:

- **Cell embeddings** for clustering, visualization and optional cross-batch alignment (`scPRIME-BC`)
- **Cell-type TF regulator rankings** together with their supporting accessible cis-regulatory peaks
- **Single-cell TF activity matrices**

## Installation

With Conda and an NVIDIA GPU:

```bash
conda env create -f environment.yml
conda activate scprime
pip install -e .
```

CPU-only installation in a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

Verify the installation on the bundled 300-cell example dataset:

```bash
bash examples/run_minimal_example.sh outputs/demo
```

## Preparing inputs for a new dataset

`scPRIME` takes an `AnnData` accessibility file (`input.h5ad`, cells × peaks, nonnegative or binary matrix in `X`) and a motif annotation directory (`motif_bundle/`).

1. Extract peak DNA sequences and scan TF motifs (`JASPAR2020` / `motifmatchr` in R):

```bash
bedtools getfasta -fi genome.fa -bed peaks.bed -fo peaks.fa
Rscript scripts/scan_motifs.R --fasta peaks.fa --output motif_counts.h5
```

2. Build the `motif_bundle/` directory aligned to `input.h5ad`:

```bash
scprime prepare-motifs --input input.h5ad --scan motif_counts.h5 --output motif_bundle
```

For `infer-regulators`, provide a cell-type column in `input.h5ad` (default `obs['celltype']`) and a two-column tab-separated `family_map.tsv` (`motif_name` and `family`). For `align-batches`, provide a batch column in `obs` (e.g. `obs['batch']`).

## Usage

### Command-line interface

```bash
# 1. Learn multi-entity embeddings
scprime train --input input.h5ad --bundle motif_bundle --output outputs/embedding

# 2. Infer cell-type regulator families and supporting peaks
scprime infer-regulators \
  --input input.h5ad \
  --bundle motif_bundle \
  --model outputs/embedding \
  --family-map family_map.tsv \
  --exclude-labels UNK \
  --output outputs/regulators

# 3. Compute single-cell TF activity
scprime tf-activity \
  --input input.h5ad \
  --bundle motif_bundle \
  --model outputs/embedding \
  --output outputs/tf_activity.h5ad

# 4. Optional: batch correction (scPRIME-BC)
scprime align-batches \
  --input input.h5ad \
  --bundle motif_bundle \
  --parent outputs/embedding \
  --batch-key batch \
  --output outputs/batch_aligned
```

Run `scprime <command> --help` to view optional arguments (`--device cpu|cuda`, `--seed`, `--label-key`).

### Python API

```python
from scprime import train, infer_regulators, tf_activity, align_batches

train("input.h5ad", "motif_bundle", "outputs/embedding")
infer_regulators(
    "input.h5ad",
    "motif_bundle",
    "outputs/embedding",
    "family_map.tsv",
    "outputs/regulators",
    exclude_labels=("UNK",),
)
tf_activity("input.h5ad", "motif_bundle", "outputs/embedding", "outputs/tf_activity.h5ad")
align_batches(
    "input.h5ad",
    "motif_bundle",
    "outputs/embedding",
    "outputs/batch_aligned",
    batch_key="batch",
)
```

## Outputs

| Path | Description |
|---|---|
| `outputs/embedding/embedding.h5ad` | `AnnData` storing cell representations in `obsm['cell_embeddings']` and peak representations in `varm['peak_embeddings']` |
| `outputs/embedding/motif_embeddings.npy` | Learned motif representations ordered according to `motif_names.tsv` |
| `outputs/regulators/family_rankings.tsv` | Ranked TF families and path scores for each cell population |
| `outputs/regulators/supporting_peaks.tsv` | Top supporting accessible peaks and score components for each cell-type query |
| `outputs/tf_activity.h5ad` | `AnnData` (cells × motifs) containing single-cell TF activity scores |
| `outputs/batch_aligned/embedding.h5ad` | Batch-aligned cell representations (`scPRIME-BC`) |

## License

Released under the MIT License.
