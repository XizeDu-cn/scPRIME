# scPRIME tutorial

Run the end-to-end demo on the bundled 300-cell subset:

```bash
bash examples/run_minimal_example.sh outputs/tutorial
```

Or invoke the Python API directly:

```python
import anndata as ad
import numpy as np
import pandas as pd
from scprime import train, infer_regulators, tf_activity, align_batches

train("examples/minimal_data/input.h5ad", "examples/minimal_data/motif_bundle", "outputs/embedding")
infer_regulators(
    "examples/minimal_data/input.h5ad",
    "examples/minimal_data/motif_bundle",
    "outputs/embedding",
    "examples/minimal_data/family_map.tsv",
    "outputs/regulators",
    exclude_labels=("UNK",),
)
tf_activity(
    "examples/minimal_data/input.h5ad",
    "examples/minimal_data/motif_bundle",
    "outputs/embedding",
    "outputs/tf_activity.h5ad",
)
align_batches(
    "examples/minimal_data/input.h5ad",
    "examples/minimal_data/motif_bundle",
    "outputs/embedding",
    "outputs/batch_aligned",
    batch_key="batch",
)

# Inspect outputs
emb = ad.read_h5ad("outputs/embedding/embedding.h5ad")
cells = emb.obsm["cell_embeddings"]
peaks = emb.varm["peak_embeddings"]
motifs = np.load("outputs/embedding/motif_embeddings.npy")

rankings = pd.read_csv("outputs/regulators/family_rankings.tsv", sep="\t")
supporting_peaks = pd.read_csv("outputs/regulators/supporting_peaks.tsv", sep="\t")
activity = ad.read_h5ad("outputs/tf_activity.h5ad")
```

For downstream motif heatmaps or UMAP overlays, standardize each column of `activity.X` (z-score across cells) prior to plotting.
