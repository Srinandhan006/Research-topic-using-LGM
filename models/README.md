# Model files

This folder holds the model source code and the trained Cora word classifier.

## Files

- `text_classifier.py` implements multiclass logistic regression, deterministic data splits, training, prediction, artifact freshness checks, and save/load.
- `belief_propagation.py` implements message passing for the pairwise Potts MRF.
- `train.py` retrains the word classifier from `data/cora/cora.content` and replaces the saved weights.
- `artifacts/cora_text_model.npz` stores the learned numeric weights and bias.
- `artifacts/cora_text_model.json` stores label names, training settings, dataset fingerprint, and text-only metrics.

The saved weights have shape `1433 × 7`: one row per word feature and one column per topic. A seven-value bias vector is stored alongside it.

## Retrain

After dependencies are installed, run from the project root:

```bash
.venv/bin/python -m models.train
```

The API also loads this artifact automatically. It retrains and replaces it if the Cora file or training split no longer matches the saved metadata.

## Inspect the weights

```python
import numpy as np

with np.load("models/artifacts/cora_text_model.npz") as model:
    print(model["weights"].shape)
    print(model["bias"].shape)
```

The MRF interaction strength `beta` is selected in the UI for experiments; it is not learned or stored as part of this classifier artifact.
