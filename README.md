# Cora Graph Lab

A small, interactive teaching app for seeing how probabilistic inference uses the Cora paper citation graph. It combines a trained text-only logistic regression model with a pairwise Potts Markov random field (MRF) and loopy belief propagation.

## What the app does

- Loads Cora paper features, topic labels, and citation relationships.
- Creates a deterministic split: 20 labeled training papers per topic, 500 validation papers, and 1,000 test papers.
- Fits a multiclass logistic regression model using **training papers only**. Its word-feature probabilities are the unary evidence for the graphical model.
- Saves the learned text-model weights in `models/artifacts/cora_text_model.npz` and metadata in `models/artifacts/cora_text_model.json`. On startup, the app reuses the saved weights when the dataset and split match; otherwise it retrains and replaces the artifact.
- Clamps training labels as known evidence and runs damped loopy belief propagation. Validation and test labels are not given to inference.
- Shows the selected paper's local graph, predicted topic probabilities, and probability changes after each message round.
- Shows text-only validation/test accuracy as a baseline. This is a learning demo, not a claim that this simple model beats graph neural networks.

For this teaching model, citation edges are made undirected so they can be used as pairwise MRF relationships. The `beta` control sets the same-topic preference in the Potts pair potential. Cora is a useful interactive benchmark, but it is not large enough to demonstrate industrial-scale graph inference.

## 1. Dataset

The app downloads the public Cora archive on first backend startup from [LINQS](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz). It needs `cora.content` and `cora.cites`.

If you already downloaded Cora, copy the two files into `data/cora/`:

```text
data/cora/cora.content
data/cora/cora.cites
```

Or point `CORA_DATA_DIR` at the folder where you saved them. Each tab-separated `cora.content` row contains a paper ID, binary word features, and a topic label. The label is the final field, so it may be far to the right in an editor.

## 2. Run locally

Use Python 3.11+ and Node.js 20+. From the project root, start both services with one command:

```bash
./run.sh
```

The first run creates a Python environment and installs dependencies. It then starts the API and UI together. Open <http://localhost:5173>. API docs are at <http://localhost:8002/docs>. Press Ctrl+C to stop both services.

If the Cora files are outside the default folder:

```bash
CORA_DATA_DIR=/absolute/path/to/cora ./run.sh
```

On Windows PowerShell, use `$env:CORA_DATA_DIR="C:\path\to\cora"` before running `./run.sh` in WSL or Git Bash.

## 3. Run with Docker

```bash
docker compose up --build
```

Open <http://localhost:8084>. Dataset files are stored in `./data/cora` on the host. The first run needs network access if those files are not already present.

## How to explore

1. Select a paper node in the graph or type its paper ID in the search field.
2. Change neighborhood radius to see one or two citation hops.
3. Set citation influence (`beta`) and the number of message rounds.
4. Select **Run inference**. The first result is the text-only estimate; use the step slider/arrows to walk through belief propagation updates.
5. Compare the final estimate with the held-out topic when the selected paper is in the test split.

Circle colors represent the text-only top topic. The selected node has a light outline; diamond nodes have known training labels. The highlighted graph links show neighbors considered for the selected paper. Node labels are Cora paper IDs because Cora's feature file does not include readable titles.

## Model in plain language

For paper `i`, logistic regression gives a starting distribution over topics from its words. The pairwise MRF adds a factor for every citation relationship. The Potts factor rewards equal neighboring topics by `exp(beta)` and gives different-topic assignments weight `1`. Loopy belief propagation passes those neighboring topic distributions repeatedly; this app uses damping to make the iteration easier to follow. The UI displays the selected paper's marginal probabilities after each complete round.

### What training means here

When the API starts, it makes a deterministic split, then **loads the saved model** or trains logistic regression on 140 papers (20 per topic) if no matching artifact is found. It uses the papers' binary word features as inputs and their topic labels as targets. The learned weight matrix is saved in `models/artifacts/cora_text_model.npz`. The 500 validation and 1,000 test labels are kept out of fitting and out of inference; they are used only to report performance after prediction.

The Potts factor's `beta` is currently an experiment control in the UI rather than a learned parameter. Moving the slider changes how strongly neighboring topics are encouraged to match; belief propagation then performs inference with that setting. This keeps the model behavior visible and easy to explore.

You can explicitly retrain and replace the saved artifact with:

```bash
.venv/bin/python -m models.train
```

See [`models/README.md`](models/README.md) for the model-file map and how to inspect the saved weights.

## Suggested VS Code extensions

- [Graphviz Interactive Preview](https://marketplace.visualstudio.com/items?itemName=tintinweb.graphviz-interactive-preview) previews `.dot` graph files with pan, zoom, search, and edge tracing. Install it, then run `python -m backend.export_graph --paper-id 31336 --hops 1 --out cora-neighborhood.dot` and use the Command Palette → **Graphviz preview**.
- [Rainbow CSV](https://marketplace.visualstudio.com/items?itemName=mechatroner.rainbow-csv) highlights delimited columns. Open the included [`cora-preview.tsv`](cora-preview.tsv) in VS Code. Regenerate it with `python -m backend.preview_data --out cora-preview.tsv`; it keeps 20 word features plus the paper ID and topic instead of showing all 1,433 feature columns at once.
- For the actual interactive Cora citation graph, use the app at <http://localhost:5173>.

## Main files

```text
backend/app.py       Dataset loading and API
models/text_classifier.py   Logistic regression training, prediction, save/load
models/belief_propagation.py Pairwise MRF inference
models/train.py     Command to train and store the text classifier
models/artifacts/   Saved `.npz` model weights and JSON metadata
frontend/src/App.tsx React controls, Cytoscape graph, probability updates
frontend/src/styles.css  Application layout and responsive styling
backend/export_graph.py Export a paper neighborhood as Graphviz DOT
backend/preview_data.py Export a compact TSV sample for file inspection
run.sh               One-command local setup and startup
docker-compose.yml   Local container setup
```
