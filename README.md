# Hybrid Fraud Intelligence

**A relational-temporal graph neural network (RB-GNN + TGNN + attention fusion) for real-time fraud detection.**

[![CI](https://github.com/Kingpin139/hybrid-fraud-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Kingpin139/hybrid-fraud-intelligence/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-2.4+-brightgreen.svg)](https://pyg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Tabular models and pure GNNs miss coordinated, evolving fraud. This project combines three signals
in a single differentiable model:

```
H = αG + βT + γS
```

| Symbol | Meaning | Produced by |
|--------|---------|-------------|
| **G** | Graph embedding of the user (shared devices, IPs, cards, merchants, phones, e-mails) | `RBGNN` – heterogeneous GraphSAGE |
| **T** | Temporal embedding of recent behaviour (velocity, bursts, drift) | `TGNN` – GRU sequence encoder (or `RBGNNPlus` embeddings, see below) |
| **S** | Static feature embedding | MLP static encoder |
| **α, β, γ** | Fusion coefficients (non-negative, sum to 1) | `AttentionFusion` – softmax over learnable logits (+ optional per-sample attention) |

> **Project status: alpha (v0.1.0).** The model code, config, Neo4j schema, Docker setup and tests are in
> place, plus an IEEE-CIS loader, a time-split training script and versioned model artifacts. Measured
> IEEE-CIS results are in [Results](#results-measured-on-ieee-cis) (v2 test ROC-AUC 0.8575 /
> PR-AUC 0.3644). Neo4j subgraph extraction, mini-batch training and LLM explanations are not implemented
> (see the [roadmap](#roadmap)). With `HYBRID_FRAUD_ARTIFACT_DIR` set, `/score` and `/batch_score`
> return the saved v2 ONNX model's fraud probability (`"mode": "model"`); without it they return a
> clearly-labelled *placeholder* heuristic (`"mode": "placeholder"`).

## Architecture

```mermaid
flowchart LR
    TX[Transaction] --> FE[Feature engineering]
    FE --> SG["Subgraph extraction<br/>(Neo4j / PyG HeteroData)"]
    FE --> SEQ[Behaviour sequence]
    FE --> STAT[Static features]

    SG --> RB["RB-GNN<br/>(HeteroConv + SAGEConv)"]
    RB -->|"all user nodes"| SEL["select target rows<br/>(user_index)"]
    SEQ --> TG["TGNN<br/>(GRU)"]
    STAT --> SE[Static encoder]

    SEL -->|G| FU
    TG -->|T| FU
    SE -->|S| FU
    FU["Attention fusion<br/>H = αG + βT + γS"] --> RH[Risk head]
    RH --> RE["Risk engine<br/>thresholds"]
    RE --> D{{"approve / review / decline"}}

    classDef planned stroke-dasharray: 5 5;
    class SG,FE planned;
```

Dashed boxes are planned components (not yet implemented); the models, fusion, risk engine and API are implemented.

### Components

- **RB-GNN** (`hybrid_fraud.models.RBGNN`) – one `SAGEConv` per edge type inside a `HeteroConv`.
  - Nodes: `user`, `card`, `device`, `ip`, `merchant`, `phone`, `email`.
  - Edges: `transacts`, `uses`, `from`, `owns`, `shares` plus a reverse (`rev_*`) relation for each,
    including `rev_shares` for phones and e-mails, so shared identifiers flow back to users.
  - Per-node-type input projections (feature sizes may differ) and per-node-type `LayerNorm`s.
  - Only edge types present in the input `HeteroData` are used; node types that receive no messages keep
    their previous embedding (residual connection).
- **TGNN** (`TGNN`) – GRU over a `[batch, seq_len, features]` sequence; can be replaced with TGAT/TGN/DySAT.
- **RBGNN+** (`hybrid_fraud.models.RBGNNPlus`) – temporal relational GNN for a timestamped event graph:
  learnable exponential temporal decay, TGAT-style time encoding, edge attention softmax-normalised per
  destination node, reverse edges, causal scale-normalised `Δt` (edges after `query_time` are ignored) and an
  optional per-node GRU memory (detached buffer with explicit `reset()`). It is a **standalone module**:
  `HybridFraudModel` still uses the GRU `TGNN`, and `RBGNNPlus.encode(...)[target_rows]` can be passed as `T`
  to `AttentionFusion` (see [docs/architecture.md](docs/architecture.md#rbgnn-temporal-relational-gnn)).
  A runnable demo on **synthetic** data is in [`examples/rbgnn_plus_demo.py`](examples/rbgnn_plus_demo.py)
  — it is a smoke test, not a benchmark.
- **Attention fusion** (`AttentionFusion`) – the learnable parameters are **logits**; coefficients are
  `softmax(logits)`. They are initialised with `log(prior)`, so training starts exactly at the configured
  `0.40 / 0.35 / 0.25`. With `use_dynamic_attention=True`, an MLP adds per-sample logits (zero-initialised,
  so it starts at the prior). The returned `weights` dict is the batch mean.
- **Hybrid model** (`HybridFraudModel`) – G comes from *all* user nodes in the graph, while T and S are
  per scored entity. Pass `user_index` (indices of the target users in `graph['user']`) to select the
  matching rows of G; without it the graph must contain exactly `batch` users, otherwise a clear
  `ValueError` is raised.
- **Risk engine** – maps a risk score to `approve` (< 0.30), `review` (< 0.65) or `decline`, configurable in
  `config/config.yaml`.
- **Neo4j schema** (`neo4j/schema.cypher`) – constraints, indexes and a sample fraud-ring query.

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/Kingpin139/hybrid-fraud-intelligence.git
cd hybrid-fraud-intelligence

python -m venv .venv && source .venv/bin/activate

# CPU-only PyTorch (skip --index-url if you want the default build / a GPU build)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev]"
```

## Usage

### Python

```python
import torch
from torch_geometric.data import HeteroData
from hybrid_fraud.models import HybridFraudModel

graph = HeteroData()
graph["user"].x = torch.randn(6, 32)
graph["merchant"].x = torch.randn(3, 32)
graph["user", "transacts", "merchant"].edge_index = torch.tensor([[0, 1, 2, 5], [0, 1, 2, 0]])
graph["merchant", "rev_transacts", "user"].edge_index = torch.tensor([[0, 1, 2, 0], [0, 1, 2, 5]])

model = HybridFraudModel(static_dim=32, hidden_channels=64).eval()

user_index = torch.tensor([5, 0, 2])        # score users 5, 0 and 2 of the graph
temporal = torch.randn(3, 8, 64)            # [batch, seq_len, hidden_channels]
static = torch.randn(3, 32)                 # [batch, static_dim]

with torch.no_grad():
    logits, weights = model(graph, temporal, static, user_index=user_index)
risk = logits.softmax(-1)[:, 1]             # untrained model: meaningless numbers
```

A runnable version is in [`examples/inference_demo.py`](examples/inference_demo.py):

```bash
python examples/inference_demo.py
```

#### RBGNN+ on a timestamped event graph

```python
from hybrid_fraud.data import generate_synthetic_fraud_graph
from hybrid_fraud.models import RBGNNPlus

x, edge_index, edge_time, y = generate_synthetic_fraud_graph(num_nodes=200, num_edges=800)  # synthetic
model = RBGNNPlus(in_dim=x.size(1), hidden_dim=32, out_dim=2)
logits = model(x, edge_index, edge_time)                      # [200, 2]
emb = model.encode(x, edge_index, edge_time, query_time=60.0) # only edges with t <= 60 are used
```

```bash
python examples/rbgnn_plus_demo.py   # synthetic data, stratified split, baseline + ablation
```

The generator injects **no** label signal by default; `feature_signal` and `ring_edge_fraction` are explicit
toy options. Numbers from the demo are smoke-test output on synthetic data, not benchmarks.

Build a model from the YAML config with `HybridFraudModel.from_config(load_config())`.

### Data: IEEE-CIS Fraud Detection

The loader in `hybrid_fraud.data.ieee_cis` reads the Kaggle
[`ieee-fraud-detection`](https://www.kaggle.com/c/ieee-fraud-detection) files. The dataset is **not**
included and must not be committed (`data/` is git-ignored). Accept the competition rules on Kaggle, then:

```bash
pip install kaggle                       # API token in ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY
kaggle competitions download -c ieee-fraud-detection -p data/ieee-fraud-detection
unzip data/ieee-fraud-detection/ieee-fraud-detection.zip -d data/ieee-fraud-detection
```

```python
from hybrid_fraud.data import build_ieee_cis_graph, load_ieee_cis, snapshot, time_split, to_event_graph

df = load_ieee_cis("data/ieee-fraud-detection", nrows=100_000)  # chronological prefix; V1-V339 opt-in
split = time_split(df, val_frac=0.15, test_frac=0.15)           # by TransactionDT, no shuffling
graph = build_ieee_cis_graph(df, split)                          # HeteroData + fitted featurizer
train_view = snapshot(graph.data, split.train_end)               # edges up to the end of train only
events = to_event_graph(graph.data)                              # homogeneous view for RBGNNPlus
```

- **Nodes:** `transaction` (features, `y = isFraud`, `time`, `train/val/test_mask`) and the entities `card`
  (pseudo-user, see below), `device` (DeviceInfo), `email` (P_ and R_ domains share one node set), `address`
  (addr1 + addr2) and `product` (ProductCD). Every relation has a `rev_*` reverse edge, and every edge has
  `edge_time = TransactionDT`.
- **Card / pseudo-user key** (`card_key`): `card1`, `card1_addr1`, or (default) `card1_addr1_d1`. The default
  adds `floor(TransactionDT / 86400) - D1`, which is constant per account if D1 means "days since the
  account was first seen" — a common heuristic from public solutions, not ground truth.
- **Leakage controls:** the featurizer (imputation, scaling, category vocabularies) is fit on the training
  period only. `isFraud`, `TransactionID` and raw `TransactionDT` are never features, and there is no target
  encoding. Entity features are `[1, log1p(train-period degree)]`. Train, validate and test on time snapshots
  (or with `RBGNNPlus(query_time=...)`) so no prediction uses later transactions.
- **Memory:** columns are downcast (`float32` / `category`). V1–V339 are skipped unless you ask for them
  (`v_columns=["V258", ...]` or `"all"`), and `nrows` / `sample_frac` limit the rows.

Train the logistic baseline, RBGNN+ and the heterogeneous RB-GNN on the same time split:

```bash
python examples/train_ieee_cis.py --data-dir data/ieee-fraud-detection --nrows 100000 --epochs 50
```

Add `--model logistic,lightgbm` (after `pip install -e ".[lightgbm]"`) for a gradient-boosted tree
baseline, `--lgbm-raw-v` to give it the raw V1–V339 columns, and `--epochs 200 --patience 25` for early
stopping of the graph models.

`--lgbm-graph-features` feeds the graph's neighbourhood signal to LightGBM as tabular features
(`hybrid_fraud.data.graph_features`). For each entity (pseudo-user, card1, address, payer / recipient
e-mail domain, device) every transaction gets past-only aggregates: count of strictly earlier
transactions, their mean amount and the amount ratio, seconds since the previous one, and a smoothed
fraud rate computed from **training-period labels only**. Validation / test labels are never read,
and ties at the same timestamp are excluded. For training rows the fraud rate uses earlier training
labels as if they were already known (IEEE-CIS labels arrive with a chargeback delay), so it is
optimistic for training rows but not for evaluation.

The script prints val / test ROC-AUC and PR-AUC exactly as measured, with `--output results.json` to save
them. Without the data it exits with the download instructions above. Training is full-batch: start with
`--nrows`; mini-batch neighbour sampling is on the roadmap.

### API

```bash
uvicorn hybrid_fraud.api.main:app --reload     # run from the repository root
```

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx_001",
    "user_id": "user_123",
    "amount": 149.99,
    "merchant_id": "merch_456",
    "device_id": "dev_789",
    "timestamp": "2026-11-27T00:00:00Z"
  }'
```

Endpoints: `GET /health`, `POST /score`, `POST /batch_score` (max 1000 per call). Interactive docs at
`/docs`. Without a configured artifact, responses carry `"mode": "placeholder"`.

**Model mode (v2 ONNX).** Point `HYBRID_FRAUD_ARTIFACT_DIR` at a saved artifact version directory
(e.g. `artifacts/v2`, or a Hugging Face download of the model) or at an artifacts root; in the latter
case `HYBRID_FRAUD_ARTIFACT_VERSION` (default `latest`) picks the version. The service verifies the
manifest hashes and loads `serving/model.onnx` plus `preprocessing/` once at startup:

```bash
HYBRID_FRAUD_ARTIFACT_DIR=/path/to/artifacts/v2 uvicorn hybrid_fraud.api.main:app
```

The model expects raw IEEE-CIS columns, passed in `features`. `TransactionDT` (seconds) and `card1`
are required; every other IEEE-CIS column is optional and missing values are imputed by the saved
featurizer exactly as at training time. `amount` is used as `TransactionAmt` unless `features`
contains it. `/score` scores the transaction on its own; `/batch_score` scores the transactions of one
call together as one subgraph and also accepts `{"transactions": [...], "history": [...]}`, where
`history` holds earlier raw IEEE-CIS rows used as graph context (not scored), like `--history` in
`scripts/load_model.py`. Model responses carry `"mode": "model"`, `model_version` and the fusion
weights (`alpha_graph`, `beta_temporal`, `gamma_static`).

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "transaction_id": "3037000", "user_id": "8088", "amount": 453.75,
  "timestamp": "2026-11-27T00:00:00Z",
  "features": {"TransactionDT": 1189349, "card1": 8088, "ProductCD": "W", "card4": "visa"}
}'
```

> **Decision thresholds.** `approve` (< 0.30), `review` (< 0.65), `decline` (>= 0.65) are the defaults
> from `config/config.yaml`. They were checked against the v2 ONNX test predictions; see
> [Threshold validation](#decision-threshold-validation-v2-test-split).

### Saving, loading and serving models

`RelationalTemporalFusionModel` (`hybrid_fraud.models`) puts the three pieces together for the
IEEE-CIS graph: the RB-GNN relational branch (**G**), the RBGNN+ temporal branch (**T**), a static
encoder (**S**) and attention fusion. `scripts/save_model.py` trains it (or loads a checkpoint) and
writes one **versioned artifact** with everything needed to rebuild inputs and serve it:

```bash
pip install -e ".[dev,serving]"     # serving extra = onnx + onnxruntime

# Real data (nothing is hard-coded; metrics are written to the manifest as measured)
python scripts/save_model.py --data-dir data/ieee-fraud-detection --nrows 100000 --epochs 50

# No download: FAKE data in the IEEE-CIS schema (smoke test only, metrics are meaningless)
python scripts/save_model.py --fake-data 600 --epochs 5
```

Each run creates the next `artifacts/vN/` (existing versions are never overwritten) and moves the
`artifacts/latest` pointer, a plain-text file:

| Path | Content |
|------|---------|
| `model/checkpoint.pt` | full `state_dict`, per-branch state dicts (`relational`, `temporal`, `fusion`, `static_encoder`, `risk_head`) and the model config; `--save-optimizer` adds `optimizer.pt` |
| `preprocessing/` | fitted featurizer (medians, means, stds, one-hot vocabularies), graph config (card key, relations, node / edge types, event-view layout, time cutoffs, Δt scale), entity vocabularies and entity node features, all as JSON / `.npz` (no pickle) |
| `serving/` | `model.torchscript.pt` and `model.onnx` (opset 18, dynamic axes) of a pure-tensor serving wrapper, plus `serving_config.json` |
| `manifest.json` | sha256 + size of every file, `created_at`, git commit, package versions, model config, metrics and eager-vs-TorchScript-vs-ONNX parity |

Score new raw transactions (CSV / JSON / JSONL with raw IEEE-CIS columns; labels not needed). Loading
verifies every hash in the manifest first:

```bash
python scripts/load_model.py --input new.csv --backend onnx              # latest version
python scripts/load_model.py --version v1 --input new.csv --history recent.csv --backend torchscript
python scripts/load_model.py --list                                      # versions, * = latest
python scripts/load_model.py --rollback v1                               # latest -> v1
```

```python
from hybrid_fraud.serving import FraudPipeline

pipe = FraudPipeline.load("artifacts", version="latest", backend="eager")   # or torchscript / onnx
scores = pipe.predict(new_transactions_df, history=recent_transactions_df)
```

`--history` passes earlier transactions as graph context (they are not scored), so new transactions
see the same card / device / e-mail neighbourhoods the model was trained on. Without it a batch is
scored on its own subgraph. Entities never seen in training get degree-0 features, exactly as in
`build_ieee_cis_graph`.

Limitations:
- The exports reimplement the PyG layers (`HeteroConv` + `SAGEConv` mean aggregation, the RBGNN+
  layers and fusion) as plain tensor ops on the **same weights**. PyG's `HeteroData` / dict API
  doesn't script or export cleanly. Parity against the eager PyG model is checked on every save and
  recorded in the manifest. A backend that fails to export or fails parity is marked in the manifest,
  and `FraudPipeline` refuses to serve it.
- Eval-mode only: dropout is off, and the optional RBGNN+ node memory isn't supported in artifacts.
- The ONNX / TorchScript *model* needs only onnxruntime / torch. The preprocessing still imports
  `hybrid_fraud.data`, so torch and torch-geometric must be installed on the serving host.
- Full-batch: a scoring call builds one graph from `history + new` rows.

### Docker (API + Neo4j)

```bash
cp .env.example .env        # set NEO4J_PASSWORD (>= 8 characters)
docker compose up --build
```

This starts Neo4j (browser on `:7474`, Bolt on `:7687`) and the API on `:8000`. Load the schema with:

```bash
docker compose exec neo4j sh -c 'cypher-shell -u neo4j -p "${NEO4J_AUTH#neo4j/}" -f /schema/schema.cypher'
```

### Configuration

`config/config.yaml` holds model, fusion prior, risk thresholds, Neo4j, API and (reserved) training
settings. Set `HFI_CONFIG` to use another file; `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` and
`NEO4J_DATABASE` override the `neo4j` section. See [`.env.example`](.env.example).

## Project structure

```
hybrid-fraud-intelligence/
├── src/hybrid_fraud/
│   ├── models/          # RBGNN, RBGNNPlus, TGNN, AttentionFusion, HybridFraudModel,
│   │                    # RelationalTemporalFusionModel
│   ├── data/            # IEEE-CIS loader + graph builder, synthetic / fake toy data
│   ├── serving/         # Versioned artifacts: checkpoints, preprocessing, TorchScript / ONNX
│   ├── scoring/         # Risk engine (score -> decision)
│   ├── api/             # FastAPI service
│   └── config.py        # YAML + environment configuration
├── config/              # config.yaml
├── neo4j/               # Cypher schema and sample query
├── examples/            # Inference demo, RBGNN+ synthetic demo, IEEE-CIS training script
├── scripts/             # save_model.py / load_model.py (model artifacts)
├── artifacts/           # Saved model versions (git-ignored, see artifacts/README.md)
├── tests/               # pytest suite
├── docs/                # Architecture notes
├── .github/             # CI workflow, issue and PR templates
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Testing

```bash
pytest                        # unit + API tests
ruff check . && ruff format --check .
```

CI runs ruff and pytest on Python 3.10 and 3.11 with CPU-only PyTorch.

## Results (measured on IEEE-CIS)

All numbers below are measured on the Kaggle IEEE-CIS Fraud Detection training set with the same
chronological 70 / 15 / 15 split by `TransactionDT` (no shuffling) and the `card1_addr1_d1`
pseudo-user key. PR-AUC is average precision.

### v2 artifact: `RelationalTemporalFusionModel` (RB-GNN + RBGNN+ + static, attention fusion)

Source: the `manifest.json` of the v2 artifact (full 590,540 rows; train / val / test =
413,378 / 88,581 / 88,581; seed 42; up to 40 epochs, early-stopping patience 8 on validation PR-AUC;
best epoch 34; CPU). Re-scoring the 88,581 test rows with `serving/model.onnx` through the saved
preprocessing reproduces it (ONNX: test ROC-AUC 0.85748473, PR-AUC 0.36444770; eager PyTorch:
0.85748473 / 0.36444668).

| Split | Rows | ROC-AUC | PR-AUC |
|---|---|---|---|
| Validation | 88,581 | 0.8622 | 0.4056 |
| Test | 88,581 | 0.8575 | 0.3644 |

(Exact values: validation 0.8621613162537815 / 0.4056069038922362, test 0.8574847266592105 /
0.3644466752735325.)

### Baseline comparison (full data, same split)

Sources: the baseline result files `ieee_full.json` (logistic regression),
`ms/graph_full_s0.json` (standalone RBGNN+, heterogeneous RB-GNN),
`ms/lgbm_noV_full.json` and `ms/lgbm_rawV_full.json` (plain LightGBM),
`gf/gf_noV_full_s0.json`, `gf/gf_rawV_full_s0.json` and
`gf/abl_noTE_noV_full_s0.json` (LightGBM with graph features). Baselines are seed 0, single runs.
Graph baselines: max 200 epochs, early-stopping patience 25 on validation PR-AUC.

| Model | Seed / training | Val ROC-AUC | Val PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | deterministic | 0.8621 | 0.4293 | 0.8623 | 0.4308 |
| Standalone RBGNN+ | seed 0, best epoch 114 / 140 run | 0.8777 | 0.4631 | 0.8795 | 0.4472 |
| Heterogeneous RB-GNN | seed 0, best epoch 98 / 124 run | 0.8730 | 0.4643 | 0.8734 | 0.4577 |
| LightGBM (no V columns) | seed 0, best iteration 514 | 0.9162 | 0.5763 | 0.8947 | 0.5107 |
| LightGBM (+ raw V1–V339) | seed 0, best iteration 596 | 0.9195 | 0.5929 | 0.8932 | 0.5328 |
| LightGBM + graph features (no V) | seed 0, best iteration 345 | 0.9595 | 0.7221 | 0.9203 | 0.5843 |
| LightGBM + graph features (+ raw V1–V339) | seed 0, best iteration 337 | 0.9556 | 0.7186 | 0.9169 | 0.5941 |
| LightGBM + graph features without target encoding (no V) | seed 0, best iteration 728 | 0.9182 | 0.5830 | 0.8941 | 0.5143 |
| **v2 `RelationalTemporalFusionModel`** | seed 42, best epoch 34 / 40 run | **0.8622** | **0.4056** | **0.8575** | **0.3644** |

On this split the v2 hybrid model does not beat the baselines: its test ROC-AUC (0.8575) is close to
logistic regression (0.8623) and below the graph baselines and LightGBM, and its test PR-AUC (0.3644)
is the lowest in the table. v2 was trained for at most 40 epochs, while the standalone RBGNN+ and
heterogeneous RB-GNN baselines used early stopping with up to 200 epochs. An earlier 50-epoch run of
those two models on the full data (`ieee_full.json`, best epoch 49 / 44) scored test ROC-AUC 0.8589 /
PR-AUC 0.3266 (RBGNN+) and 0.8569 / 0.3972 (heterogeneous RB-GNN).

### Decision-threshold validation (v2 test split)

The 88,581 test-split predictions of v2 (`serving/model.onnx` + saved preprocessing, test rows scored
with all earlier rows as graph context) were used to measure the default thresholds. A transaction
is flagged when its fraud probability is >= the threshold. The test split has 3,083 frauds (3.48%).

| Threshold | Flagged | Flag rate | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|
| 0.30 | 27,031 | 30.52% | 0.0938 | 0.8223 | 0.1684 | 28.65% |
| 0.65 | 9,139 | 10.32% | 0.2020 | 0.5988 | 0.3021 | 8.53% |

| Decision | Score range | Transactions | Share | Frauds | Fraud rate in band |
|---|---|---|---|---|---|
| approve | < 0.30 | 61,550 | 69.48% | 548 | 0.89% |
| review | 0.30 – 0.65 | 17,892 | 20.20% | 689 | 3.85% |
| decline | >= 0.65 | 9,139 | 10.32% | 1,846 | 20.20% |

Score distribution on the test split: min 0.0002, median 0.2042, 75th percentile 0.3471, 90th 0.6591,
95th 0.8116, 99th 0.9654, max 0.9910. The scores are not calibrated probabilities, and 0.30 flags
about 30% of transactions, so treat both thresholds as measured but not tuned operating points.

## Mobile-Money Transfer & Cash-Out Fusion (Kaggle PaySim: RB-GNN+ + LightGBM)

To evaluate mobile-money transfer and cash-out takeover patterns (such as RAT + SMS-OTP digital-loan
takeover followed by rapid sweeps into mule wallets), the repo includes a two-stage **RB-GNN+ +
LightGBM fusion pipeline** trained on the real Kaggle **PaySim** dataset (`ealaxi/paysim1`,
`PS_20174392719_1491204439457_log.csv`):

- **Data scope & leakage prevention:** Filtered to fraud-bearing `TRANSFER` and `CASH_OUT`
  transactions (2,770,409 rows; 8,213 fraud = 0.2965%) with a strict chronological split by `step`
  (`train`: steps 1–323, 1,951,895 rows; `val`: steps 324–377, 410,437 rows; `test`: steps
  378–743, 408,077 rows). Post-settlement columns (`newbalanceOrig`, `newbalanceDest`,
  `isFlaggedFraud`) are **excluded**; only pre-transaction columns and strictly causal (past-only)
  directed `nameOrig -> nameDest` money-flow & 2-hop relay features are used.
- **Stage 1 (RB-GNN+):** `RBGNNPlus` runs over chronological windows of the directed
  `nameOrig -> nameDest` event graph (trained on the first 55% of `train`) to output a graph
  risk probability (`rbgnn_risk_score`) and 16-dim temporal node embeddings.
- **Stage 2 (LightGBM + Platt Calibration + TreeSHAP):** Trained out-of-time on the remaining 45%
  of `train` (early-stopped and Platt-calibrated on `val`), returning exact TreeSHAP
  (`pred_contrib=True`) top-3 reason codes and **non-SMS action tiers** (`approve`,
  `step_up_callback_or_video_kyc`, `hold_transfer_and_review` — explicitly avoiding SMS OTP when
  a victim's phone may be compromised by RAT malware).

### Measured benchmark on Kaggle PaySim (`TRANSFER` + `CASH_OUT`, held-out test steps 378–743)

| Model | Val ROC-AUC | Val PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|
| Tabular LightGBM only (pre-tx features) | 0.9944 | 0.6928 | 0.9967 | 0.9319 |
| RB-GNN+ only (Stage 1 graph model) | 1.0000 | 1.0000 | 0.9990 | 0.9971 |
| **RB-GNN+ + LightGBM Fusion (calibrated)** | **1.0000** | **0.9894** | **0.9992** | **0.9988** |

### Operating threshold bands on the PaySim test split (408,077 rows; 4,010 frauds)

Thresholds tuned strictly on the validation split (`step_up = 0.9239`, `hold = 0.9800`):

| Action tier | Transactions | Volume share | Frauds | Fraud rate in band | Fraud capture |
|---|---:|---:|---:|---:|---:|
| `approve` | 404,057 | 99.01% | 4 | 0.00% | 0.10% |
| `step_up_callback_or_video_kyc` | 13 | 0.00% | 0 | 0.00% | 0.00% |
| `hold_transfer_and_review` | 4,007 | 0.98% | 4,006 | 99.97% | 99.90% |

> **Important benchmark caveat:** PaySim is a mobile-money simulator where fraudulent takeovers
> drain the exact origin balance (`amount == oldbalanceOrg` in 8,018 of 8,213 fraud rows, with 0
> legitimate exact full-balance drains). Even without post-settlement columns, this simulator
> artifact produces ~0.99+ ROC-AUC / PR-AUC on PaySim. Live bank or MFS production deployments
> should recalibrate thresholds on real transaction and mobile-app telemetry logs.

### Training & serving the PaySim fusion model

```bash
# Train and save the SHA-256 verified artifact bundle (downloads ealaxi/paysim1 via kagglehub if --csv-path is omitted)
python examples/train_paysim_fusion.py --artifact-dir artifacts/paysim-fusion

# Serve via FastAPI on POST /score/paysim
HYBRID_FRAUD_PAYSIM_ARTIFACT_DIR=artifacts/paysim-fusion uvicorn hybrid_fraud.api.main:app --port 8000
```

## Bank Account Application Fraud Fusion (Feedzai BAF NeurIPS 2022)

To evaluate bank account opening fraud with real temporal drift and device/session signals, the
repo includes a leakage-free **Feedzai BAF** loader and **RB-GNN+ + LightGBM fusion pipeline**
(`src/hybrid_fraud/data/baf.py`, `src/hybrid_fraud/models/baf_fusion.py`) trained on Kaggle
`sgpjesus/bank-account-fraud-dataset-neurips-2022` (`Base.csv`, 1,000,000 rows, 11,029 frauds = 1.1029%):

- **Official NeurIPS 2022 temporal split:** `train` = months 0–5 (794,989 rows, 8,151 frauds),
  `val` = month 6 (108,168 rows, 1,450 frauds), `test` = month 7 (96,843 rows, 1,428 frauds).
- **Leakage prevention:** categorical vocabularies and `-1` sentinel medians are fit strictly on
  train; causal cohort graph features (device/channel/payment/housing and demographic/risk cohorts)
  use strictly earlier rows `j < i` and never read `fraud_bool`.

### Measured benchmark on Feedzai BAF (`Base.csv`, held-out test month 7)

| Model | Val ROC-AUC | Val PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|
| **Tabular LightGBM only** | **0.8899** | **0.1703** | **0.8877** | **0.1987** |
| RB-GNN+ only (temporal cohort graph) | 0.8731 | 0.1330 | 0.8767 | 0.1483 |
| RB-GNN+ + LightGBM Fusion (calibrated) | 0.8886 | 0.1675 | 0.8857 | 0.1929 |

### Operating threshold bands on the BAF test split (96,843 rows; 1,428 frauds)

Thresholds tuned strictly on validation (`step_up = 0.0276`, `hold = 0.1150`):

| Action tier | Applications | Volume share | Frauds | Fraud rate in band | Fraud capture |
|---|---:|---:|---:|---:|---:|
| `approve` | 87,178 | 90.02% | 484 | 0.56% | 33.89% |
| `step_up_callback_or_video_kyc` | 7,885 | 8.14% | 507 | 6.43% | 35.50% |
| `hold_application_and_review` | 1,780 | 1.84% | 437 | 24.55% | 30.60% |

> **Honest takeaway on BAF:** Feedzai anonymized away raw user, device, and IP identifiers for
> privacy, leaving only coarse attribute cohorts rather than a true entity graph. On pure
> anonymized tabular applications without entity IDs, tabular LightGBM slightly edges out
> cohort-graph fusion (0.1987 vs. 0.1929 test PR-AUC).

## Multi-Hop Anti-Money Laundering Fusion (IBM AML: RB-GNN+ + LightGBM)

To evaluate multi-hop laundering networks (fan-in mule aggregation, smurfing fan-out, pass-through
relays, 2-hop cycles, and cross-currency layering), the repo includes a strictly causal **IBM AML**
loader and **RB-GNN+ + LightGBM fusion pipeline** (`src/hybrid_fraud/data/ibm_aml.py`,
`src/hybrid_fraud/models/ibm_aml_fusion.py`) trained on Kaggle
`ealtman2019/ibm-transactions-for-anti-money-laundering-aml` (`HI-Small_Trans.csv`, 5,078,345 rows,
5,177 laundering events = 0.1019%):

- **Strict chronological 70/15/15 split (zero timestamp overlap):**
  - `train`: 3,554,957 rows (2,856 laundering; `2022/09/01 00:00` – `2022/09/07 14:55`)
  - `val`: 761,749 rows (760 laundering; `2022/09/07 14:56` – `2022/09/09 03:16`)
  - `test`: 761,639 rows (1,561 laundering; `2022/09/09 03:17` – `2022/09/18 16:18`)
- **Stage 1 (RB-GNN+):** directed temporal `From Account -> To Account` event graph across
  chronological windows.
- **Stage 2 (LightGBM Fusion + Platt Calibration + TreeSHAP):** fuses pre-transaction tabular
  features, 18 strictly causal past-only multi-hop graph features, and Stage 1 RB-GNN+ risk score
  and 16-dim embeddings.

### Measured benchmark on IBM AML (`HI-Small_Trans.csv`, held-out chronological test split)

| Model | Val ROC-AUC | Val PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|
| Tabular LightGBM only | 0.9192 | 0.0505 | 0.9523 | 0.2021 |
| RB-GNN+ only (directed account graph) | 0.9839 | 0.3660 | 0.9865 | 0.3287 |
| **RB-GNN+ + LightGBM Fusion (calibrated)** | **0.9846** | **0.5528** | **0.9912** | **0.7526** |

### Operating threshold bands on the IBM AML test split (761,639 rows; 1,561 laundering events)

Thresholds tuned strictly on validation (`step_up = 0.0200`, `hold = 0.3000`):

| Action tier | Transactions | Volume share | Laundering | Laundering rate | Capture |
|---|---:|---:|---:|---:|---:|
| `approve` | 755,031 | 99.13% | 223 | 0.03% | 14.29% |
| `step_up_callback_or_video_kyc` | 5,334 | 0.70% | 300 | 5.62% | 19.22% |
| `hold_transfer_and_review` | 1,274 | 0.17% | 1,038 | 81.48% | 66.50% |

At the `hold` tier alone (`>= 0.30`), fusion captures **66.50%** of all laundering at **81.48%
precision** and **0.031% FPR**; combined with `step_up` (`>= 0.02`), it captures **85.71%** while
flagging only **0.87%** of traffic.

## Multi-Dataset Benchmark Summary

| Dataset | Rows (Positives) | Graph Structure | Tabular LightGBM Test PR-AUC | RB-GNN+ Only Test PR-AUC | Graph + LightGBM Fusion Test PR-AUC |
|---|---:|---|---:|---:|---:|
| **IEEE-CIS** (card payments) | 590,540 (3.50%) | Card / device / email entity graph | 0.5328 | 0.4472 | **0.5941** |
| **Kaggle PaySim** (mobile money) | 2,770,409 (0.30%) | Directed `Orig -> Dest` transfer graph | 0.9319 | 0.9971 | **0.9988** |
| **Feedzai BAF** (bank applications) | 1,000,000 (1.10%) | Anonymized attribute cohorts (no entity IDs) | **0.1987** | 0.1483 | 0.1929 |
| **IBM AML** (`HI-Small_Trans.csv`) | 5,078,345 (0.10%) | Directed multi-hop `Bank:Acct -> Bank:Acct` graph | 0.2021 | 0.3287 | **0.7526** |

## Roadmap

- [x] IEEE-CIS loader + `HeteroData` / event-graph builder with a time-based split, and a training script
- [x] Run and publish IEEE-CIS results (v2 artifact and baselines; single seeds, see Results)
- [x] PaySim loader + RB-GNN+ + LightGBM fusion pipeline (`src/hybrid_fraud/data/paysim.py`, `src/hybrid_fraud/models/paysim_fusion.py`, `/score/paysim`)
- [x] Feedzai BAF and IBM AML causal graph loaders + RB-GNN+ + LightGBM fusion pipelines
- [ ] More dataset loaders (Elliptic, Amazon review fraud)
- [ ] Mini-batch training with time-respecting neighbour sampling, for the full 590k-transaction graph
- [ ] Training / evaluation scripts (focal loss, class-imbalance handling) and measured benchmarks
- [ ] Neo4j client: k-hop subgraph extraction within the latency budget (`neo4j.subgraph_timeout_ms`)
- [x] Wire trained weights into the API (v2 ONNX via `HYBRID_FRAUD_ARTIFACT_DIR`; placeholder kept as fallback)
- [x] RBGNN+ temporal relational GNN (decay, time encoding, per-destination attention, memory) — standalone, synthetic-data demo only
- [ ] Wire `RBGNNPlus` into `HybridFraudModel` as a selectable temporal encoder (needs a timestamped event graph per batch)
- [ ] Full temporal GNN variants: chronological batching with time-respecting neighbour sampling (TGAT), TGN message store
  and memory updates, DySAT
- [ ] Experiment runner: seeds, time-based splits, baselines (logistic / MLP / static SAGE), mean ± std over runs
- [ ] Explainability: path tracing, fusion-weight reporting, optional LLM narratives
- [ ] Streaming ingestion (e.g. Kafka) and online updates for concept drift

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and ideas are welcome via issues.

## Citation

```bibtex
@software{hybrid_fraud_intelligence,
  title  = {Hybrid Fraud Intelligence: RB-GNN + TGNN Architecture},
  author = {Mahtab, Tanvir},
  year   = {2026},
  url    = {https://github.com/Kingpin139/hybrid-fraud-intelligence}
}
```

## License

[MIT](LICENSE)
