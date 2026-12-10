# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Model saving / serving pipeline (`hybrid_fraud.serving`, `scripts/save_model.py`,
  `scripts/load_model.py`):
  - `RelationalTemporalFusionModel`: the RB-GNN relational branch, the RBGNN+ temporal branch, a
    static encoder and `AttentionFusion` on the IEEE-CIS graph, rebuildable from a JSON config.
  - Checkpoints with the full `state_dict` and per-branch state dicts (relational / temporal / fusion /
    static encoder / risk head), an optional optimizer state, and `torch.load(weights_only=True)`.
  - Serialised preprocessing (featurizer, graph config, entity vocabularies and features as JSON /
    npz). `IEEECISPreprocessor.build` rebuilds inputs for new raw transactions exactly like
    `build_ieee_cis_graph`.
  - TorchScript and ONNX (opset 18, dynamic axes) exports of a pure-tensor serving wrapper, with an
    eager-vs-export parity check recorded in the manifest.
  - Versioned `artifacts/vN` directories that are never overwritten, a `manifest.json` with sha256
    for every file plus versions, git commit, config, metrics and parity, a plain-text `latest`
    pointer, and rollback (`--rollback vN` / `set_latest`). Loading verifies every hash.
  - `serving` extra (onnx, onnxruntime). CI also runs a fake-data save / verify.
- `TransactionFeaturizer.to_dict` / `from_dict`, `AttentionFusion.fuse` (tensor-only fusion), and
  `hybrid_fraud.data.fake_ieee_cis.write_fake_ieee_cis`, which moved from `tests/conftest.py`.
- `hybrid_fraud.data.ieee_cis`: loader for the Kaggle IEEE-CIS Fraud Detection data
  (`train_transaction.csv` + `train_identity.csv`). It downcasts dtypes, makes V1–V339 opt-in, supports
  `nrows` / `sample_frac` / `usecols`, and accepts `id-XX` headers from the test files.
  - `time_split`: chronological train / val / test split by `TransactionDT`, strict at tied timestamps.
  - `TransactionFeaturizer`, fit on train rows only: signed log1p, median imputation, scaling,
    missing-value flags, top-k one-hot and time-of-day / day-of-week.
  - `build_ieee_cis_graph`: `HeteroData` with transaction nodes plus `card` (pseudo-user
    `card1 + addr1 + (day - D1)` heuristic), `device`, `email`, `address` and `product` entities, reverse
    edges and `edge_time`.
  - `snapshot` (drops edges after a time) and `to_event_graph` (homogeneous view for `RBGNNPlus`).
- `examples/train_ieee_cis.py`: logistic baseline, RBGNN+ and the heterogeneous RB-GNN on the same time
  split, reporting val / test ROC-AUC and PR-AUC. It exits with Kaggle CLI download instructions if
  the data is missing.
- `examples/train_ieee_cis.py`:
  - `--model lightgbm` adds a gradient-boosted tree baseline. It needs the new `lightgbm` extra and is
    early-stopped on validation PR-AUC.
  - `--lgbm-raw-v` appends the raw V1–V339 columns for the tree model only.
  - `--patience` adds early stopping for the graph models.
  - `--model` accepts a comma list, and results record best epoch / iteration, epochs run and seconds
    per model.
- `hybrid_fraud.data.graph_features.entity_aggregate_features`: leakage-safe per-entity aggregates for
  tabular models. It computes past-only counts, amount stats, recency and a smoothed fraud rate from
  training labels only, and `examples/train_ieee_cis.py --lgbm-graph-features` uses it for LightGBM
  (opt-in; default runs are unchanged).
- Optional dependency extra `lightgbm` in `pyproject.toml`.
- 22 IEEE-CIS tests on a generated **fake** fixture in the real schema: parsing, time split, leakage,
  reverse edges, snapshots, event view, script end-to-end.
- `RBGNNPlus` (`hybrid_fraud.models.rbgnn_plus`): temporal relational GNN for timestamped event
  graphs with learnable exponential **temporal decay**, TGAT-style **time encoding**, **edge attention
  softmax-normalised per destination node**, internal **reverse edges**, and an optional per-node GRU
  **memory** (non-trainable buffer, written detached, explicit `reset()`). `Δt` is causal
  (`query_time - edge_time >= 0`, edges after `query_time` are dropped) and scale-normalised.
  `encode()` returns node embeddings that can be used as the `T` input of `AttentionFusion`.
- `hybrid_fraud.data`: `generate_synthetic_fraud_graph` (no label signal by default; the feature
  shift and bursty fraud-ring edges are opt-in toy options) and `stratified_node_split`.
- `examples/rbgnn_plus_demo.py`: stratified split, class-weighted loss, best-validation
  checkpointing, feature-only logistic baseline and a no-edges ablation. Output is labelled
  *synthetic* — it is a smoke test, not a benchmark.
- 25 tests for the above (attention sums to 1 per destination, no future edges, memory
  reset / detach, reverse edges, shapes, synthetic generator, demo).

### Fixed
- `examples/train_ieee_cis.py --v-columns all` silently loaded no V columns; it now loads V1–V339.

### Notes
- `HybridFraudModel` is unchanged and still uses the GRU `TGNN`; `RBGNNPlus` is a standalone module
  (it needs a timestamped event graph, not per-target sequences). See `docs/architecture.md` for how
  to plug it into fusion.

## [0.1.0] - 2026-11-27

Initial public release.

### Added
- `RBGNN`: heterogeneous GraphSAGE network (`HeteroConv` + `SAGEConv`) over users, cards,
  devices, IPs, merchants, phones and e-mails, with reverse edges for every relation
  (including `rev_shares` for phone / e-mail).
- `TGNN`: GRU-based temporal encoder.
- `AttentionFusion`: `H = αG + βT + γS` with static (global) or dynamic (per-sample) coefficients.
- `HybridFraudModel`: end-to-end model with an optional `user_index` argument that selects the
  target users' rows of `G`, plus `HybridFraudModel.from_config(...)`.
- `hybrid_fraud.config`: YAML config loader with `HFI_CONFIG` and `NEO4J_*` environment overrides.
- `risk_engine`: risk-score → `approve` / `review` / `decline` mapping, stable sigmoid calibration.
- FastAPI service (`/health`, `/score`, `/batch_score`) — scoring is a clearly-labelled
  **placeholder heuristic** (`mode: "placeholder"`) until the trained model and Neo4j subgraph
  extraction are wired in.
- Neo4j schema, Dockerfile, docker-compose, example script, docs.
- GitHub Actions CI (ruff + pytest on Python 3.10 / 3.11, CPU PyTorch), issue / PR templates.
- 47 tests covering models, config, risk engine, API and the example.

### Fixed (relative to the pre-release sources)
- Test graph built merchant edges with `randint(0, 5)` although only 3 merchants exist; source and
  destination indices are now drawn from their own node-type ranges.
- `HybridFraudModel` used every user-node embedding as `G` while `T` / `S` are per batch; target rows
  are now selected with `user_index`, and mismatches raise a clear `ValueError`.
- `('user', 'shares', 'phone' | 'email')` had no reverse edges, so those signals never reached users.
- A single `LayerNorm` was shared by all node types; it is now one per node type and layer.
- Node types without incoming messages were silently dropped after a layer; they are now kept (residual).
- `AttentionFusion`: the learnable α/β/γ were passed through a softmax (so they did not start at
  0.40/0.35/0.25) and were unused when dynamic attention was on. They are now logits initialised with
  `log(prior)`, and are added to the attention logits in dynamic mode.
- `config.yaml`: `weight_decay: 1e-5` was parsed by YAML as a *string*; now `1.0e-5`. Removed the
  unused/ambiguous `decline` threshold and aligned API thresholds with the config.
- `calibrate_score` raised `OverflowError` for large negative logits.
- API no longer returns fabricated fusion weights, component scores or confidence.
- Dockerfile did not copy `README.md` (required by `pyproject.toml`), used an editable install and
  the CUDA PyTorch wheel; it now installs CPU PyTorch, runs as a non-root user and has a healthcheck.
- docker-compose: removed obsolete `version`, password configurable through `.env`.
- `.gitignore` pattern `data/` would also have ignored the `hybrid_fraud/data` package.
- Placeholder `your-org` URLs replaced with `Kingpin139`.

[0.1.0]: https://github.com/Kingpin139/hybrid-fraud-intelligence/releases/tag/v0.1.0
