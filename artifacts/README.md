# Model artifacts

`scripts/save_model.py` writes versioned artifacts here (`artifacts/v1`, `artifacts/v2`, ...).
They are git-ignored because they contain model binaries; only this README is tracked. An example
manifest from a real run (first 50,000 IEEE-CIS transactions, CPU) is in
[`docs/examples/manifest.example.json`](../docs/examples/manifest.example.json).

```
artifacts/
  latest                 plain-text pointer, e.g. "v2" (not a symlink)
  v1/
    manifest.json        every file + sha256 + bytes, created_at, git commit, package versions,
                         model config, metrics, export status and parity results
    model/               checkpoint.pt (full + per-branch state_dicts), model_config.json,
                         optimizer.pt (optional)
    preprocessing/       featurizer.json, graph_config.json, entity_vocab.json,
                         entity_features.npz, source/ieee_cis.py (reference copy)
    serving/             model.torchscript.pt, model.onnx, serving_config.json
```

- A new save never overwrites an existing version: the next `vN` is reserved with an atomic
  `mkdir`. A failed save removes only the directory it reserved.
- Loading verifies every sha256 in `manifest.json` and fails on a modified, missing or unlisted file.
- Roll back with `python scripts/load_model.py --rollback v1`, or load any version directly with
  `--version vN`.
