"""
Model artifact pipeline: checkpoints, preprocessing, TorchScript / ONNX parity, manifests, versions.

Runs on tiny FAKE data in the IEEE-CIS schema (no download needed).
"""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hybrid_fraud.data import (
    TransactionFeaturizer,
    build_ieee_cis_graph,
    load_ieee_cis,
    time_split,
    to_event_graph,
)
from hybrid_fraud.data.fake_ieee_cis import write_fake_ieee_cis
from hybrid_fraud.models import HybridFraudModel, RelationalTemporalFusionModel
from hybrid_fraud.serving import (
    ArtifactIntegrityError,
    FraudPipeline,
    IEEECISPreprocessor,
    ServingModel,
    list_versions,
    load_branch,
    load_checkpoint,
    read_latest,
    save_artifact,
    save_checkpoint,
    set_latest,
    split_state_dict,
    verify_artifact,
)
from hybrid_fraud.serving import export as ex

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None and (
    importlib.util.find_spec("onnx") is not None
)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _perturb(model: torch.nn.Module, seed: int = 1) -> None:
    """Move away from the (partly zero) initialisation so parity checks are meaningful."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = write_fake_ieee_cis(tmp_path_factory.mktemp("fake") / "ieee", n=240, seed=3)
    df = load_ieee_cis(d)
    split = time_split(df)
    graph = build_ieee_cis_graph(df, split)
    event = to_event_graph(graph.data)
    torch.manual_seed(0)
    model = RelationalTemporalFusionModel.from_graph(graph.data, event.x.size(1), hidden_channels=8)
    _perturb(model)
    model.eval()
    pre = IEEECISPreprocessor.from_graph(graph, event)
    return {"df": df, "split": split, "graph": graph, "event": event, "model": model, "pre": pre}


@pytest.fixture(scope="module")
def saved(setup, tmp_path_factory):
    root = tmp_path_factory.mktemp("artifacts")
    df, pre = setup["df"], setup["pre"]
    out = save_artifact(
        setup["model"],
        pre,
        root,
        example_batch=pre.build(df.iloc[-60:]),
        parity_batch=pre.build(df.iloc[40:137], history=df.iloc[:40]),
        metrics={"val": {"auc": None}},
    )
    return root, out


# ------------------------------------------------------------------ checkpoints


def test_checkpoint_roundtrip_full_and_per_branch(setup, tmp_path):
    model = setup["model"]
    branches = split_state_dict(model)
    assert set(branches) == {"relational", "temporal", "fusion", "static_encoder", "risk_head"}
    assert sum(len(b) for b in branches.values()) == len(model.state_dict())
    assert "base_logits" in branches["fusion"]
    assert any(k.startswith("convs.") for k in branches["relational"])
    assert any(k.startswith("layers.") for k in branches["temporal"])

    path = tmp_path / "ckpt.pt"
    opt = torch.optim.Adam(model.parameters())
    summary = save_checkpoint(model, path, optimizer=opt, optimizer_path=tmp_path / "opt.pt")
    assert summary["num_tensors"] == len(model.state_dict())
    loaded, payload = load_checkpoint(path)  # rebuilt from the stored config
    assert loaded.config == model.config
    ref = model.state_dict()
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, ref[k]), k
    for name, sd in payload["branches"].items():
        for k, v in sd.items():
            assert torch.equal(v, branches[name][k])
    assert torch.load(tmp_path / "opt.pt", weights_only=True)["state_dict"]["param_groups"]


def test_load_single_branch(setup, tmp_path):
    model = setup["model"]
    path = tmp_path / "ckpt.pt"
    save_checkpoint(model, path)
    fresh = RelationalTemporalFusionModel.from_config(model.config)
    load_branch(fresh, path, "fusion")
    assert torch.equal(fresh.fusion.base_logits, model.fusion.base_logits)
    assert not torch.equal(
        fresh.risk_head[0].weight, model.risk_head[0].weight
    )  # other branches untouched
    with pytest.raises(KeyError):
        load_branch(fresh, path, "nope")


def _full_user_graph():
    """A HeteroData with every node / edge type of the default RB-GNN schema."""
    from torch_geometric.data import HeteroData

    from hybrid_fraud.models.rb_gnn import DEFAULT_EDGE_TYPES

    data = HeteroData()
    sizes = {"user": 5, "card": 3, "device": 3, "ip": 2, "merchant": 3, "phone": 2, "email": 2}
    for nt, n in sizes.items():
        data[nt].x = torch.randn(n, 4)
    for src, rel, dst in DEFAULT_EDGE_TYPES:
        if not rel.startswith("rev_"):
            ei = torch.stack(
                [torch.randint(0, sizes[src], (6,)), torch.randint(0, sizes[dst], (6,))]
            )
            data[src, rel, dst].edge_index = ei
            data[dst, f"rev_{rel}", src].edge_index = ei.flip(0)
    return data


def test_hybrid_model_checkpoint_branches(graph, tmp_path):
    model = HybridFraudModel(static_dim=6, hidden_channels=8)
    model(graph, torch.randn(5, 3, 8), torch.randn(5, 6))  # graph lacks some node types
    with pytest.raises(ValueError, match="lazy"):
        split_state_dict(model)  # unused LazyLinear inputs cannot be checkpointed
    full = _full_user_graph()
    model = HybridFraudModel(static_dim=6, hidden_channels=8)
    model(full, torch.randn(5, 3, 8), torch.randn(5, 6))
    branches = split_state_dict(model)
    assert branches["relational"] and branches["temporal"] and branches["fusion"]
    save_checkpoint(model, tmp_path / "h.pt")
    other = HybridFraudModel(static_dim=6, hidden_channels=8)
    other(full, torch.randn(5, 3, 8), torch.randn(5, 6))
    load_checkpoint(tmp_path / "h.pt", model=other)
    for k, v in other.state_dict().items():
        assert torch.equal(v, model.state_dict()[k])


# ------------------------------------------------------------------ preprocessing


def test_featurizer_json_roundtrip(setup):
    fz = setup["graph"].featurizer
    again = TransactionFeaturizer.from_dict(json.loads(json.dumps(fz.to_dict())))
    np.testing.assert_array_equal(again.transform(setup["df"]), fz.transform(setup["df"]))


def test_preprocessing_save_load_rebuilds_training_graph(setup, tmp_path):
    pre, graph, df = setup["pre"], setup["graph"], setup["df"]
    pre.save(tmp_path / "pre")
    loaded = IEEECISPreprocessor.load(tmp_path / "pre")
    # Rebuilding from the raw training frame gives exactly the training graph.
    batch = loaded.build(df.drop(columns=["isFraud"]))
    data = batch.data
    assert data.node_types == graph.data.node_types
    assert data.edge_types == graph.data.edge_types
    for nt in data.node_types:
        assert torch.equal(data[nt].x, graph.data[nt].x), nt
    for et in data.edge_types:
        assert torch.equal(data[et].edge_index, graph.data[et].edge_index), et
        assert torch.equal(data[et].edge_time, graph.data[et].edge_time), et
    assert torch.equal(batch.event.x, setup["event"].x)
    assert torch.equal(batch.event.edge_index, setup["event"].edge_index)
    assert batch.unseen_entities == {nt: 0 for nt in batch.unseen_entities}


def test_preprocessing_from_csv_strings_and_unseen_entities(setup, tmp_path):
    pre, df = setup["pre"], setup["df"]
    path = tmp_path / "new.csv"
    df.iloc[-20:].to_csv(path, index=False)  # through CSV, like real raw input
    a = pre.build(pd.read_csv(path))
    b = pre.build(df.iloc[-20:])
    for nt in a.data.node_types:
        assert torch.equal(a.data[nt].x, b.data[nt].x)
    new = df.iloc[-3:].copy()
    new["card1"] = 99_999.0  # a card never seen in training -> degree-0 features [1, 0]
    batch = pre.build(new)
    assert batch.unseen_entities["card"] >= 1
    assert torch.equal(batch.data["card"].x[0], torch.tensor([1.0, 0.0]))


def test_eager_pipeline_with_history_matches_training_graph_scores(setup, saved):
    root, _ = saved
    model, graph, event, df, split = (
        setup["model"],
        setup["graph"],
        setup["event"],
        setup["df"],
        setup["split"],
    )
    tx = graph.data["transaction"]
    test_idx = tx.test_mask.nonzero().squeeze(1)
    with torch.no_grad():
        logits, _ = model(
            graph.data,
            event.x,
            event.edge_index,
            event.edge_time,
            test_idx,
            query_time=float(event.edge_time.max()),
            time_scale=setup["pre"].time_scale,
        )
    expected = torch.softmax(logits, -1)[:, 1].numpy()
    pipe = FraudPipeline.load(root, backend="eager")
    preds = pipe.predict(df[split.test], history=df[~split.test])
    np.testing.assert_array_equal(preds["TransactionID"].to_numpy(), tx.transaction_id[test_idx])
    np.testing.assert_allclose(preds["fraud_probability"].to_numpy(), expected, atol=1e-6)


# ------------------------------------------------------------------ exports / parity


def test_serving_wrapper_matches_pyg_model(setup):
    pre, df = setup["pre"], setup["df"]
    batch = pre.build(
        df.iloc[100:180], history=df.iloc[:100], query_time=float(setup["split"].val_end)
    )
    report = ex.parity_report(setup["model"], batch, pre.time_scale, atol=1e-5, rtol=1e-5)
    assert report["serving_wrapper"]["passed"], report


def test_torchscript_parity(setup, saved):
    root, out = saved
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["exports"]["torchscript"]["status"] == "ok"
    assert manifest["parity"]["torchscript"]["passed"]
    df = setup["df"]
    ts = FraudPipeline.load(root, backend="torchscript")
    eager = FraudPipeline.load(root, backend="eager")
    new, hist = df.iloc[150:211], df.iloc[90:150]  # different size than the export sample
    np.testing.assert_allclose(
        ts.predict(new, history=hist)["fraud_probability"],
        eager.predict(new, history=hist)["fraud_probability"],
        atol=1e-5,
    )


@pytest.mark.skipif(not HAS_ORT, reason="onnx / onnxruntime not installed")
def test_onnx_parity_dynamic_sizes(setup, saved):
    root, out = saved
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["exports"]["onnx"]["status"] == "ok", manifest["exports"]["onnx"]
    assert manifest["parity"]["onnx"]["passed"]
    onnx_pipe = FraudPipeline.load(root, backend="onnx")
    eager = FraudPipeline.load(root, backend="eager")
    df = setup["df"]
    for new, hist in ((df.iloc[-7:], None), (df.iloc[30:200], df.iloc[:30])):
        a = onnx_pipe.predict(new, history=hist)
        b = eager.predict(new, history=hist)
        np.testing.assert_allclose(a["fraud_probability"], b["fraud_probability"], atol=1e-5)
        np.testing.assert_allclose(a["alpha_graph"], b["alpha_graph"], atol=1e-5)


@pytest.mark.skipif(not HAS_ORT, reason="onnx / onnxruntime not installed")
def test_onnx_handles_empty_relations(setup, saved):
    root, _ = saved
    new = setup["df"].iloc[-5:].copy()
    for c in ("DeviceInfo", "R_emaildomain"):
        new[c] = np.nan  # no device / R-email edges at all in this batch
    batch = FraudPipeline.load(root, backend="onnx").prepare(new)
    assert batch.data["device"].num_nodes == 0
    a = FraudPipeline.load(root, backend="onnx").predict(new)
    b = FraudPipeline.load(root, backend="eager").predict(new)
    np.testing.assert_allclose(a["fraud_probability"], b["fraud_probability"], atol=1e-5)


def test_serving_model_rejects_memory(setup):
    model = setup["model"]
    bad = RelationalTemporalFusionModel.from_config(model.config)
    bad.temporal.memory = torch.nn.Module()  # pretend a stateful memory is attached
    with pytest.raises(NotImplementedError):
        ServingModel(bad, 1.0)


# ------------------------------------------------------------------ manifest / integrity


def test_manifest_lists_every_file_with_hashes(saved):
    _, out = saved
    manifest = verify_artifact(out)
    listed = {f["path"] for f in manifest["files"]}
    on_disk = {
        p.relative_to(out).as_posix()
        for p in out.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    assert listed == on_disk
    for required in (
        "model/checkpoint.pt",
        "model/model_config.json",
        "preprocessing/featurizer.json",
        "preprocessing/graph_config.json",
        "preprocessing/entity_vocab.json",
        "preprocessing/entity_features.npz",
        "serving/model.torchscript.pt",
        "serving/serving_config.json",
    ):
        assert required in listed
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in manifest["files"])
    for key in ("torch", "torch_geometric", "numpy", "python"):
        assert manifest["packages"][key]
    assert manifest["version"] == out.name and manifest["created_at"]
    assert "commit" in manifest["git"]
    assert manifest["model"]["config"]["hidden_channels"] == 8
    assert set(manifest["model"]["branches"]) >= {"relational", "temporal", "fusion"}


def test_tampered_file_fails_verification_and_load(saved, tmp_path):
    root, out = saved
    copy_root = tmp_path / "artifacts"
    shutil.copytree(out, copy_root / out.name)
    target = copy_root / out.name / "preprocessing" / "featurizer.json"
    target.write_text(target.read_text().replace('"clip": 10.0', '"clip": 11.0'))
    with pytest.raises(ArtifactIntegrityError, match="modified: preprocessing/featurizer.json"):
        verify_artifact(copy_root / out.name)
    with pytest.raises(ArtifactIntegrityError):
        FraudPipeline.load(copy_root, version=out.name)
    (copy_root / out.name / "extra.bin").write_bytes(b"x")
    with pytest.raises(ArtifactIntegrityError, match="unlisted: extra.bin"):
        verify_artifact(copy_root / out.name)
    (copy_root / out.name / "serving" / "model.torchscript.pt").unlink()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        verify_artifact(copy_root / out.name)


# ------------------------------------------------------------------ versions / rollback


def test_version_increment_latest_and_rollback(setup, tmp_path):
    pre, df, model = setup["pre"], setup["df"], setup["model"]
    root = tmp_path / "artifacts"
    batch = pre.build(df.iloc[-30:])
    v1 = save_artifact(model, pre, root, example_batch=batch, export_onnx=False)
    v1_hash = json.loads((v1 / "manifest.json").read_text())["files"]

    changed = RelationalTemporalFusionModel.from_config(model.config)
    changed.load_state_dict(model.state_dict())
    _perturb(changed, seed=7)
    v2 = save_artifact(changed, pre, root, example_batch=batch, export_onnx=False)
    assert (v1.name, v2.name) == ("v1", "v2")
    assert list_versions(root) == ["v1", "v2"] and read_latest(root) == "v2"
    assert json.loads((v2 / "manifest.json").read_text())["parent_version"] == "v1"
    assert json.loads((v1 / "manifest.json").read_text())["files"] == v1_hash  # untouched

    p_latest = FraudPipeline.load(root).predict(df.iloc[-10:])
    set_latest(root, "v1")  # rollback
    assert read_latest(root) == "v1"
    p_rolled = FraudPipeline.load(root).predict(df.iloc[-10:])
    p_v1 = FraudPipeline.load(root, version="v1").predict(df.iloc[-10:])
    assert FraudPipeline.load(root).version == "v1"
    np.testing.assert_array_equal(p_rolled["fraud_probability"], p_v1["fraud_probability"])
    assert not np.allclose(p_rolled["fraud_probability"], p_latest["fraud_probability"])

    v3 = save_artifact(
        model, pre, root, example_batch=batch, export_onnx=False, export_torchscript=False
    )
    assert v3.name == "v3" and read_latest(root) == "v3"
    manifest = json.loads((v3 / "manifest.json").read_text())
    assert manifest["exports"]["torchscript"]["status"] == "skipped"
    with pytest.raises(RuntimeError, match="not usable"):
        FraudPipeline.load(root, version="v3", backend="torchscript")
    with pytest.raises(FileNotFoundError):
        set_latest(root, "v9")
    with pytest.raises(ValueError):
        set_latest(root, "../v1")


def test_failed_save_leaves_no_partial_version(setup, tmp_path, monkeypatch):
    pre, df, model = setup["pre"], setup["df"], setup["model"]
    root = tmp_path / "artifacts"
    batch = pre.build(df.iloc[-20:])
    save_artifact(model, pre, root, example_batch=batch, export_onnx=False)

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr("hybrid_fraud.serving.bundle.write_manifest", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        save_artifact(model, pre, root, example_batch=batch, export_onnx=False)
    assert list_versions(root, complete_only=False) == ["v1"]
    assert read_latest(root) == "v1"


# ------------------------------------------------------------------ scripts


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_save_and_load_scripts_end_to_end(tmp_path, capsys):
    save_model, load_model = _load_script("save_model"), _load_script("load_model")
    root = tmp_path / "artifacts"
    common = ["--fake-data", "200", "--hidden", "8", "--artifacts-root", str(root)]
    out = save_model.main([*common, "--epochs", "2", "--save-optimizer", "--parity-rows", "40"])
    assert out.name == "v1" and (out / "model" / "optimizer.pt").is_file()
    out2 = save_model.main(
        [*common, "--epochs", "0", "--init-checkpoint", str(out / "model" / "checkpoint.pt")]
    )
    assert out2.name == "v2"

    raw = tmp_path / "new.csv"
    data_dir = write_fake_ieee_cis(tmp_path / "raw", n=200, seed=42)
    pd.read_csv(data_dir / "train_transaction.csv").tail(15).drop(columns=["isFraud"]).to_csv(
        raw, index=False
    )
    preds_path = tmp_path / "preds.csv"
    backend = "onnx" if HAS_ORT else "torchscript"
    load_model.main(
        [
            "--artifacts",
            str(root),
            "--input",
            str(raw),
            "--backend",
            backend,
            "--output",
            str(preds_path),
        ]
    )
    preds = pd.read_csv(preds_path)
    assert len(preds) == 15 and preds["fraud_probability"].between(0, 1).all()

    # v2 holds v1's weights unchanged -> identical scores
    a = load_model.main(["--artifacts", str(root), "--version", "v1", "--input", str(raw)])
    b = load_model.main(["--artifacts", str(root), "--version", "v2", "--input", str(raw)])
    np.testing.assert_allclose(a["fraud_probability"], b["fraud_probability"], atol=1e-6)

    load_model.main(["--artifacts", str(root), "--rollback", "v1"])
    assert read_latest(root) == "v1"
    load_model.main(["--artifacts", str(root), "--list"])
    load_model.main(["--artifacts", str(root), "--version", "v2", "--verify-only"])
    text = capsys.readouterr().out
    assert "* v1" in text and "OK:" in text


# ------------------------------------------------------------------ hub downloads (Hugging Face)


def test_verify_allows_hub_metadata_but_still_detects_tampering(saved, tmp_path):
    """A Hugging Face download adds README.md, .gitattributes and .cache/, and the folder is not
    named vN; verification must pass, while modified or other unlisted files still fail."""
    _, out = saved
    hub = tmp_path / "rb-gnn-plus-fraud-detection"
    shutil.copytree(out, hub)
    (hub / "README.md").write_text("# model card\n")
    (hub / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n")
    cache = hub / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "manifest.json.metadata").write_text("x")
    manifest = verify_artifact(hub)
    assert manifest["version"] == out.name
    FraudPipeline.load(hub, backend="eager")

    (hub / "notes.txt").write_text("still unlisted")
    with pytest.raises(ArtifactIntegrityError, match="unlisted: notes.txt"):
        verify_artifact(hub)
    (hub / "notes.txt").unlink()
    (hub / "serving" / "README.md").write_text("only the top-level model card is allowed")
    with pytest.raises(ArtifactIntegrityError, match="unlisted: serving/README.md"):
        verify_artifact(hub)
    (hub / "serving" / "README.md").unlink()
    feat = hub / "preprocessing" / "featurizer.json"
    feat.write_text(feat.read_text().replace('"clip": 10.0', '"clip": 11.0'))
    with pytest.raises(ArtifactIntegrityError, match="modified: preprocessing/featurizer.json"):
        verify_artifact(hub)


def test_verify_still_checks_version_directory_names(saved, tmp_path):
    _, out = saved
    wrong = tmp_path / ("v98" if out.name != "v98" else "v99")
    shutil.copytree(out, wrong)
    with pytest.raises(ArtifactIntegrityError, match="Manifest says version"):
        verify_artifact(wrong)
