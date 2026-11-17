"""Smoke test: the repository installs, imports and runs on a clean machine.

Checks, in order:
  1. every module in Model/ imports and exposes PINN
  2. each model constructs and completes a forward pass
  3. the datasets are present and readable
  4. a short end-to-end training run produces the expected output files

Run directly (python tests/smoke_test.py) or via GitHub Actions.
"""
import os
import sys
import glob
import importlib
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAILED = []


def arg_set(**over):
    """Arguments matching the defaults used in the paper."""
    class A:
        pass
    a = A()
    base = dict(
        epochs=1, early_stop=50, F_layers_num=3, F_hidden_dim=128, F_nhead=8,
        dropout=0.032, alpha=0.261, beta=0.139, grid_size=8, spline_order=3,
        hidden_dims=[64, 64, 64], grid_max_size=8, grid_min_size=8,
        grid_growth_step=3, grid_shrink_step=1, grid_error_high=0.01,
        grid_error_low=5e-4, grid_update_interval=0,
        grid_shrink_data_loss_guard=1e-3, prune_enable=False, prune_interval=20,
        prune_keep_ratio=0.85, prune_min_keep=2, prune_start_epoch=50,
        prune_stop_epoch=100, prune_threshold=1e-2, prune_cooldown_epochs=10,
        prune_lr_scale=0.1, prune_cooldown_lr_scale=0.2,
        post_cooldown_warmup_epochs=5, lr=3.674e-4, warmup_epochs=1,
        warmup_lr=5.86e-5, final_lr=1.8e-6, iter_per_epoch=1, device=None,
        save_folder=tempfile.mkdtemp(), log_dir="test.log", data="HUST",
        lr_F=1e-3,
    )
    base.update(over)
    for k, v in base.items():
        setattr(a, k, v)
    return a


def test_imports():
    files = sorted(glob.glob(os.path.join(ROOT, "Model", "*.py")))
    ok = 0
    for f in files:
        name = os.path.basename(f)[:-3]
        try:
            mod = importlib.import_module(f"Model.{name}")
            assert hasattr(mod, "PINN"), f"{name} has no PINN class"
            ok += 1
        except Exception as exc:                      # noqa: BLE001
            FAILED.append(f"import {name}: {type(exc).__name__}: {exc}")
    print(f"[1] imports: {ok}/{len(files)}")
    return ok, len(files)


def test_forward():
    files = sorted(glob.glob(os.path.join(ROOT, "Model", "*.py")))
    ok = 0
    for f in files:
        name = os.path.basename(f)[:-3]
        if name == "kan_core":
            continue        # exposes layers, not a standalone model
        try:
            mod = importlib.import_module(f"Model.{name}")
            model = mod.PINN(arg_set())
            # follow the device the model itself selected
            dev = next(model.parameters()).device
            x = torch.randn(4, 17, device=dev)
            out = model(x)
            u = out[0] if isinstance(out, (tuple, list)) else out
            assert u.shape[0] == 4, f"bad batch dim {tuple(u.shape)}"
            ok += 1
        except Exception as exc:                      # noqa: BLE001
            FAILED.append(f"forward {name}: {type(exc).__name__}: {exc}")
    print(f"[2] forward: {ok}/{len(files) - 1}")
    return ok, len(files) - 1


def test_architecture():
    """The proposed model has a fixed parameter count; any drift is a real change."""
    try:
        mod = importlib.import_module("Model.transformer_kan")
        model = mod.PINN(arg_set())
        n = sum(prm.numel() for prm in model.parameters())
        assert n == 641985, f"expected 641,985 parameters, got {n:,}"
        print(f"[3] architecture: {n:,} parameters")
        return 1, 1
    except Exception as exc:                          # noqa: BLE001
        FAILED.append(f"architecture: {type(exc).__name__}: {exc}")
        print("[3] architecture: failed")
        return 0, 1


def test_reported_metrics():
    """The workbooks behind the paper must still contain the published numbers."""
    import pandas as pd
    checks = [
        ("HUST_ablation/transformer_kan/HUST_results.xlsx", 0.006180, 0.005200),
        ("MIT_ablation/transformer_kan/MIT_results.xlsx", 0.007886, 0.006972),
    ]
    ok = 0
    for rel, rmse_ref, mape_ref in checks:
        try:
            df = pd.read_excel(os.path.join(ROOT, "results", rel), sheet_name=0)
            rmse, mape = df["RMSE"].mean(), df["MAPE"].mean()
            assert abs(rmse - rmse_ref) < 1e-5, f"RMSE {rmse:.6f} != {rmse_ref}"
            assert abs(mape - mape_ref) < 1e-5, f"MAPE {mape:.6f} != {mape_ref}"
            ok += 1
        except Exception as exc:                      # noqa: BLE001
            FAILED.append(f"metrics {rel}: {type(exc).__name__}: {exc}")
    print(f"[4] reported metrics: {ok}/{len(checks)}")
    return ok, len(checks)


def test_data():
    expect = {"HUST": 77, "TJU": 130, "MIT": 125}
    dirs = {"HUST": "HUST data", "TJU": "TJU data", "MIT": "MIT data"}
    ok = 0
    for key, sub in dirs.items():
        n = len(glob.glob(os.path.join(ROOT, "data", sub, "**", "*.csv"),
                          recursive=True))
        if n >= expect[key]:
            ok += 1
        else:
            FAILED.append(f"data {key}: {n} CSV, expected {expect[key]}")
    print(f"[5] data: {ok}/3")
    return ok, 3


def test_train():
    """One epoch on the smallest configuration that exercises the full path."""
    try:
        sys.argv = ["train.py", "--model", "transformer_kan", "--data", "HUST",
                    "--epochs", "1", "--warmup_epochs", "1"]
        spec = importlib.util.spec_from_file_location(
            "train_entry", os.path.join(ROOT, "train.py"))
        train_entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_entry)
        ret = train_entry.main()

        # one epoch on HUST lands in this range; a wrong loss weight, a broken
        # data split or a mis-scaled target moves it far outside
        if isinstance(ret, (tuple, list)) and len(ret) == 2:
            valid_mse = ret[0]
            assert 5e-4 < valid_mse < 3e-3, \
                f"first-epoch valid MSE {valid_mse:.6f} outside the expected range"

        runs = glob.glob(os.path.join(ROOT, "runs", "*", "Experiment*"))
        assert runs, "no run directory created"
        produced = os.listdir(runs[0])
        for f in ["pred_label.npy", "true_label.npy", "model.pth"]:
            assert f in produced, f"{f} missing from {runs[0]}"
        print(f"[6] train: ok ({os.path.basename(runs[0])})")
        return 1, 1
    except Exception as exc:                          # noqa: BLE001
        FAILED.append(f"train: {type(exc).__name__}: {exc}")
        print("[6] train: failed")
        return 0, 1


def main():
    print(f"Root: {ROOT}")
    print(f"Torch {torch.__version__}, CUDA {torch.cuda.is_available()}\n")
    results = [test_imports(), test_forward(), test_architecture(),
               test_reported_metrics(), test_data(), test_train()]

    print()
    passed = sum(a for a, _ in results)
    total = sum(b for _, b in results)
    print(f"{passed}/{total} checks passed")

    if FAILED:
        print("\nFailures:")
        for f in FAILED:
            print("  " + f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
