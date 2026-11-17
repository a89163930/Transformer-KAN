#!/usr/bin/env python
"""Transformer-KAN — unified training entry point.

Every model in ``Model/`` exposes a ``PINN`` class with the same interface, so a
single entry point can drive all of them:

    python train.py --model transformer_kan --data HUST
    python train.py --model itransformer_baseline --data HUST --seed 0
    python train.py --model CNN_baseline         --data MIT  --epochs 200

The train/valid/test split follows the paper exactly (see ``docs/REPRODUCE.md``).
"""

import argparse
import importlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataloader.dataloader import HUSTdata, TJUdata, MITdata  # noqa: E402

DATA_ROOT = ROOT / "data"
HUST_ROOT = DATA_ROOT / "HUST data"
TJU_ROOT = DATA_ROOT / "TJU data"
MIT_ROOT = DATA_ROOT / "MIT data"


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------
# Data splits (identical to the paper)
# ----------------------------------------------------------------------
def load_hust(args, out_dir):
    """HUST: 20 held-out cells, the remaining 57 used for training."""
    test_id = ["1-4", "1-8", "2-4", "2-8", "3-4", "3-8", "4-4", "4-8",
               "5-4", "5-7", "6-4", "6-8", "7-4", "7-8", "8-4", "8-8",
               "9-4", "9-8", "10-4", "10-8"]
    data = HUSTdata(root=str(HUST_ROOT), args=args)
    train_list, test_list = [], []
    for f in sorted(os.listdir(HUST_ROOT)):
        path = str(HUST_ROOT / f)
        (test_list if f[:-4] in test_id else train_list).append(path)
    tr = data.read_all(specific_path_list=train_list)
    te = data.read_all(specific_path_list=test_list)
    return {"train": tr["train_2"], "valid": tr["valid_2"], "test": te["test_3"]}


def load_tju(args, out_dir):
    """TJU: per-batch split by cell index modulo 10 -> (5,9) / (4,8) / (5,9)."""
    mod = [(5, 9), (4, 8), (5, 9)]
    data = TJUdata(root=str(TJU_ROOT), args=args)
    use_in_batch = args.in_same_batch or (
        args.train_batch == -1 and args.test_batch == -1)
    if use_in_batch:
        batchs = sorted(os.listdir(TJU_ROOT))
        batch_root = TJU_ROOT / batchs[args.batch]
        train_list, test_list = [], []
        for i, f in enumerate(sorted(os.listdir(batch_root))):
            uid = i + 1
            target = test_list if uid % 10 in mod[args.batch] else train_list
            target.append(str(batch_root / f))
        tr = data.read_all(specific_path_list=train_list)
        te = data.read_all(specific_path_list=test_list)
    else:
        tr = data.read_one_batch(args.train_batch)
        te = data.read_one_batch(args.test_batch)
    return {"train": tr["train_2"], "valid": tr["valid_2"], "test": te["test_3"]}


def load_mit(args, out_dir):
    """MIT: every fifth cell (index % 5 == 0) is held out."""
    data = MITdata(root=str(MIT_ROOT), args=args)
    train_list, test_list = [], []
    for batch in sorted(["2017-05-12", "2017-06-30", "2018-04-12"]):
        batch_root = MIT_ROOT / batch
        for f in sorted(os.listdir(batch_root)):
            idx = int(f.split("-")[-1].split(".")[0])
            target = test_list if idx % 5 == 0 else train_list
            target.append(str(batch_root / f))
    tr = data.read_all(specific_path_list=train_list)
    te = data.read_all(specific_path_list=test_list)
    return {"train": tr["train_2"], "valid": tr["valid_2"], "test": te["test_3"]}


LOADERS = {"HUST": load_hust, "TJU": load_tju, "MIT": load_mit}


# ----------------------------------------------------------------------
# Arguments — paper configuration
# ----------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description="Transformer-KAN training entry")

    # which model / where to write
    p.add_argument("--model", type=str, default="transformer_kan",
                   help="module name under Model/ (default: the paper's main model)")
    p.add_argument("--data", type=str, default="HUST", choices=["HUST", "TJU", "MIT"])
    p.add_argument("--seed", type=int, default=42,
                   help="use 42+k, k=0..9, for the 10-split protocol")
    p.add_argument("--save_folder", type=str, default=None,
                   help="output directory (default: runs/<model>_<data>/Experiment<seed-41>)")
    p.add_argument("--log_dir", type=str, default="logging.txt")   # plotting/ reads this name

    # data
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--normalization_method", type=str, default="z-score")
    p.add_argument("--in_same_batch", action="store_true",
                   help="TJU: split within one batch instead of across batches")
    p.add_argument("--batch", type=int, default=0, help="TJU batch index 0/1/2")
    p.add_argument("--train_batch", type=int, default=-1, choices=[-1, 1, 2, 3],
                   help="TJU only: read a single preprocessing batch (1-based). "
                        "Leave unset to use the paper's in-batch modulo-10 split.")
    p.add_argument("--test_batch", type=int, default=-1, choices=[-1, 1, 2, 3])

    # optimisation
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--early_stop", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.00036741297903229345)
    p.add_argument("--warmup_epochs", type=int, default=30)
    p.add_argument("--warmup_lr", type=float, default=5.8635698651744656e-05)
    p.add_argument("--final_lr", type=float, default=0.0000018120791572224328)

    # Transformer encoder
    p.add_argument("--F_layers_num", type=int, default=3)
    p.add_argument("--F_hidden_dim", type=int, default=128)
    p.add_argument("--F_nhead", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.03215724841975576)
    p.add_argument("--it_pooling", type=str, default="flatten",
                   choices=["mean", "max", "flatten"])

    # loss weights
    p.add_argument("--alpha", type=float, default=0.26074226408448237)
    p.add_argument("--beta", type=float, default=0.13887340091826791)

    # KAN
    p.add_argument("--grid_size", type=int, default=8)
    p.add_argument("--spline_order", type=int, default=3)
    p.add_argument("--hidden_dims", type=int, nargs="+", default=[64, 64, 64])
    p.add_argument("--grid_max_size", type=int, default=8)
    p.add_argument("--grid_min_size", type=int, default=8)
    p.add_argument("--grid_growth_step", type=int, default=3)
    p.add_argument("--grid_shrink_step", type=int, default=1)
    p.add_argument("--grid_error_high", type=float, default=0.010)
    p.add_argument("--grid_error_low", type=float, default=0.0005)
    p.add_argument("--grid_update_interval", type=int, default=0,
                   help="0 = fixed grid (paper setting)")
    p.add_argument("--grid_shrink_data_loss_guard", type=float, default=1e-3)

    # structural pruning (disabled in the paper's main experiments)
    p.add_argument("--prune_enable", action="store_true")
    p.add_argument("--prune_interval", type=int, default=20)
    p.add_argument("--prune_keep_ratio", type=float, default=0.85)
    p.add_argument("--prune_min_keep", type=int, default=2)
    p.add_argument("--prune_start_epoch", type=int, default=50)
    p.add_argument("--prune_stop_epoch", type=int, default=100)
    p.add_argument("--prune_threshold", type=float, default=1e-2)
    p.add_argument("--prune_cooldown_epochs", type=int, default=10)
    p.add_argument("--prune_lr_scale", type=float, default=0.1)
    p.add_argument("--prune_cooldown_lr_scale", type=float, default=0.2)
    p.add_argument("--post_cooldown_warmup_epochs", type=int, default=5)

    # misc
    p.add_argument("--iter_per_epoch", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = get_args()

    if args.save_folder is None:
        # seed = 42 + k maps to Experiment<k+1>, the layout the plotting scripts read
        exp_idx = args.seed - 42 + 1
        if exp_idx < 1:
            exp_idx = args.seed
        args.save_folder = str(
            ROOT / "runs" / f"{args.model}_{args.data}" / f"Experiment{exp_idx}")
    os.makedirs(args.save_folder, exist_ok=True)

    set_seed(args.seed)

    print("=" * 62)
    print(f"  model : {args.model}")
    print(f"  data  : {args.data}   seed={args.seed}")
    print(f"  out   : {args.save_folder}")
    print(f"  torch : {torch.__version__}   cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  gpu   : {torch.cuda.get_device_name(0)}")
    print("=" * 62)

    # dynamic model import — every module in Model/ exposes PINN
    try:
        module = importlib.import_module(f"Model.{args.model}")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Cannot import Model.{args.model}: {exc}\n"
            f"Run `ls Model/` to see the available module names."
        ) from exc
    if not hasattr(module, "PINN"):
        raise SystemExit(f"Model/{args.model}.py does not define a PINN class.")

    dataloaders = LOADERS[args.data](args, args.save_folder)

    pinn = module.PINN(args)
    n_params = sum(p.numel() for p in pinn.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    result = pinn.Train(
        trainloader=dataloaders["train"],
        validloader=dataloaders["valid"],
        testloader=dataloaders["test"],
    )
    print(f"Finished. Outputs in {args.save_folder}")
    print(f"Return value: {result}")


if __name__ == "__main__":
    main()
