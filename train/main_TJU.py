# TJU training driver used for the paper experiments.
# Derived from main_TJU_auto.py (final version) with machine-specific paths replaced
# by repository-relative ones.

import os
import gc
import argparse
import traceback
import random
import numpy as np

# ===============================================================
# Keep the Intel Fortran runtime from intercepting console-close events
# Must be set before any import
# ===============================================================
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_SDP_DISABLE_FLASH_ATTENTION"] = "1"
os.environ["PYTORCH_SDP_DISABLE_MEM_EFFICIENT_ATTENTION"] = "1"
os.environ["PYTORCH_SDP_DISABLE_HEURISTIC"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch

# ===============================================================
# Seed helper
# ===============================================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

from dataloader.dataloader import TJUdata
# Trains the model proposed in the paper. To run a different variant,
# change the import below to the corresponding module in Model/.
from Model.transformer_kan import PINN

# --- make the repository root importable so `Model.*` and `dataloader.*` resolve ---
import sys as _sys, os as _os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)


# ===============================================================
# NNI support
# ===============================================================
try:
    import nni
    _NNI_AVAILABLE = True
except ImportError:
    _NNI_AVAILABLE = False
    print("[Warn] nni is not installed; NNI search mode is unavailable (pip install nni)")

# ===============================================================
# Path constants
# ===============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TJU_DATA_ROOT = f'{PROJECT_ROOT}/data/TJU data'

# ===============================================================
# Argument parsing
# ===============================================================
def get_args():
    parser = argparse.ArgumentParser(
        description='Transformer-KAN (TJU): single-token Transformer + KAN dynamics PINN'
    )

    # Data
    parser.add_argument('--data', type=str, default='TJU')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--normalization_method', type=str, default='z-score')
    parser.add_argument('--in_same_batch', type=bool, default=True)
    parser.add_argument('--train_batch', type=int, default=-1, choices=[-1,0,1,2])
    parser.add_argument('--test_batch',  type=int, default=-1, choices=[-1,0,1,2])
    parser.add_argument('--batch', type=int, default=0, choices=[0,1,2])

    # Training (100 epochs by default for TJU)
    parser.add_argument('--epochs',         type=int,   default=100)
    parser.add_argument('--early_stop',     type=int,   default=25)
    parser.add_argument('--lr',             type=float, default=0.0005304676784913425)
    parser.add_argument('--warmup_epochs',  type=int,   default=30)
    parser.add_argument('--warmup_lr',      type=float, default=5.022198451698366e-05)
    parser.add_argument('--final_lr',       type=float, default=0.0000032687905349242003)
    parser.add_argument('--iter_per_epoch', type=int,   default=1)

    # iTransformer
    parser.add_argument('--F_layers_num', type=int,   default=4)
    parser.add_argument('--F_hidden_dim', type=int,   default=128)
    parser.add_argument('--F_nhead',      type=int,   default=8)
    parser.add_argument('--dropout',      type=float, default=0.011184248821336243)
    parser.add_argument('--it_pooling',   type=str,   default='flatten', choices=['mean', 'max', 'flatten'])

    # Loss weights
    parser.add_argument('--alpha', type=float, default=0.05508198864594318)
    parser.add_argument('--beta',  type=float, default=0.11344044727835402)

    # KAN
    parser.add_argument('--grid_size',         type=int,   default=10)
    parser.add_argument('--spline_order',       type=int,   default=3)
    parser.add_argument('--hidden_dims',        type=int, nargs='+', default=[64, 64, 64])
    parser.add_argument('--grid_max_size',      type=int,   default=10)
    parser.add_argument('--grid_min_size',      type=int,   default=10)
    parser.add_argument('--grid_growth_step',   type=int,   default=3)
    parser.add_argument('--grid_shrink_step',   type=int,   default=1)
    parser.add_argument('--grid_error_high',    type=float, default=0.01)
    parser.add_argument('--grid_error_low',     type=float, default=0.0005)
    parser.add_argument('--grid_update_interval', type=int, default=3)
    parser.add_argument('--grid_shrink_data_loss_guard', type=float, default=1e-3)

    # Pruning
    parser.add_argument('--prune_enable',               type=bool,  default=False)
    parser.add_argument('--prune_interval',             type=int,   default=20)
    parser.add_argument('--prune_keep_ratio',           type=float, default=0.85)
    parser.add_argument('--prune_min_keep',             type=int,   default=2)
    parser.add_argument('--prune_stop_epoch',           type=int,   default=100)
    parser.add_argument('--prune_start_epoch',          type=int,   default=50)
    parser.add_argument('--prune_threshold',            type=float, default=1e-2)
    parser.add_argument('--prune_cooldown_epochs',      type=int,   default=10)
    parser.add_argument('--prune_lr_scale',             type=float, default=0.1)
    parser.add_argument('--prune_cooldown_lr_scale',    type=float, default=0.2)
    parser.add_argument('--post_cooldown_warmup_epochs',type=int,   default=5)

    # Other
    parser.add_argument('--num_workers', type=int,  default=8)
    parser.add_argument('--pin_memory',  type=bool, default=True)
    parser.add_argument('--save_folder', type=str,  default=None)
    parser.add_argument('--log_dir',     type=str,  default='logging.txt')
    # ==================== additional loss hyperparameters ====================
    # Fixed a priori and excluded from the search space
    parser.add_argument('--huber_delta', type=float, default=0.01,
                        help='[V6] Huber loss delta, L2->L1 transition threshold')
    parser.add_argument('--gamma_rel',   type=float, default=0.05,
                        help='[V6] Weight of relative error (MAPE-like) term')
    # =========================================================================
    args = parser.parse_args()


    # NNI overrides
    try:
        if _NNI_AVAILABLE:
            params = nni.get_next_parameter()
            if params:
                args.alpha         = params.get('alpha',             args.alpha)
                args.beta          = params.get('beta',              args.beta)
                args.lr            = params.get('lr',                args.lr)
                args.warmup_epochs = int(params.get('warmup_epochs', args.warmup_epochs))
                args.final_lr      = params.get('final_lr',          args.final_lr)
                args.dropout       = params.get('dropout',           args.dropout)
                args.grid_size     = int(params.get('grid_size',     args.grid_size))
                args.grid_min_size = args.grid_size
                args.F_layers_num  = int(params.get('F_layers_num',  args.F_layers_num))
                args.F_hidden_dim  = int(params.get('F_hidden_dim',  args.F_hidden_dim))
                args.grid_error_high = params.get('grid_error_high', args.grid_error_high)
                args.grid_error_low  = params.get('grid_error_low',  args.grid_error_low)
                
                if 'hidden_dims' in params:
                    args.hidden_dims = params['hidden_dims']
                if 'batch_size' in params:
                    args.batch_size = int(params['batch_size'])
                
                nhead_map      = {64: 4, 128: 8, 256: 8}
                args.F_nhead   = nhead_map.get(args.F_hidden_dim, 8)
    except ImportError:
        pass

    # Derive warmup_lr from the base LR
    args.warmup_lr = max(args.lr * 0.1, 1e-5)
    return args

# ===============================================================
# Data loading
# ===============================================================
def load_TJU_data(args, small_sample=None):
    data = TJUdata(root=TJU_DATA_ROOT, args=args)
    train_list, test_list = [], []
    mod = [(5, 9), (4, 8), (5, 9)]
    
    if args.in_same_batch:
        batchs     = sorted(os.listdir(TJU_DATA_ROOT))
        batch_root = os.path.join(TJU_DATA_ROOT, batchs[args.batch])
        files      = sorted(os.listdir(batch_root))
        for i, f in enumerate(files):
            uid = i + 1
            if uid % 10 == mod[args.batch][0] or uid % 10 == mod[args.batch][1]:
                test_list.append(os.path.join(batch_root, f))
            else:
                train_list.append(os.path.join(batch_root, f))
        
        if small_sample is not None:
            train_list = train_list[:small_sample]
            
        train_loader = data.read_all(specific_path_list=train_list)
        test_loader  = data.read_all(specific_path_list=test_list)
    else:
        train_loader = data.read_one_batch(args.train_batch)
        test_loader  = data.read_one_batch(args.test_batch)
        
    return {
        'train': train_loader['train_2'],
        'valid': train_loader['valid_2'],
        'test':  test_loader['test_3'],
    }

# ===============================================================
# Device information
# ===============================================================
def print_device_info(prefix=""):
    print("=" * 50)
    print(f"{prefix}Device check:")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)} (index {torch.cuda.current_device()})")
    else:
        print("CUDA is not available; running on CPU")
    print("=" * 50)

# ===============================================================
# Single training run
# ===============================================================
def run_tju_experiment(args):
    dataloader = load_TJU_data(args)
    pinn = PINN(args)
    ret = pinn.Train(
        trainloader=dataloader['train'],
        validloader=dataloader['valid'],
        testloader=dataloader['test']
    )

    if isinstance(ret, tuple):
        best_valid_mse = float(ret[0])
        best_test_mse  = ret[1]
    elif isinstance(ret, (float, int)):
        best_valid_mse = float(ret)
        best_test_mse  = None
    else:
        raise RuntimeError("PINN.Train did not return a valid MSE.")
    return best_valid_mse, best_test_mse

# ===============================================================
# Standard mode: 3 batches x 10 repeated runs
# ===============================================================
def main():
    args = get_args()
    
    # Full-length validation, consistent with the NNI search
    args.epochs = 200
    args.early_stop = 50
    print_device_info()
    
    for batch in [0, 1, 2]:
        args.in_same_batch = True
        args.batch         = batch
        for e in range(10):
            # Increasing seed per run keeps the repeats independent and reproducible
            current_seed = 42 + e
            seed_everything(current_seed)
            
            print(f"Starting TJU batch={batch} run {e + 1}/10 (seed {current_seed})")
            args.save_folder = f'results/TJU results/{batch}-{batch}/Experiment{e + 1}'
            os.makedirs(args.save_folder, exist_ok=True)
            
            try:
                best_valid, best_test = run_tju_experiment(args)
                print(f"TJU batch={batch} run {e+1}/10 finished | best_valid={best_valid:.6e}, best_test={best_test}")
            except Exception as err:
                print(f"TJU batch={batch} run {e+1} failed: {err}")
                print(traceback.format_exc())
                continue

# ===============================================================
# Few-shot mode
# ===============================================================
def small_sample():
    args        = get_args()
    num_battery = 2
    batch       = 2
    print_device_info(prefix="TJU few-shot - ")
    
    for e in range(10):
        # Same dynamic seed
        current_seed = 42 + e
        seed_everything(current_seed)
        
        print(f"Starting TJU few-shot run (num_battery={num_battery}) {e + 1}/10 (seed {current_seed})")
        args.in_same_batch = True
        args.batch         = batch
        args.batch_size    = 128
        args.save_folder   = f'results/TJU results (small sample {num_battery})/{batch}-{batch}/Experiment{e + 1}'
        os.makedirs(args.save_folder, exist_ok=True)
        
        try:
            best_valid, best_test = run_tju_experiment(args)
            print(f"TJU few-shot run {e+1}/10 finished | best_valid={best_valid:.6e}, best_test={best_test}")
        except Exception as err:
            print(f"TJU few-shot run {e+1} failed: {err}")
            continue

# ===============================================================
# NNI trial mode: optimise over the three batches jointly
# ===============================================================
def main_nni_trial():
    if not _NNI_AVAILABLE:
        raise RuntimeError("nni is not installed; trial mode is unavailable")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    args = get_args()
    args.epochs        = 200
    args.early_stop    = 50
    args.save_folder   = None
    
    print_device_info(prefix=f"[NNI Trial {nni.get_trial_id()}] ")
    try:
        total_rmse = 0.0
        for b in [0, 1, 2]:
            args.in_same_batch = True
            args.batch         = b
            
            # Reset the global seed to 42 before each batch
            seed_everything(42)
            
            best_valid, best_test_mse = run_tju_experiment(args)
            batch_rmse = float(best_test_mse) ** 0.5
            print(f"[NNI Trial {nni.get_trial_id()}] Batch {b} test RMSE: {batch_rmse:.8f}")
            total_rmse += batch_rmse
            
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        avg_rmse = total_rmse / 3.0
        print(f"[NNI] Mean RMSE over 3 batches = {avg_rmse:.8f}")
        nni.report_final_result(avg_rmse)
    except Exception as err:
        print(f"[NNI] Trial failed: {err}")
        nni.report_final_result(1.0)

# ===============================================================
# Entry point
# ===============================================================
if __name__ == '__main__':
    if _NNI_AVAILABLE and nni.get_trial_id() != 'STANDALONE':
        main_nni_trial()
    else:
        main()
        # small_sample()