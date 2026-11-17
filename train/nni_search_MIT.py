import sys
# nni_search_mit.py
# Run with: python nni_search_MIT.py
# Progress: open http://localhost:8095 in a browser

import os
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
from nni.experiment import Experiment

# Hyperparameter search with NNI. Every entry below is part of the search
# space reported with the released model.

# --- make the repository root importable so `Model.*` and `dataloader.*` resolve ---
import sys as _sys, os as _os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


search_space = {
    "alpha":           {"_type": "loguniform", "_value": [0.01, 0.50]},
    "beta":            {"_type": "loguniform", "_value": [0.05, 0.50]},

    "lr":              {"_type": "loguniform", "_value": [1e-4, 1e-3]},
    "final_lr":        {"_type": "loguniform", "_value": [1e-6, 1e-5]},
    "warmup_epochs":   {"_type": "choice",     "_value": [15, 20, 30]},
    "dropout":         {"_type": "uniform",    "_value": [0.05, 0.15]},

    "hidden_dims":     {"_type": "choice",     "_value": [
        [64, 64, 64],      # reference capacity
        [128, 128],        # wide and shallow, aids gradient flow
        [128, 64, 32],     # funnel shape, moderate parameter count
        [128, 128, 64]
    ]},
    "grid_size":       {"_type": "choice",     "_value": [8, 10, 12]},

    "F_layers_num":    {"_type": "choice",     "_value": [3, 4, 5]},
    "F_hidden_dim":    {"_type": "choice",     "_value": [128, 256]},

    "batch_size":      {"_type": "choice",     "_value": [64, 128, 256, 512]},

    "grid_error_high": {"_type": "loguniform", "_value": [8e-3, 2e-2]},
    "grid_error_low":  {"_type": "loguniform", "_value": [2e-4, 8e-4]},
}

experiment = Experiment('local')
experiment.config.experiment_name      = 'transformer_kan_MIT'
experiment.config.trial_command = f"{sys.executable} {os.path.join(PROJECT_ROOT, 'train', 'main_MIT.py')}"
experiment.config.trial_code_directory = '.'
experiment.config.search_space         = search_space

experiment.config.tuner.name = 'TPE'
experiment.config.tuner.class_args = {
    'optimize_mode': 'minimize',   # minimise the test RMSE
    'seed':          42,
}

experiment.config.assessor.name = 'Medianstop'
experiment.config.assessor.class_args = {
    'optimize_mode': 'minimize',
    'start_step':    40,  # Must exceed the largest warmup_epochs
}

experiment.config.max_trial_number        = 80
experiment.config.trial_concurrency       = 1
experiment.config.max_experiment_duration = '6d' # 200-epoch runs on a large model

experiment.run(port=8095)
