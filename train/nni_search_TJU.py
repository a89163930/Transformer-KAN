import sys
# nni_search_tju.py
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
    "alpha":           {"_type": "loguniform", "_value": [0.04, 0.12]},
    "beta":            {"_type": "loguniform", "_value": [0.04, 0.15]},

    "lr":              {"_type": "loguniform", "_value": [1e-4, 1e-3]},
    "final_lr":        {"_type": "loguniform", "_value": [2e-6, 6e-6]},
    "warmup_epochs":   {"_type": "choice",     "_value": [15, 20, 30]},
    "dropout":         {"_type": "loguniform", "_value": [0.01, 0.07]},

    "hidden_dims":     {"_type": "choice",     "_value": [
        [64, 64, 64],
        [32, 32, 32],
    ]},
    "grid_size":       {"_type": "choice",     "_value": [8, 10]},

    "F_layers_num":    {"_type": "choice",     "_value": [4]},
    "F_hidden_dim":    {"_type": "choice",     "_value": [128]},

    "batch_size":      {"_type": "choice",     "_value": [256]},

    "grid_error_high": {"_type": "choice",     "_value": [0.01]},
    "grid_error_low":  {"_type": "choice",     "_value": [0.0005]},
}





experiment = Experiment('local')
experiment.config.experiment_name       = 'kan_core_TJU_stage1'
experiment.config.trial_command = f"{sys.executable} {os.path.join(PROJECT_ROOT, 'train', 'main_TJU.py')}"
experiment.config.trial_code_directory  = '.'
experiment.config.search_space          = search_space

experiment.config.tuner.name = 'TPE'
experiment.config.tuner.class_args = {
    'optimize_mode': 'minimize',
    'seed':          42,
}

# experiment.config.assessor.name = 'Medianstop'
# experiment.config.assessor.class_args = {
#     'optimize_mode': 'minimize',
#     'start_step':    30,
# }

experiment.config.max_trial_number        = 100
experiment.config.trial_concurrency       = 1
experiment.config.max_experiment_duration = '7d'

experiment.run(port=8091)