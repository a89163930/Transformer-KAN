import sys
# nni_search_hust.py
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
    "alpha":         {"_type": "loguniform", "_value": [0.10, 0.35]},
    "beta":          {"_type": "loguniform", "_value": [0.05, 0.25]},

    "lr":            {"_type": "loguniform", "_value": [2e-4, 6e-4]},
    "final_lr":      {"_type": "loguniform", "_value": [5e-7, 5e-6]},

    "warmup_epochs": {"_type": "choice",     "_value": [20, 30]},

    "dropout":       {"_type": "uniform",    "_value": [0.03, 0.10]},

    "hidden_dims":   {"_type": "choice",     "_value": [
        [64, 64, 64],
        [64, 64, 64, 64],
        [96, 96, 96],
    ]},

    "F_layers_num":  {"_type": "choice",     "_value": [3, 4]},
    "F_hidden_dim":  {"_type": "choice",     "_value": [128]},

    "batch_size":    {"_type": "choice",     "_value": [256, 512]},
}


experiment = Experiment('local')

experiment.config.experiment_name      = 'transformer_kan_HUST'



experiment.config.trial_command = f"{sys.executable} {os.path.join(PROJECT_ROOT, 'train', 'main_HUST.py')}"
experiment.config.trial_code_directory = '.'
experiment.config.search_space         = search_space

experiment.config.tuner.name = 'TPE'
experiment.config.tuner.class_args = {
    'optimize_mode':    'minimize',
    'seed':             42,
}

experiment.config.assessor.name = 'Medianstop'
experiment.config.assessor.class_args = {
    'optimize_mode': 'minimize',
    'start_step':    40,   # generous warm-up for the larger model
}

experiment.config.max_trial_number        = 80   # larger search space, so more trials
experiment.config.trial_concurrency       = 1
experiment.config.max_experiment_duration = '6d' # 200-epoch runs on a large model

# Fixed port
experiment.run(port=8093)
