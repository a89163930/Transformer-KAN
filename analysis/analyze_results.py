import numpy as np
import os

# Print the results directory layout
print("Results directory layout:")
for root, dirs, files in os.walk('revise_results/MIT results'):
    level = root.replace('revise_results/MIT results', '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    subindent = ' ' * 2 * (level + 1)
    for file in files:
        print(f'{subindent}{file}')

# Inspect one experiment
exp_path = 'revise_results/MIT results/Experiment1'
if os.path.exists(exp_path):
    print(f"\nFiles in Experiment1:")
    for file in os.listdir(exp_path):
        print(f"  {file}")
        
    # Load the prediction and target arrays
    try:
        pred = np.load(os.path.join(exp_path, 'pred_label.npy'))
        true = np.load(os.path.join(exp_path, 'true_label.npy'))
        print(f"\nPrediction shape: {pred.shape}")
        print(f"Target shape: {true.shape}")
        print(f"First five predictions: {pred.flatten()[:5]}")
        print(f"First five targets: {true.flatten()[:5]}")
    except Exception as e:
        print(f"Could not load the label files: {e}")
else:
    print("Experiment directory not found")

# Inspect the log file
log_path = os.path.join(exp_path, 'logging.txt')
if os.path.exists(log_path):
    print(f"\nLog contents:")
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for i, line in enumerate(lines[:20]):  # First 20 lines only
            print(f"  {i+1}: {line.strip()}")
        if len(lines) > 20:
            print(f"  ... ({len(lines)-20} more lines)")
else:
    print("Log file not found")
