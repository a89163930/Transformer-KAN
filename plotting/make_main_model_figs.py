# -*- coding: utf-8 -*-
"""Figures for the main model: prediction scatter and degradation trajectories."""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE = os.environ.get("TKAN_RUNS") or str(REPO_ROOT / "runs" / "transformer_kan_HUST")
OUT = os.path.join(os.environ.get("TKAN_FIGS") or str(REPO_ROOT / "figures"), "")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.8, 'mathtext.fontset': 'stix',
    'figure.dpi': 300,
})


def load(exp=1):
    pr = np.load(os.path.join(BASE, f'Experiment{exp}', 'pred_label.npy')).reshape(-1)
    tr = np.load(os.path.join(BASE, f'Experiment{exp}', 'true_label.npy')).reshape(-1)
    return pr, tr


def segments(true):
    diff = np.diff(true)
    sp = np.where(diff > 0.1)[0]
    idx = np.concatenate(([0], sp + 1, [len(true)]))
    return [(idx[i], idx[i + 1]) for i in range(len(idx) - 1)]


def battery_ids():
    with open(os.path.join(BASE, 'Experiment1', 'logging.txt')) as f:
        lines = f.readlines()
    line = lines[3][1:-2]
    parts = line.replace('data/HUST data/', '').replace('.csv', '').replace("'", '').split(', ')
    return [p.split('/')[-1] for p in parts]


pr, tr = load(1)
segs = segments(tr)
bids = battery_ids()
print('Number of cell IDs:', len(bids), bids[:6], '...')

# ---- Figure 1: predicted vs. true scatter, coloured by error direction; layout follows Fig. 4a of Wang F. et al. ----
fig, ax = plt.subplots(figsize=(3.6, 3.2))
err = np.abs(pr - tr)
cmap = plt.cm.colors.LinearSegmentedColormap.from_list(
    'err', ['#74AED4', '#7BDFF2', '#FBDD85', '#F46F43', '#CF3D3E'], N=256)
sc = ax.scatter(tr, pr, c=err, cmap=cmap, s=2.5, alpha=0.75,
                vmin=0, vmax=0.1, linewidths=0, rasterized=True)
ax.plot([0.65, 1.15], [0.65, 1.15], '--', c='#ff4d4e', lw=1.0)
ax.set_aspect('equal')
lim = [0.79, 1.105]
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
ax.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
ax.set_xlabel('True SOH'); ax.set_ylabel('Prediction')
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, ticks=[0, 0.02, 0.04, 0.06, 0.08, 0.1])
cb.set_label('Absolute error', fontsize=7)
cb.ax.tick_params(labelsize=6.5)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'scatter_pred_true.pdf'), bbox_inches='tight')
plt.close()
print('saved scatter_pred_true.pdf')

# ---- Degradation trajectories for four representative cells ----
pick = [0, 4, 9, 19]           # indices
fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.2))
for ax, si in zip(axes.ravel(), pick):
    a, b = segs[si]
    t = np.arange(b - a)
    ax.plot(t, tr[a:b], color='#333333', lw=1.0, label='Measured')
    ax.plot(t, pr[a:b], color='#1f77b4', lw=1.0, label='Estimated')
    nm = bids[si] if si < len(bids) else f'#{si+1}'
    ax.set_title(f'Battery {nm}', fontsize=8)
    ax.set_xlabel('Cycle')
    ax.set_ylabel('SOH')
    ax.grid(linestyle=':', color='#dddddd', linewidth=0.4)
    ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc='best', fontsize=6.5, handlelength=1.8,
              handletextpad=0.5)
plt.tight_layout(h_pad=1.1, w_pad=0.9)
plt.savefig(os.path.join(OUT, 'degradation_trajectory.pdf'), bbox_inches='tight')
plt.close()
print('saved degradation_trajectory.pdf')
