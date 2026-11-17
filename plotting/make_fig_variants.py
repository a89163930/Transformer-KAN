# -*- coding: utf-8 -*-
"""Candidate layouts:
 A. Scatter panels, one per group of test cells, coloured by error
 B. Trajectory panel: multi-cell overlay with markers (layout follows Fig. 2 of Wang F. et al.)
 C. Combined panel: scatter on top, trajectories below
"""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE = os.environ.get("TKAN_RUNS") or str(REPO_ROOT / "runs" / "transformer_kan_HUST")
OUT = os.path.join(os.environ.get("TKAN_FIGS") or str(REPO_ROOT / "figures"), "")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.5, 'axes.linewidth': 0.8, 'mathtext.fontset': 'stix',
    'figure.dpi': 300,
})

ERRCOL = ['#74AED4', '#7BDFF2', '#FBDD85', '#F46F43', '#CF3D3E']
err_cmap = plt.cm.colors.LinearSegmentedColormap.from_list('err', ERRCOL, N=256)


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
    parts = lines[3][1:-2].replace('data/HUST data/', '').replace('.csv', '').replace("'", '').split(', ')
    return [p.split('/')[-1] for p in parts]


pr, tr = load(1)
segs = segments(tr)
bids = battery_ids()

# ============================================================
# A. Scatter panels grouped by cell index, 2 rows by 5 columns
# ============================================================
groups = {}
for i, bid in enumerate(bids):
    g = bid.split('-')[0]
    groups.setdefault(g, []).append(i)
order_g = sorted(groups.keys(), key=lambda s: int(s))
print('A: groups', len(order_g), order_g)

fig, axes = plt.subplots(2, 5, figsize=(7.16, 3.4), sharex=True, sharey=True)
last = None
for k, g in enumerate(order_g):
    ax = axes[k // 5, k % 5]
    idxs = groups[g]
    tr_g = np.concatenate([tr[segs[i][0]:segs[i][1]] for i in idxs])
    pr_g = np.concatenate([pr[segs[i][0]:segs[i][1]] for i in idxs])
    last = ax.scatter(tr_g, pr_g, c=np.abs(pr_g - tr_g), cmap=err_cmap, s=1.2,
                      vmin=0, vmax=0.1, linewidths=0, rasterized=True)
    ax.plot([0.65, 1.15], [0.65, 1.15], '--', c='#ff4d4e', lw=0.7)
    ax.set_xlim([0.79, 1.105]); ax.set_ylim([0.79, 1.105])
    ax.set_aspect('equal')
    ax.set_title(f'Battery {g}-*', fontsize=7)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    if k // 5 == 1:
        ax.set_xlabel('True SOH', fontsize=7)
    if k % 5 == 0:
        ax.set_ylabel('Prediction', fontsize=7)
cb = fig.colorbar(last, ax=axes, fraction=0.02, pad=0.015, ticks=[0, 0.05, 0.1])
cb.set_label('Absolute error', fontsize=7)
cb.ax.tick_params(labelsize=6)
plt.savefig(os.path.join(OUT, 'variantA_scatter_grid.pdf'), bbox_inches='tight')
plt.close()
print('saved variantA_scatter_grid.pdf')

# ============================================================
# B. Trajectories: multiple cells overlaid with markers
# ============================================================
pick = [0, 4, 9, 14, 19]
cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']
fig, ax = plt.subplots(figsize=(7.16, 2.8))
for c, si in zip(cols, pick):
    a, b = segs[si]
    t = np.arange(b - a)
    ax.plot(t, tr[a:b], color=c, lw=1.0, marker='o', markersize=1.6,
            markevery=80, markeredgewidth=0, label=f'{bids[si]} (measured)')
    ax.plot(t, pr[a:b], color=c, lw=0.9, ls='--', alpha=0.85,
            label=f'{bids[si]} (estimated)')
ax.set_xlabel('Cycle'); ax.set_ylabel('SOH')
ax.set_ylim([0.78, 1.13])
ax.grid(linestyle=':', color='#dddddd', linewidth=0.4)
ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=5, fontsize=6, loc='upper right',
          handlelength=2.0, columnspacing=1.0)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'variantB_traj_overlay.pdf'), bbox_inches='tight')
plt.close()
print('saved variantB_traj_overlay.pdf')

# ============================================================
# C. Combined panel: scatter on top, four trajectories below
# ============================================================
fig = plt.figure(figsize=(7.16, 4.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.32)

ax0 = fig.add_subplot(gs[0, 0:2])
sc = ax0.scatter(tr, pr, c=np.abs(pr - tr), cmap=err_cmap, s=1.6,
                 vmin=0, vmax=0.1, linewidths=0, rasterized=True)
ax0.plot([0.65, 1.15], [0.65, 1.15], '--', c='#ff4d4e', lw=0.9)
ax0.set_aspect('equal')
ax0.set_xlim([0.79, 1.105]); ax0.set_ylim([0.79, 1.105])
ax0.set_xlabel('True SOH', fontsize=7.5); ax0.set_ylabel('Prediction', fontsize=7.5)
ax0.set_title('(a) Prediction vs. measured SOH', fontsize=8)
for s in ['top', 'right']:
    ax0.spines[s].set_visible(False)
cb = fig.colorbar(sc, ax=ax0, fraction=0.046, pad=0.03, ticks=[0, 0.05, 0.1])
cb.set_label('Abs. error', fontsize=7)
cb.ax.tick_params(labelsize=6)

# Bottom right: 2x2 trajectories
sub = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
for ax, si in zip(sub, [0, 9]):
    a, b = segs[si]
    t = np.arange(b - a)
    ax.plot(t, tr[a:b], color='#333333', lw=1.0, label='Measured')
    ax.plot(t, pr[a:b], color='#1f77b4', lw=1.0, ls='--', label='Estimated')
    ax.set_title(f'Battery {bids[si]}', fontsize=7)
    ax.set_xlabel('Cycle', fontsize=7); ax.set_ylabel('SOH', fontsize=7)
    ax.grid(linestyle=':', color='#dddddd', linewidth=0.4); ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
ax.set_title('(b) Degradation trajectories', fontsize=8)
sub[1].legend(frameon=False, fontsize=6, loc='lower left')

# Right: all cell trajectories, thin overlaid lines
axw = fig.add_subplot(gs[0:2, 2:4])
for i, si in enumerate(range(20)):
    a, b = segs[si]
    t = np.linspace(0, 1, b - a)
    axw.plot(t, tr[a:b], color='#1f77b4', lw=0.5, alpha=0.55,
             label='Measured' if i == 0 else None)
    axw.plot(t, pr[a:b], color='#d62728', lw=0.5, alpha=0.45,
             label='Estimated' if i == 0 else None)
axw.set_title('(c) All 20 test batteries (normalized cycle)', fontsize=8)
axw.set_xlabel('Normalized cycle', fontsize=7.5); axw.set_ylabel('SOH', fontsize=7.5)
axw.legend(frameon=False, fontsize=6.5, loc='lower left')
axw.grid(linestyle=':', color='#dddddd', linewidth=0.4); axw.set_axisbelow(True)
for s in ['top', 'right']:
    axw.spines[s].set_visible(False)

plt.savefig(os.path.join(OUT, 'variantC_combined.pdf'), bbox_inches='tight')
plt.close()
print('saved variantC_combined.pdf')
