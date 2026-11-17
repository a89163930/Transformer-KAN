# -*- coding: utf-8 -*-
"""Overlay of the ten repeated runs.
 D1. One test cell: ten predicted curves, their mean, and the measured curve
 D2. Five test cells: measured curve and mean +/- std band
"""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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


def load(exp, kind):
    return np.load(os.path.join(BASE, f'Experiment{exp}', f'{kind}_label.npy')).reshape(-1)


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


tr = load(1, 'true')
P = np.vstack([load(e, 'pred') for e in range(1, 11)])   # 10 x N
Pmean = P.mean(axis=0)
Pstd = P.std(axis=0, ddof=1)
segs = segments(tr)
bids = battery_ids()

# ---- D1: ten runs on a single cell ----
si = 9                       # cell 4-8
a, b = segs[si]
t = np.arange(b - a)
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for e in range(10):
    ax.plot(t, P[e][a:b], color='#74AED4', lw=0.45, alpha=0.55,
            label='10 individual runs' if e == 0 else None)
ax.plot(t, Pmean[a:b], color='#1f77b4', lw=1.3, label='Mean of 10 runs')
ax.plot(t, tr[a:b], color='#333333', lw=1.1, ls='--', label='Measured')
ax.set_xlabel('Cycle'); ax.set_ylabel('SOH')
ax.set_title(f'Battery {bids[si]}', fontsize=8)
ax.grid(linestyle=':', color='#dddddd', linewidth=0.4)
ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc='lower left', fontsize=6.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'variantD1_single_10runs.pdf'), bbox_inches='tight')
plt.close()
print('saved variantD1_single_10runs.pdf')

# ---- D2: five cells, mean +/- std band ----
pick = [0, 4, 9, 14, 19]
cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']
fig, ax = plt.subplots(figsize=(7.16, 2.9))
for c, si in zip(cols, pick):
    a, b = segs[si]
    t = np.arange(b - a)
    m, s = Pmean[a:b], Pstd[a:b]
    ax.plot(t, tr[a:b], color='#333333', lw=0.9, ls='--', alpha=0.9,
            label='Measured' if si == pick[0] else None)
    ax.plot(t, m, color=c, lw=1.0, label=f'Battery {bids[si]}')
    ax.fill_between(t, m - s, m + s, color=c, alpha=0.25, linewidth=0)
ax.set_xlabel('Cycle'); ax.set_ylabel('SOH')
ax.set_ylim([0.78, 1.13])
ax.grid(linestyle=':', color='#dddddd', linewidth=0.4)
ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
handles = [Line2D([0], [0], color='#333333', lw=0.9, ls='--')] + \
          [Line2D([0], [0], color=c, lw=1.0) for c in cols]
labels = ['Measured'] + [f'Battery {bids[i]}' for i in pick]
ax.legend(handles, labels, frameon=False, ncol=6, fontsize=6, loc='upper right',
          handlelength=1.8, columnspacing=0.9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'variantD2_multi_10runs_band.pdf'), bbox_inches='tight')
plt.close()
print('saved variantD2_multi_10runs_band.pdf')

# Statistics
print()
print(f'Mean per-point std = {Pstd.mean():.6f} (SOH spans ~0.30) -> {Pstd.mean()/0.30*100:.2f}% relative spread')
