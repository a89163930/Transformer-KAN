# -*- coding: utf-8 -*-
"""Measured HUST degradation trajectories, shown as a population of cells.
All cells are drawn as thin grey lines; eight representative cells are highlighted in colour.
"""
import os
from pathlib import Path
import glob
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA = os.environ.get("TKAN_DATA") or str(REPO_ROOT / "data" / "HUST data")
OUT = os.path.join(os.environ.get("TKAN_FIGS") or str(REPO_ROOT / "figures"), "")
os.makedirs(OUT, exist_ok=True)
NOMINAL = 1.1

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.8, 'mathtext.fontset': 'stix',
    'figure.dpi': 300,
})

curves = []
for f in sorted(glob.glob(os.path.join(DATA, '*.csv'))):
    df = pd.read_csv(f)
    soh = df['capacity'].values.astype(float) / NOMINAL
    below = np.where(soh <= 0.8)[0]
    eol = int(below[0]) if len(below) else len(soh)
    curves.append((os.path.basename(f)[:-4], soh, eol))

# Sort by end of life and pick eight evenly spaced representatives
curves_sorted = sorted(curves, key=lambda x: x[2])
n_pick = 8
idx = np.linspace(0, len(curves_sorted) - 1, n_pick).round().astype(int)
picks = [curves_sorted[i] for i in idx]
pick_names = {c[0] for c in picks}
print('Representative cells:', [(c[0], c[2]) for c in picks])

fig, ax = plt.subplots(figsize=(3.7, 2.8))
# Background: all cells
for name, soh, eol in curves:
    if name in pick_names:
        continue
    ax.plot(np.arange(len(soh)), soh, color='#C9D6E4', lw=0.5, alpha=0.75, zorder=1)

# Foreground: the eight representatives
# Palette: orange, blue and magenta, ordered by hue so neighbours stay distinct
colors = ['#F29332', '#6BAAD2', '#E89194', '#0B72B2', '#F7C98F', '#8F9ECB', '#D9676E', '#9FD5F2']
handles = []
for k, (name, soh, eol) in enumerate(picks):
    ln, = ax.plot(np.arange(len(soh)), soh, color=colors[k % 10], lw=1.0, zorder=3)
    handles.append(ln)

ax.axhline(0.8, color='#333333', lw=0.9, ls='--', zorder=2)
handles.append(Line2D([0], [0], color='#C9D6E4', lw=0.8))
labels = [c[0] for c in picks] + [f'All {len(curves)} cells']

ax.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.0, 1.0),
          frameon=False, ncol=3, fontsize=6.5,
          handlelength=1.4, columnspacing=0.8, handletextpad=0.4, labelspacing=0.3)

ax.set_xlabel('Cycle'); ax.set_ylabel('SOH')
ax.set_xlim([0, 1600]); ax.set_ylim([0.76, 1.16])
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'hust_degradation.pdf'), bbox_inches='tight')
plt.close()
print('saved hust_degradation.pdf (multi-cell, 8 highlighted)')
