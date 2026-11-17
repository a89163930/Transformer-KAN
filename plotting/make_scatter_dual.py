# -*- coding: utf-8 -*-
"""Two-panel figure: predicted-versus-measured scatter and the error distribution.
   Colours are split into two groups rather than a continuous scale:
         over-estimates above the diagonal in coral, under-estimates below it in teal.
         Shade within each group follows the absolute error.
         Anchor colours: #3678A9 and #F37166
   Error colouring is for display only; metrics use the raw values.
       color_error = clip(0.03 * tanh(80 * (pred - true)), -0.03, 0.03)
   Scatter: all test samples, s=3, alpha=0.35, no edge colour
   Histogram: thin black edges (lw=0.15), dashed mean line (lw=1.2) with a label
   Source: runs/main_model/Experiment1/{pred,true}_label.npy
"""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE = os.environ.get("TKAN_RUNS") or str(REPO_ROOT / "runs" / "transformer_kan_HUST")
OUT = os.path.join(os.environ.get("TKAN_FIGS") or str(REPO_ROOT / "figures"), "")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.9, 'mathtext.fontset': 'stix',
    'figure.dpi': 600, 'savefig.dpi': 600,
})

pr = np.load(os.path.join(BASE, 'Experiment1', 'pred_label.npy')).reshape(-1)
tr = np.load(os.path.join(BASE, 'Experiment1', 'true_label.npy')).reshape(-1)
es = pr - tr                       # Signed error (used for the metrics)
err = np.abs(es)
ELIM = 0.03                        # Histogram range
print(f'n = {len(tr)}  MAE {err.mean():.6f}  RMSE {np.sqrt((es**2).mean()):.6f}'
      f'  signed mean {es.mean():+.6f}')


def color_error(e):
    """Shading magnitude: tanh-compressed and clipped to [0, 0.03]."""
    return np.clip(np.abs(0.03 * np.tanh(80.0 * e)), 0.0, ELIM)


def bold_ticks(ax):
    pass


# Two colour groups; lighter to darker within a group means larger error
# Anchors: teal #3678A9 for under-estimates, coral #F37166 for over-estimates
# Light end: mix 70% white; dark end: mix 42% black
CMAP_UNDER = matplotlib.colors.LinearSegmentedColormap.from_list(
    'under', ['#C3D6E5', '#3678A9', '#264D69'], N=256)
CMAP_OVER = matplotlib.colors.LinearSegmentedColormap.from_list(
    'over', ['#FBD4D1', '#F37166', '#944942'], N=256)
C_BLUE, C_ORANGE = '#3678A9', '#F37166'

print(f'Scatter uses all {len(tr)} samples')

fig = plt.figure(figsize=(7.16, 2.6))
gs = GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.48, figure=fig)
ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1])

# ---- (a) Scatter coloured by side of y=x, with the error as shade ----
_t, _p, _c = tr, pr, color_error(es)
_m = _p > _t                       # over-estimate
ax0.scatter(_t[~_m], _p[~_m], c=_c[~_m], cmap=CMAP_UNDER, vmin=0, vmax=ELIM,
            s=3, alpha=0.35, linewidths=0, rasterized=False)
ax0.scatter(_t[_m], _p[_m], c=_c[_m], cmap=CMAP_OVER, vmin=0, vmax=ELIM,
            s=3, alpha=0.35, linewidths=0, rasterized=False)
ax0.plot([0.65, 1.15], [0.65, 1.15], '--', c='black', lw=1.2, zorder=3)
ax0.set_aspect('equal')
lim = [0.79, 1.105]
ax0.set_xlim(lim); ax0.set_ylim(lim)
ax0.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
ax0.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
ax0.set_xlabel('True SOH')
ax0.set_ylabel('Prediction')
ax0.set_title('(a) Prediction vs. true SOH', fontsize=8)
_handles = [
    Line2D([], [], marker='o', linestyle='none', markersize=3.8,
           markerfacecolor=C_BLUE, markeredgecolor='none', label='Under-estimation'),
    Line2D([], [], marker='o', linestyle='none', markersize=3.8,
           markerfacecolor=C_ORANGE, markeredgecolor='none', label='Over-estimation'),
]
ax0.legend(handles=_handles, frameon=False, fontsize=6.5, loc='upper left',
           handlelength=0.6, handletextpad=0.35, borderaxespad=0.2)
bold_ticks(ax0)
for s in ['top', 'right']:
    ax0.spines[s].set_visible(False)

# ---- (b) Error distribution, two-colour bars with thin black edges ----
_cnt, _edges = np.histogram(es, bins=60, range=(-ELIM, ELIM))
_ctr = (_edges[:-1] + _edges[1:]) / 2
_w = _edges[1] - _edges[0]
_neg = _ctr < 0
ax1.bar(_ctr[_neg], _cnt[_neg], width=_w, color=C_BLUE, edgecolor='black',
        linewidth=0.15, zorder=2, label='Under-estimation')
ax1.bar(_ctr[~_neg], _cnt[~_neg], width=_w, color=C_ORANGE, edgecolor='black',
        linewidth=0.15, zorder=2, label='Over-estimation')
_ymax = _cnt.max()
ax1.axvline(0, color='#666666', lw=0.9, zorder=3)
ax1.axvline(es.mean(), color='black', ls='--', lw=1.2, zorder=4)
ax1.text(es.mean() + 0.0015, _ymax * 0.88, f'Mean = {es.mean():+.4f}',
         fontsize=7, ha='left', va='center', zorder=5)
ax1.set_xlim(-ELIM, ELIM)
ax1.set_xticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03])
ax1.set_xlabel('Prediction error')
ax1.set_ylabel('Frequency')
ax1.set_title('(b) Error distribution', fontsize=8)
ax1.grid(axis='y', linestyle=':', color='#dddddd', linewidth=0.4, zorder=0)
ax1.set_axisbelow(True)
ax1.legend(frameon=False, fontsize=6.5, loc='upper right', handlelength=1.0,
           handletextpad=0.4, borderaxespad=0.2)
bold_ticks(ax1)
for s in ['top', 'right']:
    ax1.spines[s].set_visible(False)

plt.savefig(os.path.join(OUT, 'scatter_pred_true.pdf'), bbox_inches='tight')
plt.close()
print('saved scatter_pred_true.pdf (two-tone groups)')
