import os
from pathlib import Path
# -*- coding: utf-8 -*-
"""Ablation effect sizes and parameter efficiency, in the journal figure style."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.3,
    'mathtext.fontset': 'stix',
    'figure.dpi': 300,
})

OUT = os.path.join(os.environ.get("TKAN_FIGS") or str(REPO_ROOT / "figures"), "")
os.makedirs(OUT, exist_ok=True)

# ============================================================
# Ablation effect size: RMSE increase, log scale
# ============================================================
fig, ax = plt.subplots(figsize=(3.5, 2.6))

factors = ['Encoder\n(Transformer\n$\\rightarrow$ iTransformer)',
           'Coupling\n(h$_{feat}$\nremoved)',
           'Dynamics\n(KAN $\\rightarrow$\nMLP)']
effects = [0.000922, 0.000019, 0.000007]   # RMSE increment
colors = ['#1a1a1a', '#8a8a8a', '#c4c4c4']

bars = ax.bar(range(3), effects, color=colors, width=0.58,
              edgecolor='black', linewidth=0.6)
ax.set_yscale('log')
ax.set_ylim(2e-6, 4e-3)
ax.set_yticks([1e-5, 1e-4, 1e-3])
ax.set_ylabel('RMSE increment')
ax.set_xticks(range(3))
ax.set_xticklabels(factors)

for b, e in zip(bars, effects):
    ax.text(b.get_x() + b.get_width()/2, e*1.7,
            f'{e*1e3:.3f}', ha='center', va='bottom', fontsize=7.5)
ax.text(0.98, 0.95, r'$\times 10^{-3}$', transform=ax.transAxes,
        ha='right', va='top', fontsize=7.5)

ax.set_title('Ablation effect size on HUST', fontsize=9)
plt.tight_layout()
plt.savefig(OUT + 'ablation_effect.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# Parameter efficiency: RMSE against parameter count, log x-axis
# ============================================================
fig, ax = plt.subplots(figsize=(3.5, 2.6))

kan_params = [242000, 94000, 41000]
kan_rmse   = [0.006180, 0.006150, 0.006183]
mlp_params = [19000]
mlp_rmse   = [0.006199]

ax.plot(kan_params, kan_rmse, 'o-', color='black', markersize=5,
        label='KAN', linewidth=1.3, zorder=3)
ax.plot(mlp_params, mlp_rmse, 's', color='#8a8a8a', markersize=7,
        label='MLP', markeredgecolor='black', markeredgewidth=0.6, zorder=3)

ax.set_xscale('log')
ax.set_xlabel('Number of parameters (log scale)')
ax.set_ylabel('RMSE')
ax.set_ylim(0.00608, 0.00626)
ax.set_yticks([0.00610, 0.00615, 0.00620, 0.00625])
ax.legend(frameon=False, loc='lower left')

for x, y, w in zip(kan_params, kan_rmse, [64, 32, 16]):
    ax.annotate(f'[{w}, {w}, {w}]', (x, y), textcoords='offset points',
                xytext=(6, -12), fontsize=7)
ax.annotate('[64, 64, 64]', (mlp_params[0], mlp_rmse[0]),
            textcoords='offset points', xytext=(8, 6), fontsize=7)

ax.set_title('Parameter efficiency on HUST', fontsize=9)
plt.tight_layout()
plt.savefig(OUT + 'param_efficiency.pdf', bbox_inches='tight')
plt.close()

print('saved: ablation_effect.pdf, param_efficiency.pdf')
