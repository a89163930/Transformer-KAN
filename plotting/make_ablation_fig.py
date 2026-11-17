import os
from pathlib import Path
# -*- coding: utf-8 -*-
"""Ablation effect sizes: increase in test RMSE when a component is removed."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

OUT = os.path.join(os.environ.get("TKAN_FIGS") or str(REPO_ROOT / "figures"), "")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.8, 'mathtext.fontset': 'stix',
    'figure.dpi': 300,
})

REF = 0.006180
# RMSE increase relative to the full model
items = [
    # Palette 04; the encoder has the largest effect, so it gets #EF7F10
    ('Encoder\n(Transf. \u2192 iTransf.)', 0.000922, '#EF7F10'),
    ('Physics\n(\u2212 PDE, \u2212 mono)', 0.000032, '#66A4D4'),
    ('Dynamics\n(KAN \u2192 MLP)',          0.000023, '#6AD095'),
    ('Coupling\n(\u2212 h-feat)',           0.000019, '#E8D623'),
]
labs = [x[0] for x in items]
vals = np.array([x[1] for x in items])
cols = [x[2] for x in items]

order = np.argsort(-vals)
labs = [labs[i] for i in order]
vals = vals[order]
cols = [cols[i] for i in order]

fig, ax = plt.subplots(figsize=(3.5, 2.5))
x = np.arange(len(labs))
bars = ax.bar(x, vals, color=cols, width=0.6, edgecolor='black', linewidth=0.6)
ax.set_yscale('log')
ax.set_ylim(5e-6, 4e-3)
ax.set_yticks([1e-5, 1e-4, 1e-3])
ax.set_ylabel('RMSE increment')
ax.set_xticks(x)
ax.set_xticklabels(labs)

for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.5,
            f'{v*1e3:.3f}', ha='center', va='bottom', fontsize=7)
ax.text(0.98, 0.95, r'$\times 10^{-3}$', transform=ax.transAxes,
        ha='right', va='top', fontsize=7)

for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(axis='y', linestyle=':', color='#dddddd', linewidth=0.4)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(OUT + 'ablation_effect.pdf', bbox_inches='tight')
plt.close()
print('saved ablation_effect.pdf')
print('Increase:', dict(zip(labs, np.round(vals, 6))))
print(f'Encoder effect is {vals[0]/vals[1]:.0f}x the next largest')
