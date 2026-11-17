import os
from pathlib import Path

# -*- coding: utf-8 -*-
"""Box plots of MAE across the three datasets.
HUST and MIT: {method_dir}/*results.xlsx, battery_mean_0/MAE over 10 runs
TJU: {method_dir}/Ours-TJU_results.xlsx, battery_mean_0/1/2/MAE over 3 batches x 10 runs
Style: tab10 palette with a full frame
"""
import openpyxl, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

BASE = os.environ.get("TKAN_RUNS") or str(REPO_ROOT / "runs")
ORDER = ["Transformer-KAN","iTransformer","MLP-PINN","Transformer","CNN","MLP","LSTM"]
SHORT = {"Transformer-KAN":"T-KAN","iTransformer":"iTransf.","CNN":"CNN","Transformer":"Transf.",
         "MLP-PINN":"M-PINN","MLP":"MLP","LSTM":"LSTM"}
color_map = {"Transformer-KAN":"#1f77b4","iTransformer":"#ff7f0e","CNN":"#2ca02c",
             "Transformer":"#9467bd","MLP-PINN":"#8c564b","MLP":"#e377c2","LSTM":"#7f7f7f"}
CFG = {
 "HUST": {"MLP":"HUST_sota/mlp_baseline","CNN":"HUST_sota/cnn_baseline","LSTM":"HUST_sota/lstm_baseline",
   "Transformer":"supplementary/HUST/transformer_baseline","iTransformer":"supplementary/HUST/itransformer_baseline",
   "MLP-PINN":"supplementary/HUST/mlp_pinn_wangf","Transformer-KAN":"HUST_ablation/transformer_kan"},
 "MIT": {"MLP":"MIT_sota/mlp_baseline","CNN":"MIT_sota/cnn_baseline","LSTM":"MIT_sota/lstm_baseline",
   "Transformer":"supplementary/MIT/transformer_baseline","iTransformer":"supplementary/MIT/itransformer_baseline",
   "MLP-PINN":"supplementary/MIT/mlp_pinn_wangf","Transformer-KAN":"MIT_ablation/transformer_kan"},
 "TJU": {"MLP":"TJU_sota/mlp_baseline","CNN":"TJU_sota/cnn_baseline","LSTM":"TJU_sota/lstm_baseline",
   "Transformer":"TJU_sota/transformer_baseline","iTransformer":"supplementary/TJU/itransformer_baseline",
   "MLP-PINN":"supplementary/TJU/mlp_pinn_wangf","Transformer-KAN":"TJU_ablation/transformer_kan"},
}
def find_xlsx(rel):
    root = os.path.join(BASE, rel)
    for dp,dn,fn in os.walk(root):
        for f in fn:
            if f.endswith(".xlsx") and "result" in f.lower(): return os.path.join(dp,f)
    return None
def mae_col(o):
    hh = [o.cell(1,c).value for c in range(1,10)]
    idx = {str(v).strip():i+1 for i,v in enumerate(hh) if v}
    return idx.get("MAE")
def read_mae(ds, rel):
    p = find_xlsx(rel)
    if not p: return []
    wb = openpyxl.load_workbook(p, data_only=True)
    if ds == "TJU":
        vals = []
        for bi in (0,1,2):
            sh = f"battery_mean_{bi}"
            if sh not in wb.sheetnames: continue
            o = wb[sh]; k = mae_col(o)
            if k: vals += [o.cell(r,k).value for r in range(2,12)]
        return [v for v in vals if isinstance(v,(int,float))]
    sh = "battery_mean_0" if "battery_mean_0" in wb.sheetnames else next(s for s in wb.sheetnames if s.startswith("battery_mean"))
    o = wb[sh]; k = mae_col(o)
    return [o.cell(r,k).value for r in range(2,12)] if k else []

DATA = {}
for ds, meths in CFG.items():
    DATA[ds] = {m: read_mae(ds, rel) for m, rel in meths.items()}
    got = {m: len(DATA[ds][m]) for m in ORDER}
    print(f"{ds}: " + " | ".join(f"{SHORT[m]} {got[m]}v" for m in ORDER))
    if any(v == 0 for v in got.values()):
        raise SystemExit(f"!! {ds}: no data for {got}")

plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
   "font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
   "mathtext.fontset":"stix","figure.dpi":300})

fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.6))
for ax, ds in zip(axes, ["HUST","MIT","TJU"]):
    _tag = "(a)" if ds=="HUST" else ("(b)" if ds=="MIT" else "(c)")
    vals = [DATA[ds][m] for m in ORDER]
    bp = ax.boxplot(vals, tick_labels=[SHORT[m] for m in ORDER], widths=0.62, patch_artist=True,
                    showfliers=False, medianprops=dict(linewidth=0),
                    boxprops=dict(edgecolor="black", linewidth=0.6),
                    whiskerprops=dict(color="black", linewidth=0.6),
                    capprops=dict(color="black", linewidth=0.6))
    for p,m in zip(bp["boxes"], ORDER):
        p.set_facecolor(color_map[m]); p.set_edgecolor("black"); p.set_linewidth(0.6)
    ax.set_title(f"{_tag} {ds}", fontsize=8); ax.set_ylabel("MAE", fontsize=8)
    ax.grid(axis="y", linestyle=":", color="#dddddd", linewidth=0.4); ax.set_axisbelow(True)
    for s in ["top","right","bottom","left"]:
        ax.spines[s].set_visible(True); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(axis="x", labelsize=7)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
plt.tight_layout(h_pad=1.2, w_pad=1.0)
plt.savefig(os.path.join(OUT, "error_boxplot_all_F.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(OUT, "_box_v10.pdf"), bbox_inches="tight")
plt.close()
print("\nOK: error_boxplot_all_F.pdf / _box_v10.pdf")
for ds in ["HUST","MIT","TJU"]:
    print(f"== {ds}")
    for m in ORDER:
        v = np.array(DATA[ds][m]); print(f"  {m:16s} n={len(v):2d} mean {v.mean():.6f} median {np.median(v):.6f}")
