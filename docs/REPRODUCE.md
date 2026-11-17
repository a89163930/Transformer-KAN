# Reproduction guide

Everything reported in the paper can be regenerated from this repository. The
datasets ship with the code, so no download step is required.

---

## 1. Environment

```bash
pip install -r requirements.txt
```

Verified with:

| Package | Version |
|---|---|
| Python | 3.11 |
| torch | 2.9.1 + cu126 |
| numpy | 1.26.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.7 |
| tqdm | 4.67.1 |
| openpyxl | 3.1.5 |
| efficient-kan | 0.1.0 |

A CUDA GPU is strongly recommended. A single HUST run takes roughly 20 minutes on a
modern GPU and considerably longer on CPU.

---

## 2. Data

Already in `data/`. Expected layout:

```
data/
├── HUST data/            77 CSV files, {group}-{cell}.csv
├── TJU data/
│   ├── Dataset_1_NCA_battery/      → TJU-b1
│   ├── Dataset_2_NCM_battery/      → TJU-b2
│   └── Dataset_3_NCM_NCA_battery/  → TJU-b3
└── MIT data/
    ├── 2017-05-12/
    ├── 2017-06-30/
    └── 2018-04-12/
```

Column meanings are documented in [`DATA.md`](DATA.md).

---

## 3. Training entry points

Two equivalent entry points are provided:

| Entry | Use it for |
|---|---|
| `train.py` | Any model in `Model/` via `--model`; simplest way to run a single configuration |
| `train/main_{HUST,TJU,MIT}.py` | The per-dataset drivers used for the paper experiments, including the full 10-run loop and NNI support |

The files under `train/` correspond to the final version of each driver, with
machine-specific paths replaced by repository-relative ones. Hyperparameter
search is driven by `train/nni_search_{HUST,TJU,MIT}.py`.

---

## 4. Train the main model

```bash
python train.py --model transformer_kan --data HUST
python train.py --model transformer_kan --data TJU
python train.py --model transformer_kan --data MIT
```

`train.py` resolves `--model` against `Model/` at runtime, so the same command
drives every model in the repository.

Each run writes to `runs/<model>_<data>/Experiment<k>/`, where `seed = 42 + k`
maps to `Experiment<k+1>`:

```
model.pth                       best checkpoint (valid-MSE selected)
true_label.npy                  test-set ground truth
pred_label.npy                  test-set predictions
logging.txt                     full training log
```

The prediction arrays are what the plotting scripts consume, so a run plus

```bash
TKAN_RUNS=runs/transformer_kan_HUST python plotting/make_main_model_figs.py
```

produces the figures directly. The `Experiment*/` layer is what makes the ten
repeats of the paper protocol (`seed = 42 + k`, `k = 0..9`) addressable by the
figure and aggregation scripts.

---

## 5. Hyperparameters

Defaults are set in each model's `get_args()`; the values below are the ones used
for every model in the paper, so results stay comparable.

| Parameter | Value |
|---|---|
| `batch_size` | 256 |
| `epochs` | 200 |
| `lr` | 3.674 × 10⁻⁴ |
| `warmup_epochs` | 30 |
| `warmup_lr` | 5.864 × 10⁻⁵ |
| `final_lr` | 1.812 × 10⁻⁶ |
| `F_layers_num` | 3 |
| `F_hidden_dim` (d_model) | 128 |
| `F_nhead` | 8 |
| `dropout` | 0.03216 |
| `alpha` (PDE weight) | 0.26074 |
| `beta` (monotonicity weight) | 0.13887 |
| `grid_size` (KAN) | 8 |
| `spline_order` (KAN) | 3 |
| `hidden_dims` (KAN) | [64, 64, 64] |

The resulting architecture: `d_ff = 2·d_model = 256`, KAN layers
162 → 64 → 64 → 64 → 1, and `g + k = 11` B-spline basis functions per edge.

---

## 6. Repeated-split protocol

The paper reports means over **10 random splits**, using

```python
seed = 42 + k        # k = 0, 1, ..., 9
```

Run each configuration ten times with the seed incremented, then aggregate. The
per-run workbooks in `results/` are the raw material for those aggregates; the
Aggregate the ten runs per configuration before reporting a mean and standard
deviation.

---

## 7. Reproduce the comparison tables

```bash
for m in mlp_baseline cnn_baseline lstm_baseline transformer_baseline          itransformer_baseline mlp_pinn_wangf transformer_kan; do
  for d in HUST TJU MIT; do
    python train.py --model $m --data $d
  done
done
```

## 8. Reproduce the 13-variant ablation (Table IV)

```bash
for m in transformer_baseline itransformer_baseline itransformer_mlp \
         itransformer_mlp_pinn itransformer_kan_nocoupling mlp_kan \
         transformer_mlp itransformer_kan_nophys itransformer_kan \
         transformer_kan_nocoupling transformer_kan_nophys \
         transformer_kan_coupling_nophys transformer_kan; do
  python train.py --model $m --data HUST
done
```

`Model/README.md` maps every variant to its encoder / dynamics / coupling /
physics configuration.

---

## 9. Figures

```bash
python plotting/make_main_model_figs.py    # prediction scatter + error histogram
python plotting/make_boxplot_mae.py        # MAE distribution across methods
python plotting/make_hust_degradation.py   # degradation trajectories
python plotting/make_ablation_fig.py       # ablation effect sizes
python plotting/make_fig_variants.py       # 13-variant comparison
python plotting/make_fig_10runs.py         # 10-split stability
```

The scripts read `pred_label.npy` / `true_label.npy` from experiment output
directories and write figures. Paths are taken from the environment so the code
stays portable:

| Variable | Default | Meaning |
|---|---|---|
| `TKAN_RUNS` | `runs/transformer_kan_HUST` | Directory holding `Experiment*/`, e.g. `runs/transformer_kan_HUST` |
| `TKAN_FIGS` | `figures` | Output directory for generated PDFs |
| `TKAN_DATA` | `data/HUST data` | Raw CSV directory |

For example:

```bash
TKAN_RUNS=runs/transformer_kan_HUST TKAN_FIGS=out python plotting/make_main_model_figs.py
```

---

## 10. What is not in the repository

| Artefact | Size | Why |
|---|---|---|
| `*.pth` checkpoints | ~5 GB (2658 files) | Reproducible; exceeds practical git limits |
| `*.npy` prediction arrays | ~296 MB | Regenerated by any training run |
| Training logs | ~102 MB | Regenerable |

Per-run result workbooks under `results/` (88 workbooks) **are** included, so the
numbers reported in the paper can be cross-checked without retraining anything.
