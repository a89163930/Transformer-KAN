# Datasets

Three public lithium-ion battery aging datasets are used in this work. All files
are provided in the repository under `data/` in the exact form consumed by the
training code, so no preprocessing step is needed.

---

## HUST

**Location**: `data/HUST data/` — 77 CSV files, one per cell.
**Naming**: `{group}-{cell}.csv`, e.g. `1-2.csv`, `10-6.csv`.
**Cells**: 77 (77 files ≈ 1 file per cell).

Each CSV is a per-cycle table with **17 columns** — 16 CC-CV statistical
features plus the measured capacity:

| # | Column | Description |
|---|---|---|
| 1 | `voltage mean` | Mean terminal voltage over the charge segment |
| 2 | `voltage std` | Standard deviation of voltage |
| 3 | `voltage kurtosis` | Kurtosis of the voltage distribution |
| 4 | `voltage skewness` | Skewness of the voltage distribution |
| 5 | `CC Q` | Charge capacity delivered in the CC stage |
| 6 | `CC charge time` | Duration of the CC stage |
| 7 | `voltage slope` | Slope of the voltage curve in the CC stage |
| 8 | `voltage entropy` | Shannon entropy of the voltage signal |
| 9 | `current mean` | Mean current |
| 10 | `current std` | Standard deviation of current |
| 11 | `current kurtosis` | Kurtosis of the current distribution |
| 12 | `current skewness` | Skewness of the current distribution |
| 13 | `CV Q` | Charge capacity delivered in the CV stage |
| 14 | `CV charge time` | Duration of the CV stage |
| 15 | `current slope` | Slope of the current curve in the CV stage |
| 16 | `current entropy` | Shannon entropy of the current signal |
| 17 | `capacity` | Discharge capacity of the cycle → SOH target |

The model input is the 16 statistical features (columns 1–16) plus the **cycle
index** `t`, giving `x = [s; t] ∈ ℝ¹⁷`. SOH is derived from `capacity` relative
to its initial value.

---

## TJU

**Location**: `data/TJU data/` — 130 files in three batch sub-directories:

| Sub-directory | Batch label in the paper |
|---|---|
| `Dataset_1_NCA_battery/` | TJU-b1 |
| `Dataset_2_NCM_battery/` | TJU-b2 |
| `Dataset_3_NCM_NCA_battery/` | TJU-b3 |

The three batches use different cathode chemistries (NCA / NCM / mixed) and are
reported separately throughout the paper.

---

## MIT

**Location**: `data/MIT data/` — 125 files in three date sub-directories:

| Sub-directory | Content |
|---|---|
| `2017-05-12/` | Fast-charging cells, batch 1 |
| `2017-06-30/` | Fast-charging cells, batch 2 |
| `2018-04-12/` | Fast-charging cells, batch 3 |

Each CSV is one cell's cycle-level record following the Severson et al.
fast-charging protocol.

---

## Provenance

The CSV files here are not raw measurements. They are the pre-processed
per-cycle feature tables distributed with PINN4SOH:

> https://github.com/wang-fujin/PINN4SOH

Each row is one cycle: the 16 CC-CV statistical features plus capacity, which
serves as the SOH target. The feature-extraction pipeline lives in that project,
not here.

Underlying measurement campaigns:

| Folder | Source |
|---|---|
| `HUST data/` | Huazhong University of Science and Technology |
| `TJU data/` | Tianjin University (NCA / NCM / mixed batches) |
| `MIT data/` | Severson, K. A. et al., *Nature Energy* 4, 383-391 (2019); https://data.matr.io/1/ |

Cite the dataset publications and the PINN4SOH paper when using these files.

---

## A note on omitted artefacts

Model checkpoints and prediction arrays are not committed. The `.pth` checkpoints
total roughly 5 GB across 2658 runs; the `.npy` arrays add about 296 MB. Both are
regenerated exactly by the corresponding training script — see
`docs/REPRODUCE.md`. Per-experiment result workbooks under `results/` *are*
included, so the numbers reported in the paper can be checked without retraining.
