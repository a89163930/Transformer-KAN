# Model definitions

30 Python files. Every model is a self-contained `nn.Module` with a `__main__`
block, so each can be inspected on its own. The directory must remain named
`Model/` (capital M) because the modules import each other as
`from Model.<module> import ...`.

All models expose the same `PINN` class, which is what `train.py --model <name>`
loads.

---

## Main model

| File | Description |
|---|---|
| **`transformer_kan.py`** | Main model proposed in the paper. Single-token Transformer encoder for state mapping, KAN dynamics approximator, `h_feat` feature coupling, PDE residual and pairwise order-consistency terms. |
| `kan_core.py` | KAN building blocks: `KANLinear` with ridge-regression coefficient solve, `TorchKAN` with grid resizing and activation pruning, `Dynamical_F_KAN` wrapper. |
| `transformer_kan_per_feature.py` | Variant embedding each input feature as its own token instead of a single token. Verification control. |

---

## Baselines (Table III)

| File | Method |
|---|---|
| `mlp_baseline.py` | MLP - 3 layers, 128 units, SiLU |
| `cnn_baseline.py` | CNN - 3 x Conv1d + global average pooling |
| `lstm_baseline.py` | LSTM - 2 layers |
| `transformer_baseline.py` | Transformer - standard encoder, data-driven only |
| `itransformer_baseline.py` | iTransformer - data-driven only |
| `mlp_pinn_wangf.py` | MLP-PINN baseline reproducing Wang F. et al. (Nat. Commun. 2024); see the Acknowledgements section for the original repository |

All six are trained under the same protocol as the main model.

---

## Architecture variants (Table IV)

Each file differs from `transformer_kan.py` in one factor:

| File | Encoder | Dynamics | Coupling | Physics |
|---|---|---|---|---|
| `transformer_baseline.py` | Transformer | - | x | x |
| `itransformer_baseline.py` | iTransformer | - | x | x |
| `itransformer_mlp.py` | iTransformer | MLP | x | x |
| `itransformer_mlp_pinn.py` | iTransformer | MLP | x | yes |
| `itransformer_kan_nocoupling.py` | iTransformer | KAN | x | yes |
| `mlp_kan.py` | MLP | KAN | x | yes |
| `transformer_mlp.py` | Transformer | MLP | x | yes |
| `itransformer_kan_nophys.py` | iTransformer | KAN | yes | x |
| `itransformer_kan.py` | iTransformer | KAN | yes | yes |
| `transformer_kan_nocoupling.py` | Transformer | KAN | x | yes |
| `transformer_kan_nophys.py` | Transformer | KAN | x | x |
| `transformer_kan_coupling_nophys.py` | Transformer | KAN | yes | x |
| **`transformer_kan.py`** | Transformer | KAN | yes | yes |

Two swap-only controls isolate the encoder and the dynamics subnet:

| File | Difference from the main model |
|---|---|
| `transformer_mlp_coupling.py` | Dynamics subnet KAN -> MLP, everything else identical |
| `mlp_kan_coupling.py` | Encoder Transformer -> MLP, everything else identical |

---

## Single-mechanism ablations

| File | Removed mechanism |
|---|---|
| `ablation_no_pde.py` | PDE residual term (alpha = 0) |
| `ablation_no_mono.py` | Monotonicity term (beta = 0) |
| `ablation_no_coupling.py` | `h_feat` coupling channel |
| `ablation_no_kan.py` | KAN dynamics subnet -> MLP |
| `ablation_transformer_mlp.py` | Transformer encoder + MLP dynamics, no coupling, physics on |
| `ablation_transformer_kan_nomono.py` | No-coupling Transformer-KAN without the monotonicity term |
| `ablation_transformer_kan_nopde.py` | No-coupling Transformer-KAN without the PDE term |

---

## Shared infrastructure

| File | Description |
|---|---|
| `base.py` | `LR_Scheduler` (warm-up + cosine with a final-LR floor) and shared layer definitions |
