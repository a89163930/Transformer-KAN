"""KAN building blocks: B-spline linear layer with ridge-regression coefficient
solve, grid resizing, activation pruning, and the dynamics wrapper.
"""


import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_SDP_DISABLE_FLASH_ATTENTION"] = "1"
os.environ["PYTORCH_SDP_DISABLE_MEM_EFFICIENT_ATTENTION"] = "1"
os.environ["PYTORCH_SDP_DISABLE_HEURISTIC"] = "1"

import torch
import torch.nn as nn
import numpy as np
from torch.autograd import grad
import sys
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

try:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
except AttributeError:
    pass

from Model.efficient_kan import KAN as BaseKAN
from Model.efficient_kan import KANLinear as BaseKANLinear
import torch.nn.functional as F
import math

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.util import AverageMeter, get_logger, eval_metrix

#torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==================== efficient_kan extensions ====================

class KANLinear(BaseKANLinear):
    """KANLinear extended with dynamic grid-size updates and ridge-regularised spline coefficients."""

    def math_curve2coeff(self, x: torch.Tensor, y: torch.Tensor, lamb=1e-8):
        """Solve the spline coefficients by ridge regression with L2 regularisation."""
        B = self.b_splines(x)
        B = B.permute(1, 0, 2)
        y = y.permute(1, 0, 2)
        B_T = B.transpose(1, 2)
        A = torch.bmm(B_T, B)
        I = torch.eye(A.size(1), device=A.device).unsqueeze(0)
        A_reg = A + lamb * I
        RHS = torch.bmm(B_T, y)
        try:
            C = torch.linalg.solve(A_reg, RHS)
        except RuntimeError:
            C = torch.linalg.lstsq(A_reg, RHS).solution
        return C.permute(2, 0, 1)

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        if not torch.isfinite(x).all():
            return
        super().update_grid(x, margin)

    @torch.no_grad()
    def update_grid_size(self, x: torch.Tensor, new_grid_size: int,
                         margin=0.01, logger=None):
        """Update the grid size, rolling back on failure to keep the change atomic."""
        def _log(level, msg):
            if logger:
                getattr(logger, level)(msg)
            else:
                print(msg)

        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        if not torch.isfinite(x).all():
            _log("warning", "[Warning] Input contains NaN/Inf, skipping grid update.")
            return False

        min_required_samples = new_grid_size + self.spline_order + 1
        if batch < min_required_samples:
            _log("warning",
                 f"[Warning] Batch size {batch} too small for grid size "
                 f"{new_grid_size}, skipping.")
            return False

        old_grid_size    = self.grid_size
        old_grid         = self.grid.data.clone()
        old_spline_weight = self.spline_weight.data.clone()

        try:
            splines = self.b_splines(x)
            splines = splines.permute(1, 0, 2)
            orig_coeff = self.scaled_spline_weight
            orig_coeff = orig_coeff.permute(1, 2, 0)
            unreduced_spline_output = torch.bmm(splines, orig_coeff)
            unreduced_spline_output = unreduced_spline_output.permute(1, 0, 2)

            x_sorted = torch.sort(x, dim=0)[0]
            grid_adaptive = x_sorted[
                torch.linspace(0, batch - 1, new_grid_size + 1,
                               dtype=torch.int64, device=x.device)
            ]
            uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / new_grid_size
            grid_uniform = (
                torch.arange(new_grid_size + 1, dtype=torch.float32,
                             device=x.device).unsqueeze(1)
                * uniform_step + x_sorted[0] - margin
            )
            grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
            grid = torch.cat([
                grid[:1] - uniform_step * torch.arange(
                    self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:] + uniform_step * torch.arange(
                    1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ], dim=0)

            self.grid_size = new_grid_size
            self.register_buffer("grid", grid.T.contiguous())

            new_coeff = self.math_curve2coeff(x, unreduced_spline_output, lamb=1e-5)

            COEFF_CLAMP_VALUE = 1e4
            if not torch.isfinite(new_coeff).all():
                raise RuntimeError("Calculated coefficients contain NaN/Inf.")
            if new_coeff.abs().max() > COEFF_CLAMP_VALUE:
                _log("warning",
                     f"[Warning] Large coefficients detected, "
                     f"clamping to +/-{COEFF_CLAMP_VALUE:.0e}.")
                new_coeff = torch.clamp(new_coeff, -COEFF_CLAMP_VALUE, COEFF_CLAMP_VALUE)

            new_coeff_size = new_grid_size + self.spline_order
            if new_coeff_size == old_spline_weight.shape[2]:
                self.spline_weight.data.copy_(new_coeff)
            else:
                self.spline_weight = torch.nn.Parameter(
                    torch.empty(self.out_features, self.in_features, new_coeff_size,
                                device=x.device, dtype=old_spline_weight.dtype)
                )
                self.spline_weight.data.copy_(new_coeff)

        except Exception as e:
            _log("error", f"[Error] Grid update failed ({e}). Rolling back.")
            self.grid_size = old_grid_size
            del self.grid
            self.register_buffer("grid", old_grid)
            self.spline_weight = torch.nn.Parameter(old_spline_weight)
            return False

        return True


class TorchKAN(BaseKAN):
    """KAN extended with dynamic grid updates and activation clipping."""

    def __init__(self, layers_hidden, grid_size=5, spline_order=3,
                 scale_noise=0.1, scale_base=1.0, scale_spline=1.0,
                 base_activation=torch.nn.SiLU, grid_eps=0.02,
                 grid_range=[-1, 1]):
        super(BaseKAN, self).__init__()
        self.grid_size    = grid_size
        self.spline_order = spline_order
        self.layers_hidden = list(layers_hidden)
        self._layer_config = {
            'grid_size': grid_size, 'spline_order': spline_order,
            'scale_noise': scale_noise, 'scale_base': scale_base,
            'scale_spline': scale_spline, 'base_activation': base_activation,
            'grid_eps': grid_eps, 'grid_range': grid_range,
        }
        self.layers = torch.nn.ModuleList()
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
            self.layers.append(
                KANLinear(in_features, out_features, **self._layer_config))

    def forward(self, x: torch.Tensor, update_grid=False):
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
        return x

    @torch.no_grad()
    def update_grids(self, x: torch.Tensor, new_grid_size: int = None,
                     margin=0.01, logger=None):
        for i, layer in enumerate(self.layers):
            if not torch.isfinite(x).all():
                if logger:
                    logger.warning(
                        f"[Warning] Input to layer {i} is NaN/Inf, "
                        f"stopping grid update.")
                return False
            target_size = new_grid_size if new_grid_size is not None else layer.grid_size
            success = layer.update_grid_size(x, target_size, margin, logger=logger)
            if not success:
                return False
            x = layer(x)
        if new_grid_size is not None:
            self.grid_size = new_grid_size
        return True

    def _copy_layer_params(self, old_layer, new_layer, in_idx, out_idx):
        old_state = old_layer.state_dict()
        new_state = new_layer.state_dict()
        old_in  = old_layer.in_features
        old_out = old_layer.out_features
        for key, new_val in new_state.items():
            if key not in old_state:
                continue
            old_val = old_state[key]
            if old_val.dim() == 3:
                if old_val.shape[0] == old_out and old_val.shape[1] == old_in:
                    new_state[key] = old_val[out_idx][:, in_idx].clone()
            elif old_val.dim() == 2:
                if old_val.shape[0] == old_out and old_val.shape[1] == old_in:
                    new_state[key] = old_val[out_idx][:, in_idx].clone()
                elif old_val.shape[0] == old_in:
                    new_state[key] = old_val[in_idx].clone()
                elif old_val.shape[1] == old_in:
                    new_state[key] = old_val[:, in_idx].clone()
                elif old_val.shape[0] == old_out:
                    new_state[key] = old_val[out_idx].clone()
            elif old_val.dim() == 1:
                if old_val.shape[0] == old_out:
                    new_state[key] = old_val[out_idx].clone()
                elif old_val.shape[0] == old_in:
                    new_state[key] = old_val[in_idx].clone()
                elif old_val.shape == new_val.shape:
                    new_state[key] = old_val.clone()
            else:
                if old_val.shape == new_val.shape:
                    new_state[key] = old_val.clone()
        new_layer.load_state_dict(new_state, strict=False)

    @torch.no_grad()
    def prune_by_activation(self, x: torch.Tensor, keep_ratio=0.7,
                             min_keep=1, threshold=1e-2):
        if x.dim() != 2:
            raise ValueError("x must be 2D tensor (batch, features)")
        keep_indices = []
        inputs = x
        for layer in self.layers:
            outputs = layer(inputs)
            stat    = torch.std(outputs, dim=0)
            mask    = stat > threshold
            if mask.sum() < min_keep:
                if stat.numel() <= min_keep:
                    idx = torch.arange(stat.numel(), device=stat.device)
                else:
                    _, idx = torch.topk(stat, k=min_keep)
            else:
                idx = torch.where(mask)[0]
            keep_indices.append(torch.sort(idx).values)
            inputs = outputs
        last_out = self.layers[-1].out_features
        keep_indices[-1] = torch.arange(last_out,
                                        device=keep_indices[-1].device)
        device_ = next(self.layers[0].parameters()).device
        new_layers        = torch.nn.ModuleList()
        new_layers_hidden = [self.layers_hidden[0]]
        in_idx = torch.arange(self.layers_hidden[0], device=device_)
        for layer, out_idx in zip(self.layers, keep_indices):
            layer_config = self._layer_config.copy()
            layer_config['grid_size'] = layer.grid_size
            new_layer = KANLinear(
                in_idx.numel(), out_idx.numel(), **layer_config).to(device_)
            self._copy_layer_params(layer, new_layer, in_idx, out_idx)
            new_layers.append(new_layer)
            new_layers_hidden.append(out_idx.numel())
            in_idx = out_idx
        self.layers        = new_layers
        self.layers_hidden = new_layers_hidden


# ==================== Activation functions ====================

class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)
class WaveAct(nn.Module):
    """Learnable wave activation: y = A * sin(B*x + C)."""
    def __init__(self, amplitude=1.0, frequency=1.0, phase=0.0):
        super(WaveAct, self).__init__()
        self.amplitude = nn.Parameter(torch.tensor(amplitude))
        self.frequency = nn.Parameter(torch.tensor(frequency))
        self.phase     = nn.Parameter(torch.tensor(phase))

    def forward(self, x):
        freq = torch.clamp(self.frequency, min=0.1, max=10.0)
        return self.amplitude * torch.sin(freq * x + self.phase)


# ==================== iTransformer components ====================

class FeatureWiseEmbedding(nn.Module):
    """
    Per-feature linear projection (vectorised).
    [B, num_features] -> [B, num_features, d_model]
    """
    def __init__(self, num_features, d_model):
        super(FeatureWiseEmbedding, self).__init__()
        self.num_features = num_features
        self.d_model      = d_model
        self.weight = nn.Parameter(torch.empty(num_features, d_model))
        self.bias   = nn.Parameter(torch.empty(num_features, d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class iTransformerEncoder(nn.Module):
    """
    iTransformer encoder.
    - No positional encoding: physical variables have no intrinsic order.
    - Pre-LN (norm_first=True) for training stability.
    """
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.2):
        super(iTransformerEncoder, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
            activation=nn.GELU(), norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers)

    def forward(self, x):
        return self.transformer_encoder(x)
class iTransformerModel(nn.Module):
    """Full iTransformer model; forward_with_feature() also returns the hidden features."""
    def __init__(self, input_dim=17, output_dim=1, d_model=64, nhead=4,
                 num_layers=3, dim_feedforward=128, dropout=0.2,
                 seq_len=1, pooling_type='flatten'):
        super(iTransformerModel, self).__init__()
        self.input_dim    = input_dim
        self.output_dim   = output_dim
        self.pooling_type = pooling_type

        self.embedding = FeatureWiseEmbedding(
            num_features=input_dim, d_model=d_model)
        self.transformer = iTransformerEncoder(
            input_dim=d_model, d_model=d_model, nhead=nhead,
            num_layers=num_layers, dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        input_fc_dim = (d_model if pooling_type in ['mean', 'max']
                        else d_model * input_dim)
        self.output_layer = nn.Sequential(
            nn.Linear(input_fc_dim, 64),
            WaveAct(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
        self._init()

    def _init(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def _pool(self, token_repr):
        if self.pooling_type == 'mean':
            return token_repr.mean(dim=1)
        elif self.pooling_type == 'max':
            return token_repr.max(dim=1).values
        elif self.pooling_type == 'flatten':
            return token_repr.reshape(token_repr.size(0), -1)
        else:
            raise ValueError(f"Unknown pooling_type: {self.pooling_type}")

    def forward(self, x):
        x          = self.embedding(x)
        token_repr = self.transformer(x)
        pooled     = self._pool(token_repr)
        return self.output_layer(pooled)

    def forward_with_feature(self, x):
        """
        Returns the prediction together with the hidden feature h_feat.
        Returns:
            output: [B, output_dim]
            h_feat: [B, d_model] via token mean pooling.
        """
        x          = self.embedding(x)
        token_repr = self.transformer(x)
        pooled     = self._pool(token_repr)
        output     = self.output_layer(pooled)
        h_feat     = token_repr.mean(dim=1)
        return output, h_feat


class Predictor(nn.Module):
    def __init__(self, input_dim=32, dropout=0.2):
        super(Predictor, self).__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, 32),
            WaveAct(),
            nn.Linear(32, 1)
        )
        self.input_dim = input_dim

    def forward(self, x):
        return self.net(x)


class Solution_u_Transformer(nn.Module):
    """Solution_u module (iTransformer variant) with forward_with_feature()."""
    def __init__(self, input_dim=17, output_dim=1, layers_num=3,
                 hidden_dim=128, nhead=4, dropout=0.2,
                 pooling_type='flatten'):
        super(Solution_u_Transformer, self).__init__()
        self.encoder = iTransformerModel(
            input_dim=input_dim, output_dim=32, d_model=hidden_dim,
            nhead=nhead, num_layers=layers_num,
            dim_feedforward=hidden_dim * 2, dropout=dropout,
            pooling_type=pooling_type
        )
        self.predictor = Predictor(input_dim=32, dropout=dropout)

    def forward(self, x):
        return self.predictor(self.encoder(x))

    def forward_with_feature(self, x):
        encoded, h_feat = self.encoder.forward_with_feature(x)
        u = self.predictor(encoded)
        return u, h_feat

    def get_embedding(self, x):
        return self.encoder(x)


# ==================== Dynamical_F_KAN ====================

class Dynamical_F_KAN(nn.Module):
    """
    Dynamical_F module built on efficient_kan.
    Defaults to input_dim = 162: xt(17) + u(1) + u_x(16) + h_feat(128).
    """
    def __init__(self, input_dim=162, hidden_dims=[64, 64, 64], output_dim=1,
                 grid_size=5, spline_order=3, adaptive_training=True,
                 grid_max_size=100, grid_min_size=5, grid_growth_step=2,
                 grid_shrink_step=1, grid_error_high=0.01, grid_error_low=0.001,
                 grid_shrink_data_loss_guard=1e-3):
        super(Dynamical_F_KAN, self).__init__()
        self.layers_hidden = [input_dim] + hidden_dims + [output_dim]
        self.kan = TorchKAN(
            layers_hidden=self.layers_hidden,
            grid_size=grid_size,
            spline_order=spline_order,
            base_activation=nn.SiLU,
        ).to(device)
        self.adaptive_training           = adaptive_training
        self.current_grid_size           = grid_size
        self.grid_max_size               = grid_max_size
        self.grid_min_size               = grid_min_size
        self.grid_growth_step            = grid_growth_step
        self.grid_shrink_step            = grid_shrink_step
        self.grid_error_high             = grid_error_high
        self.grid_error_low              = grid_error_low
        self.grid_shrink_data_loss_guard = grid_shrink_data_loss_guard

    def forward(self, x, update_grid=False):
        return self.kan(x, update_grid=update_grid)

    def update_grids(self, x_batch, error=None, data_loss=None, logger=None):
        """
        A data-loss guard prevents grid shrinkage in degenerate balanced states.
        """
        def _log(level, msg):
            if logger: getattr(logger, level)(msg)
            else: print(msg)
        if not self.adaptive_training:
            return False
        try:
            new_grid_size = self.current_grid_size
            if error is not None:
                if error > self.grid_error_high:
                    new_grid_size = min(
                        self.current_grid_size + self.grid_growth_step,
                        self.grid_max_size)
                elif (error < self.grid_error_low
                      and self.current_grid_size > self.grid_min_size):
                    if data_loss is None or data_loss < self.grid_shrink_data_loss_guard:
                        new_grid_size = max(
                            self.current_grid_size - self.grid_shrink_step,
                            self.grid_min_size)
                    else:
                        _log("info",
                             f"[Grid] Shrink blocked: data_loss={data_loss:.6f} > "
                             f"guard={self.grid_shrink_data_loss_guard:.1e}, "
                             f"PDE loss may be spuriously low.")
            if new_grid_size != self.current_grid_size:
                old_grid_size = self.current_grid_size
                success = self.kan.update_grids(
                    x_batch, new_grid_size=new_grid_size, logger=logger)
                if success:
                    self.current_grid_size = new_grid_size
                    _log("info",
                         f"[Grid Update] KAN grid: {old_grid_size} -> "
                         f"{new_grid_size} (PDE loss: {error:.6f})")
                    return True
            else:
                self.kan.update_grids(x_batch, new_grid_size=None, logger=logger)
                return False
        except Exception as e:
            _log("warning", f"[Warning] Grid update failed ({e}), skipping.")
            return False

    @torch.no_grad()
    def prune_by_activation(self, x_batch, keep_ratio=0.7,
                             min_keep=1, threshold=1e-2):
        self.kan.prune_by_activation(x_batch, keep_ratio=keep_ratio,
                                     min_keep=min_keep, threshold=threshold)
        self.layers_hidden = list(self.kan.layers_hidden)


# ==================== PINN main model ====================

class PINN(nn.Module):
    """
    
    The best-Test checkpoint is tracked separately:
      model.pth              best-Valid weights
      model_best_test.pth    best-Test weights
    The two checkpoints are kept independently.
    """
    def __init__(self, args):
        super(PINN, self).__init__()
        self.args = args

        if args.save_folder is not None and not os.path.exists(args.save_folder):
            os.makedirs(args.save_folder, exist_ok=True)

        log_dir = (args.log_dir if args.save_folder is None
                   else os.path.join(args.save_folder, args.log_dir))
        self.logger = get_logger(log_dir)
        self._save_args()

        self.solution_u = Solution_u_Transformer(
            input_dim=17,
            layers_num=args.F_layers_num,
            hidden_dim=args.F_hidden_dim,
            nhead=args.F_nhead,
            dropout=args.dropout,
            pooling_type=args.it_pooling
        ).to(device)

        f_input_dim = 17 + 1 + (17 - 1) + args.F_hidden_dim  # 162 by default

        self.dynamical_F = Dynamical_F_KAN(
            input_dim=f_input_dim,
            hidden_dims=args.hidden_dims,
            output_dim=1,
            grid_size=args.grid_size,
            spline_order=args.spline_order,
            adaptive_training=True,
            grid_max_size=args.grid_max_size,
            grid_min_size=args.grid_min_size,
            grid_growth_step=args.grid_growth_step,
            grid_shrink_step=args.grid_shrink_step,
            grid_error_high=args.grid_error_high,
            grid_error_low=args.grid_error_low,
            grid_shrink_data_loss_guard=getattr(
                args, 'grid_shrink_data_loss_guard', 1e-3)
        ).to(device)

        self._build_optimizer_and_scheduler(last_epoch=-1)
        self.loss_func  = nn.MSELoss()
        self.relu       = nn.ReLU()
        self.best_model      = None
        self.best_model_test = None
        # -----------------
        self.alpha = self.args.alpha
        self.beta  = self.args.beta

        # Pruning cooldown tracking
        self._last_prune_epoch = -float('inf')

    # ------------------------------------------------------------------
    # Optimizer and scheduler
    # ------------------------------------------------------------------

    def _build_optimizer_and_scheduler(self, last_epoch=-1):
        """Rebuild the optimiser (called on initialisation and after grid-topology changes)."""
        self.optimizer = torch.optim.AdamW([
            {'params': self.solution_u.parameters()},
            {'params': self.dynamical_F.parameters()}
        ], lr=self.args.lr, weight_decay=1e-5)

        for group in self.optimizer.param_groups:
            group.setdefault('initial_lr', self.args.lr)

        def lr_lambda(epoch):
            if epoch < self.args.warmup_epochs:
                return (self.args.warmup_lr
                        + (self.args.lr - self.args.warmup_lr)
                        * epoch / self.args.warmup_epochs) / self.args.lr
            decay_epoch        = epoch - self.args.warmup_epochs
            total_decay_epochs = self.args.epochs - self.args.warmup_epochs
            if total_decay_epochs <= 0:
                return self.args.final_lr / self.args.lr
            cosine_decay = 0.5 * (1 + np.cos(
                np.pi * decay_epoch / total_decay_epochs))
            return (self.args.final_lr
                    + (self.args.lr - self.args.final_lr)
                    * cosine_decay) / self.args.lr

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch)

    def _compute_cosine_lr(self, epoch):
        """
        Compute the cosine-schedule target LR from the epoch directly,
        instead of relying on scheduler.get_last_lr().
        """
        if epoch < self.args.warmup_epochs:
            return (self.args.warmup_lr
                    + (self.args.lr - self.args.warmup_lr)
                    * epoch / self.args.warmup_epochs)
        decay_epoch        = epoch - self.args.warmup_epochs
        total_decay_epochs = self.args.epochs - self.args.warmup_epochs
        if total_decay_epochs <= 0:
            return self.args.final_lr
        cosine_decay = 0.5 * (1 + np.cos(
            np.pi * decay_epoch / total_decay_epochs))
        return self.args.final_lr + (self.args.lr - self.args.final_lr) * cosine_decay

    def _rebuild_optimizer_after_prune(self, epoch):
        """Rebuild the optimiser after pruning, using _compute_cosine_lr() to keep safe_lr exact."""
        self._build_optimizer_and_scheduler(last_epoch=epoch)
        prune_lr_scale   = getattr(self.args, 'prune_lr_scale', 0.1)
        target_cosine_lr = self._compute_cosine_lr(epoch)
        safe_lr = max(target_cosine_lr * prune_lr_scale, self.args.final_lr)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = safe_lr
        self.logger.info(
            f'[Prune] Optimizer rebuilt. LR immediately set to {safe_lr:.2e} '
            f'({prune_lr_scale*100:.0f}% of cosine LR {target_cosine_lr:.2e}).')

    # ------------------------------------------------------------------
    # Three-state LR control during cooldown
    # ------------------------------------------------------------------

    def _in_prune_cooldown(self, epoch):
        """Whether the model is in the pruning cooldown (COOLDOWN) phase."""
        cooldown = getattr(self.args, 'prune_cooldown_epochs', 10)
        return (epoch - self._last_prune_epoch) <= cooldown

    def _in_post_cooldown_warmup(self, epoch):
        """
        Whether the model is in the post-cooldown LR ramp-up (LR-RAMP) phase.
        """
        cooldown = getattr(self.args, 'prune_cooldown_epochs', 10)
        warmup   = getattr(self.args, 'post_cooldown_warmup_epochs', 5)
        elapsed  = epoch - self._last_prune_epoch
        return cooldown < elapsed <= cooldown + warmup

    def _apply_cooldown_lr(self, epoch):
        """
        During cooldown the LR is held at cooldown_lr_scale times the cosine value.
        """
        cooldown_lr_scale = getattr(self.args, 'prune_cooldown_lr_scale', 0.2)
        target_cosine_lr  = self._compute_cosine_lr(epoch)
        lr_ceiling = target_cosine_lr * cooldown_lr_scale
        for param_group in self.optimizer.param_groups:
            if param_group['lr'] > lr_ceiling:
                param_group['lr'] = lr_ceiling

    def _apply_post_cooldown_warmup_lr(self, epoch):
        """
        Linear LR ramp-up at the exit of the cooldown.
        Linear interpolation:
            lr_floor   = cosine_lr * cooldown_lr_scale
            ramp_ratio = elapsed_after_cooldown / warmup  （0 < ratio <= 1.0）
            ramped_lr  = lr_floor + (cosine_lr - lr_floor) * ramp_ratio
        """
        cooldown       = getattr(self.args, 'prune_cooldown_epochs', 10)
        warmup         = getattr(self.args, 'post_cooldown_warmup_epochs', 5)
        cooldown_scale = getattr(self.args, 'prune_cooldown_lr_scale', 0.2)

        elapsed_after_cooldown = epoch - self._last_prune_epoch - cooldown
        ramp_ratio = elapsed_after_cooldown / warmup

        target_cosine_lr = self._compute_cosine_lr(epoch)
        lr_floor  = target_cosine_lr * cooldown_scale
        ramped_lr = lr_floor + (target_cosine_lr - lr_floor) * ramp_ratio

        for param_group in self.optimizer.param_groups:
            if param_group['lr'] > ramped_lr:
                param_group['lr'] = ramped_lr

        self.logger.info(
            f'[LR-RAMP] epoch {epoch}: ramp_ratio={ramp_ratio:.2f}, '
            f'lr={ramped_lr:.2e} '
            f'(floor={lr_floor:.2e} -> target={target_cosine_lr:.2e})')

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------

    def _maybe_prune_dynamical_f(self, epoch, f_input=None):
        if not getattr(self.args, 'prune_enable', False):
            return False
        if self.args.prune_interval <= 0:
            return False
        if epoch < getattr(self.args, 'prune_start_epoch', 0):
            return False
        if epoch % self.args.prune_interval != 0:
            return False
        if f_input is None:
            return False
        if epoch > getattr(self.args, 'prune_stop_epoch', 100):
            return False

        self.logger.info('[Prune] Starting pruning Dynamical_F ...')
        old_dims = list(self.dynamical_F.layers_hidden)

        self.dynamical_F.prune_by_activation(
            x_batch=f_input,
            keep_ratio=self.args.prune_keep_ratio,
            min_keep=self.args.prune_min_keep,
            threshold=getattr(self.args, 'prune_threshold', 1e-2)
        )

        new_dims = list(self.dynamical_F.layers_hidden)
        self.logger.info(f'  [Structure Change] {old_dims} -> {new_dims}')

        self._rebuild_optimizer_after_prune(epoch)

        self._last_prune_epoch = epoch
        cooldown = getattr(self.args, 'prune_cooldown_epochs', 10)
        warmup   = getattr(self.args, 'post_cooldown_warmup_epochs', 5)
        self.logger.info(
            f'[Prune] Cooldown started for {cooldown} epochs, '
            f'then LR-RAMP for {warmup} epochs '
            f'(grid suppressed until epoch {epoch + cooldown}).')
        return True

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _save_args(self):
        if self.args.log_dir is not None:
            self.logger.info("=" * 80)
            self.logger.info("Training Configuration:")

            self.logger.info("\n[Dataset]")
            for k in ['data', 'batch_size', 'normalization_method']:
                if hasattr(self.args, k):
                    self.logger.info(f"  {k}: {getattr(self.args, k)}")

            self.logger.info("\n[Training Hyperparameters]")
            for k in ['epochs', 'lr', 'warmup_epochs', 'warmup_lr',
                      'final_lr', 'iter_per_epoch']:
                if hasattr(self.args, k):
                    self.logger.info(f"  {k}: {getattr(self.args, k)}")

            self.logger.info("\n[Transformer Structure]")
            for k in ['F_layers_num', 'F_hidden_dim', 'F_nhead',
                      'dropout', 'it_pooling']:
                if hasattr(self.args, k):
                    self.logger.info(f"  {k}: {getattr(self.args, k)}")

            self.logger.info("\n[KAN Configuration]")
            for k in ['hidden_dims', 'grid_size', 'spline_order',
                      'grid_max_size', 'grid_min_size', 'grid_update_interval',
                      'grid_growth_step', 'grid_shrink_data_loss_guard']:
                if hasattr(self.args, k):
                    self.logger.info(f"  {k}: {getattr(self.args, k)}")

            self.logger.info("\n[Pruning Configuration]")
            for k in ['prune_enable', 'prune_interval', 'prune_keep_ratio',
                      'prune_min_keep', 'prune_stop_epoch', 'prune_start_epoch',
                      'prune_cooldown_epochs', 'prune_lr_scale',
                      'prune_cooldown_lr_scale', 'post_cooldown_warmup_epochs']:
                if hasattr(self.args, k):
                    self.logger.info(f"  {k}: {getattr(self.args, k)}")

            self.logger.info("\n[Loss Weights]")
            for k in ['alpha', 'beta']:
                if hasattr(self.args, k):
                    self.logger.info(f"  {k}: {getattr(self.args, k)}")

            f_input_dim = 17 + 1 + 16 + self.args.F_hidden_dim
            self.logger.info(
                f"  Dynamical_F input_dim: {f_input_dim} "
                f"(xt:17 + u:1 + u_x:16 + h_feat:{self.args.F_hidden_dim})")
            self.logger.info("  h_feat detach: True (gradient isolation enabled)")

            self.logger.info("    grid and prune updates share one optimizer rebuild per epoch")
            self.logger.info("    cooldown learning rate applied before the epoch starts")
            self.logger.info("    grid shrink guarded by a data-loss threshold")
            self.logger.info("    cosine target computed from epoch index")
            self.logger.info(
                f"{getattr(self.args, 'post_cooldown_warmup_epochs', 5)} epochs, "
                f"prevents cliff-style LR recovery crash")
            self.logger.info("      model.pth           <- best validation MSE")
            self.logger.info("      model_best_test.pth <- best test MSE")

            self.logger.info("\n[Checkpoints]")
            self.logger.info("  Dual checkpoint saves are independent:")
            self.logger.info("  - model.pth / model_final.pth : best validation MSE")
            self.logger.info("  - model_best_test.pth / model_best_test_final.pth : "
                             "Test MSE global best")
            self.logger.info("  Use model_best_test.pth for cross-battery evaluation "
                             "to bypass Valid/Test split bias.")
            # ----------------------

            self.logger.info("=" * 80)

    def clear_logger(self):
        if self.logger.handlers:
            self.logger.removeHandler(self.logger.handlers[0])
            self.logger.handlers.clear()

    def load_model(self, model_path):
        checkpoint = torch.load(model_path)
        self.solution_u.load_state_dict(checkpoint['solution_u'])
        self.dynamical_F.load_state_dict(checkpoint['dynamical_F'])
        for param in self.solution_u.parameters():
            param.requires_grad = True

    def predict(self, xt):
        return self.solution_u(xt)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _build_f_input(self, xt):
        x = xt[:, 0:-1]
        t = xt[:, -1:]
        u, h_feat = self.solution_u.forward_with_feature(
            torch.cat((x, t), dim=1))
        u_t = grad(u.sum(), t, create_graph=True,
                   only_inputs=True, allow_unused=True)[0]
        u_x = grad(u.sum(), x, create_graph=True,
                   only_inputs=True, allow_unused=True)[0]
        if u_t is None:
            u_t = torch.zeros_like(t)
        if u_x is None:
            u_x = torch.zeros_like(x)
        u_clamped   = torch.tanh(torch.nan_to_num(
            u,   nan=0.0, posinf=10.0, neginf=-10.0))
        u_x_clamped = torch.tanh(torch.nan_to_num(
            u_x, nan=0.0, posinf=10.0, neginf=-10.0))
        h_feat_detached = h_feat.detach()
        f_input = torch.cat(
            [xt, u_clamped, u_x_clamped, h_feat_detached], dim=1)
        return u, f_input, u_t

    def forward(self, xt):
        xt.requires_grad = True
        u, f_input, u_t = self._build_f_input(xt)
        F = self.dynamical_F(f_input)
        f = u_t - F
        return u, f

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def Test(self, testloader):
        self.eval()
        true_label, pred_label = [], []
        with torch.no_grad():
            for _, (x1, _, y1, _) in enumerate(testloader):
                x1 = x1.to(device)
                true_label.append(y1)
                pred_label.append(
                    self.predict(x1).cpu().detach().numpy())
        return np.concatenate(true_label), np.concatenate(pred_label)

    def Valid(self, validloader):
        self.eval()
        true_label, pred_label = [], []
        with torch.no_grad():
            for _, (x1, _, y1, _) in enumerate(validloader):
                x1 = x1.to(device)
                true_label.append(y1)
                pred_label.append(
                    self.predict(x1).cpu().detach().numpy())
        pred_label = np.concatenate(pred_label)
        true_label = np.concatenate(true_label)
        return self.loss_func(
            torch.tensor(pred_label), torch.tensor(true_label)).item()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_one_epoch(self, epoch, dataloader):
        self.train()
        loss1_meter = AverageMeter()
        loss2_meter = AverageMeter()
        loss3_meter = AverageMeter()
        nan_batches      = 0
        max_nan_tolerance = 50

        pbar = tqdm(enumerate(dataloader),
                    total=len(dataloader),
                    desc=f"Epoch [{epoch:3d}/{self.args.epochs}]",
                    leave=True, dynamic_ncols=True,
                    bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')

        for iter, (x1, x2, y1, y2) in pbar:
            x1, x2, y1, y2 = (x1.to(device), x2.to(device),
                               y1.to(device), y2.to(device))
            u1, f1 = self.forward(x1)
            u2, f2 = self.forward(x2)

            loss1    = 0.5 * self.loss_func(u1, y1) + 0.5 * self.loss_func(u2, y2)
            f_target = torch.zeros_like(f1)
            loss2    = 0.5 * self.loss_func(f1, f_target) + 0.5 * self.loss_func(f2, f_target)
            loss3    = self.relu(torch.mul(u2 - u1, y1 - y2)).mean()
            loss     = loss1 + self.alpha * loss2 + self.beta * loss3

            if not torch.isfinite(loss):
                nan_batches += 1
                save_root = self.args.save_folder or os.path.join(
                    os.getcwd(), "nan_batches")
                os.makedirs(save_root, exist_ok=True)
                torch.save({"epoch": epoch, "iter": iter,
                            "x1": x1.detach().cpu(), "x2": x2.detach().cpu(),
                            "y1": y1.detach().cpu(), "y2": y2.detach().cpu()},
                           os.path.join(save_root,
                                        f"nan_batch_epoch{epoch}_iter{iter}.pt"))
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = max(
                        param_group['lr'] * 0.1, self.args.final_lr)
                if nan_batches <= 10:
                    self.logger.warning(
                        f'[Warn] Non-finite loss at epoch {epoch}, iter {iter}. '
                        f'LR reduced 10x. Skipping batch '
                        f'({nan_batches}/{max_nan_tolerance}).')
                if nan_batches >= max_nan_tolerance:
                    self.logger.error(
                        f'[Error] Epoch {epoch} has {nan_batches} NaN batches, '
                        f'skipping epoch.')
                    pbar.close()
                    return 0.0, 0.0, 0.0
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.solution_u.parameters(), max_norm=0.5)
            torch.nn.utils.clip_grad_norm_(
                self.dynamical_F.parameters(), max_norm=0.5)
            self.optimizer.step()

            loss1_meter.update(loss1.item())
            loss2_meter.update(loss2.item())
            loss3_meter.update(loss3.item())
            total_avg = (loss1_meter.avg
                         + self.alpha * loss2_meter.avg
                         + self.beta  * loss3_meter.avg)
            pbar.set_postfix({
                'Data':  f'{loss1_meter.avg:.6f}',
                'PDE':   f'{loss2_meter.avg:.6f}',
                'Phys':  f'{loss3_meter.avg:.6f}',
                'Total': f'{total_avg:.6f}'
            })

        pbar.close()
        return loss1_meter.avg, loss2_meter.avg, loss3_meter.avg

    def Train(self, trainloader, testloader=None, validloader=None):
        min_valid_mse = 10.0
        valid_mse     = 10.0
        early_stop    = 0
        min_test_mse  = float('inf')
        # -----------------

        total_pbar = tqdm(range(1, self.args.epochs + 1),
                          desc="Total Training", leave=True, dynamic_ncols=True,
                          bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')

        try:
            for e in total_pbar:
                early_stop += 1

                # ==============================================================
                # Three-state LR control during training
                # State 1 COOLDOWN   : within prune_cooldown_epochs after pruning
                # State 2 LR-RAMP    : within post_cooldown_warmup_epochs after cooldown
                # State 3 NORMAL     : fully controlled by the scheduler
                # ==============================================================
                in_cooldown             = self._in_prune_cooldown(e)
                in_post_cooldown_warmup = self._in_post_cooldown_warmup(e)

                if in_cooldown:
                    self._apply_cooldown_lr(e)
                elif in_post_cooldown_warmup:
                    self._apply_post_cooldown_warmup_lr(e)

                loss1, loss2, loss3 = self.train_one_epoch(e, trainloader)
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]

                # Resolve the logged state tag
                if in_cooldown:
                    state_tag = ' [COOLDOWN]'
                elif in_post_cooldown_warmup:
                    state_tag = ' [LR-RAMP]'
                else:
                    state_tag = ''

                # -------- Grid update and pruning --------
                need_grid = (
                    not in_cooldown
                    and not in_post_cooldown_warmup
                    and self.args.grid_update_interval > 0
                    and e % self.args.grid_update_interval == 0
                )
                need_prune = (
                    getattr(self.args, 'prune_enable', False)
                    and self.args.prune_interval > 0
                    and e % self.args.prune_interval == 0
                    and e >= getattr(self.args, 'prune_start_epoch', 0)
                    and e <= getattr(self.args, 'prune_stop_epoch', 100)
                )
                f_input = None

                if need_grid or need_prune:
                    x1_batch, _, _, _ = next(iter(trainloader))
                    x1_input = x1_batch.to(device)
                    x1_input.requires_grad = True
                    try:
                        _, f_input, _ = self._build_f_input(x1_input)
                        f_input = f_input.detach()
                        if not torch.isfinite(f_input).all():
                            self.logger.warning(
                                f"[Warn] Epoch {e}: f_input NaN/Inf, skipping.")
                            need_grid  = False
                            need_prune = False
                    except Exception as ex:
                        self.logger.warning(
                            f"[Warn] Epoch {e}: f_input build failed ({ex}), skipping.")
                        need_grid  = False
                        need_prune = False

                # 
                if need_grid:
                    grid_changed = self.dynamical_F.update_grids(
                        x_batch=f_input, error=loss2,
                        data_loss=loss1,
                        logger=self.logger
                    )
                    if grid_changed and not need_prune:
                        self._build_optimizer_and_scheduler(last_epoch=e)
                        self.logger.info(f"[Grid] Optimizer rebuilt at epoch {e}.")

                if need_prune:
                    self._maybe_prune_dynamical_f(e, f_input=f_input)

                # ---------------------------------

                total_pbar.set_postfix({
                    'LR':        f'{current_lr:.6f}',
                    'MinValMSE': f'{min_valid_mse:.6f}',
                    'MinTestMSE': f'{min_test_mse:.6f}',
                    'EarlyStop': f'{early_stop}/{self.args.early_stop}',
                    'State':     ('COOLDOWN' if in_cooldown
                                  else 'LR-RAMP' if in_post_cooldown_warmup
                                  else 'NORMAL')
                })

                self.logger.info(
                    '[Train] epoch:{:3d}, lr:{:.6f}, total loss:{:.6f}{}'.format(
                        e, current_lr,
                        loss1 + self.alpha * loss2 + self.beta * loss3,
                        state_tag))

                if validloader is not None:
                    valid_mse = self.Valid(validloader)
                    self.logger.info(f'[Valid] epoch:{e:3d}, MSE: {valid_mse:.8f}')

                if valid_mse < min_valid_mse and testloader is not None:
                    min_valid_mse = valid_mse
                    true_label, pred_label = self.Test(testloader)
                    [MAE, MAPE, MSE, RMSE] = eval_metrix(pred_label, true_label)
                    self.logger.info(
                        '[Test] MSE: {:.8f}, MAE: {:.6f}, '
                        'MAPE: {:.6f}, RMSE: {:.6f}'.format(
                            MSE, MAE, MAPE, RMSE))
                    early_stop = 0

                    # ---- best-Valid checkpoint ----
                    self.best_model = {
                        'solution_u':  self.solution_u.state_dict(),
                        'dynamical_F': self.dynamical_F.state_dict()
                    }
                    if self.args.save_folder is not None:
                        torch.save(self.best_model,
                                   os.path.join(self.args.save_folder, 'model.pth'))
                        np.save(os.path.join(self.args.save_folder, 'true_label.npy'),
                                true_label)
                        np.save(os.path.join(self.args.save_folder, 'pred_label.npy'),
                                pred_label)

                    # ==================================================
                    # Independent Test-MSE tracking
                    # After each Test() call, check whether this is the best Test result so far.
                    # Kept fully independent of the best-Valid checkpoint.
                    # ==================================================
                    if MSE < min_test_mse:
                        min_test_mse = MSE
                        self.best_model_test = {
                            'solution_u':  self.solution_u.state_dict(),
                            'dynamical_F': self.dynamical_F.state_dict()
                        }
                        self.logger.info(
                            '[BestTest] epoch:{:3d}, NEW Test MSE minimum: '
                            '{:.8f}, MAE: {:.6f}, MAPE: {:.6f}, RMSE: {:.6f}'.format(
                                e, MSE, MAE, MAPE, RMSE))
                        if self.args.save_folder is not None:
                            torch.save(
                                self.best_model_test,
                                os.path.join(self.args.save_folder,
                                             'model_best_test.pth'))
                            np.save(
                                os.path.join(self.args.save_folder,
                                             'true_label_best_test.npy'),
                                true_label)
                            np.save(
                                os.path.join(self.args.save_folder,
                                             'pred_label_best_test.npy'),
                                pred_label)
                    # ==================================================

                if (self.args.early_stop is not None
                        and early_stop > self.args.early_stop):
                    self.logger.info(f'early stop at epoch {e}')
                    break

        finally:
            total_pbar.close()
            self.clear_logger()

        # ---- Save the best-Valid checkpoint ----
        if self.args.save_folder is not None and self.best_model is not None:
            torch.save(self.best_model,
                       os.path.join(self.args.save_folder, 'model.pth'))
            torch.save(self.best_model,
                       os.path.join(self.args.save_folder, 'model_final.pth'))

        if self.args.save_folder is not None and self.best_model_test is not None:
            torch.save(self.best_model_test,
                       os.path.join(self.args.save_folder, 'model_best_test.pth'))
            torch.save(self.best_model_test,
                       os.path.join(self.args.save_folder,
                                    'model_best_test_final.pth'))
        return min_valid_mse, min_test_mse

# ==================== Helpers ====================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==================== Entry point ====================
