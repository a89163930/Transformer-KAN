"""Transformer-KAN variant that embeds each input feature as a separate token.
"""
import sys
import os as _os
_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch, torch.nn as nn, numpy as np, os, math
from torch.autograd import grad
from utils.util import AverageMeter, get_logger, eval_metrix
from Model.base import LR_Scheduler
from Model.kan_core import Dynamical_F_KAN
device = 'cuda' if torch.cuda.is_available() else 'cpu'


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class FeatureWiseEmbedding(nn.Module):
    """One token per feature: x [B,17] -> [B,17,d_model]"""
    def __init__(self, input_dim=17, d_model=128):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, d_model))

    def forward(self, x):
        # x: [B, 17] -> [B, 17, 1] * [17, d_model] + [17, d_model] -> [B, 17, d_model]
        return x.unsqueeze(-1) * self.weight + self.bias


class PINN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        d_model = args.F_hidden_dim
        nhead = args.F_nhead
        num_layers = args.F_layers_num
        dropout = args.dropout

        # ---- Per-feature token embedding (sequence length 17) ----
        self.input_proj = FeatureWiseEmbedding(17, d_model).to(device)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout).to(device)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers).to(device)
        self.head = nn.Linear(d_model, 1).to(device)

        # ---- Dynamics: KAN (162 dims, with h_feat coupling) ----
        f_input_dim = 17 + 1 + 16 + d_model  # xt+u+u_x+h_feat
        self.dynamical_F = Dynamical_F_KAN(
            f_input_dim, args.hidden_dims, 1, args.grid_size, args.spline_order).to(device)

        state_params = (list(self.input_proj.parameters()) + list(self.transformer.parameters())
                        + list(self.head.parameters()))
        self.opt1 = torch.optim.Adam(state_params, lr=args.warmup_lr)
        self.opt2 = torch.optim.Adam(self.dynamical_F.parameters(), lr=args.lr)
        self.scheduler = LR_Scheduler(self.opt1, args.warmup_epochs, args.warmup_lr,
                                       args.epochs, args.lr, args.final_lr)

        self.loss_func = nn.MSELoss()
        self.relu = nn.ReLU()
        self.alpha, self.beta = args.alpha, args.beta
        os.makedirs(args.save_folder or '.', exist_ok=True)
        self.logger = get_logger(os.path.join(args.save_folder or '.', args.log_dir))
        self.best_model = None

    def _save_args(self):
        if hasattr(self, 'args') and hasattr(self, 'logger'):
            self.logger.info("=" * 60)
            self.logger.info("  Model: transformer_kan_per_feature")
            self.logger.info("=" * 60)
            for k, v in self.args.__dict__.items():
                self.logger.info(f"  {k}:{v}")

    def predict(self, x):
        x = self.input_proj(x)            # [B, 17] -> [B, 17, d_model]
        x = self.pos_enc(x)
        x = self.transformer(x)           # [B, 17, d_model]
        return self.head(x.mean(dim=1))   # mean pooling -> [B, 1]

    def predict_with_feature(self, x):
        """Returns (u, h_feat); h_feat is the Transformer hidden representation after mean pooling."""
        x = self.input_proj(x)            # [B, 17, d_model]
        x = self.pos_enc(x)
        h = self.transformer(x)           # [B, 17, d_model]
        u = self.head(h.mean(dim=1))      # [B, 1]
        return u, h.mean(dim=1)           # [B, 1], [B, d_model]

    def forward(self, xt):
        xt.requires_grad = True
        x, t = xt[:, :-1], xt[:, -1:]
        u, h_feat = self.predict_with_feature(xt)
        u_t = grad(u.sum(), t, create_graph=True, only_inputs=True, allow_unused=True)[0]
        u_x = grad(u.sum(), x, create_graph=True, only_inputs=True, allow_unused=True)[0]
        if u_t is None: u_t = torch.zeros_like(t)
        if u_x is None: u_x = torch.zeros_like(x)
        uc = torch.tanh(torch.nan_to_num(u, nan=0., posinf=10., neginf=-10.))
        uxc = torch.tanh(torch.nan_to_num(u_x, nan=0., posinf=10., neginf=-10.))
        F = self.dynamical_F(torch.cat([xt, uc, uxc, h_feat.detach()], dim=1))
        return u, u_t - F

    def train_one_epoch(self, e, dl):
        self.train()
        m1, m2, m3 = AverageMeter(), AverageMeter(), AverageMeter()
        for x1, x2, y1, y2 in dl:
            x1, x2, y1, y2 = x1.to(device), x2.to(device), y1.to(device), y2.to(device)
            u1, f1 = self.forward(x1)
            u2, f2 = self.forward(x2)
            l1 = 0.5 * self.loss_func(u1, y1) + 0.5 * self.loss_func(u2, y2)
            l2 = 0.5 * self.loss_func(f1, torch.zeros_like(f1)) + 0.5 * self.loss_func(f2, torch.zeros_like(f2))
            l3 = self.relu(torch.mul(u2 - u1, y1 - y2)).mean() if self.beta > 0 else torch.tensor(0., device=device)
            loss = l1 + self.alpha * l2 + self.beta * l3
            self.opt1.zero_grad(); self.opt2.zero_grad(); loss.backward()
            self.opt1.step(); self.opt2.step()
            m1.update(l1.item()); m2.update(l2.item()); m3.update(l3.item())
        return m1.avg, m2.avg, m3.avg

    def Test(self, tl):
        self.eval(); p, t = [], []
        with torch.no_grad():
            for x1, _, y1, _ in tl:
                x1 = x1.to(device); p.append(self.predict(x1).cpu().detach().numpy()); t.append(y1)
        return np.concatenate(t), np.concatenate(p)

    def Valid(self, vl):
        self.eval(); p, t = [], []
        with torch.no_grad():
            for x1, _, y1, _ in vl:
                x1 = x1.to(device); p.append(self.predict(x1).cpu().detach().numpy()); t.append(y1)
        p = np.concatenate(p); t = np.concatenate(t)
        return self.loss_func(torch.tensor(p), torch.tensor(t)).item()

    def Train(self, trainloader, validloader=None, testloader=None):
        best_mse, es = 10, 0
        for e in range(1, self.args.epochs + 1):
            es += 1
            l1, _, _ = self.train_one_epoch(e, trainloader)
            self.scheduler.step()
            current_lr = self.scheduler.get_lr()
            self.logger.info('[Train] epoch:{}, lr:{:.6f}, loss:{:.6f}'.format(e, current_lr, l1))
            if e % 1 == 0 and validloader:
                vm = self.Valid(validloader)
                self.logger.info('[Valid] epoch:{}, MSE: {}'.format(e, vm))
                if vm < best_mse:
                    best_mse, es = vm, 0
                    if testloader and self.args.save_folder:
                        tl, pl = self.Test(testloader)
                        mae, mape, mse, rmse = eval_metrix(pl, tl)
                        self.logger.info('[Test] MSE: {:.8f}, MAE: {:.6f}, MAPE: {:.6f}, RMSE: {:.6f}'.format(mse, mae, mape, rmse))
                        np.save(os.path.join(self.args.save_folder, 'true_label.npy'), tl)
                        np.save(os.path.join(self.args.save_folder, 'pred_label.npy'), pl)
                        self.best_model = {
                            'input_proj': self.input_proj.state_dict(),
                            'transformer': self.transformer.state_dict(),
                            'head': self.head.state_dict(),
                            'dynamical_F': self.dynamical_F.state_dict()
                        }
            if self.args.early_stop and es > self.args.early_stop:
                self.logger.info('early stop at epoch {}'.format(e))
                break
        self.logger.removeHandler(self.logger.handlers[0])
        self.logger.handlers.clear()
        if self.args.save_folder and self.best_model:
            torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))
        if testloader: tl, pl = self.Test(testloader); mse = eval_metrix(pl, tl)[2]
        return best_mse, mse
