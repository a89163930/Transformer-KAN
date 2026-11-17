"""Transformer-KAN with feature coupling but without physics constraints.
"""
import sys
import os as _os
_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch, torch.nn as nn, numpy as np, os, math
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


class PINN(nn.Module):
    """Coupling on, physics off: h_feat is fed to the KAN but no PDE or monotonicity constraint applies."""
    def __init__(self, args):
        super().__init__()
        self.args = args

        d_model = args.F_hidden_dim
        nhead = args.F_nhead
        num_layers = args.F_layers_num
        dropout = args.dropout

        self.input_proj = nn.Linear(17, d_model).to(device)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout).to(device)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers).to(device)
        self.head = nn.Linear(d_model, 1).to(device)

        # KAN dynamics kept (162 dims incl. h_feat) but not used in the loss
        f_input_dim = 17 + 1 + 16 + d_model
        self.dynamical_F = Dynamical_F_KAN(
            f_input_dim, args.hidden_dims, 1, args.grid_size, args.spline_order).to(device)

        # Purely data-driven: single optimiser, MSE loss only
        params_all = (list(self.input_proj.parameters()) + list(self.transformer.parameters())
                      + list(self.head.parameters()) + list(self.dynamical_F.parameters()))
        self.optimizer = torch.optim.Adam(params_all, lr=args.lr)
        self.scheduler = LR_Scheduler(self.optimizer, args.warmup_epochs, args.warmup_lr,
                                       args.epochs, args.lr, args.final_lr)
        self.loss_func = nn.MSELoss()
        os.makedirs(args.save_folder or '.', exist_ok=True)
        self.logger = get_logger(os.path.join(args.save_folder or '.', args.log_dir))
        self.best_model = None

    def _save_args(self):
        if hasattr(self, 'args') and hasattr(self, 'logger'):
            self.logger.info("=" * 60)
            self.logger.info("  Model: transformer_kan_coupling_nophys")
            self.logger.info("=" * 60)
            for k, v in self.args.__dict__.items():
                self.logger.info(f"  {k}:{v}")

    def forward(self, x):
        """Alias of predict(), so the module can be called directly."""
        return self.predict(x)

    def predict(self, x):
        x = self.input_proj(x).unsqueeze(1)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return self.head(x.mean(dim=1))

    def train_one_epoch(self, e, dl):
        self.train()
        m1 = AverageMeter()
        for x1, _, y1, _ in dl:
            x1, y1 = x1.to(device), y1.to(device)
            u1 = self.predict(x1)
            loss = self.loss_func(u1, y1)
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            m1.update(loss.item())
        return m1.avg, 0.0, 0.0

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
                        self.best_model = self.state_dict()
            if self.args.early_stop and es > self.args.early_stop:
                self.logger.info('early stop at epoch {}'.format(e))
                break
        self.logger.removeHandler(self.logger.handlers[0])
        self.logger.handlers.clear()
        if self.args.save_folder and self.best_model:
            torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))
        if testloader: tl, pl = self.Test(testloader); mse = eval_metrix(pl, tl)[2]
        return best_mse, mse
