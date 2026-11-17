"""iTransformer baseline: data-driven only.
"""
import sys, os as _os
_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch, torch.nn as nn, numpy as np
from utils.util import AverageMeter, get_logger, eval_metrix
from Model.base import LR_Scheduler
device = 'cuda' if torch.cuda.is_available() else 'cpu'


class FeatureWiseEmbedding(nn.Module):
    def __init__(self, num_features, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, d_model))
        self.bias = nn.Parameter(torch.empty(num_features, d_model))
        nn.init.xavier_normal_(self.weight); nn.init.zeros_(self.bias)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight + self.bias


class iTransformerEncoder(nn.Module):
    def __init__(self, d_model=128, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation=nn.GELU(), norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x)


class iTransformerRegressor(nn.Module):
    def __init__(self, input_dim=17, d_model=128, nhead=8, num_layers=3, dropout=0.2):
        super().__init__()
        self.embedding = FeatureWiseEmbedding(input_dim, d_model)
        self.transformer = iTransformerEncoder(d_model, nhead, num_layers, d_model*2, dropout)
        self.head = nn.Sequential(
            nn.Linear(d_model * input_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)       # (B, F, D)
        x = x.reshape(x.size(0), -1)  # flatten
        return self.head(x)


class PINN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        if args.save_folder and not _os.path.exists(args.save_folder):
            _os.makedirs(args.save_folder)
        log_dir = args.log_dir if args.save_folder is None else _os.path.join(args.save_folder, args.log_dir)
        self.logger = get_logger(log_dir)
        self._save_args()

        self.model = iTransformerRegressor(
            input_dim=17, d_model=args.F_hidden_dim, nhead=args.F_nhead,
            num_layers=args.F_layers_num, dropout=args.dropout
        ).to(device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=1e-5)
        self.scheduler = LR_Scheduler(self.optimizer, args.warmup_epochs, args.warmup_lr,
                                      args.epochs, args.lr, args.final_lr)
        self.loss_func = nn.MSELoss()
        self.best_model = None

    def _save_args(self):
        if hasattr(self, 'args') and hasattr(self, 'logger'):
            self.logger.info("=" * 60)
            self.logger.info("  Model: itransformer_baseline")
            self.logger.info("=" * 60)
            self.logger.info("Args:")
            for k, v in self.args.__dict__.items():
                self.logger.info(f"  {k}:{v}")

    def clear_logger(self):
        if self.logger.handlers:
            self.logger.removeHandler(self.logger.handlers[0])
            self.logger.handlers.clear()

    def load_model(self, model_path):
        ckpt = torch.load(model_path)
        self.model.load_state_dict(ckpt['model'])
        for p in self.model.parameters(): p.requires_grad = True

    def forward(self, x):
        """Alias of predict(), so the module can be called directly."""
        return self.predict(x)

    def predict(self, x):
        return self.model(x)

    def Test(self, testloader):
        self.eval()
        true_label, pred_label = [], []
        with torch.no_grad():
            for x1, _, y1, _ in testloader:
                x1 = x1.to(device)
                u = self.predict(x1)
                true_label.append(y1)
                pred_label.append(u.cpu().detach().numpy())
        return np.concatenate(true_label), np.concatenate(pred_label)

    def Valid(self, validloader):
        self.eval()
        true_label, pred_label = [], []
        with torch.no_grad():
            for x1, _, y1, _ in validloader:
                x1 = x1.to(device)
                u = self.predict(x1)
                true_label.append(y1)
                pred_label.append(u.cpu().detach().numpy())
        return self.loss_func(torch.tensor(np.concatenate(pred_label)),
                              torch.tensor(np.concatenate(true_label))).item()

    def train_one_epoch(self, epoch, dataloader):
        self.train()
        loss_meter = AverageMeter()
        for x1, _, y1, _ in dataloader:
            x1, y1 = x1.to(device), y1.to(device)
            u = self.predict(x1)
            loss = self.loss_func(u, y1)
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            loss_meter.update(loss.item())
        return loss_meter.avg

    def Train(self, trainloader, testloader=None, validloader=None):
        min_valid_mse = 10.0; valid_mse = 10.0; early_stop = 0
        for e in range(1, self.args.epochs + 1):
            early_stop += 1
            loss = self.train_one_epoch(e, trainloader)
            current_lr = self.scheduler.step()
            self.logger.info('[Train] epoch:{:3d}, lr:{:.6f}, loss:{:.6f}'.format(e, current_lr, loss))
            if validloader:
                valid_mse = self.Valid(validloader)
                self.logger.info('[Valid] epoch:{:3d}, MSE: {:.8f}'.format(e, valid_mse))
            if valid_mse < min_valid_mse and testloader:
                min_valid_mse = valid_mse
                tl, pl = self.Test(testloader)
                MAE, MAPE, MSE, RMSE = eval_metrix(pl, tl)
                self.logger.info('[Test] MSE: {:.8f}, MAE: {:.6f}, MAPE: {:.6f}, RMSE: {:.6f}'.format(MSE, MAE, MAPE, RMSE))
                early_stop = 0
                self.best_model = {'model': self.model.state_dict()}
                if self.args.save_folder:
                    torch.save(self.best_model, _os.path.join(self.args.save_folder, 'model.pth'))
                    np.save(_os.path.join(self.args.save_folder, 'true_label.npy'), tl)
                    np.save(_os.path.join(self.args.save_folder, 'pred_label.npy'), pl)
            if self.args.early_stop and early_stop > self.args.early_stop:
                self.logger.info('early stop at epoch {}'.format(e)); break
        self.clear_logger()
        if self.args.save_folder and self.best_model:
            torch.save(self.best_model, _os.path.join(self.args.save_folder, 'model.pth'))
        return min_valid_mse, valid_mse
