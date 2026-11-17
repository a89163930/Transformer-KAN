"""iTransformer encoder with MLP dynamics and physics constraints.
"""
import sys, os as _os
_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path: sys.path.insert(0, _project_root)

import torch, torch.nn as nn, numpy as np, os
from torch.autograd import grad
from utils.util import AverageMeter, get_logger, eval_metrix
from Model.base import LR_Scheduler
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- iTransformer components ---
class FeatureWiseEmbedding(nn.Module):
    def __init__(self, num_features, d_model):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, d_model))
        self.bias = nn.Parameter(torch.empty(num_features, d_model))
        nn.init.xavier_normal_(self.weight); nn.init.zeros_(self.bias)
    def forward(self, x): return x.unsqueeze(-1) * self.weight + self.bias

class iTransformerEncoder(nn.Module):
    def __init__(self, d_model=128, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True, activation=nn.GELU(), norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
    def forward(self, x): return self.encoder(x)

class MLP_Dynamics(nn.Module):
    def __init__(self, d_in, d_h=128, layers=3, dropout=0.2):
        super().__init__()
        s = []
        for i in range(layers):
            s.append(nn.Linear(d_in if i == 0 else d_h, 1 if i == layers-1 else d_h))
            if i < layers - 1: s.extend([nn.SiLU(), nn.Dropout(dropout)])
        self.net = nn.Sequential(*s)
    def forward(self, x): return self.net(x)

class PINN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        if args.save_folder and not os.path.exists(args.save_folder): os.makedirs(args.save_folder)
        log_dir = args.log_dir if args.save_folder is None else os.path.join(args.save_folder, args.log_dir)
        self.logger = get_logger(log_dir)
        self._save_args()

        self.embedding = FeatureWiseEmbedding(17, args.F_hidden_dim).to(device)
        self.transformer = iTransformerEncoder(args.F_hidden_dim, args.F_nhead, args.F_layers_num, args.F_hidden_dim*2, args.dropout).to(device)
        self.predictor = nn.Sequential(nn.Linear(args.F_hidden_dim*17, 64), nn.SiLU(), nn.Dropout(args.dropout), nn.Linear(64, 1)).to(device)

        f_d_in = 17 + 1 + 16  # xt + u + u_x (no h_feat, no coupling)
        self.dynamical_F = MLP_Dynamics(f_d_in, args.F_hidden_dim, args.F_layers_num, args.dropout).to(device)

        self.optimizer = torch.optim.AdamW(list(self.embedding.parameters()) + list(self.transformer.parameters()) + list(self.predictor.parameters()) + list(self.dynamical_F.parameters()), lr=args.lr, weight_decay=1e-5)
        self.scheduler = LR_Scheduler(self.optimizer, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr)
        self.loss_func = nn.MSELoss(); self.relu = nn.ReLU()
        self.alpha = args.alpha; self.beta = args.beta
        self.best_model = None

    def _save_args(self):
        if hasattr(self, 'args') and hasattr(self, 'logger'):
            self.logger.info("=" * 60); self.logger.info("  Model: itransformer_mlp_pinn"); self.logger.info("=" * 60)
            self.logger.info("Args:")
            for k, v in self.args.__dict__.items(): self.logger.info(f"  {k}:{v}")

    def clear_logger(self):
        if self.logger.handlers: self.logger.removeHandler(self.logger.handlers[0]); self.logger.handlers.clear()

    def load_model(self, model_path):
        ckpt = torch.load(model_path)
        self.embedding.load_state_dict(ckpt['embedding'])
        self.transformer.load_state_dict(ckpt['transformer'])
        self.predictor.load_state_dict(ckpt['predictor'])
        self.dynamical_F.load_state_dict(ckpt['dynamical_F'])

    def predict(self, xt): return self.solution_u(xt)

    def solution_u(self, xt): return self.predictor(self.transformer(self.embedding(xt)).reshape(xt.size(0), -1))

    def Test(self, testloader):
        self.eval(); true_label, pred_label = [], []
        with torch.no_grad():
            for x1, _, y1, _ in testloader:
                x1 = x1.to(device); u = self.solution_u(x1)
                true_label.append(y1); pred_label.append(u.cpu().detach().numpy())
        return np.concatenate(true_label), np.concatenate(pred_label)

    def Valid(self, validloader):
        self.eval(); true_label, pred_label = [], []
        with torch.no_grad():
            for x1, _, y1, _ in validloader:
                x1 = x1.to(device); u = self.solution_u(x1)
                true_label.append(y1); pred_label.append(u.cpu().detach().numpy())
        return self.loss_func(torch.tensor(np.concatenate(pred_label)), torch.tensor(np.concatenate(true_label))).item()

    def forward(self, xt):
        xt.requires_grad = True; x = xt[:, :-1]; t = xt[:, -1:]
        u = self.solution_u(xt)
        u_t = grad(u.sum(), t, create_graph=True, only_inputs=True, allow_unused=True)[0]
        u_x = grad(u.sum(), x, create_graph=True, only_inputs=True, allow_unused=True)[0]
        if u_t is None: u_t = torch.zeros_like(t)
        if u_x is None: u_x = torch.zeros_like(x)
        f_input = torch.cat([xt, u, u_x], dim=1)
        F = self.dynamical_F(f_input)
        return u, u_t - F

    def train_one_epoch(self, epoch, dataloader):
        self.train(); l1m = AverageMeter(); l2m = AverageMeter(); l3m = AverageMeter()
        for x1, x2, y1, y2 in dataloader:
            x1, x2, y1, y2 = x1.to(device), x2.to(device), y1.to(device), y2.to(device)
            u1, f1 = self.forward(x1); u2, f2 = self.forward(x2)
            loss1 = 0.5*self.loss_func(u1, y1) + 0.5*self.loss_func(u2, y2)
            loss2 = 0.5*self.loss_func(f1, torch.zeros_like(f1)) + 0.5*self.loss_func(f2, torch.zeros_like(f2))
            loss3 = self.relu(torch.mul(u2-u1, y1-y2)).mean()
            loss = loss1 + self.alpha*loss2 + self.beta*loss3
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            l1m.update(loss1.item()); l2m.update(loss2.item()); l3m.update(loss3.item())
        return l1m.avg, l2m.avg, l3m.avg

    def Train(self, trainloader, testloader=None, validloader=None):
        min_valid_mse = 10.0; valid_mse = 10.0; early_stop = 0
        for e in range(1, self.args.epochs+1):
            early_stop += 1
            l1, l2, l3 = self.train_one_epoch(e, trainloader)
            current_lr = self.scheduler.step()
            self.logger.info('[Train] epoch:{:3d}, lr:{:.6f}, total loss:{:.6f}'.format(e, current_lr, l1+self.alpha*l2+self.beta*l3))
            if validloader:
                valid_mse = self.Valid(validloader)
                self.logger.info('[Valid] epoch:{:3d}, MSE: {:.8f}'.format(e, valid_mse))
            if valid_mse < min_valid_mse and testloader:
                min_valid_mse = valid_mse
                tl, pl = self.Test(testloader)
                MAE, MAPE, MSE, RMSE = eval_metrix(pl, tl)
                self.logger.info('[Test] MSE: {:.8f}, MAE: {:.6f}, MAPE: {:.6f}, RMSE: {:.6f}'.format(MSE, MAE, MAPE, RMSE))
                early_stop = 0
                self.best_model = {'embedding': self.embedding.state_dict(), 'transformer': self.transformer.state_dict(), 'predictor': self.predictor.state_dict(), 'dynamical_F': self.dynamical_F.state_dict()}
                if self.args.save_folder:
                    torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))
                    np.save(os.path.join(self.args.save_folder, 'true_label.npy'), tl)
                    np.save(os.path.join(self.args.save_folder, 'pred_label.npy'), pl)
            if self.args.early_stop and early_stop > self.args.early_stop:
                self.logger.info('early stop at epoch {}'.format(e)); break
        self.clear_logger()
        if self.args.save_folder and self.best_model: torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))
        return min_valid_mse, valid_mse
