"""
Pure baseline: CNN with three Conv1d layers and global pooling, no physics
"""
import sys
import os as _os
_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch, torch.nn as nn, numpy as np, os
from utils.util import AverageMeter, get_logger, eval_metrix
from Model.base import LR_Scheduler
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class PINN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.conv = nn.Sequential(nn.Conv1d(1,args.F_hidden_dim//4,3,padding=1),nn.SiLU(),nn.Conv1d(args.F_hidden_dim//4,args.F_hidden_dim//2,3,padding=1),nn.SiLU(),nn.Conv1d(args.F_hidden_dim//2,args.F_hidden_dim,3,padding=1),nn.SiLU()).to(device)
        self.pool = nn.AdaptiveAvgPool1d(1).to(device)
        self.head = nn.Linear(args.F_hidden_dim,1).to(device)
        params = list(self.conv.parameters())+list(self.pool.parameters())+list(self.head.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)
        self.scheduler = LR_Scheduler(self.optimizer, args.warmup_epochs, args.warmup_lr, args.epochs, args.lr, args.final_lr)
        self.loss_func = nn.MSELoss()
        os.makedirs(args.save_folder or '.', exist_ok=True)
        self.logger = get_logger(os.path.join(args.save_folder or '.', args.log_dir))
        self.best_model = None


    def predict(self, x): return self.head(self.pool(self.conv(x.unsqueeze(1))).squeeze(-1))
    def forward(self, xt): return self.predict(xt), torch.zeros(xt.shape[0],1,device=device)

    def train_one_epoch(self, e, dl):
        self.train(); m = AverageMeter()
        for x1, _, y1, _ in dl:
            x1, y1 = x1.to(device), y1.to(device)
            loss = self.loss_func(self.predict(x1), y1)
            self.optimizer.zero_grad(); loss.backward(); self.optimizer.step()
            m.update(loss.item())
        return m.avg, 0.0, 0.0

    def Test(self, tl):
        self.eval(); p, t = [], []
        with torch.no_grad():
            for x1,_,y1,_ in tl: x1=x1.to(device); p.append(self.predict(x1).cpu().detach().numpy()); t.append(y1)
        return np.concatenate(t), np.concatenate(p)

    def Valid(self, vl):
        self.eval(); p, t = [], []
        with torch.no_grad():
            for x1,_,y1,_ in vl: x1=x1.to(device); p.append(self.predict(x1).cpu().detach().numpy()); t.append(y1)
        p=np.concatenate(p); t=np.concatenate(t)
        return self.loss_func(torch.tensor(p), torch.tensor(t)).item()

    def Train(self, trainloader, validloader=None, testloader=None):
        best_mse, es = 10, 0
        for e in range(1, self.args.epochs+1):
            es += 1
            l1, _, _ = self.train_one_epoch(e, trainloader)
            current_lr = self.scheduler.step()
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
                        np.save(os.path.join(self.args.save_folder,'true_label.npy'), tl)
                        np.save(os.path.join(self.args.save_folder,'pred_label.npy'), pl)
                        self.best_model = self.state_dict()
            if self.args.early_stop and es > self.args.early_stop:
                self.logger.info('early stop at epoch {}'.format(e))
                break
        self.logger.removeHandler(self.logger.handlers[0])
        self.logger.handlers.clear()
        if self.args.save_folder and self.best_model:
            torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))
        if testloader: tl, pl = self.Test(testloader); mse = eval_metrix(pl,tl)[2]
        return best_mse, mse
