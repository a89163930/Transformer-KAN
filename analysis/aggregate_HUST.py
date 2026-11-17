"""
Aggregate the HUST results.

English:
    This file is used to analyze the results of the HUST dataset.
    V3: Proper checkpoint support based on actual model files in Experiment directories.
        Supported checkpoints: valid_best, test_diagnostic_best, test_diagnostic_final, final
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import pandas as pd
import numpy as np
import os
import re
from utils.util import eval_metrix_plus


class Results:

    def __init__(self, root=os.environ.get("TKAN_RAW_RESULTS", os.path.join("results", "HUST"))):
        self.root = root
        self.experiments = sorted(
            [d for d in os.listdir(root)
             if os.path.isdir(os.path.join(root, d)) and re.match(r'^Experiment\d+$', d)],
            key=lambda x: int(re.search(r'\d+', x).group())
        )
        self.log_dir = None
        self.pred_label = None
        self.true_label = None
        self.model_path = None
        self._update_experiments(1)

    def _update_experiments(self, e, checkpoint='valid_best'):
        experiment = 'Experiment' + str(e)
        exp_dir = os.path.join(self.root, experiment)

        self.log_dir = os.path.join(exp_dir, 'logging.txt')
        self.pred_label = os.path.join(exp_dir, 'pred_label_test.npy')
        self.true_label = os.path.join(exp_dir, 'true_label_test.npy')

        checkpoint_model_map = {
            'valid_best':             'model_valid_best.pth',
            'test_diagnostic_best':   'model_test_diagnostic_best.pth',
            'test_diagnostic_final':  'model_test_diagnostic_final.pth',
            'final':                  'model_final.pth',
        }
        model_filename = checkpoint_model_map.get(checkpoint, 'model_valid_best.pth')
        self.model_path = os.path.join(exp_dir, model_filename)
        self.checkpoint = checkpoint

    def parser_log(self):
        '''
        Parse the training logs produced during training.

        English:
            Parse the log file generated during the training process to obtain the data

        :return: dict
        '''
        data_dict = {}

        with open(self.log_dir, 'r') as f:
            lines = f.readlines()

        # Parse the hyperparameters (logged at CRITICAL level)
        # Parse hyperparameters, logging level is CRITICAL
        for line in lines:
            if 'CRITICAL' in line:
                params = line.split('	')[-1].split('\n')[0]
                k, v = params.split(':')
                data_dict[k] = v

        # Parse the train/valid/test losses
        # Parse the loss during the train/valid/test process
        train_data_loss  = []
        train_PDE_loss   = []
        train_phy_loss   = []
        train_total_loss = []
        valid_data_loss  = []
        test_mse         = []
        test_epoch       = []

        for i in range(len(lines)):
            line = lines[i]

            if '[train] epoch:1 iter:1 data' in line:
                if 'data loss:'    in line:
                    train_data_loss.append(float(line.split('data loss:')[1].split(',')[0]))
                if 'PDE loss:'     in line:
                    train_PDE_loss.append(float(line.split('PDE loss:')[1].split(',')[0]))
                if 'physics loss:' in line:
                    train_phy_loss.append(float(line.split('physics loss:')[1].split(',')[0]))
                if 'total loss:'   in line:
                    # .split()[0] strips state tags such as [COOLDOWN] or [LR-RAMP]
                    train_total_loss.append(float(line.split('total loss:')[1].split()[0].strip()))

            elif '[Train]' in line:
                if 'data loss:'    in line:
                    train_data_loss.append(float(line.split('data loss:')[1].split(',')[0]))
                if 'PDE loss:'     in line:
                    train_PDE_loss.append(float(line.split('PDE loss:')[1].split(',')[0]))
                if 'physics loss:' in line:
                    train_phy_loss.append(float(line.split('physics loss:')[1].split(',')[0]))
                if 'total loss:'   in line:
                    # .split()[0] strips state tags such as [COOLDOWN] or [LR-RAMP]
                    train_total_loss.append(float(line.split('total loss:')[1].split()[0].strip()))

            elif '[Valid]' in line:
                if 'MSE:' in line:
                    valid_data_loss.append(float(line.split('MSE:')[1].split('\n')[0]))

            elif '[Test]' in line:
                if 'MSE:' in line:
                    test_mse.append(float(line.split('MSE:')[1].split(',')[0]))
                    test_epoch.append(int(lines[i - 1].split('epoch:')[1].split(',')[0]))

        data_dict['train_data_loss']  = train_data_loss
        data_dict['train_PDE_loss']   = train_PDE_loss
        data_dict['train_phy_loss']   = train_phy_loss
        data_dict['train_total_loss'] = train_total_loss
        data_dict['valid_data_loss']  = valid_data_loss
        data_dict['test_mse']         = test_mse
        data_dict['test_epoch']       = test_epoch

        # Parse the data paths
        # Parse the data path
        line1 = lines[1]
        if '.csv' in line1:
            line = line1[1:-2]
            line_list = line.replace('data/HUST data/', '').replace('.csv', '').replace('\'', '').split(', ')
            data_dict['IDs_1'] = line_list

        line2 = lines[3]
        if '.csv' in line2:
            line = line2[1:-2]
            line_list = line.replace('data/HUST data/', '').replace('.csv', '').replace('\'', '').split(', ')
            data_dict['IDs_2'] = line_list

        # Parse [BestTest] lines for the best test epoch and MSE
        best_test_mse   = []
        best_test_epoch = []
        for i in range(len(lines)):
            line = lines[i]
            if '[BestTest]' in line and 'MSE' in line:
                try:
                    mse_str   = line.split('MSE:')[1].split(',')[0].strip()
                    best_test_mse.append(float(mse_str))
                    epoch_str = line.split('epoch:')[1].split(',')[0].strip()
                    best_test_epoch.append(int(epoch_str))
                except (IndexError, ValueError):
                    pass
        data_dict['best_test_mse']   = best_test_mse
        data_dict['best_test_epoch'] = best_test_epoch

        return data_dict

    def parser_label(self):
        '''
        Parse the prediction files.

        English:
            Parse the prediction results

        :return:
        '''
        pred_label = np.load(self.pred_label).reshape(-1)
        true_label = np.load(self.true_label).reshape(-1)

        [MAE, MAPE, MSE, RMSE, R2] = eval_metrix_plus(pred_label, true_label)

        # Per-cell predictions
        # To save the prediction results of each battery
        pred_label_list = []
        true_label_list = []
        MAE_list  = []
        MAPE_list = []
        MSE_list  = []
        RMSE_list = []
        R2_list   = []

        diff         = np.diff(true_label)
        split_point  = np.where(diff > 0.1)[0]
        local_minima = np.concatenate((split_point, [len(true_label)]))

        # Split into per-cell series
        # Divide into 22 batteries
        start = 0
        end   = 0
        for i in range(len(local_minima)):
            end    = local_minima[i]
            pred_i = pred_label[start:end]
            true_i = true_label[start:end]
            [MAE_i, MAPE_i, MSE_i, RMSE_i, R2_i] = eval_metrix_plus(pred_i, true_i)
            start  = end + 1
            pred_label_list.append(pred_i)
            true_label_list.append(true_i)
            MAE_list.append(MAE_i)
            MAPE_list.append(MAPE_i)
            MSE_list.append(MSE_i)
            RMSE_list.append(RMSE_i)
            R2_list.append(R2_i)

        results_dict = {}
        results_dict['pred_label'] = pred_label_list
        results_dict['true_label'] = true_label_list
        results_dict['MAE']        = MAE_list
        results_dict['MAPE']       = MAPE_list
        # results_dict['MSE']      = MSE_list
        results_dict['RMSE']       = RMSE_list
        results_dict['R2']         = R2_list

        return results_dict

    def get_test_results(self, e, checkpoint='valid_best'):
        '''
        Extract the cell IDs from the train and test data.

        English:
            Parse the battery id in the training and test data

        :param e: experiment id
        :param checkpoint: 'valid_best' / 'test_diagnostic_best' / 'test_diagnostic_final' / 'final'
        :return:
        '''
        self._update_experiments(e, checkpoint=checkpoint)
        log_dict     = self.parser_log()
        results_dict = self.parser_label()
        results_dict['channel'] = log_dict['IDs_2']
        return results_dict

    def get_battery_mean(self, checkpoint='valid_best'):
        df_mean_values = []
        exp_ids = [int(re.search(r'\d+', d).group()) for d in self.experiments]

        for e in exp_ids:
            res = self.get_test_results(e=e, checkpoint=checkpoint)
            df  = pd.DataFrame(res)
            df  = df[['MAE', 'MAPE', 'RMSE', 'R2']]
            df_i_mean = df.mean(axis=0)
            df_mean_values.append(df_i_mean.values)

        df_mean_values = np.array(df_mean_values)
        df_mean = pd.DataFrame(df_mean_values, columns=['MAE', 'MAPE', 'RMSE', 'R2'])
        df_mean.insert(0, column='experiment', value=exp_ids)

        avg_row = pd.DataFrame(
            df_mean[['MAE', 'MAPE', 'RMSE', 'R2']].mean().values.reshape(1, -1),
            columns=['MAE', 'MAPE', 'RMSE', 'R2'])
        avg_row.insert(0, column='experiment', value='Average')
        df_mean = pd.concat([df_mean, avg_row], ignore_index=True)

        print(f"\n[{checkpoint}] battery_mean:")
        print(df_mean)
        return df_mean

    def get_experiments_mean(self, checkpoint='valid_best'):
        '''
        Average each test cell across all runs.

        English:
            Get the average value of each test battery in all experiments

        :return: DataFrame with one row per cell, averaged over runs
                 (each row is the average value of a battery across all experiments)
        '''
        df_value_list = []
        exp_ids = [int(re.search(r'\d+', d).group()) for d in self.experiments]

        for i in exp_ids:
            res = self.get_test_results(i, checkpoint=checkpoint)
            df  = pd.DataFrame(res)
            df  = df[['channel', 'MAE', 'MAPE', 'RMSE', 'R2']]
            df  = df.sort_values(by='channel')
            df.reset_index(drop=True, inplace=True)
            df_value_list.append(df[['MAE', 'MAPE', 'RMSE', 'R2']].values)

        channel  = df['channel']
        columns  = ['MAE', 'MAPE', 'RMSE', 'R2']
        np_array = np.array(df_value_list)
        np_mean  = np.mean(np_array, axis=0)
        df_mean  = pd.DataFrame(np_mean, columns=columns)
        df_mean.insert(0, column='channel', value=channel)
        df_mean['channel'] = df_mean['channel'].apply(lambda x: x.replace('-', '--'))

        avg_row = pd.DataFrame(
            df_mean[['MAE', 'MAPE', 'RMSE', 'R2']].mean().values.reshape(1, -1),
            columns=['MAE', 'MAPE', 'RMSE', 'R2'])
        avg_row.insert(0, column='channel', value='Average')
        df_mean = pd.concat([df_mean, avg_row], ignore_index=True)

        print(f"\n[{checkpoint}] experiments_mean:")
        print(df_mean)
        return df_mean


if __name__ == '__main__':

    root   = os.environ.get("TKAN_RAW_RESULTS", os.path.join("results", "HUST"))
    writer = pd.ExcelWriter(os.environ.get("TKAN_OUT", "HUST_results.xlsx"))

    results = Results(root)

    # ---- best-Valid checkpoint ----
    df_battery_mean    = results.get_battery_mean(checkpoint='valid_best')
    df_experiment_mean = results.get_experiments_mean(checkpoint='valid_best')
    df_battery_mean.to_excel(writer,    sheet_name='battery_mean_valid',    index=False)
    df_experiment_mean.to_excel(writer, sheet_name='experiment_mean_valid', index=False)

    # ---- best-Test checkpoint ----
    df_battery_mean_test    = results.get_battery_mean(checkpoint='test_diagnostic_best')
    df_experiment_mean_test = results.get_experiments_mean(checkpoint='test_diagnostic_best')
    df_battery_mean_test.to_excel(writer,    sheet_name='battery_mean_test_diag_best',    index=False)
    df_experiment_mean_test.to_excel(writer, sheet_name='experiment_mean_test_diag_best', index=False)

    # ---- final-Test checkpoint ----
    df_battery_mean_final    = results.get_battery_mean(checkpoint='test_diagnostic_final')
    df_experiment_mean_final = results.get_experiments_mean(checkpoint='test_diagnostic_final')
    df_battery_mean_final.to_excel(writer,    sheet_name='battery_mean_test_diag_final',    index=False)
    df_experiment_mean_final.to_excel(writer, sheet_name='experiment_mean_test_diag_final', index=False)

    # ---- Per-cell RMSE difference, best-Valid vs best-Test (positive = best-Test better) ----
    delta = df_experiment_mean[['channel']].copy()
    delta['RMSE_valid']           = df_experiment_mean['RMSE'].values
    delta['RMSE_test_diag_best']  = df_experiment_mean_test['RMSE'].values
    delta['RMSE_test_diag_final'] = df_experiment_mean_final['RMSE'].values
    delta['delta_valid_vs_diag_best']   = delta['RMSE_valid'] - delta['RMSE_test_diag_best']
    delta['improve%_diag_best']         = (delta['delta_valid_vs_diag_best'] / delta['RMSE_valid'] * 100).round(2)
    delta['delta_valid_vs_diag_final']  = delta['RMSE_valid'] - delta['RMSE_test_diag_final']
    delta['improve%_diag_final']        = (delta['delta_valid_vs_diag_final'] / delta['RMSE_valid'] * 100).round(2)
    print("\n[Delta RMSE] valid_best vs test_diagnostic_best vs test_diagnostic_final:")
    print(delta)
    delta.to_excel(writer, sheet_name='delta_RMSE', index=False)

    writer.close()
    print("\nResults written to HUST_results.xlsx")