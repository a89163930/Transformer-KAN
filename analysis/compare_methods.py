'''
Parse the comparison results.

English:
Parse the results of the comparative experiment
'''
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent

# Add the root to sys.path
sys.path.append(str(project_root))
import pandas as pd
import numpy as np
import os
from utils.util import eval_metrix
import matplotlib.pyplot as plt

class Results:
    def __init__(self,root=os.environ.get("TKAN_RAW_RESULTS", os.path.join("results", "XJTU")),gap=0.07):
        self.root = root
        self.experiments = os.listdir(root)
        self.dataset = root.split('/')[-2]
        self.gap = gap
        self.log_dir = None
        self.pred_label = None
        self.true_label = None
        self._update_experiments(1)

    def _update_experiments(self,train_batch=0,test_batch=1,experiment=1):
        if  'XJTU' in self.dataset or 'TJU' in self.dataset:
            subfolder = f'{train_batch}-{test_batch}/Experiment{experiment}'
        else:
            subfolder = f'Experiment{experiment}'
        self.log_dir = os.path.join(self.root, subfolder,'logging.txt')
        self.pred_label = os.path.join(self.root, subfolder,'pred_label.npy')
        self.true_label = os.path.join(self.root, subfolder,'true_label.npy')

    def parser_log(self):
        '''
        Parse the training logs produced during training.
        English:
        parse the log file generated during the training process to obtain the data
        :return: dict
        '''
        data_dict = {}

        with open(self.log_dir, 'r') as f:
            lines = f.readlines()

        # Parse the hyperparameters (logged at CRITICAL level)
        # Parse hyperparameters, logging level is CRITICAL
        for line in lines:
            if 'CRITICAL' in line:
                params = line.split('\t')[-1].split('\n')[0]
                k, v = params.split(':')
                data_dict[k] = v

        # Parse the train/valid/test losses
        # Parse the loss during the train/valid/test process
        train_data_loss = []
        valid_data_loss = []


        # Loss at the first iteration
        # The loss of the first iter
        for i in range(len(lines)):
            line = lines[i]
            if '[train] epoch:1 iter:1 data' in line:
                train_data_loss.append(float(line.split('data loss:')[1].split('\n')[0]))

            elif '[Train]' in line:
                train_data_loss.append(float(line.split('data loss:')[1].split('\n')[0]))
            elif '[Valid]' in line:
                valid_data_loss.append(float(line.split('data loss:')[1].split('\n')[0]))

        data_dict['train_data_loss'] = train_data_loss

        data_dict['valid_data_loss'] = valid_data_loss


        # Parse the data paths
        # Parse the data path
        line1 = lines[1]
        if '.csv' in line1:
            line = line1[1:-2]
            line_list = line.replace(f'data/{self.dataset} data/', '').replace('.csv','').replace('\'','').split(', ')
            data_dict['IDs_1'] = line_list

        line2 = lines[3]
        if '.csv' in line2:
            line = line2[1:-2]
            line_list = line.replace(f'data/{self.dataset} data/', '').replace('.csv', '').replace('\'', '').split(', ')
            for i in range(len(line_list)):
                line_list[i] = line_list[i].split('\\')[-1]
            data_dict['IDs_2'] = line_list

        return data_dict

    def parser_label(self):
        '''
        Parse the prediction files.
        Parse the prediction results
        :return:
        '''
        pred_label = np.load(self.pred_label).reshape(-1)
        true_label = np.load(self.true_label).reshape(-1)


        # Per-cell predictions
        # To save the prediction results of each battery
        pred_label_list = []
        true_label_list = []
        MAE_list = []
        MAPE_list = []
        MSE_list = []
        RMSE_list = []

        diff = np.diff(true_label)
        split_point = np.where(diff > self.gap)[0]
        local_minima = np.concatenate((split_point, [len(true_label)]))

        start = 0
        end = 0
        for i in range(len(local_minima)):
            end = local_minima[i]
            pred_i = pred_label[start:end]
            true_i = true_label[start:end]
            [MAE_i, MAPE_i, MSE_i, RMSE_i] = eval_metrix(pred_i, true_i)
            start = end + 1

            pred_label_list.append(pred_i)
            true_label_list.append(true_i)
            MAE_list.append(MAE_i)
            MAPE_list.append(MAPE_i)
            MSE_list.append(MSE_i)
            RMSE_list.append(RMSE_i)

        results_dict = {}
        results_dict['pred_label'] = pred_label_list
        results_dict['true_label'] = true_label_list
        results_dict['MAE'] = MAE_list
        results_dict['MAPE'] = MAPE_list
        # results_dict['MSE'] = MSE_list
        results_dict['RMSE'] = RMSE_list

        return results_dict


    def get_test_results(self,train=0,test=1,e=1):
        '''
        Extract the cell IDs from the train and test data.
        English:
        Parse the battery id in the training and test data
        :param e: experiment id
        :return:
        '''
        self._update_experiments(train_batch=train,test_batch=test,experiment=e)
        log_dict = self.parser_log()
        results_dict = self.parser_label()
        results_dict['channel'] = log_dict['IDs_2']
        return results_dict

    def get_experiments_mean(self,train_batch=0,test_batch=0,num=10):
        '''
        Average each test cell across all runs.
        English:
        Get the average value of each test battery in all experiments
        :return: DataFrame with one row per cell, averaged over the runs
        '''
        df_value_list = []
        for i in range(1,1+num):
            res = self.get_test_results(train_batch,test_batch,i)
            df = pd.DataFrame(res)
            df = df[['channel','MAE', 'MAPE', 'RMSE']]
            df = df.sort_values(by='channel')
            df.reset_index(drop=True, inplace=True)
            df_value_list.append(df[['MAE','MAPE','RMSE']].values)
        channel = df['channel']
        columns = ['MAE', 'MAPE', 'RMSE']

        np_array = np.array(df_value_list)
        np_mean = np.mean(np_array,axis=0)
        df_mean = pd.DataFrame(np_mean,columns=columns)
        df_mean.insert(0,column='channel',value=channel)
        #df_mean['channel'] = df_mean['channel'].astype(str)
        #df_mean['channel'] = df_mean['channel'].apply(lambda x: x[-9:])
        print(df_mean)
        return df_mean

    def get_battery_average(self,train_batch=0,test_batch=0,num=10):
        '''
        Average all cells within each run.
        English:
        Calculate the average value of all batteries in each experiment
        :param train_batch:
        :param test_batch:
        :return: DataFrame with one row per run
        '''
        df_mean_values = []
        for i in range(1,1+num):
            res = self.get_test_results(train_batch,test_batch,i)
            df_i = pd.DataFrame(res)
            df_i = df_i[['MAE', 'MAPE', 'RMSE']]
            df_mean_values.append(df_i.mean(axis=0).values)
            #print(df_i.mean(axis=0).values)
        df_mean_values = np.array(df_mean_values)
        df_mean = pd.DataFrame(df_mean_values,columns=['MAE', 'MAPE', 'RMSE'])
        df_mean.insert(0,'experiment',range(1,1+num))
        mean = df_mean.mean(axis=0)
        print('-' * 50)
        print(f'batch {train_batch + 1}')
        print(f'mean:  MAPE:{mean.iloc[2]:.4f}, RMSE:{mean.iloc[3]:.4f}')

        return df_mean

if __name__ == '__main__':
    root = os.environ.get("TKAN_RAW_RESULTS", os.path.join("results", "XJTU")) # "XJTU-CNN results" or "XJTU-MLP results"
    writer = pd.ExcelWriter(os.environ.get("TKAN_OUT", "XJTU-MLP_results.xlsx"))
    xjtu_gap = 0.05
    tju_gap = 0.07
    results = Results(root,gap=xjtu_gap)

    for batch in range(6):
        df_battery_mean = results.get_battery_average(train_batch=batch,test_batch=batch)
        mean_row = df_battery_mean.mean(axis=0)# Column means
        mean_row = mean_row.to_dict()  # To dict
        mean_row['experiment'] = 'mean'
        df_battery_mean = pd.concat([df_battery_mean, pd.DataFrame([mean_row])], ignore_index=True)
        df_battery_mean.to_excel(writer, sheet_name=f'battery_mean_{batch}', index=False)
        # df_experiment_mean = results.get_experiments_mean(train_batch=batch,test_batch=batch)
        #df_experiment_mean.to_excel(writer,f'experiment_mean_{batch}',index=False)
    writer.close()



