from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.model_initialization import initialize_output_bias_from_train_prior
from utils.tools import EarlyStopping, cal_accuracy, eval_validation, eval_code2_test, eval_test, plot_training_history, save_thresholds
import torch
import torch.nn as nn
from torch import optim
import os
import warnings
import numpy as np
from tqdm import tqdm
import time
import pickle
warnings.filterwarnings('ignore')


class Exp_Classification(Exp_Basic):
    def __init__(self, args):
        super(Exp_Classification, self).__init__(args)

    def _build_model(self):
        if self.args.task_name == 'classification':
            train_data, train_loader = self._get_data(flag='TRAIN')
        elif self.args.task_name == 'few_shot_classification':
            train_data, train_loader = self._get_data(flag='TRAIN_FEW_SHOT')
        test_data, test_loader = self._get_data(flag='TEST')
        self.args.seq_len = max(train_data.max_seq_len, test_data.max_seq_len)
        self.args.enc_in = train_data.feature_df.shape[1]
        self.args.num_class = len(train_data.class_names)
        self.args.class_name = train_data.class_names

        # model init
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        print(f'Total number of parameters: {sum(p.numel() for p in model.parameters())}')
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.RAdam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        # For ecg
        criterion = nn.BCEWithLogitsLoss()
        return criterion

    def print_trainable_parameters(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'Total number of parameters: {total_params:,}')
        print(f'Total trainable parameters: {trainable_params:,}')

        # Module-wise parameter breakdown
        print("\nParameter breakdown by module:")
        for name, param in self.model.named_parameters():
            pct = (param.numel() / total_params) * 100
            status = "Trainable" if param.requires_grad else "Frozen"
            print(f"{name:<60} | {param.numel():>9} params | {pct:6.2f}% | {status}")


    def vali(self, setting, vali_data, vali_loader, criterion):
        total_loss = []
        preds = []
        trues = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, label) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                label = label.to(self.device)
                outputs = self.model(batch_x)

                pred = outputs.detach().cpu()
                loss = criterion(pred, label.float().cpu())
                total_loss.append(loss.item())
                preds.append(outputs.detach())
                trues.append(label)

        total_loss = np.average(total_loss)
        preds = torch.cat(preds, 0)
        trues = torch.cat(trues, 0)
        probs = torch.sigmoid(preds)

        acc, f1, auc, metric_class, threshold = eval_validation(
            probs.cpu().numpy(),
            trues.cpu().numpy(),
            self.args.class_name,
            setting,
            self.args.data_sub,
            self.args.output_path,
            self.args.task_name,
            self.args.threshold_selection,
        )
        self.model.train()
        return total_loss, auc, threshold



    def train(self, setting):
        if self.args.task_name == 'classification':
            train_data, train_loader = self._get_data(flag='TRAIN')
        elif self.args.task_name == 'few_shot_classification':
            train_data, train_loader = self._get_data(flag='TRAIN_FEW_SHOT')
        vali_data, vali_loader = self._get_data(flag='VAL')

        if self.args.output_bias:
            initialize_output_bias_from_train_prior(
                self.model, train_data, self.args.model, self.args.class_name,
            )
        self.print_trainable_parameters()

        path = os.path.join(self.args.output_path, self.args.task_name, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        train_steps = len(train_loader)

        early_stop_on_auc = self.args.early_stop_metric == 'auroc'
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True, higher=early_stop_on_auc)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        epoch_times = []
        history = []
        result_path = os.path.join(self.args.output_path, self.args.task_name, setting)
        os.makedirs(result_path, exist_ok=True)
        for epoch in range(self.args.train_epochs):
            epoch_start_time = time.time()
            iter_count = 0
            train_loss = []

            self.model.train()

            for i, (batch_x, label) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}")):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                label = label.to(self.device)
                outputs = self.model(batch_x)

                loss = criterion(outputs, label.float())
                train_loss.append(loss.item())

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
                model_optim.step()

            epoch_duration = time.time() - epoch_start_time
            epoch_times.append(epoch_duration)

            train_loss = np.average(train_loss)
            val_loss, val_auc, threshold = self.vali(setting, vali_data, vali_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.3f} Vali Loss: {3:.3f} Val auc: {4:.3f}"
                  .format(epoch + 1, train_steps, train_loss, val_loss, val_auc))
            history.append({
                "epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_auroc_macro": float(val_auc),
            })

            monitor_metric = val_auc if early_stop_on_auc else val_loss
            early_stopping(monitor_metric, self.model, path)

            if early_stopping.early_stop:
                print("Early stopping")
                break
            elif early_stopping.counter == 0:
                self.threshold = threshold
                np.save(os.path.join(path, 'threshold.npy'), self.threshold)
                np.save(os.path.join(result_path, 'threshold.npy'), self.threshold)
                save_thresholds(self.args.class_name, self.threshold, path)
                save_thresholds(self.args.class_name, self.threshold, result_path)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        threshold_path = os.path.join(path, 'threshold.npy')
        if os.path.exists(threshold_path):
            self.threshold = np.load(threshold_path)
        plot_training_history(history, result_path)

        avg_epoch_time = np.mean(epoch_times)
        print("Average epoch time: {:.2f}s".format(avg_epoch_time), f"batch: {self.args.batch_size}")
        return self.model


    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='TEST')
        if test:
            print('loading model (test only)')
            checkpoint_dir = os.path.join(self.args.output_path, self.args.task_name, setting)
            self.model.load_state_dict(torch.load(os.path.join(checkpoint_dir, 'checkpoint.pth'), map_location=self.device))
            threshold_path = os.path.join(checkpoint_dir, 'threshold.npy')
            if os.path.exists(threshold_path):
                self.threshold = np.load(threshold_path)
        preds = []
        trues = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, label) in enumerate(tqdm(test_loader, desc=f"Test")):

                batch_x = batch_x.float().to(self.device)
                label = label.to(self.device)

                outputs = self.model(batch_x)
                preds.append(outputs.detach())
                trues.append(label)

        preds = torch.cat(preds, 0)
        trues = torch.cat(trues, 0)
        probs = torch.sigmoid(preds)

        print(f"The best threshold is ", self.threshold)
        if self.args.data == 'CODE-2':
            results = eval_code2_test(test_data.patient_to_indices, test_data.labels, probs.cpu().numpy(), self.args.class_name,
                                      self.threshold, setting, self.args.model_id, self.args.output_path,
                                      self.args.task_name, self.args.model)
        else:
            results = eval_test(trues.cpu().numpy(), probs.cpu().numpy(), self.args.class_name, self.threshold, setting, self.args.model_id, self.args.output_path, self.args.task_name)

        self.print_macro_metrics(results)

        # result save
        folder_path = f'{self.args.output_path}/{self.args.task_name}/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        file_name= f"{self.args.model}_metrics.txt"
        self.save_results_to_txt(results, os.path.join(folder_path,file_name), setting)
        return

    def print_macro_metrics(self, results):
        overall = results.get("overall", {})
        metric_names = ["auroc_macro", "auprc_macro", "balanced_accuracy", "accuracy"]
        print("Macro / overall test metrics:")
        for name in metric_names:
            if name in overall:
                print(f"  {name}: {overall[name]:.4f}")

    def save_results_to_txt(self, results, filename, setting):
        with open(filename, 'a') as f:
            f.write(f"{setting}:\n")
            for key, value in results.items():
                f.write(f"{key}:\n")
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        if isinstance(subvalue, dict):
                            subvalue_str = ", ".join(f"{k}: {v:.4f}" for k, v in subvalue.items())
                            f.write(f"  {subkey} — {subvalue_str}\n")
                        else:
                            f.write(f"  {subkey}: {subvalue:.4f}\n")
                else:
                    f.write(f"  {value:.4f}\n")
            f.write("\n")
