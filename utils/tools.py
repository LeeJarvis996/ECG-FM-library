import json
import os
from sklearn.metrics import average_precision_score
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math
from sklearn.metrics import roc_auc_score, precision_recall_curve, roc_curve, auc
import pickle
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
plt.switch_backend('agg')





def apply_thresholds(preds, thresholds):
	tmp = []
	for p in preds:
		tmp_p = (p > thresholds).astype(int)
		if np.sum(tmp_p) == 0:
			tmp_p[np.argmax(p)] = 1
		tmp.append(tmp_p)
	tmp = np.array(tmp)
	return tmp




class EarlyStopping:
    def __init__(self, patience=5, verbose=False, delta=0, higher=True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        if higher:
            self.inf = -np.inf
        else:
            self.inf = np.inf
        self.delta = delta
        self.higher_better = higher

    def __call__(self, metric, model, path):
        score = metric
        if self.higher_better:
            if self.best_score is None:
                self.best_score = score
                self.save_checkpoint(metric, model, path)
            elif score < self.best_score + self.delta:
                self.counter += 1
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.save_checkpoint(metric, model, path)
                self.counter = 0
        else:
            if self.best_score is None:
                self.best_score = score
                self.save_checkpoint(metric, model, path)
            elif score > self.best_score + self.delta:
                self.counter += 1
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.save_checkpoint(metric, model, path)
                self.counter = 0

    def save_checkpoint(self, metric, model, path):
        if self.verbose:
            if self.higher_better:
                print(f'Validation auc increased ({self.inf:.6f} --> {metric:.6f}).  Saving model ...')
            else:
                print(f'Validation (BCE) loss decreased ({self.inf:.6f} --> {metric:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.inf = metric


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.plot(true, label='GroundTruth', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')




def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)



from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def plot_pr(recall, precision, f1_scores, max_idx, best_thresh, save_dir, class_name, flag='test'):
    plt.figure()
    plt.plot(recall, precision, label='PR Curve')
    plt.scatter(recall[max_idx], precision[max_idx], color='red',
                label=f'Best F1={f1_scores:.2f}\nThresh={best_thresh:.2f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Class {class_name} PR Curve')
    plt.legend()
    plt.grid(True)

    # 保存图像
    filename = os.path.join(save_dir, f"{flag}_{class_name.replace('/', '_')}_pr.png")
    plt.savefig(filename)
    plt.close()
    return

def plot_roc(fpr, tpr, auc_score, max_idx, best_thresh, save_dir, class_name, flag='test'):
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.2f})')
    plt.scatter(fpr[max_idx], tpr[max_idx], color='red',
                label=f'Best Thresh = {best_thresh:.2f}')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')  # 随机猜测线
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Class {class_name} ROC Curve')
    plt.legend()
    plt.grid(True)

    # 保存图像
    filename = os.path.join(save_dir, f"{flag}_{class_name.replace('/', '_')}_roc.png")
    plt.savefig(filename)
    plt.close()


def plot_pred(probs, save_dir, class_name, flag='test'):
    import seaborn as sns
    plt.figure()
    sns.histplot(probs, bins=50, kde=True)
    plt.title(f"Prediction Probability Distribution: {class_name}")
    plt.xlabel("Predicted probability")
    plt.ylabel("Count")
    filename = os.path.join(save_dir, f"{flag}_{class_name.replace('/', '_')}_pred.png")
    plt.savefig(filename)
    plt.close()
    return



def _safe_auc(y_true, probs, average):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    try:
        return float(roc_auc_score(y_true, probs, average=average))
    except ValueError:
        return float("nan")


def _safe_auprc(y_true, probs, average):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    try:
        return float(average_precision_score(y_true, probs, average=average))
    except ValueError:
        return float("nan")


def _youden_thresholds(y_true, probs):
    thresholds = []
    for i in range(probs.shape[1]):
        gt = y_true[:, i]
        pred = probs[:, i]
        if len(np.unique(gt)) < 2:
            thresholds.append(0.5)
            continue
        fpr, tpr, thresholds_roc = roc_curve(gt, pred)
        best_idx = int(np.argmax(tpr - fpr))
        best_thresh = thresholds_roc[best_idx]
        if not np.isfinite(best_thresh):
            best_thresh = 0.5
        thresholds.append(float(best_thresh))
    return np.asarray(thresholds, dtype=np.float32)


def _f1_thresholds(y_true, probs):
    thresholds = []
    for i in range(probs.shape[1]):
        gt = y_true[:, i]
        pred = probs[:, i]
        if len(np.unique(gt)) < 2:
            thresholds.append(0.5)
            continue
        precision, recall, pr_thresholds = precision_recall_curve(gt, pred)
        if len(pr_thresholds) == 0:
            thresholds.append(0.5)
            continue
        f1_scores = np.divide(
            2 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros_like(pr_thresholds, dtype=float),
            where=(precision[:-1] + recall[:-1]) != 0,
        )
        best_idx = int(np.argmax(f1_scores))
        thresholds.append(float(pr_thresholds[best_idx]))
    return np.asarray(thresholds, dtype=np.float32)


def select_validation_thresholds(y_true, probs, method="youden"):
    if method == "f1":
        return _f1_thresholds(y_true, probs)
    if method == "youden":
        return _youden_thresholds(y_true, probs)
    raise ValueError(f"Unknown threshold selection method: {method}")


def _multilabel_metrics(y_true, probs, class_name, threshold):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs)
    threshold = np.asarray(threshold, dtype=np.float32)
    y_pred = apply_thresholds(probs, threshold)

    results = {
        "overall": {
            "auroc_macro": _safe_auc(y_true, probs, "macro"),
            "auroc_micro": _safe_auc(y_true, probs, "micro"),
            "auprc_macro": _safe_auprc(y_true, probs, "macro"),
            "auprc_micro": _safe_auprc(y_true, probs, "micro"),
            "accuracy": float(np.mean(y_pred == y_true)),
            "balanced_accuracy": float(np.mean([
                balanced_accuracy_score(y_true[:, i], y_pred[:, i])
                for i in range(y_true.shape[1])
                if len(np.unique(y_true[:, i])) > 1
            ])) if any(len(np.unique(y_true[:, i])) > 1 for i in range(y_true.shape[1])) else float("nan"),
        },
        "per_class": {},
    }

    for i, name in enumerate(class_name):
        gt = y_true[:, i]
        pred = y_pred[:, i]
        score = probs[:, i]
        labels = [0, 1]
        tn, fp, fn, tp = confusion_matrix(gt, pred, labels=labels).ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        npv = tn / (tn + fn) if (tn + fn) else 0.0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0.0
        balanced_acc = (recall + specificity) / 2

        results["per_class"][name] = {
            "auroc": _safe_auc(gt, score, None),
            "auprc": _safe_auprc(gt, score, None),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "npv": float(npv),
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_acc),
            "support_positive": int(gt.sum()),
            "support_negative": int((gt == 0).sum()),
            "threshold": float(threshold[i]),
        }

    return results, y_pred


def _result_dir(path, task, model_id, setting):
    folder_path = os.path.join(path, task, setting)
    os.makedirs(folder_path, exist_ok=True)
    return folder_path


def _json_ready(value):
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def save_evaluation_outputs(results, folder_path, prefix="test", predictions=None):
    with open(os.path.join(folder_path, f"{prefix}_metrics.json"), "w") as f:
        json.dump(_json_ready(results), f, indent=2)

    class_rows = []
    for class_name, metrics in results.get("per_class", {}).items():
        row = {"class_name": class_name}
        row.update(metrics)
        class_rows.append(row)
    if class_rows:
        pd.DataFrame(class_rows).to_csv(os.path.join(folder_path, f"{prefix}_class_metrics.csv"), index=False)

    if predictions is not None:
        with open(os.path.join(folder_path, f"{prefix}_predictions.pkl"), "wb") as f:
            pickle.dump(predictions, f)


def save_thresholds(class_name, threshold, folder_path):
    os.makedirs(folder_path, exist_ok=True)
    pd.DataFrame({
        "class_name": class_name,
        "threshold": np.asarray(threshold, dtype=float),
    }).to_csv(os.path.join(folder_path, "thresholds.csv"), index=False)


def plot_training_history(history, folder_path):
    if not history:
        return
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(folder_path, "training_history.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="train")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["val_auroc_macro"], label="validation AUROC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro AUROC")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(folder_path, "training_curves.png"), dpi=150)
    plt.close(fig)


def eval_validation(probs, y_true, class_name, setting, model_id, path, task, threshold_selection="youden"):
    threshold = select_validation_thresholds(y_true, probs, threshold_selection)
    results, _ = _multilabel_metrics(y_true, probs, class_name, threshold)
    auc_score = results["overall"]["auroc_macro"]
    f1 = float(np.nanmean([m["f1"] for m in results["per_class"].values()]))
    acc = results["overall"]["accuracy"]
    metric_class = pd.DataFrame(results["per_class"]).T
    return acc, f1, auc_score, metric_class, threshold



from sklearn.metrics import precision_score, recall_score
def compute_sample_f1_max(y_true, probs):
    thresholds = np.linspace(0.0, 1.0, 101)
    fmax = 0.0
    best_threshold = 0.0
    for tau in thresholds:
        y_pred = (probs >= tau).astype(int)

        sample_precisions = []
        sample_recalls = []

        for yt, yp in zip(y_true, y_pred):
            if np.sum(yp) == 0 and np.sum(yt) == 0:
                precision = 1.0
                recall = 1.0
            elif np.sum(yp) == 0:
                precision = 0.0
                recall = 0.0
            else:
                tp = np.sum((yt == 1) & (yp == 1))
                precision = tp / np.sum(yp)
                recall = tp / np.sum(yt) if np.sum(yt) > 0 else 0.0
            sample_precisions.append(precision)
            sample_recalls.append(recall)
        pr_tau = np.mean(sample_precisions)
        rc_tau = np.mean(sample_recalls)
        if pr_tau + rc_tau > 0:
            f1_tau = 2 * pr_tau * rc_tau / (pr_tau + rc_tau)
        else:
            f1_tau = 0.0

        if f1_tau > fmax:
            fmax = f1_tau
            best_threshold = tau
    return fmax


def compute_sample_fmax(y_true, probs, thresholds=np.linspace(0.0, 1.0, 101)):
    """
    Compute sample-centric F_max metric.

    Parameters:
        y_true: np.ndarray, shape = (num_samples, num_classes)
        probs: np.ndarray, shape = (num_samples, num_classes)
        thresholds: list or np.ndarray of thresholds to evaluate

    Returns:
        f_max: float, the best F1 score over all thresholds
    """
    f_max = 0.0
    for tau in thresholds:
        precision_list = []
        recall_list = []
        for i in range(y_true.shape[0]):
            pred_labels = set(np.where(probs[i] >= tau)[0])
            true_labels = set(np.where(y_true[i] == 1)[0])
            if len(pred_labels) == 0 and len(true_labels) == 0:
                continue  # skip samples with no true/pred labels
            tp = len(pred_labels & true_labels)
            precision = tp / len(pred_labels) if len(pred_labels) > 0 else 0.0
            recall = tp / len(true_labels) if len(true_labels) > 0 else 0.0
            precision_list.append(precision)
            recall_list.append(recall)

        if len(precision_list) == 0 or len(recall_list) == 0:
            continue  # avoid division by zero
        avg_precision = np.mean(precision_list)
        avg_recall = np.mean(recall_list)
        if avg_precision + avg_recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
        f_max = max(f_max, f1)
    return f_max



def eval_code2_test(patient_to_indices, labels, probs, class_name, threshold, setting, model_id, path, task, model_name):
    """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
    raise NotImplementedError(
        "CODE-II-open and CODE-II-test are not yet publicly available. "
        "The dataset-specific evaluation implementation will be provided after their public release."
    )


def eval_test(y_true, probs, class_name, threshold, setting, model_id, path, task):
    folder_path = _result_dir(path, task, model_id, setting)
    results, y_pred = _multilabel_metrics(y_true, probs, class_name, threshold)
    save_evaluation_outputs(
        results,
        folder_path,
        prefix="test",
        predictions={
            "probs": probs,
            "y_true": y_true,
            "y_pred": y_pred,
            "threshold": threshold,
        },
    )
    return results
