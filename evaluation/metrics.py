import numpy as np
import warnings
from sklearn.metrics import f1_score, precision_score, recall_score, jaccard_score
class MetricCalculator:
    @staticmethod
    def calculate_metrics(y_true, y_pred_probs, threshold=0.5):
        y_pred = (y_pred_probs > threshold).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ins_acc = jaccard_score(y_true, y_pred, average='samples')
            ins_f1 = f1_score(y_true, y_pred, average='samples')
            ins_pre = precision_score(y_true, y_pred, average='samples')
            ins_rec = recall_score(y_true, y_pred, average='samples')
            mac_f1 = f1_score(y_true, y_pred, average='macro')
            P = np.sum(y_true == 1, axis=0)
            N_samples = np.sum(y_true == 0, axis=0)
            TP = np.sum((y_true == 1) & (y_pred == 1), axis=0)
            TN = np.sum((y_true == 0) & (y_pred == 0), axis=0)
            pos_acc = np.divide(TP, P, out=np.zeros_like(TP, dtype=float), where=P!=0)
            neg_acc = np.divide(TN, N_samples, out=np.zeros_like(TN, dtype=float), where=N_samples!=0)
            mA_per_attr = (pos_acc + neg_acc) / 2
            mA = np.mean(mA_per_attr)
            predict_sum = np.sum(y_pred == 1, axis=0)
            target_sum = np.sum(y_true == 1, axis=0)
            attr_prec = np.divide(TP, predict_sum, out=np.zeros_like(TP, dtype=float), where=predict_sum!=0)
            attr_rec = np.divide(TP, target_sum, out=np.zeros_like(TP, dtype=float), where=target_sum!=0)
            attr_f1 = np.divide(2 * attr_prec * attr_rec, (attr_prec + attr_rec), out=np.zeros_like(TP, dtype=float), where=(attr_prec + attr_rec)!=0)
        return {
            'mA': mA,
            'Instance Acc': ins_acc,
            'Instance F1': ins_f1,
            'Instance Prec': ins_pre,
            'Instance Rec': ins_rec,
            'Macro F1': mac_f1,
            'per_attribute': {
                'mA': mA_per_attr,
                'Precision': attr_prec,
                'Recall': attr_rec,
                'F1-Score': attr_f1
            }
        }