# -*- coding: utf-8 -*-
"""Research-level metrics: Accuracy, macro Precision/Recall/F1, ROC-AUC
(macro + per class), per-class report, confusion matrix."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, classification_report)


def evaluate(y_true, y_prob, classes):
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(1)
    C = len(classes)
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pc, rc, f1c, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(C)), zero_division=0)
    onehot = np.eye(C)[y_true]
    try:
        auc_macro = float(roc_auc_score(onehot, y_prob, average="macro", multi_class="ovr"))
    except ValueError:
        auc_macro = float("nan")
    auc_pc = []
    for k in range(C):
        try:
            auc_pc.append(float(roc_auc_score(onehot[:, k], y_prob[:, k])))
        except ValueError:
            auc_pc.append(float("nan"))
    return {
        "accuracy": acc, "precision_macro": float(p), "recall_macro": float(r),
        "f1_macro": float(f1), "roc_auc_macro": auc_macro,
        "per_class": {classes[k]: {"precision": float(pc[k]), "recall": float(rc[k]),
                                   "f1": float(f1c[k]), "roc_auc": auc_pc[k],
                                   "support": int(sup[k])} for k in range(C)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(C))).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=classes,
                                                       zero_division=0, digits=4),
    }
