from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, average_precision_score, classification_report

def calculate_metrics(y_true: list[int] | np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int); probs = np.asarray(probabilities, dtype=float); pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(5)))
    p, r, f1, support = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
    specificity = []
    for i in range(5):
        tp=cm[i,i]; fn=cm[i,:].sum()-tp; fp=cm[:,i].sum()-tp; tn=cm.sum()-tp-fn-fp
        specificity.append(float(tn/(tn+fp)) if tn+fp else 0.0)
    # Five-class ROC-AUC uses macro One-vs-One pairwise comparisons (not OvR).
    try: roc = float(roc_auc_score(y, probs, multi_class="ovo", average="macro", labels=list(range(5))))
    except ValueError: roc = None
    try: pr = float(average_precision_score(np.eye(5)[y], probs, average="macro"))
    except ValueError: pr = None
    return {"accuracy": float(accuracy_score(y,pred)), "precision_macro":float(p.mean()), "recall_macro":float(r.mean()), "specificity_macro":float(np.mean(specificity)), "macro_f1":float(f1.mean()), "weighted_f1":float(np.average(f1,weights=support)) if support.sum() else 0.0, "class_precision":p.tolist(), "class_recall":r.tolist(), "class_specificity":specificity, "class_f1":f1.tolist(), "support":support.tolist(), "confusion_matrix":cm.tolist(), "auc_ovo_macro":roc, "pr_auc_macro":pr, "classification_report":classification_report(y,pred,labels=list(range(5)),target_names=["normal","LA_A","LA_B","LA_C","LA_D"],output_dict=True,zero_division=0)}
