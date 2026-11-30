import unittest
import numpy as np
import csv
import tempfile
from pathlib import Path
from src.metrics import calculate_metrics
from src.utils import save_classification_report, format_metrics_table, format_class_metrics_table
from src.regression import regression_metrics
class MetricTests(unittest.TestCase):
    def test_basic_metrics_and_confusion(self):
        y=np.array([0,1,2,3,4]);p=np.eye(5)*.9+.02
        m=calculate_metrics(y,p);self.assertEqual(m["accuracy"],1.0);self.assertAlmostEqual(m["auc_ovo_macro"],1.0);self.assertNotIn("roc_auc_ovr_macro",m);self.assertNotIn("class_accuracy_ovr",m);self.assertEqual(len(m["class_f1"]),5);self.assertEqual(len(m["confusion_matrix"]),5);self.assertAlmostEqual(m["weighted_f1"],1.0)

    def test_specificity_is_written_per_class_and_macro(self):
        y=np.array([0,1,2,3,4]); pred=np.array([1,1,2,3,4]); probs=np.eye(5)[pred]*0.9+0.02
        metrics=calculate_metrics(y,probs)
        self.assertAlmostEqual(metrics['class_specificity'][1],0.75)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'report.csv'; save_classification_report(metrics,path)
            with path.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
            keyed={r['']:r for r in rows}
            self.assertAlmostEqual(float(keyed['LA_A']['specificity']),0.75)
            self.assertAlmostEqual(float(keyed['macro avg']['specificity']),metrics['specificity_macro'])
            self.assertEqual(keyed['accuracy']['specificity'],'')

    def test_specificity_is_printed_for_both_tasks(self):
        y=np.array([0,1,2,3,4]); pred=np.array([1,1,2,3,4])
        classification=calculate_metrics(y,np.eye(5)[pred]*0.9+0.02)
        regression=regression_metrics(y,pred.astype(float))
        for metrics in (classification,regression):
            overall=format_metrics_table([('Val',0.0,metrics)])
            per_class=format_class_metrics_table(metrics)
            self.assertIn('Specificity (macro)',overall)
            self.assertIn(f"{metrics['specificity_macro']:.4f}",overall)
            self.assertIn('Specificity',per_class)
            self.assertIn('0.7500',per_class)
