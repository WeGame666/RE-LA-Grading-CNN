import unittest
import numpy as np
import logging
import tempfile
import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from src.regression import regression_to_class, regression_metrics, train_regression, evaluate_regression

class RegressionTests(unittest.TestCase):
    def test_threshold_boundaries(self):
        scores=[-10,0.4999,0.5,1.4999,1.5,2.4999,2.5,3.4999,3.5,10]
        self.assertEqual(regression_to_class(scores).tolist(),[0,0,1,1,2,2,3,3,4,4])

    def test_metrics_and_unavailable_auc(self):
        result=regression_metrics([0,1,2,3,4],[0,1,2,3,4])
        self.assertEqual(result['accuracy'],1.0)
        self.assertEqual(result['mse'],0.0)
        self.assertAlmostEqual(result['qwk'],1.0)
        self.assertIsNone(result['auc'])
        self.assertIsNone(result['pr_auc'])
        self.assertEqual(result['class_specificity'],[1.0]*5)

    def test_training_logs_metrics_and_resumes_legacy_history(self):
        class SampleDataset(Dataset):
            def __len__(self): return 5
            def __getitem__(self,i): return torch.tensor([float(i)]),i,str(i)
        loader=DataLoader(SampleDataset(),batch_size=5)
        config={'training':{'lr':0.001,'weight_decay':0,'scheduler_patience':10,'scheduler_factor':0.2,'amp':False,'epochs':1},'experiment':{'model':'synthetic'}}
        logger=logging.getLogger('regression-test'); logger.setLevel(logging.INFO)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=torch.nn.Linear(1,1)
            train_regression(model,loader,loader,config,root,torch.device('cpu'),logger)
            checkpoint=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
            checkpoint['history']=[{'epoch':1,'train_mse':1.0,'val_mse':1.0,'lr':0.001}]
            torch.save(checkpoint,root/'last.pt'); config['training']['epochs']=2
            train_regression(model,loader,loader,config,root,torch.device('cpu'),logger,resume=True)
            with (root/'history.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['train_precision_macro'],'')
            self.assertEqual(rows[1]['val_auc_ovo_macro'],'N/A')
            self.assertNotEqual(rows[1]['val_LA_A_recall'],'')
            result=evaluate_regression(model,loader,root/'best.pt',root/'eval',torch.device('cpu'),logger)
            self.assertIn('specificity_macro',result)
