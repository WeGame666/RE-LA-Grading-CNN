import unittest
from pathlib import Path
import pandas as pd
from src.dataset import leakage_report
from src.folds import configure_fold
from src.utils import load_config

ROOT=Path(__file__).resolve().parents[1]

class HoldoutTests(unittest.TestCase):
    def test_holdout_preserves_source_and_isolates_training(self):
        old=ROOT/'data'/'splits'/'fold_1'
        original=pd.concat([pd.read_csv(old/f'{p}.csv') for p in ('train','val','test')])
        folder=ROOT/'data'/'splits'/'holdout_82'
        train=pd.read_csv(folder/'train.csv'); val=pd.read_csv(folder/'val.csv')
        self.assertEqual((len(train),len(val)),(200,50))
        self.assertEqual(set(train.image_path)|set(val.image_path),set(original.image_path))
        self.assertTrue(set(train.image_path).isdisjoint(val.image_path))
        self.assertTrue(set(train.patient_id).isdisjoint(val.patient_id))
        self.assertEqual(train.label.value_counts().sort_index().tolist(),[40]*5)
        self.assertEqual(val.label.value_counts().sort_index().tolist(),[10]*5)
        report=leakage_report({'train':folder/'train.csv','val':folder/'val.csv'})
        self.assertFalse(report['leakage_detected'])

    def test_strategy_preserves_fivefold_and_shares_validation(self):
        holdout=configure_fold(load_config(ROOT/'configs'/'holdout_82.yaml'),1)
        self.assertEqual(holdout['data']['test_csv'],holdout['data']['val_csv'])
        self.assertEqual(Path(holdout['data']['stats_file']),Path('data/splits/holdout_82/train_stats.json'))
        with self.assertRaises(ValueError): configure_fold(load_config(ROOT/'configs'/'holdout_82.yaml'),2)
        fivefold=configure_fold(load_config(ROOT/'configs'/'classification.yaml'),2)
        self.assertEqual(Path(fivefold['data']['train_csv']),Path('data/splits/fold_2/train.csv'))
        self.assertEqual(Path(fivefold['data']['test_csv']),Path('data/splits/fold_2/test.csv'))
        self.assertNotEqual(holdout['output_dir'],fivefold['output_dir'])
