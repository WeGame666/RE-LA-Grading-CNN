import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import yaml
from src.folds import configure_fold
from src.utils import load_config
from scripts import run_all

ROOT=Path(__file__).resolve().parents[1]

class Fivefold82Tests(unittest.TestCase):
    def test_split_counts_coverage_and_isolation(self):
        root=ROOT/'data'/'splits'/'holdout_82_5fold'; val_sets=[]
        for fold in range(1,6):
            folder=root/f'fold_{fold}'; train=pd.read_csv(folder/'train.csv'); val=pd.read_csv(folder/'val.csv')
            self.assertEqual((len(train),len(val)),(200,50))
            self.assertEqual(train.label.value_counts().sort_index().tolist(),[40]*5)
            self.assertEqual(val.label.value_counts().sort_index().tolist(),[10]*5)
            self.assertTrue(set(train.patient_id).isdisjoint(val.patient_id))
            self.assertTrue(set(train.image_path).isdisjoint(val.image_path))
            self.assertFalse((folder/'test.csv').exists())
            val_sets.append(set(val.image_path))
            cfg=configure_fold(load_config(ROOT/'configs'/'fivefold_82.yaml'),fold)
            self.assertEqual(cfg['data']['test_csv'],cfg['data']['val_csv'])
            self.assertEqual(Path(cfg['data']['stats_file']),folder.relative_to(ROOT)/'train_stats.json')
        self.assertEqual(len(set.union(*val_sets)),250)
        self.assertEqual(sum(map(len,val_sets)),250)

    def test_batch_uses_five_folds_and_validation_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'configs').mkdir(); cfg={'data':{'split_strategy':'holdout_82_5fold'},'normalization':{'mean':None,'std':None},'training':{},'output_dir':'results'}
            (root/'configs'/'test.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
            for fold in range(1,6):
                path=root/'data'/'splits'/'holdout_82_5fold'/f'fold_{fold}'; path.mkdir(parents=True); (path/'train_stats.json').write_text('{}')
            calls=[]
            def fake_run(command,**kwargs):
                calls.append(command)
                if Path(command[1]).name=='test.py':
                    fold=int(command[command.index('--fold')+1]); d=root/'results'/'resnet50'/'regression'/f'fold_{fold}'/'seed_42'/'validation_eval'; d.mkdir(parents=True)
                    (d/'metrics.json').write_text(json.dumps({'accuracy':0.5,'mse':0.4}),encoding='utf-8')
            args=['run_all.py','--config','configs/test.yaml','--models','resnet50','--tasks','regression']
            with patch.object(run_all,'ROOT',root),patch.object(run_all.subprocess,'run',side_effect=fake_run),patch('sys.argv',args),redirect_stdout(StringIO()): run_all.main()
            self.assertEqual(len(calls),10)
            self.assertEqual([int(c[c.index('--fold')+1]) for c in calls if Path(c[1]).name=='train.py'],[1,2,3,4,5])
            self.assertTrue((root/'results'/'fold_validation_results.csv').is_file())
            self.assertTrue((root/'results'/'fold_validation_mean_std.csv').is_file())
