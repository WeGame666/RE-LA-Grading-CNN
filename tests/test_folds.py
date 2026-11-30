import unittest
from pathlib import Path
import pandas as pd

class FoldTests(unittest.TestCase):
    def test_rotation_and_isolation(self):
        root=Path(__file__).resolve().parents[1]/'data'/'splits'
        test_sets=[]
        for fold in range(1,6):
            folder=root/f'fold_{fold}'
            frames=[pd.read_csv(folder/f'{split}.csv') for split in ('train','val','test')]
            self.assertEqual([len(frame) for frame in frames],[150,50,50])
            for col in ('patient_id','image_path'):
                sets=[set(frame[col]) for frame in frames]
                self.assertTrue(all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i+1,3)))
            test_sets.append(set(frames[2].image_path))
        self.assertEqual(len(set.union(*test_sets)),250)
        self.assertTrue(all(test_sets[i].isdisjoint(test_sets[j]) for i in range(5) for j in range(i+1,5)))
