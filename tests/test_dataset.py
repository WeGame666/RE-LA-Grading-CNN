import tempfile,unittest
from pathlib import Path
import pandas as pd
from PIL import Image
from src.dataset import EndoscopyDataset
from src.transforms import build_transforms
class DatasetTests(unittest.TestCase):
    def test_load_rgb_and_label(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);Image.new("RGB",(24,20),(20,40,60)).save(root/"x.png");pd.DataFrame([{"image_path":"x.png","label":2,"patient_id":"p1","center":"c1"}]).to_csv(root/"s.csv",index=False)
            cfg={"image_size":[288,352],"normalization":{"mean":[.5]*3,"std":[.5]*3},"augmentation":{"horizontal_flip":.5,"rotation_degrees":180,"brightness":.5,"contrast":.5,"saturation":.5}}
            x,y,path=EndoscopyDataset(root/"s.csv",root,build_transforms(cfg))[0];self.assertEqual(tuple(x.shape),(3,288,352));self.assertEqual(y,2);self.assertTrue(path.endswith("x.png"))
