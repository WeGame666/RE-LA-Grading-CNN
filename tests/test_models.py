import unittest
import torch
from src.models import MODEL_NAMES, build_model


class ModelTests(unittest.TestCase):
    def test_classifiers_output_five_logits(self):
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(name, pretrained=False).eval()
                with torch.no_grad():
                    output = model(torch.randn(1, 3, 288, 352))
                self.assertEqual(tuple(output.shape), (1, 5))

    def test_new_resnet_regressors_output_one_score(self):
        for name in ("resnet18", "resnet34"):
            with self.subTest(model=name):
                model = build_model(name, pretrained=False, task_type="regression").eval()
                with torch.no_grad():
                    output = model(torch.randn(1, 3, 64, 64))
                self.assertEqual(tuple(output.shape), (1, 1))
