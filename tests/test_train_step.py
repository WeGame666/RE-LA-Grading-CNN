import unittest
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from src.trainer import _run_epoch, create_grad_scaler
class TrainStepTests(unittest.TestCase):
    def test_batch_updates_weights(self):
        x=torch.randn(4,3,16,16);y=torch.tensor([0,1,2,3]);ds=TensorDataset(x,y,torch.arange(4));loader=DataLoader(ds,batch_size=4);model=nn.Sequential(nn.Flatten(),nn.Linear(768,5));opt=torch.optim.Adam(model.parameters(),lr=.001);before=model[-1].weight.detach().clone();_run_epoch(model,loader,nn.CrossEntropyLoss(),torch.device("cpu"),opt,None,False);self.assertFalse(torch.equal(before,model[-1].weight))
    def test_amp_scaler_compatibility_api(self):
        scaler=create_grad_scaler(False);self.assertFalse(scaler.is_enabled())
