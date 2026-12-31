'''
co-works with AB_PackEverything.py
'''
import utilBasicRun

from torch.package import PackageImporter
from engine.utilTrain import TrainState, DenoiserVrf
import torch
import shutil
import yaml
import sys


if __name__ == '__main__':
    myState2 = TrainState.LoadPackage(
        r"out.pkg",
        device=torch.device('cuda:3' if torch.cuda.is_available() else 'cpu'),
    )
    print(type(myState2.model).__name__, myState2.step)
    myState2.tpm.myPrint()