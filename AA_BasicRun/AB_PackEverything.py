'''
the latest version of TrainState supports saving and loading package to avoid missing the 
    model file or train param
this file packes the 'old' checkpoint from SCH into the new package format
'''
import utilBasicRun

from torch.package import PackageImporter
from engine.utilTrain import TrainState, TrainParam
import torch
import sys
import os
import torch.optim as optim


if __name__ == '__main__':
    sys.path.insert(0, r"AA_BasicRun/A_DataSet/NOAH_L3_L0ch16_res_x2_Five5k")
    import net_torch_noahtcv_SCH
    from net_torch_noahtcv_SCH import NOAH_L3_L0ch16_res_x2 as Network

    path_model_folder = r"AA_BasicRun/A_DataSet/NOAH_L3_L0ch16_res_x2_Five5k"
    path_ckpt = os.path.join(path_model_folder, r"DumpCkpt/top_model_psnr_45.47_step_4900000.pth")
    path_train_param = os.path.join(path_model_folder, r"TrainArg.yaml")

    tpm = TrainParam(path_train_param)
    model = Network()
    myState = TrainState(sModelName = type(model).__name__, model = Network, tpm = tpm)
    myState.optimizer = optim.Adam(myState.model.parameters(), lr=tpm.lr)
    myState.LoadModelFromPath(path_ckpt, device=torch.device('cuda:3' if torch.cuda.is_available() else 'cpu'))

    myState.SavePackage("out.pkg")