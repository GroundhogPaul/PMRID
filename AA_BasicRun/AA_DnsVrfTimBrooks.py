'''
denoise a vrf using a neural network, noise is concated to input as Tim Brooks' paper
input yaml contains:
    model_path: path to model file
    model_name: name of model
    VrfPath: path to vrf file
    SensorName: name of sensor
    SettingFile: the noise model of sensor
    ckpt: path to checkpoint file

TODO: pack model file + train param + ckpt into a pytorch package, so everything would be self-contained
'''
import utilBasicRun

import numpy as np
import os, sys
from engine.utilTrain import TrainState, DenoiserVrf
import torch
import shutil
import yaml
from RawContainer.utilVrf import vrf

class DnsVrfTimBrooks:
    def __init__(self, sYamlPath, curDenoiserVrf = DenoiserVrf):
        # ---------- read yaml config ---------- #
        self.sYamlPath = sYamlPath
        assert os.path.exists(self.sYamlPath), f"Yaml file doesn't exist: {self.sYamlPath}"

        with open(sYamlPath, 'r') as f:
            config_yaml = yaml.safe_load(f)

            # ----- neural network ----- 
            self.model_path = config_yaml['model_path']
            assert os.path.exists(self.model_path), f"Model file does not exist: {self.model_path}"
            self.model_name = config_yaml['model_name']
            model_work_path = os.path.abspath(os.path.dirname(os.path.dirname(self.model_path)))
            if model_work_path not in sys.path:
                sys.path.append(model_work_path)

            # ----- vrf -----
            self.sVrfPath = config_yaml['VrfPath']
            self.sVrfOutName = config_yaml['SensorName']
            self.sSettingFile = config_yaml['SettingFile']
            assert os.path.exists(self.sSettingFile), f"Setting file doesn't exist: {self.sSettingFile}"
            self.sVrfCpyName = self.sVrfOutName + "_noisy.vrf"

            sOutFolderName = config_yaml['OutFolderName']
            self.sOut_folder = os.path.join(os.path.dirname(os.path.dirname(self.model_path)), sOutFolderName)
            os.makedirs(self.sOut_folder, exist_ok=True)

            self.bLoaded = False
        
        self.DenoiserVrf = curDenoiserVrf

        # ---------- load network ----------
        from net_torch_noahtcv_SCH import NOAH_L3_L0ch16_res_x2 as Network
        self.myState = TrainState(sModelName=self.model_name, model=Network, tpm=None)
        self.myState.LoadModelFromPath(self.model_path, device=torch.device('cuda:3' if torch.cuda.is_available() else 'cpu'))
        shutil.copy(self.sSettingFile, os.path.join(self.sOut_folder, os.path.basename(self.sSettingFile)))
        shutil.copy(self.model_path, os.path.join(self.sOut_folder, os.path.basename(self.model_path)))
        shutil.copy(self.sYamlPath, os.path.join(self.sOut_folder, os.path.basename(self.sYamlPath)))
    
    def Process(self, sVrfCpyPath = None, sVrfOutPath = None):
        sVrfOutName = self.sVrfOutName + f"_{self.myState.sModelName}_{self.myState.batch_idx_total}.vrf"

        # ----- copy input vrf ----- #
        if sVrfCpyPath is not None:
            self.sVrfCpyPath = sVrfCpyPath
        else:
            self.sVrfCpyPath = os.path.join(self.sOut_folder, self.sVrfCpyName)
        shutil.copy(self.sVrfPath, self.sVrfCpyPath)

        # ----------denoise and save ---------- #
        if sVrfOutPath is not None:
            self.sVrfOutPath = sVrfOutPath
        else:
            self.sVrfOutPath = os.path.join(self.sOut_folder, sVrfOutName)

        self.DenoiserVrf(self.sVrfPath, self.sVrfOutPath, 
                    sSettingFile = self.sSettingFile, 
                    model = self.myState.model, 
                    mode = "Concat")

if __name__ == '__main__':
    # ---------- read vrf ---------- #
    # sVrfPath, sVrfOutName, sSettingFile = r"D:\image_database\jn1_mfnr_bestshot\unpacked\33\5_unpacked.vrf", "Lark033", r"TODO: convert to setting file D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx682_asr\AiRawDns_imx682_058_100.setting"
    # sVrfPath, sVrfOutName, sFolderNoiseParam = r"D:\users\xiaoyaopan\PxyAI\DataSet\AiRawDns\dump20260707imx219\77536_1_AiRawDns_Input.vrf", "77536_1", r"D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx219_asr\NoiseParamInterp"
    # sVrfPath, sVrfOutName, sFolderNoiseParam = r"D:\users\xiaoyaopan\PxyAI\DataSet\AiRawDns\HardScene\imx682_ColorChecker_F0_A64_unpack.vrf", "Dark_0", r"D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx682_asr\NoiseParamInterp"

    sYamlPath = r"./AA_BasicRun/A_DataSet/AA_DnsVrfTimBrooksUT.yaml"
    myDns = DnsVrfTimBrooks(sYamlPath)
    myDns.Process()


    print("done")

