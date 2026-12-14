import utilBasicRun

import numpy as np
import skimage
import os, sys
import cv2
import re
from engine.utilTrain import TrainState, DenoiserVrf
import torch
import shutil
import glob
from RawContainer.utilVrf import vrf

if __name__ == '__main__':
    # ---------- read model ---------- #
    # ----- assert ckpt paths ----- #
    # model_path = "./A_DataSet/NOAH_L3_L0ch16_res_x2_Five5k/DumpCkpt/top_model_psnr_45.47_step_4900000.pth"
    model_path = "./AA_BasicRun/A_DataSet/NOAH_L3_L0ch16_res_x2_Five5k/DumpCkpt/top_model_psnr_45.47_step_4900000.pth"
    assert os.path.exists(model_path), f"Model file does not exist: {model_path}"
    model_name = "NOAH_L3_L0ch16_res_x2"
    model_work_path = os.path.abspath(os.path.dirname(os.path.dirname(model_path)))
    if model_work_path not in sys.path:
        sys.path.append(model_work_path)
    from net_torch_noahtcv_SCH import NOAH_L3_L0ch16_res_x2 as Network

    myState = TrainState(sModelName=model_name, model=Network, tpm=None)
    myState.LoadModelFromPath(model_path, device=torch.device('cuda:3' if torch.cuda.is_available() else 'cpu'))

    # ----- output folder ----- #
    sModel_folder = os.path.dirname(os.path.dirname(model_path))
    sOut_folder = os.path.join(sModel_folder, 'denoise_vrf_out')
    os.makedirs(sOut_folder, exist_ok=True)

    # ---------- read vrf ---------- #
    # sVrfPath, sVrfOutName, sSettingFile = r"D:\image_database\jn1_mfnr_bestshot\unpacked\33\5_unpacked.vrf", "Lark033", r"TODO: convert to setting file D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx682_asr\AiRawDns_imx682_058_100.setting"
    sVrfPath, sVrfOutName, sSettingFile = r".\AA_BasicRun\A_Dataset\imx682\scene135\rear_primary_sensor_0.vrf", "imx682", r"D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx682_asr\AiRawDns_imx682_058_100.setting"
    # sVrfPath, sVrfOutName, sFolderNoiseParam = r"D:\users\xiaoyaopan\PxyAI\DataSet\AiRawDns\dump20260707imx219\77536_1_AiRawDns_Input.vrf", "77536_1", r"D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx219_asr\NoiseParamInterp"
    # sVrfPath, sVrfOutName, sFolderNoiseParam = r"D:\users\xiaoyaopan\PxyAI\DataSet\AiRawDns\HardScene\imx682_ColorChecker_F0_A64_unpack.vrf", "Dark_0", r"D:\users\xiaoyaopan\PxyAI\DataSet\SensorParam\imx682_asr\NoiseParamInterp"
    sVrfCpyName = sVrfOutName + "_noisy.vrf"
    assert os.path.exists(sVrfPath), f"Input vrf doesn't exist: {sVrfPath}"

    sVrfOutName = sVrfOutName + f"_{myState.sModelName}_{myState.batch_idx_total}.vrf"

    # ----- copy input vrf ----- #
    sVrfCpyPath =  os.path.join(sOut_folder, sVrfCpyName)
    shutil.copy(sVrfPath, sVrfCpyPath)

    # # -----denoise and save ----- #
    sVrfOutPath =  os.path.join(sOut_folder, sVrfOutName)
    DenoiserVrf(sVrfPath, sVrfOutPath, 
                sSettingFile = sSettingFile, 
                model = myState.model, 
                mode = "Concat")

    sVrfPathStd = r"D:\users\xiaoyaopan\PxyAI\PMRID_OFFICIAL\PMRID\AA_BasicRun\A_DataSet\NOAH_L3_L0ch16_res_x2_Five5k\denoise_vrf_out\imx682_NOAH_L3_L0ch16_res_x2_4900000_std.vrf"
    vrfOutCur = vrf(sVrfOutPath)
    vrfStd = vrf(sVrfPathStd)
    assert vrfOutCur == vrfStd, f"Output vrf doesn't match std: {vrfOutCur} != {vrfStd}"

    print("done")