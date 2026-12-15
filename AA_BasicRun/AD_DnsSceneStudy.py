'''
denoise vrf batch based on AA_DnsVrfTimBrooks.py and AA_DnsVrfTimBrooksUT.py
'''
import os
from AA_DnsVrfTimBrooks import DnsVrfTimBrooks

import utilBasicRun
from engine.utilTrain import TrainState, DenoiserVrf, DenoiserConcat

import utilBasic
from RawContainer.utilVrf import vrf, read_vrf, read_vrf_01, save_vrf_image, save_raw_image, CFAPatternEnum, FlipBayerPattern2Pattern
from RawContainer.utilRaw import RawUtils
from SensorNoise.UtilSensorNoise import interpolate_gain_var_folder
from SensorNoise.ModelGaussGauss import AiRawDnsParam
from RawContainer.utilVrf import vrf, read_vrf, read_vrf_01, save_vrf_image, save_raw_image, CFAPatternEnum, FlipBayerPattern2Pattern
import numpy as np
import torch


def DenoiserVrf8bitIO(sVrfPath, sVrfOutPath, sSettingFile, model, mode):
    # re-code the DenoiserVrf function in utilTrain.py for modified denoising method
    sFilterName = "CAiRawDns"
    assert mode == "Concat" or mode == "KSigma", f"Unsupported mode: {mode}. Supported modes are 'Concat' and 'KSigma'."
    # ----- read vrf info ----- #
    vrfCur = vrf(sVrfPath)
    # ----- cal parameter ----- 
    bitDepthIn, bitDepthOut = vrfCur.m_bitDepth, 12
    assert bitDepthOut >= bitDepthIn, "you don't want to lose bit depth"
    out_ratio = 2**(bitDepthOut - bitDepthIn)

    ISO = vrfCur.m_ISO
    AGain = vrfCur.m_nSensorGain

    mySensorNoise = AiRawDnsParam()
    mySensorNoise.LoadFromSettingFile(sSettingFile)
    ReadNoise = mySensorNoise.GetReadNoise(AGain)
    ShotNoise = mySensorNoise.GetShotNoise(AGain)
    print(f"{sFilterName}: ISO_={ISO}, m_A_ReadVar={mySensorNoise.m_A_ReadVar:0.8f}, ReadNoise={ReadNoise:0.8f}, ShotNoise={ShotNoise:0.8f}")

    blc_in = mySensorNoise.GetBlcUsed(AGain, vrfCur.m_bitDepth)
    wlc_in = vrfCur.m_WhiteLevel
    blc_out = mySensorNoise.GetBlcUsed(AGain, bitDepthOut)
    wlc_out = (wlc_in + 1) * out_ratio - 1
    addBackPercent = mySensorNoise.GetAddBackUsed(AGain)
    WeightTotal = 100
    WeightOld = addBackPercent * out_ratio
    WeightNew = WeightTotal - addBackPercent
    print(f"    AiRawDns: {sFilterName}: SettingFile used:{sSettingFile}")
    print(f"    AiRawDns: bitDepthIn={bitDepthIn}, bitDepthOut={bitDepthOut}")
    print(f"    AiRawDns: WhiteLvlIn={wlc_in}, WhiteLvlOut={wlc_out}")
    print(f"    AiRawDns: BlackLvlIn={blc_in}, BlackLvlOut={blc_out}")
    print(f"    AiRawDns: WeightOld={WeightOld}, WeightNew={WeightNew}")
    print(f"    AiRawDns: addBackPercent={addBackPercent}")

    # ----- read vrf ----- #
    dgain = 1.0
    noisy_bayerGRBG_01 = read_vrf_01(sVrfPath, vrfCur.m_W, vrfCur.m_H, blc_in, dgain, wlc_in, bClipBlc=True)
    noisy_bayerRGGB_01 = np.fliplr(noisy_bayerGRBG_01)

    ## ----- round to 8 bit ----- #
    noisy_bayerRGGB_01 = np.round(noisy_bayerRGGB_01 * 255) / 255.0
    device = next(model.parameters()).device
    noisy_bayerRGGB_01 = torch.from_numpy(np.ascontiguousarray(noisy_bayerRGGB_01)).to(device)
    if mode == "Concat":
        pred_bayerRGGB_01 = DenoiserConcat(noisy_bayerRGGB_01, model, AGain, mySensorNoise)
    else:
        assert False, f"Unsupported mode: {mode}. Supported modes are 'Concat' and 'KSigma'."

    # # ----- save vrf ----- #
    out_ratio = 4  #out 12bit
    out_black_level = blc_in * out_ratio  # 根据实际情况调整
    out_white_level = (wlc_in + 1) * out_ratio - 1
    pred_bayerGRBG_01 = np.fliplr(pred_bayerRGGB_01)
    pred_bayerGRBG_addback = (pred_bayerGRBG_01 * WeightNew + noisy_bayerGRBG_01 * WeightOld) / WeightTotal
    denoised_image_addback = save_raw_image(pred_bayerGRBG_addback, sVrfOutPath.replace(".vrf", ".raw"), out_white_level, out_black_level)
    save_vrf_image(denoised_image_addback, sVrfPath, sVrfOutPath, wlc_out)

    return

if __name__ == '__main__':
    sYamlPath = r"./AA_BasicRun/AD_DnsScene.yaml"
    myDns = DnsVrfTimBrooks(sYamlPath, curDenoiserVrf = DenoiserVrf8bitIO)
    myDns.sOut_folder = myDns.sOut_folder # substitute the output folder in myDns if necessary

    sOutNameComment = "_U8inF32out" # describe the denoising method
    sSceneFolder = "D:/image_database/imx682/realworld_Unpack"
    for i in range(200):
        sVrfPath = os.path.join(sSceneFolder, f"scene{i}", "rear_primary_sensor_0.vrf")
        myDns.sVrfPath = sVrfPath # substitute the vrf path in myDns

        sOutFolder = myDns.sOut_folder
        sCpyPath = os.path.join(sOutFolder, f"scene{i:03d}_noisy.vrf")
        sOutPath = os.path.join(sOutFolder, f"scene{i:03d}{sOutNameComment}_dns.vrf")

        myDns.Process(sVrfCpyPath = sCpyPath, sVrfOutPath = sOutPath)

    print("done")

