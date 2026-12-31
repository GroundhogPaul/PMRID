'''
denoise vrf batch based on AA_DnsVrfTimBrooks.py and AA_DnsVrfTimBrooksUT.py
'''
import os
import glob
import shutil
from AA_DnsVrfTimBrooks import DnsVrfTimBrooks

import utilBasicRun
from engine.utilTrain import TrainState, DenoiserVrf

import utilBasic
from RawContainer.utilVrf import vrf, read_vrf, read_vrf_01, save_vrf_image, save_raw_image, CFAPatternEnum, FlipBayerPattern2Pattern
from RawContainer.utilRaw import RawUtils
from SensorNoise.UtilSensorNoise import interpolate_gain_var_folder
from SensorNoise.ModelGaussGauss import AiRawDnsParam
from RawContainer.utilVrf import vrf, read_vrf, read_vrf_01, save_vrf_image, save_raw_image, CFAPatternEnum, FlipBayerPattern2Pattern
import numpy as np
import torch
import cv2

def DenoiserConcat(noisy_bayerRGGB, net, AGain, mySensorNoise, sMaskSavePath=None):
    assert isinstance(noisy_bayerRGGB, torch.Tensor), f"Input must be a pytorch tensor, current type: {type(noisy_bayerRGGB)}"

    # ----- padd to 32 multiple ----- #
    noisy_rggb = RawUtils.bayer2rggb(noisy_bayerRGGB)
    noisy_rggb = noisy_rggb.permute(2, 0, 1).unsqueeze(0)  # [1,4,H,W]

    B, C, H, W = noisy_rggb.shape
    pad_h = (32 - H % 32) % 32
    pad_w = (32 - W % 32) % 32
    noisy_rggb = torch.nn.functional.pad(noisy_rggb, (0, pad_w, 0, pad_h), mode='constant', value = 0)

    varRead = mySensorNoise.GetReadNoise(AGain)
    stdShot = mySensorNoise.GetShotNoise(AGain)

    # ----- cal var and concat ----- #
    noisy_rggb = torch.clamp(noisy_rggb, 0, 1)
    var_rggb = torch.sqrt(noisy_rggb * stdShot + varRead).to(torch.float32)

    # --------- forward --------- #
    # ----- simulate 8 bit quant: noisy ----- 
    noisy_rggb = torch.round(noisy_rggb*255.0) / 255.0
    # ----- simulate 8 bit quant: var ----- 
    var_quant_scale = 891.18 * 4
    var_rggb = torch.round(var_rggb*var_quant_scale)
    print(f"var after quant: max = {torch.max(var_rggb)}, min = {torch.min(var_rggb)}")
    assert torch.max(var_rggb) <= 255 
    assert torch.min(var_rggb) >= 0 
    var_rggb = var_rggb / var_quant_scale

    # ----- eval ----- # 
    pred_rggb = net(noisy_rggb, var_rggb)[0].detach()  # [B,4,H,W]
    noise = noisy_rggb[0] - pred_rggb
    noise_clamp = torch.clamp(noise, -0.125, 0.125)
    noise_quant = (torch.round((noise_clamp + 0.125)*4*255.0) / 255.0 / 4) - 0.125
    pred_rggb = noisy_rggb[0] - noise_quant * 0.9
    pred_rggb = torch.clamp(pred_rggb, 0, 1)

    # ----- study noise range ----- #
    # noise_abs = abs(noise)
    # print(f"noise abs max: {torch.max(noise_abs)}")
    # sMaskSavePath = "NoiseStudy.png"
    # if sMaskSavePath is not None:
    #     mask2d = (noise_abs.amax(dim=1)[0] > 0.125)[:H, :W].detach().cpu().numpy().astype(np.uint8) * 255
    #     mask_bgr = cv2.cvtColor(mask2d, cv2.COLOR_GRAY2BGR)
    #     mask_bgr = np.fliplr(mask_bgr)
    #     cv2.imwrite(sMaskSavePath, mask_bgr)

    # ----- depad ----- #
    pred_rggb = pred_rggb[:, :H, :W]
    pred_bayerRGGB = RawUtils.rggb2bayer(pred_rggb.permute(1, 2, 0)).detach().cpu().numpy()

    return pred_bayerRGGB

def DenoiserVrfU8ioTwickU12(sVrfPath, sVrfOutPath, sSettingFile, model, mode):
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

    device = next(model.parameters()).device
    noisy_bayerRGGB_01 = torch.from_numpy(np.ascontiguousarray(noisy_bayerRGGB_01)).to(device)
    if mode == "Concat":
        pred_bayerRGGB_01 = DenoiserConcat(noisy_bayerRGGB_01, model, AGain, mySensorNoise, sMaskSavePath=sVrfOutPath.replace(".vrf", "_noisemask.png"))
    else:
        assert False, f"Unsupported mode: {mode}. Supported modes are 'Concat' and 'KSigma'."

    # ----- save vrf ----- #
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
    myDns = DnsVrfTimBrooks(sYamlPath, curDenoiserVrf = DenoiserVrfU8ioTwickU12)
    myDns.sOut_folder = os.path.join(os.path.dirname(myDns.sOut_folder), "DnsVrf_imx682_StudyNoiseRange")
    os.makedirs(myDns.sOut_folder, exist_ok=True)
    shutil.copy(__file__, os.path.join(myDns.sOut_folder, os.path.basename(__file__)))

    sOutNameComment = "_StudyNoiseRange" # describe the denoising method
    sSceneFolder = "D:/image_database/imx682/realworld_MarkAGain_Unpack"

    sVrfPaths = glob.glob(os.path.join(sSceneFolder, "*.vrf"))

    for i, sVrfPath in enumerate(sVrfPaths):
        # if i != 135:
            # continue
        myDns.sVrfPath = sVrfPath # substitute the vrf path in myDns
        sName = os.path.basename(sVrfPath).split(".")[0]

        if "A64" not in sName:
            continue

        sOutFolder = myDns.sOut_folder
        sCpyPath = os.path.join(sOutFolder, f"{sName}_noisy.vrf")
        sOutPath = os.path.join(sOutFolder, f"{sName}{sOutNameComment}_dns.vrf")

        myDns.Process(sVrfCpyPath = sCpyPath, sVrfOutPath = sOutPath)

    print("done")