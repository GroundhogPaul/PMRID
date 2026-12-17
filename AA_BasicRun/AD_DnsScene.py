'''
denoise vrf batch based on AA_DnsVrfTimBrooks.py and AA_DnsVrfTimBrooksUT.py
'''
import utilBasicRun

import os
import glob
from engine.utilTrain import TrainState, DenoiserVrf
from AA_DnsVrfTimBrooks import DnsVrfTimBrooks

if __name__ == '__main__':
    sYamlPath = r"./AA_BasicRun/AD_DnsScene.yaml"
    myDns = DnsVrfTimBrooks(sYamlPath)
    myDns.sOut_folder = myDns.sOut_folder # substitute the output folder in myDns if necessary

    sOutNameComment = "" # describe the denoising method
    sSceneFolder = "D:/image_database/imx682/realworld_MarkAGain_Unpack"

    sVrfPaths = glob.glob(os.path.join(sSceneFolder, "*.vrf"))

    for sVrfPath in sVrfPaths:
        myDns.sVrfPath = sVrfPath # substitute the vrf path in myDns
        sName = os.path.basename(sVrfPath).split(".")[0]

        sOutFolder = myDns.sOut_folder
        sCpyPath = os.path.join(sOutFolder, f"{sName}_noisy.vrf")
        sOutPath = os.path.join(sOutFolder, f"{sName}{sOutNameComment}_dns.vrf")

        myDns.Process(sVrfCpyPath = sCpyPath, sVrfOutPath = sOutPath)

    print("done")

