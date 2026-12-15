'''
denoise vrf batch based on AA_DnsVrfTimBrooks.py and AA_DnsVrfTimBrooksUT.py
'''
import utilBasicRun

import os
from engine.utilTrain import TrainState, DenoiserVrf
from AA_DnsVrfTimBrooks import DnsVrfTimBrooks

if __name__ == '__main__':
    sYamlPath = r"./AA_BasicRun/AD_DnsScene.yaml"
    myDns = DnsVrfTimBrooks(sYamlPath)
    myDns.sOut_folder = myDns.sOut_folder # substitute the output folder in myDns if necessary

    sOutNameComment = "" # describe the denoising method
    sSceneFolder = "D:/image_database/imx682/realworld_Unpack"
    for i in range(200):
        sVrfPath = os.path.join(sSceneFolder, f"scene{i}", "rear_primary_sensor_0.vrf")
        myDns.sVrfPath = sVrfPath # substitute the vrf path in myDns

        sOutFolder = myDns.sOut_folder
        sCpyPath = os.path.join(sOutFolder, f"scene{i:03d}_{sOutNameComment}_noisy.vrf")
        sOutPath = os.path.join(sOutFolder, f"scene{i:03d}_{sOutNameComment}_dns.vrf")

        myDns.Process(sVrfCpyPath = sCpyPath, sVrfOutPath = sOutPath)

    print("done")

