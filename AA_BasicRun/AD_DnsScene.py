'''

'''
import utilBasicRun

import numpy as np
import os, sys
from engine.utilTrain import TrainState, DenoiserVrf
import torch
import shutil
import yaml
from AA_DnsVrfTimBrooks import DnsVrfTimBrooks
from RawContainer.utilVrf import vrf


if __name__ == '__main__':
    sYamlPath = r"./AA_BasicRun/AD_DnsScene.yaml"
    myDns = DnsVrfTimBrooks(sYamlPath)

    sSceneFolder = "D:/image_database/imx682/realworld_Unpack"
    for i in range(200):
        sVrfPath = os.path.join(sSceneFolder, f"scene{i}", "rear_primary_sensor_0.vrf")
        myDns.sVrfPath = sVrfPath
        myDns.sVrfOutPath = os.path.join(sSceneFolder, f"scene{i}", "rear_primary_sensor_0_dns.vrf")

        sOutFolder = myDns.sOut_folder
        sCpyPath = os.path.join(sOutFolder, f"scene{i:03d}_noisy.vrf")
        sOutPath = os.path.join(sOutFolder, f"scene{i:03d}_dns.vrf")

        myDns.Process(sVrfCpyPath = sCpyPath, sVrfOutPath = sOutPath)

    print("done")

