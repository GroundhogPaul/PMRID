import sys, os
from pathlib import Path
# ----- add the parent folder to environment ----- 
ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import utilBasic
from RawContainer.utilVrf import vrf, read_vrf, read_vrf_01, save_vrf_image, save_raw_image, CFAPatternEnum, FlipBayerPattern2Pattern
from RawContainer.utilRaw import RawUtils
from SensorNoise.UtilSensorNoise import interpolate_gain_var_folder
from SensorNoise.ModelGaussGauss import AiRawDnsParam

import numpy as np
import torch
import yaml

class TrainParam:
    def __init__(self, sPathTrainParamYml):
        assert os.path.exists(sPathTrainParamYml), f"train param yml file not found: {sPathTrainParamYml}"
        with open(sPathTrainParamYml, 'r') as f:
            config_yaml = yaml.safe_load(f)

        self.sPathTrainParamYml = sPathTrainParamYml
        self.output_dir = config_yaml['output_dir']
        # sFolderTrainParamYml = os.path.dirname(sPathTrainParamYml)
        # assert Path(self.output_dir) == Path(sFolderTrainParamYml), "Yes, I insist TrainParam.yml in the output folder"

        self.train_pattern = config_yaml['train_pattern']
        self.test_pattern = config_yaml['test_pattern']

        self.image_size = int(config_yaml['image_size'])
        self.batch_size = int(config_yaml['batch_size'])
        self.batch_per_step = int(config_yaml['batch_per_step'])
        self.lr = float(config_yaml['lr'])
        self.num_step = int(config_yaml['num_step'])

        self.cal_train_loss_per_step = int(config_yaml['cal_train_loss_per_step']) # means the frequency to write train loss and train img
        self.cal_eval_loss_per_step = int(config_yaml['cal_eval_loss_per_step']) # means the frequency to dump ckpt and eval img
        self.resume = bool(config_yaml['resume'])
        self.resume_Mode = config_yaml['resume_mode']  # Latest, BestTrain, BestEval
        self.device = config_yaml['device']

        self.folderDumpLog = os.path.join(self.output_dir, "DumpLog")
        os.makedirs(self.folderDumpLog, exist_ok=True)
        self.folderDump1stImg = os.path.join(self.output_dir, "Dump1stImg")
        os.makedirs(self.folderDump1stImg, exist_ok=True)
        self.folderDumpPred = os.path.join(self.output_dir, "DumpPred")
        os.makedirs(self.folderDumpPred, exist_ok=True)

        self.folderDumpCkpt = os.path.join(self.output_dir, "DumpCkpt")
        os.makedirs(self.folderDumpCkpt, exist_ok=True)
    
    def myPrint(self):
        print("TrainParam:")
        print(f"  output_dir: {self.output_dir}")
        print(f"  train_pattern: {self.train_pattern}")
        print(f"  test_pattern: {self.test_pattern}")
        print(f"  image_size: {self.image_size}")
        print(f"  batch_size: {self.batch_size}")
        print(f"  batch_per_step: {self.batch_per_step}")
        print(f"  lr: {self.lr}")
        print(f"  num_step: {self.num_step}")
        print(f"  cal_train_loss_per_step: {self.cal_train_loss_per_step}")
        print(f"  cal_eval_loss_per_step: {self.cal_eval_loss_per_step}")
        print(f"  resume: {self.resume}")
        print(f"  resume_Mode: {self.resume_Mode}")
        print(f"  device: {self.device}")

class TrainState:
    def __init__(self, sModelName, model, tpm:TrainParam):
        assert isinstance(sModelName, str)
        assert isinstance(tpm, TrainParam)

        self.optimizer = None
        self.sModelName = sModelName
        self.model = model()
        self.train_loss = torch.tensor(-1)
        self.eval_loss = torch.tensor(-1)

        self.tpm = tpm # remains read only as the original train param
        self.model.to(tpm.device)
        self.lr = tpm.lr
        self.step = 0
        self.batch_idx_total = tpm.num_step * tpm.batch_per_step

        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(self.tpm.folderDumpLog)
    
    def printStatus(self, interval=10):
        if self.batch_idx_total % interval == 0:
            print(f"batch_idx_total={self.batch_idx_total}, step={self.step}, loss={self.train_loss.item():.4f}")
    
    def LogStatus(self):
        self.writer.add_scalar('train_loss', self.train_loss.item(), self.step)
        self.writer.add_scalar('lr', self.lr, self.step)
    
    def SaveModel(self, folderDumpCkpt):
        # eval_train = self.eval_loss.item()
        sModelDump = os.path.join(folderDumpCkpt, f"{self.step:06d}_L{self.train_loss.item():.4f}.ckpt")
        torch.save({
            'sModelName': self.sModelName,
            'state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),

            'lr': self.lr,
            'step': self.step,
            'batch_idx_total': self.batch_idx_total,
            'train_loss':self.train_loss,
            'eval_loss':self.eval_loss
            }, sModelDump)
        self.LogStatus()
    
    def LoadModel(self):
        if not self.tpm.resume:
            print("resume mode off, training a new model from step:0")
            return

        assert self.tpm.resume_Mode == "Latest" or self.tpm.resume_Mode == "BestTrain" or self.tpm.resume_Mode == "BestEval"
        assert os.path.exists(self.tpm.folderDumpCkpt)
        path_ckpt = self._SelectBestModel(self.tpm.resume_Mode)
        if path_ckpt is None:
            print(f"!!! no checkpoint found in {self.tpm.folderDumpCkpt}, training a new model from step:0")
            return path_ckpt

        self.LoadModelFromPath(path_ckpt, self.tpm.device)
        return path_ckpt
    
    def LoadModelFromPath(self, path_ckpt, device):
        assert os.path.exists(path_ckpt), f"Model file does not exist: {path_ckpt}"
        ckpt = torch.load(path_ckpt, weights_only=False)
        self.model.load_CKPT(sCKPT = path_ckpt, device=device)
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        self.lr = ckpt['lr']
        self.step = ckpt['step']
        self.batch_idx_total = ckpt['batch_idx_total']
        self.train_loss = ckpt['train_loss']
        self.eval_loss = ckpt['eval_loss']

        print(f"load model from {path_ckpt}, step:{self.step}, batch: {self.batch_idx_total}")
        print("current model name: ", self.sModelName, ", loaded model name: ", ckpt['sModelName'])

    def SavePackage(self, sPathOut, mock_modules=None):
        """
        把网络源码 + 类信息 + 训练状态打到一个自包含的 torch.package 归档。

        包内三类资源：
        1) 网络源码 .py           —— save_module
        2) class_info.pkl         —— 类名元数据,pickle.dumps 后的字节
        3) train_state.ckpt       —— 权重和训练状态,torch.save 后的字节
                                    (key 与 TrainState.SaveModel 的 dict 同构)
        4) TrainParam.yaml        —— 训练参数,json.dumps 后的字节
        """
        import torch.package, io, pickle, os

        model_cls = type(self.model)
        mod_name = model_cls.__module__
        cls_name = model_cls.__name__

        # --- 类信息（加载端据此 import 模块、取类） ---
        class_info = {
            "module": mod_name,
            "class":  cls_name,
        }

        # --- 训练状态，与 SaveModel 产出的 dict 同构；所有 tensor 先 detach().cpu() ---
        state_dict_cpu = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        train_state = {
            "sModelName":           self.sModelName,
            "state_dict":           state_dict_cpu,
            "optimizer_state_dict": (self.optimizer.state_dict()
                                    if self.optimizer is not None else None),
            "lr":                   self.lr,
            "step":                 self.step,
            "batch_idx_total":      self.batch_idx_total,
            "train_loss":           (self.train_loss.detach().cpu()
                                    if torch.is_tensor(self.train_loss) else self.train_loss),
            "eval_loss":            (self.eval_loss.detach().cpu()
                                    if torch.is_tensor(self.eval_loss) else self.eval_loss),
        }

        # 序列化成字节流（关键：绕开 save_pickle 的 storage 拆分）
        buf = io.BytesIO()
        torch.save(train_state, buf)
        train_state_bytes = buf.getvalue()
        class_info_bytes  = pickle.dumps(class_info)

        # yaml 强制存在（tpm 构造时已 assert 过路径存在，这里再兜一次）
        p_yaml = self.tpm.sPathTrainParamYml
        assert os.path.exists(p_yaml), f"yaml not found: {p_yaml}"
        with open(p_yaml, "rb") as f:
            yaml_bytes = f.read()

        with torch.package.PackageExporter(sPathOut) as exp:
            for m in (mock_modules or []):
                exp.mock(m)
            exp.save_module(mod_name)                                    # 源码
            exp.save_binary("meta", "class_info.pkl",   class_info_bytes)
            exp.save_binary("meta", "train_state.ckpt", train_state_bytes)
            exp.save_binary("meta", "train_param.yaml", yaml_bytes)

        print(f"[SavePackage] saved to {sPathOut}")
        print(f"  module={mod_name}, class={cls_name}")
        print(f"  step={self.step}, batch_idx_total={self.batch_idx_total}, lr={self.lr}")

    @classmethod
    def LoadPackage(cls, sPathPkg, device=None, sExtractDir=None):
        """
        一律以训练态恢复 TrainState(tpm 非 None,eval=False)。
        device: 可选，覆盖 yaml 里的 tpm.device;为 None 时沿用 yaml 里的值。
        """
        import zipfile, pickle, io, os, sys, importlib, torch

        sPathPkg = os.path.abspath(sPathPkg)
        if sExtractDir is None:
            sExtractDir = sPathPkg + "_extracted"

        with zipfile.ZipFile(sPathPkg) as z:
            names = z.namelist()

            def find_entry(suffix):
                hits = [n for n in names if n.endswith(suffix)]
                if not hits:
                    raise KeyError(f"no entry ending with {suffix!r}; entries={names}")
                return hits[0]

            class_info  = pickle.loads(z.read(find_entry("class_info.pkl")))
            ckpt        = torch.load(
                io.BytesIO(z.read(find_entry("train_state.ckpt"))),
                weights_only=False,
            )
            target_py   = [n for n in names
                        if n.endswith(f"{class_info['module']}.py")][0]
            yaml_bytes  = z.read(find_entry("train_param.yaml"))
            z.extractall(sExtractDir)

        src_dir = os.path.join(sExtractDir, os.path.dirname(target_py))
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)

        net_mod = importlib.import_module(class_info["module"])
        Network = getattr(net_mod, class_info["class"])

        # 把 yaml 写到解压目录，用 TrainParam 构造
        yaml_path = os.path.join(sExtractDir, "train_param.yaml")
        with open(yaml_path, "wb") as f:
            f.write(yaml_bytes)

        ts_mod    = importlib.import_module(cls.__module__)   # utilTrain
        TrainParam = getattr(ts_mod, "TrainParam")
        tpm = TrainParam(yaml_path)

        # 可选：用调用方传入的 device 覆盖 yaml 里的
        if device is not None:
            tpm.device = device if isinstance(device, torch.device) else torch.device(device)

        myState = cls(sModelName=ckpt["sModelName"], model=Network, tpm=tpm)
        # __init__ 里已 model.to(tpm.device)，这里再显式一次无害
        myState.model.load_state_dict(ckpt["state_dict"])
        myState.model.to(tpm.device)

        myState.lr              = ckpt["lr"]
        myState.step            = ckpt["step"]
        myState.batch_idx_total = ckpt["batch_idx_total"]
        myState.train_loss      = ckpt["train_loss"]
        myState.eval_loss       = ckpt["eval_loss"]

        if ckpt.get("optimizer_state_dict") is not None:
            if myState.optimizer is not None:
                myState.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            else:
                print("[LoadPackage] warning: optimizer is None, skip optimizer state")

        print(f"[LoadPackage] loaded from {sPathPkg}, step={myState.step}, "
            f"batch_idx_total={myState.batch_idx_total}")
        return myState

    def _SelectBestModel(self, sMode:str):
        assert sMode == "Latest" or sMode == "BestTrain" or sMode == "BestEval"
        import glob
        checkpoint_files = glob.glob(os.path.join(self.tpm.folderDumpCkpt, '*.ckpt'))
        if not checkpoint_files:
            return None
        
        scoreBest = float('inf')
        best_ckpt = None
        for f in checkpoint_files:
            ckpt = torch.load(f, weights_only=False)
            if sMode == "Latest":
                score = -ckpt['step'] # the smaller step, the newer the model
            elif sMode == "BestTrain":
                score = ckpt['train_loss'].item()
            elif sMode == "BestEval":
                score = ckpt['eval_loss'].item()
            
            if score < scoreBest:
                scoreBest = score
                best_ckpt = f

        return best_ckpt

    def nextBatch(self):
        self.batch_idx_total += 1

# ---------- Denoise ---------- #
def DenoiserConcat(noisy_bayerRGGB, net, AGain, mySensorNoise):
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
    pred_rggb = net(noisy_rggb, var_rggb)[0].detach()  # [B,4,H,W]
    # ----- Get Sigma: LW method ----- #
    pred_rggb = torch.clamp(pred_rggb, 0, 1)

    # ----- depad ----- #
    pred_rggb = pred_rggb[:, :H, :W]
    pred_bayerRGGB = RawUtils.rggb2bayer(pred_rggb.permute(1, 2, 0)).detach().cpu().numpy()

    return pred_bayerRGGB

def DenoiserVrf(sVrfPath, sVrfOutPath, sSettingFile, model, mode):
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
        pred_bayerRGGB_01 = DenoiserConcat(noisy_bayerRGGB_01, model, AGain, mySensorNoise)
    if mode == "KSigma":
        pred_bayerRGGB_01 = DenoiserKSigma(noisy_bayerRGGB_01, model, AGain, mySensorNoise)

    # # ----- save vrf ----- #
    out_ratio = 4  #out 12bit
    out_black_level = blc_in * out_ratio  # 根据实际情况调整
    out_white_level = (wlc_in + 1) * out_ratio - 1
    pred_bayerGRBG_01 = np.fliplr(pred_bayerRGGB_01)
    pred_bayerGRBG_addback = (pred_bayerGRBG_01 * WeightNew + noisy_bayerGRBG_01 * WeightOld) / WeightTotal
    denoised_image_addback = save_raw_image(pred_bayerGRBG_addback, sVrfOutPath.replace(".vrf", ".raw"), out_white_level, out_black_level)
    save_vrf_image(denoised_image_addback, sVrfPath, sVrfOutPath, wlc_out)

    return