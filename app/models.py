# -*- coding: utf-8 -*-
"""모델 3개 로딩 — 결함 분류(YOLO11s-cls), 거친 위치(YOLO11s 탐지), 수위 예측(PatchTST).

전부 프로세스 시작 시 한 번만 올리고 요청마다 재사용한다.
"""
import json, os, sys
import numpy as np, torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "실험결과")
sys.path.insert(0, ROOT)

CLASSES = ["crack", "efflorescence", "rebar_exposure", "spalling"]   # 분류 모델 폴더 알파벳순
DET_CLASSES = ["crack", "spalling", "efflorescence", "rebar_exposure"]  # 탐지 모델 인덱스순
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Vision:
    def __init__(self):
        from ultralytics import YOLO
        self.cls = YOLO(os.path.join(R, "cls2_base", "weights", "best.pt"))
        self.det = YOLO(os.path.join(R, "s640", "weights", "best.pt"))

    def diagnose(self, image_path, det_conf=0.05):
        """→ probs {class: p}, boxes [{cls, conf, xyxy(정규화)}], 이미지 크기"""
        r = self.cls.predict(image_path, imgsz=384, verbose=False, device=DEV)[0]
        p = r.probs.data.cpu().numpy()
        probs = {self.cls.names[i]: float(p[i]) for i in range(len(p))}
        d = self.det.predict(image_path, imgsz=640, conf=det_conf, verbose=False, device=DEV)[0]
        H, W = d.orig_shape
        boxes = []
        if d.boxes is not None:
            for b, c, k in zip(d.boxes.xyxy.cpu().numpy(), d.boxes.conf.cpu().numpy(), d.boxes.cls.cpu().numpy()):
                boxes.append({"cls": DET_CLASSES[int(k)], "conf": float(c),
                              "xyxy": [float(b[0]) / W, float(b[1]) / H, float(b[2]) / W, float(b[3]) / H]})
        boxes.sort(key=lambda x: -x["conf"])
        return probs, boxes[:12], (W, H)


# ---- PatchTST (train_hydro.py 와 동일 구조) ----
HCOLS = ["paldang_rf", "paldang_wl", "jamsu_wl", "haengju_wl"]
HORIZONS = [1, 3, 6]
LOOK = 96


class PatchTST(nn.Module):
    def __init__(self, patch=16, stride=8, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patch = (LOOK - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d))
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(len(HCOLS) * n_patch * d, len(HORIZONS))
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        B, L, C = x.shape
        x = x.transpose(1, 2).unfold(2, self.patch, self.stride).reshape(B * C, -1, self.patch)
        z = self.enc(self.drop(self.embed(x) + self.pos)).reshape(B, -1)
        return self.head(z)


class Hydro:
    """시드 5개 앙상블 — 저장된 가중치를 전부 올려 평균한다."""
    def __init__(self):
        self.sc = json.load(open(os.path.join(ROOT, "hydro", "scaler.json")))
        self.nets = []
        for s in range(5):
            p = os.path.join(R, "hydro", "patchtst_seed%d.pt" % s)
            if os.path.exists(p):
                n = PatchTST().to(DEV); n.load_state_dict(torch.load(p, map_location=DEV)); n.eval()
                self.nets.append(n)
        if not self.nets:
            raise FileNotFoundError("patchtst_seed*.pt 없음")

    def forecast(self, window):
        """window: (96, 4) 원단위 ndarray [강수, 팔당수위, 잠수교, 행주] → 행주 +1/+3/+6h (m)"""
        mu = np.array([self.sc["mean"][c] for c in HCOLS], np.float32)
        sd = np.array([self.sc["std"][c] for c in HCOLS], np.float32)
        z = torch.from_numpy(((window - mu) / sd).astype(np.float32)).unsqueeze(0).to(DEV)
        with torch.no_grad():
            out = torch.stack([n(z) for n in self.nets]).mean(0)[0].cpu().numpy()
        m, s = self.sc["mean"]["haengju_wl"], self.sc["std"]["haengju_wl"]
        return [float(v * s + m) for v in out]
