# -*- coding: utf-8 -*-
"""확장 데이터(41,778장) + 클래스 가중 손실 분류 학습.

_pool 을 합쳐 데이터를 37% 늘렸으나 클래스 불균형이 2.1배로 커졌다.
빈도 역수 가중치를 교차엔트로피에 적용해 보정한다.
"""
import os, sys, time
import torch
import torch.nn.functional as F
import ultralytics.nn.tasks as T
from ultralytics.nn.modules import CBAM
T.CBAM = CBAM

# 폴더 알파벳순 = crack, efflorescence, rebar_exposure, spalling
N = {"crack": 14205, "efflorescence": 11609, "rebar_exposure": 6756, "spalling": 9208}
order = ["crack", "efflorescence", "rebar_exposure", "spalling"]
tot = sum(N.values())
W = torch.tensor([tot / (len(order) * N[k]) for k in order], dtype=torch.float32)
print("클래스 가중치:", {k: round(float(w), 3) for k, w in zip(order, W)}, flush=True)


class WeightedClsLoss:
    """빈도 역수 가중 교차엔트로피."""
    def __call__(self, preds, batch):
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(preds, batch["cls"], weight=W.to(preds.device, preds.dtype), reduction="mean")
        return loss, loss.detach()


T.v8ClassificationLoss = WeightedClsLoss          # ClassificationModel.init_criterion 이 참조

from ultralytics import YOLO

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = [("cls2_base",  "yolo11s-cls.pt"),
        ("cls2_ms",    os.path.join(REPO, "cfg", "yolo11s-cls-ms.yaml"))]

if __name__ == "__main__":
    for name, cfg in RUNS:
        t0 = time.time()
        print("\n" + "=" * 55 + "\n학습: %s\n" % name + "=" * 55, flush=True)
        m = YOLO(cfg, task="classify")
        if cfg.endswith(".yaml"):
            m = m.load("yolo11s-cls.pt")
        m.train(data=r"C:\UROP112_cls2", epochs=80, imgsz=384, batch=64, device=0,
                workers=6, project=os.path.join(REPO, "실험결과"), name=name, exist_ok=True,
                patience=20, seed=0, optimizer="auto", dropout=0.2,
                mixup=0.2, cutmix=0.2, erasing=0.4,
                hsv_v=0.5, degrees=10.0, fliplr=0.5, scale=0.6, verbose=False)
        print("%s 완료 %.1f분" % (name, (time.time() - t0) / 60), flush=True)
    print("\n전체 완료", flush=True)
