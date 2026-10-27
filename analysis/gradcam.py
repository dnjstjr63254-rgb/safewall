# -*- coding: utf-8 -*-
"""CAM — 분류 모델이 사진의 어느 부분을 근거로 판단했는지 시각화.

YOLO11-cls 의 분류 헤드는 conv → 전역평균풀링 → linear 구조다.
이 경우 로짓이 공간 위치의 합으로 정확히 분해되므로(Zhou et al. 2016),
기울기 근사 없이 CAM(h,w) = Σ_c W[k,c]·A[c,h,w] 로 직접 구할 수 있다.
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
W_PATH = os.path.join(REPO, "실험결과", "cls2_base", "weights", "best.pt")
VAL = r"C:\UROP112_cls2\val"
OUT = os.path.join(REPO, "논문그림")
SZ = 384

PICK = [("crack", "101_3b34136a-fe87-42d3-b10c-7ad280883b23.jpg", "(a) 균열"),
        ("spalling", "102_3ebf3cda-c223-4cf5-9f71-a00a4778e7e0.jpg", "(b) 박리"),
        ("efflorescence", "103_2ed2e678-e051-4630-9110-f37d2ac1b888.jpg", "(c) 백태누수"),
        ("rebar_exposure", "104_bf037d61-7685-4170-be44-da2780a1b880.jpg", "(d) 철근노출")]


def load(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((SZ, SZ), Image.LANCZOS)
    return im, torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)[None]


def main():
    net = YOLO(W_PATH).model.float().cuda().eval()
    head = net.model[-1]                       # Classify: conv → pool → drop → linear
    Wl = head.linear.weight.detach()           # (4, 1280)
    feat = {}
    head.conv.register_forward_hook(lambda m, i, o: feat.__setitem__("a", o))

    for cls, fn, ko in PICK:
        im, x = load(os.path.join(VAL, cls, fn))
        with torch.no_grad():
            logits = net(x.cuda())
            if isinstance(logits, (tuple, list)): logits = logits[1]
            k = int(logits.argmax(1))
            a = feat["a"][0]                   # (1280, 12, 12)
            cam = torch.einsum("c,chw->hw", Wl[k], a)     # 로짓의 공간 분해
            cam = F.relu(cam)[None, None]
            cam = F.interpolate(cam, (SZ, SZ), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        p = float(torch.softmax(logits, 1)[0, k])
        np.save(os.path.join(OUT, "_cam_%s.npy" % cls), cam)
        im.save(os.path.join(OUT, "_src_%s.png" % cls))
        print("%-16s 예측 %-14s %.3f  (정답 %s)" % (ko, net.names[k], p, cls), flush=True)


if __name__ == "__main__":
    main()
