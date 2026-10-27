# -*- coding: utf-8 -*-
"""비교군 학습 — 같은 112 데이터, 같은 프로토콜로 타 백본을 직접 재현한다.

남의 논문 수치를 인용하지 않고 동일 조건에서 재현하는 것이 표준이다
(L-DANet 도 CrackTree/MobileNetV3/ESPNetv2 를 자기 데이터에서 돌렸다).
"""
import argparse, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.models as tvm

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = r"C:\UROP112_cls2"                            # 로컬 SSD 의 학습셋
OUT = os.path.join(REPO, "실험결과", "compare")
# 폴더 알파벳순
N = {"crack": 14205, "efflorescence": 11609, "rebar_exposure": 6756, "spalling": 9208}
ORDER = ["crack", "efflorescence", "rebar_exposure", "spalling"]


def build(name, nc):
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, nc)
    elif name == "efficientnet_v2_s":
        m = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
    elif name == "swin_t":
        m = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, nc)
    elif name == "cvt":
        from transformers import CvtForImageClassification
        hf = CvtForImageClassification.from_pretrained(
            "microsoft/cvt-13", num_labels=nc, ignore_mismatched_sizes=True)

        class Wrap(nn.Module):                     # HF 출력을 로짓 텐서로 통일
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, x): return self.m(pixel_values=x).logits
        m = Wrap(hf)
    elif name in ("yolo11s", "yolo11s_ms", "yolo11s_cbam", "yolo11s_ms_cbam", "yolo26s", "yolov8s", "yolo12s"):
        # 우리 모델도 같은 루프로 -- 비교군과 파이프라인을 통일한다
        import ultralytics.nn.tasks as T
        from ultralytics.nn.modules import CBAM
        T.CBAM = CBAM
        from ultralytics.nn.tasks import ClassificationModel
        CFG_DIR = os.path.join(REPO, "cfg") + os.sep
        cfg = {"yolo11s": "yolo11s-cls.yaml",
               "yolo26s": "yolo26s-cls.yaml",
               "yolo11s_ms": CFG_DIR + "yolo11s-cls-ms.yaml",
               "yolo11s_cbam": CFG_DIR + "yolo11s-cls-cbam.yaml",
               "yolo11s_ms_cbam": CFG_DIR + "yolo11s-cls-ms-cbam.yaml",
               "yolov8s": "yolov8s-cls.yaml",
               "yolo12s": "yolo12s-cls.yaml"}[name]
        core = ClassificationModel(cfg, nc=nc, verbose=False)
        w = {"yolo26s": "yolo26s-cls.pt", "yolov8s": "yolov8s-cls.pt",
             "yolo12s": "yolo12s-cls.pt"}.get(name, "yolo11s-cls.pt")
        from ultralytics import YOLO as _Y; _Y(w)   # 없으면 자동 다운로드
        src = torch.load(w, map_location="cpu", weights_only=False)["model"]
        if "cbam" in name:
            # CBAM 삽입으로 레이어 번호가 밀려 이름 매칭이 실패한다.
            # 순서대로 훑으며 CBAM 만 건너뛰고 같은 종류끼리 가중치를 옮긴다.
            # 그렇지 않으면 CBAM 모델만 사전학습 없이 시작해 비교가 불공정해진다.
            srcs = list(src.model); dsts = list(core.model)
            i = n_ok = 0
            for d in dsts:
                if type(d).__name__ == "CBAM":
                    continue
                while i < len(srcs) and type(srcs[i]).__name__ != type(d).__name__:
                    i += 1
                if i >= len(srcs):
                    break
                sd = srcs[i].state_dict(); dd = d.state_dict()
                keep = {k: v for k, v in sd.items() if k in dd and dd[k].shape == v.shape}
                d.load_state_dict(keep, strict=False); n_ok += len(keep); i += 1
            print("  CBAM 전이: %d 텐서" % n_ok, flush=True)
        else:
            core.load(src)

        class Wrap(nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, x):
                out = self.m(x)
                return out[1] if isinstance(out, (tuple, list)) else out
        m = Wrap(core)
    elif name.startswith("timm:"):
        import timm
        m = timm.create_model(name[5:], pretrained=True, num_classes=nc)
    else:
        raise ValueError(name)
    return m


def loaders(sz, bs, workers):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tr = transforms.Compose([
        transforms.RandomResizedCrop(sz, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.5, saturation=0.3),
        transforms.ToTensor(), transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.4)])
    va = transforms.Compose([
        transforms.Resize(int(sz * 1.14)), transforms.CenterCrop(sz),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    dtr = datasets.ImageFolder(os.path.join(DATA, "train"), tr)
    dva = datasets.ImageFolder(os.path.join(DATA, "val"), va)
    return (DataLoader(dtr, bs, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True),
            DataLoader(dva, bs, shuffle=False, num_workers=workers, pin_memory=True),
            dtr.classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="convnext_tiny,efficientnet_v2_s,cvt")
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=20,
                    help="이만큼 개선이 없으면 조기 종료")
    ap.add_argument("--data", default=None, help="데이터셋 경로 (기본값은 원본)")
    ap.add_argument("--suffix", default="", help="결과 파일명 접미사")
    args = ap.parse_args()
    global DATA
    if args.data: DATA = args.data
    os.makedirs(OUT, exist_ok=True)

    import glob as _g
    cnt = {k: len(_g.glob(os.path.join(DATA, "train", k, "*.jpg"))) for k in ORDER}
    print("데이터셋 %s" % DATA, flush=True)
    print("  학습 %s  합계 %d" % (cnt, sum(cnt.values())), flush=True)
    tot = sum(cnt.values())
    W = torch.tensor([tot / (len(ORDER) * cnt[k]) for k in ORDER]).cuda()
    dev = "cuda"

    for name in args.models.split(","):
        sz = args.imgsz          # 모든 비교군을 동일 해상도로 (공정 비교)
        ltr, lva, classes = loaders(sz, args.batch, args.workers)
        assert classes == ORDER, classes
        m = build(name, len(ORDER)).to(dev)
        npar = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        scaler = torch.amp.GradScaler("cuda")
        crit = nn.CrossEntropyLoss(weight=W, label_smoothing=0.1)

        print("\n%s  imgsz=%d  파라미터 %s" % (name, sz, format(npar, ",")), flush=True)
        best, hist, t0, bad = 0.0, [], time.time(), 0
        for ep in range(args.epochs):
            m.train()
            for x, y in ltr:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = crit(m(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sch.step()
            m.eval(); ok = n = 0
            cm = torch.zeros(len(ORDER), len(ORDER), dtype=torch.long)
            p_all, y_all = [], []            # 표본별 기록 — 부트스트랩 검정용
            with torch.no_grad():
                for x, y in lva:
                    x = x.to(dev, non_blocking=True)
                    with torch.amp.autocast("cuda"):
                        p = m(x).argmax(1).cpu()
                    ok += (p == y).sum().item(); n += len(y)
                    p_all += p.tolist(); y_all += y.tolist()
                    for t, q in zip(y.tolist(), p.tolist()): cm[q][t] += 1
            acc = ok / n; hist.append(acc)
            if acc > best:
                best, bad = acc, 0
                json.dump({"model": name, "imgsz": sz, "params": npar, "top1": best,
                           "epoch": ep + 1, "cm": cm.tolist(), "classes": ORDER,
                           "lr": args.lr, "batch": args.batch, "epochs": args.epochs,
                           "patience": args.patience, "val_pred": p_all, "val_true": y_all},
                          open(os.path.join(OUT, name.replace("timm:", "").replace(".", "_") + args.suffix + ".json"), "w"))
            else:
                bad += 1
            print("  ep %3d  top1 %.4f  (best %.4f)" % (ep + 1, acc, best), flush=True)
            if ep >= 4 and cm.max(0).values.sum().item() == 0:
                pass
            if ep >= 5 and (cm.sum(1) > 0).sum().item() == 1:
                print("  붕괴 감지: 한 클래스로만 예측 — 중단", flush=True)
                break
            if bad >= args.patience:
                print("  조기 종료: %d에폭간 개선 없음" % bad, flush=True)
                break
        print("%s 완료  best %.4f  %.1f분" % (name, best, (time.time() - t0) / 60), flush=True)
    print("\n전체 완료", flush=True)


if __name__ == "__main__":
    main()
