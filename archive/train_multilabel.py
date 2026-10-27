# -*- coding: utf-8 -*-
"""다중 라벨 분류 — 결함이 둘 이상인 사진을 버리지 않고 학습한다.

단일 라벨(softmax)은 박리 사진에 철근노출이 같이 있어도 정답을 하나로 강제해
모델이 옳게 봐도 오답 처리된다. sigmoid + BCE 로 각 결함의 유무를 독립 판정한다.
백본은 동일하게 YOLO11s-cls 를 쓴다.
"""
import argparse, csv, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from ultralytics.nn.tasks import ClassificationModel

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = r"C:\UROP112_ml"                               # 로컬 SSD 의 학습셋
OUT = os.path.join(REPO, "실험결과", "multilabel")
NAMES = ["crack", "spalling", "efflorescence", "rebar_exposure"]


class ML(Dataset):
    def __init__(self, split, tf):
        self.rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "labels.csv"), encoding="utf-8"))
                     if r["split"] == split]
        self.tf = tf
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(ROOT, "images", r["stem"] + ".jpg")).convert("RGB")
        y = torch.tensor([float(r[n]) for n in NAMES])
        return self.tf(img), y


def logits(net, x):
    out = net(x)
    return out[1] if isinstance(out, (tuple, list)) else out   # eval 은 (softmax, logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--neg_weight", type=float, default=0.5,
                    help="음성 항 가중치. 단일 zip 사진의 '없음' 은 미확인이라 낮게 둔다")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda"

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tr = transforms.Compose([
        transforms.RandomResizedCrop(args.imgsz, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.5, saturation=0.3),
        transforms.ToTensor(), transforms.Normalize(mean, std), transforms.RandomErasing(p=0.4)])
    va = transforms.Compose([
        transforms.Resize(int(args.imgsz * 1.14)), transforms.CenterCrop(args.imgsz),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    dtr, dva = ML("train", tr), ML("val", va)
    ltr = DataLoader(dtr, args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    lva = DataLoader(dva, args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    # YOLO11s-cls 백본 + 4클래스 헤드, ImageNet 가중치 전이
    net = ClassificationModel("yolo11s-cls.yaml", nc=4, verbose=False)
    ck = torch.load("yolo11s-cls.pt", map_location="cpu", weights_only=False)["model"]
    net.load(ck)
    net = net.to(dev)
    npar = sum(p.numel() for p in net.parameters())
    print("YOLO11s-cls 다중라벨  파라미터 %s  train %d / val %d" % (format(npar, ","), len(dtr), len(dva)), flush=True)

    # 클래스별 양성 비율로 pos_weight
    Y = np.array([[float(r[n]) for n in NAMES] for r in dtr.rows])
    pos = Y.mean(0)
    pos_w = torch.tensor((1 - pos) / pos, dtype=torch.float32, device=dev)
    print("pos_weight:", {n: round(float(w), 2) for n, w in zip(NAMES, pos_w)}, flush=True)

    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(args.epochs):
        net.train()
        for x, y in ltr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                l = bce(logits(net, x).float(), y)
                # 음성(라벨 없음) 항은 미확인일 수 있어 가중치를 낮춘다
                w = torch.where(y > 0.5, torch.ones_like(y), torch.full_like(y, args.neg_weight))
                loss = (l * w).mean()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sch.step()

        # 평가
        net.eval(); P = []; T = []
        with torch.no_grad():
            for x, y in lva:
                with torch.amp.autocast("cuda"):
                    P.append(torch.sigmoid(logits(net, x.to(dev)).float()).cpu()); T.append(y)
        P = torch.cat(P).numpy(); T = torch.cat(T).numpy()
        pred = (P >= 0.5).astype(int)
        f1s = []
        for i in range(4):
            tp = ((pred[:, i] == 1) & (T[:, i] == 1)).sum(); fp = ((pred[:, i] == 1) & (T[:, i] == 0)).sum()
            fn = ((pred[:, i] == 0) & (T[:, i] == 1)).sum()
            p_ = tp / (tp + fp) if tp + fp else 0; r_ = tp / (tp + fn) if tp + fn else 0
            f1s.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0)
        macro = float(np.mean(f1s))
        # 단일 라벨 사진에서의 argmax 정확도 (기존 0.8146 과 비교용)
        single = T.sum(1) == 1
        top1 = float((P[single].argmax(1) == T[single].argmax(1)).mean())
        # 정확 일치율 (모든 라벨을 다 맞힌 비율)
        exact = float((pred == T).all(1).mean())

        if macro > best:
            best, bad = macro, 0
            torch.save(net.state_dict(), os.path.join(OUT, "best.pt"))
            json.dump({"epoch": ep + 1, "macro_f1": macro, "per_class_f1": [float(v) for v in f1s],
                       "top1_single": top1, "exact_match": exact, "params": npar},
                      open(os.path.join(OUT, "best.json"), "w"), indent=1)
        else:
            bad += 1
        print("  ep %3d  macroF1 %.4f  [%s]  top1(단일) %.4f  정확일치 %.4f  (best %.4f)"
              % (ep + 1, macro, " ".join("%.3f" % v for v in f1s), top1, exact, best), flush=True)
        if bad >= args.patience:
            print("  조기 종료: %d에폭간 개선 없음" % bad, flush=True); break
    print("완료 %.1f분  best macroF1 %.4f" % ((time.time() - t0) / 60, best), flush=True)


if __name__ == "__main__":
    main()
