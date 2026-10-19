# -*- coding: utf-8 -*-
"""SegFormer 시맨틱 분할 학습 — YOLO 인스턴스 분할과의 비교/앙상블용.

왜 시맨틱인가
  균열은 서로 닿아 있어 개체로 쪼개기 어렵다. 실측상 GT 를 완벽히 예측해도
  시맨틱 마스크에서 인스턴스를 되찾는 비율이 65.6% 에 그친다(균열 10개 이상이면 58.8%).
  시맨틱은 그 손실이 없다. 대신 개체 분리를 못 하므로 YOLO 와 상호보완적이다.

손실
  균열 픽셀이 0.87% 뿐이라 순수 CE 는 '전부 배경' 으로 수렴한다.
  클래스 가중 CE + Dice 를 결합한다. dice_weight=0 이면 가중 CE 만 쓴다.
"""
from __future__ import annotations

import argparse, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset, DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import albumentations as A
from transformers import SegformerForSemanticSegmentation


class SegDS(Dataset):
    def __init__(self, root: Path, split: str, size: int, train: bool,
                 lowlight: float = 0.0):
        """lowlight > 0 이면 학습 중 그 확률로 물리 기반 저조도 열화를 적용한다.
        노출비율은 매번 [0.15, 1.0] 에서 뽑는다."""
        self.img = sorted((root / "images" / split).glob("*.jpg"))
        self.msk = root / "masks" / split
        self.size = size
        self.tf = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(0.3, 0.3, p=0.5),
        ]) if train else None
        # ImageNet 정규화
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.lowlight = lowlight
        self.rng = np.random.default_rng(1234)

    def __len__(self): return len(self.img)

    def __getitem__(self, i):
        p = self.img[i]
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        mk = cv2.imread(str(self.msk / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if im.shape[0] != self.size:
            im = cv2.resize(im, (self.size, self.size))
            mk = cv2.resize(mk, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.lowlight and self.rng.random() < self.lowlight:
            from lowlight import degrade
            im = degrade(np.ascontiguousarray(im[:, :, ::-1]),
                         float(self.rng.uniform(0.15, 1.0)), rng=self.rng)[:, :, ::-1]
        if self.tf is not None:
            a = self.tf(image=im, mask=mk); im, mk = a["image"], a["mask"]
        x = ((im.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)
        return torch.from_numpy(x.copy()), torch.from_numpy(mk.astype(np.int64))


def tversky_loss(logits, target, nc, alpha=0.5, beta=0.5, eps=1.0):
    """배경(0)을 제외한 결함 클래스에만 적용한다.

        T = TP / (TP + alpha*FN + beta*FP)

    alpha=beta=0.5 면 Dice 와 동일하다.
    alpha > beta 로 두면 '놓침(FN)' 을 '잘못 찾음(FP)' 보다 무겁게 벌준다.
    균열은 Recall 이 병목이므로 alpha 를 올린다.
    """
    p = logits.softmax(1)
    t = F.one_hot(target, nc).permute(0, 3, 1, 2).float()
    p, t = p[:, 1:], t[:, 1:]
    tp = (p * t).sum((0, 2, 3))
    fn = ((1 - p) * t).sum((0, 2, 3))
    fp = (p * (1 - t)).sum((0, 2, 3))
    return (1.0 - (tp + eps) / (tp + alpha * fn + beta * fp + eps)).mean()


@torch.no_grad()
def evaluate(model, dl, nc, dev):
    model.eval()
    cm = torch.zeros(nc, nc, dtype=torch.long, device=dev)
    for x, y in dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", torch.float16):
            lg = model(pixel_values=x).logits
        lg = F.interpolate(lg.float(), y.shape[-2:], mode="bilinear", align_corners=False)
        pr = lg.argmax(1)
        cm += torch.bincount(y.flatten() * nc + pr.flatten(), minlength=nc * nc).reshape(nc, nc)
    cm = cm.cpu().numpy().astype(np.float64)
    inter = np.diag(cm)
    union = cm.sum(1) + cm.sum(0) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description="SegFormer 시맨틱 분할 학습")
    ap.add_argument("--data", default="dataset_semantic_crack")
    ap.add_argument("--model", default="nvidia/segformer-b0-finetuned-ade-512-512")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--dice-weight", type=float, default=0.5,
                    help="영역 손실(Dice/Tversky)의 비중")
    ap.add_argument("--tversky-alpha", type=float, default=0.5,
                    help="FN 벌점 계수. 0.5면 Dice, 0.7이면 놓침을 2.3배 무겁게")
    ap.add_argument("--bg-weight", type=float, default=0.1, help="배경 클래스 CE 가중치")
    ap.add_argument("--lowlight-aug", type=float, default=0.0,
                    help="학습 중 저조도 열화를 적용할 확률 (0이면 사용 안 함)")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    root = Path(args.data)
    names = yaml.safe_load((root / "classes.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names)
    dev = "cuda"

    tr = DataLoader(SegDS(root, "train", args.imgsz, True, args.lowlight_aug), batch_size=args.batch,
                    shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    va = DataLoader(SegDS(root, "val", args.imgsz, False), batch_size=args.batch,
                    shuffle=False, num_workers=4, pin_memory=True)

    model = SegformerForSemanticSegmentation.from_pretrained(
        args.model, num_labels=nc, ignore_mismatched_sizes=True).to(dev)
    npar = sum(p.numel() for p in model.parameters())

    # 배경 99% -> 배경 가중치를 낮춰 결함 쪽으로 학습을 민다
    w = torch.ones(nc, device=dev); w[0] = args.bg_weight
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(tr))
    scaler = torch.amp.GradScaler()

    out = Path("runs") / (args.name or f"segformer_{Path(args.model).name}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[설정] {args.model}  파라미터 {npar/1e6:.2f}M  imgsz {args.imgsz}  batch {args.batch}")
    print(f"       영역손실 비중 {args.dice_weight}  tversky_alpha {args.tversky_alpha} "
          f"({'Dice' if args.tversky_alpha == 0.5 else 'Tversky'})  bg_weight {args.bg_weight}")
    print(f"       저조도 증강 확률 {args.lowlight_aug}")
    print(f"       클래스 {list(names.values())}")
    print(f"       train {len(tr.dataset):,} / val {len(va.dataset):,}\n")

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0; t0 = time.time()
        for x, y in tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                lg = model(pixel_values=x).logits
            lg = F.interpolate(lg.float(), y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(lg, y, weight=w)
            if args.dice_weight:
                a = args.tversky_alpha
                loss = ((1 - args.dice_weight) * loss
                        + args.dice_weight * tversky_loss(lg, y, nc, a, 1 - a))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()

        iou = evaluate(model, va, nc, dev)
        defect = np.nanmean(iou[1:])
        line = "  ".join(f"{names[i]} {iou[i]:.3f}" for i in range(nc))
        print(f"  ep{ep:3d}  loss {tot/len(tr):.4f}  mIoU {np.nanmean(iou):.4f}  "
              f"결함평균 {defect:.4f}  |  {line}  ({time.time()-t0:.0f}s)")
        if defect > best:
            best = defect
            torch.save({"model": model.state_dict(), "names": names,
                        "iou": iou, "epoch": ep}, out / "best.pt")

    print(f"\n[결과] 최고 결함평균 IoU {best:.4f}  |  VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
    print(f"       저장: {out/'best.pt'}")


if __name__ == "__main__":
    main()
