# -*- coding: utf-8 -*-
"""YOLO11-Seg 의 마스크 손실에 Dice 를 결합해 얇은 균열의 과소예측을 완화한다.

문제
  Ultralytics 의 마스크 손실은 순수 BCE 다.
      loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask)
  우리 데이터는 균열 픽셀이 0.41% 라 배경이 99.6% 를 차지한다.
  BCE 는 다수 클래스에 지배되므로 '전부 배경'으로 기울 때 손실이 최소가 된다.
  실측: 균열 면적비 5% 이상 구간에서 Precision 0.760 / Recall 0.137 로 붕괴.

해결
  Dice 손실은 양성 픽셀 비율에 무관하다.
      L_dice = 1 - (2*sum(p*g) + eps) / (sum(p) + sum(g) + eps)
  BCE 와 가중 결합한다.  L = (1-w)*BCE + w*Dice
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from ultralytics import YOLO
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask

DICE_WEIGHT = 0.5
EPS = 1.0


class DiceBCESegLoss(v8SegmentationLoss):
    """single_mask_loss 만 교체한다. 나머지 손실 항은 원본 그대로 둔다."""

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)

        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        bce = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area).sum()

        # Dice 는 박스 내부에서만 계산해 배경 지배를 한 번 더 줄인다
        p = crop_mask(pred_mask.sigmoid(), xyxy)
        g = crop_mask(gt_mask, xyxy)
        inter = (p * g).sum(dim=(1, 2))
        dice = 1.0 - (2.0 * inter + EPS) / (p.sum(dim=(1, 2)) + g.sum(dim=(1, 2)) + EPS)
        dice = dice.sum()

        return (1.0 - DICE_WEIGHT) * bce + DICE_WEIGHT * dice


def _init_criterion(self):
    return DiceBCESegLoss(self)


# 인스턴스가 아니라 클래스에 손실을 붙인다.
# 인스턴스에 붙이면 체크포인트를 다시 읽을 때 그 참조를 복원하지 못한다.
# DICE_WEIGHT=0.0 이면 순수 BCE 가 되어 원본과 동일하므로,
# ablation 의 기준선과 제안 모델이 완전히 같은 코드 경로를 탄다.
SegmentationModel.init_criterion = _init_criterion


def main() -> None:
    ap = argparse.ArgumentParser(description="Dice 결합 손실 YOLO11-Seg 학습")
    ap.add_argument("--model", default="yolo11n-seg.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--dice-weight", type=float, default=0.5)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    global DICE_WEIGHT
    DICE_WEIGHT = args.dice_weight

    project = (Path(__file__).parent / "runs").resolve()
    project.mkdir(parents=True, exist_ok=True)
    name = args.name or f"dice{args.dice_weight}_{Path(args.model).stem}"

    print(f"[설정] {args.model}  dice_weight={DICE_WEIGHT}  imgsz={args.imgsz}  batch={args.batch}")

    YOLO(args.model).train(
        data=str(Path(args.data).resolve()),
        imgsz=args.imgsz, batch=args.batch, epochs=args.epochs,
        mask_ratio=4, overlap_mask=True, device=0, amp=True, cache=False,
        workers=8, patience=30, close_mosaic=10, warmup_epochs=5,
        project=str(project), name=name, exist_ok=True,
    )
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n[결과] 최대 VRAM {peak:.2f} GB")


if __name__ == "__main__":
    main()
