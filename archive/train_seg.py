# -*- coding: utf-8 -*-
"""YOLO11-Seg 학습 / 벤치마크 (RTX 4080 16GB 기준)

imgsz, mask_ratio, buffer_px 는 서로 물려 있다.
  - GT 마스크는 imgsz / mask_ratio 해상도로 래스터화된다.
  - 균열 리본이 그 해상도에서 1px 이상 남아야 라벨이 끊기지 않는다.
        w * (imgsz / 1920) / mask_ratio >= 0.75
  - mask_ratio=4(기본)에서 imgsz 640 -> w>=12
    mask_ratio=1 이면 같은 imgsz 에서 w>=3 까지 내려갈 수 있다(메모리 대가).

--bench 를 주면 짧게 돌려 속도와 VRAM 만 측정하고 끝낸다.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def min_buffer_px(imgsz: int, mask_ratio: int, src_width: int) -> float:
    """균열 마스크가 끊기지 않는 최소 버퍼 폭(원본 픽셀 기준).

    src_width 는 라벨을 만들 때 기준이 된 이미지 폭이다.
    리사이즈 학습이면 1920(원본), 타일 학습이면 타일 폭(=imgsz, 축소 없음).
    """
    return 0.75 * mask_ratio * src_width / imgsz


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO11-Seg 학습")
    ap.add_argument("--model", default="yolo11l-seg.pt")
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--mask-ratio", type=int, default=4)
    ap.add_argument("--buffer-px", type=int, default=12,
                    help="prepare_dataset.py 에서 쓴 값. 정합성 경고용")
    ap.add_argument("--name", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--src-width", type=int, default=1920,
                    help="라벨 기준 이미지 폭. 타일 학습이면 타일 크기(축소 없음)")
    ap.add_argument("--bench", action="store_true", help="속도/VRAM만 측정")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    need = min_buffer_px(args.imgsz, args.mask_ratio, args.src_width)
    print(f"[설정] imgsz={args.imgsz}  mask_ratio={args.mask_ratio}  batch={args.batch}")
    print(f"       GT 마스크 해상도 = {args.imgsz // args.mask_ratio}px")
    print(f"       필요 버퍼 폭 >= {need:.1f}px  /  현재 데이터셋 {args.buffer_px}px", end="  ")
    print("OK" if args.buffer_px >= need else "!! 균열 라벨이 끊깁니다. 데이터셋을 다시 만드세요")

    name = args.name or f"seg_i{args.imgsz}_m{args.mask_ratio}_w{args.buffer_px}"

    # 전역 Ultralytics 설정(SETTINGS)의 runs_dir 이 다른 프로젝트를 가리키고 있어도
    # 이 스크립트는 항상 자기 디렉터리 밑에 결과를 남긴다.
    project = (Path(__file__).parent / "runs").resolve()
    project.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    model.train(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=2 if args.bench else args.epochs,
        mask_ratio=args.mask_ratio,
        overlap_mask=True,
        workers=args.workers,
        patience=args.patience,
        device=0,
        amp=True,
        cache=False,          # 데이터 9GB. RAM 캐시 안 함
        close_mosaic=10,
        plots=not args.bench,
        val=not args.bench,
        project=str(project),
        name=name,
        exist_ok=True,
        # 소수 클래스(rebar 27개) 때문에 초반 학습이 불안정할 수 있어 워밍업을 늘림
        warmup_epochs=5,
    )

    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n[결과] 최대 VRAM {peak:.2f} GB / 16.0 GB  |  소요 {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
