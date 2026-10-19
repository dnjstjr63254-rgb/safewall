# -*- coding: utf-8 -*-
"""균열 객체 탐지 학습(박스).

세그멘테이션 대비 얼마나 쉬운지 확인하기 위해, 같은 타일 데이터에서
폴리곤을 축정렬 박스로 바꾼 라벨로 같은 크기 모델을 학습한다.

Windows 에서는 DataLoader 워커가 spawn 으로 뜨면서 이 파일을 다시 import 하므로,
학습 호출은 반드시 __main__ 가드 안에 둔다.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="균열 탐지 학습")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--data", default="dataset_detect_crack320/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--name", default="n_detect320")
    args = ap.parse_args()

    from ultralytics import YOLO

    project = (Path(__file__).parent / "runs").resolve()
    project.mkdir(parents=True, exist_ok=True)
    print(f"[설정] {args.model}  imgsz {args.imgsz}  batch {args.batch}  epochs {args.epochs}")

    YOLO(args.model).train(
        data=str(Path(args.data).resolve()),
        imgsz=args.imgsz, batch=args.batch, epochs=args.epochs,
        device=0, amp=True, cache=False, workers=8, patience=30,
        close_mosaic=10, warmup_epochs=5,
        project=str(project), name=args.name, exist_ok=True,
    )


if __name__ == "__main__":
    main()
