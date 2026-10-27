# -*- coding: utf-8 -*-
"""결함별 단독 탐지 모델 순차 학습 — crack_only 와 동일 조건."""
import os, sys, time
from ultralytics import YOLO

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO, "실험결과")

RUNS = [("spalling", r"C:\UROP112_spalling\data.yaml"),
        ("efflorescence", r"C:\UROP112_efflorescence\data.yaml"),
        ("rebar_exposure", r"C:\UROP112_rebar_exposure\data.yaml")]

if __name__ == "__main__":
    for name, data in RUNS:
        t0 = time.time()
        print("\n" + "=" * 60, flush=True)
        print("학습 시작:", name, flush=True)
        print("=" * 60, flush=True)
        YOLO("yolo11s.pt").train(
            data=data, epochs=100, imgsz=640, batch=32, device=0, workers=4,
            project=RUNS_DIR, name="only_" + name, exist_ok=True,
            patience=20, seed=0, optimizer="auto", deterministic=False,
            scale=0.75, hsv_v=0.5, degrees=5.0, close_mosaic=15,
            fliplr=0.5, flipud=0.0, verbose=False, plots=True)
        print("%s 완료 — %.1f분" % (name, (time.time() - t0) / 60), flush=True)
    print("\n전체 완료", flush=True)
