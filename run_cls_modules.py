# -*- coding: utf-8 -*-
"""분류 모듈 실험 — 기준선과 동일 조건에서 구조만 교체."""
import sys, time
import ultralytics.nn.tasks as T
from ultralytics.nn.modules import CBAM
T.CBAM = CBAM                      # parse_model 이 globals() 에서 찾으므로 주입

from ultralytics import YOLO

RUNS = [("cls384_ms",      r"C:\Users\AI-KYJ\Desktop\실험실자료\[사업]2026 UROP\개발\cfg\yolo11s-cls-ms.yaml"),
        ("cls384_cbam",    r"C:\Users\AI-KYJ\Desktop\실험실자료\[사업]2026 UROP\개발\cfg\yolo11s-cls-cbam.yaml"),
        ("cls384_ms_cbam", r"C:\Users\AI-KYJ\Desktop\실험실자료\[사업]2026 UROP\개발\cfg\yolo11s-cls-ms-cbam.yaml")]

if __name__ == "__main__":
    for name, cfg in RUNS:
        t0 = time.time()
        print("\n" + "=" * 55, flush=True)
        print("학습:", name, flush=True)
        print("=" * 55, flush=True)
        YOLO(cfg, task="classify").load("yolo11s-cls.pt").train(
            data=r"C:\UROP112_cls", epochs=80, imgsz=384, batch=64, device=0,
            workers=6, project=r"C:\Users\AI-KYJ\Desktop\실험실자료\[사업]2026 UROP\개발\실험결과", name=name, exist_ok=True,
            patience=20, seed=0, optimizer="auto", dropout=0.2,
            mixup=0.2, cutmix=0.2, erasing=0.4,
            hsv_v=0.5, degrees=10.0, fliplr=0.5, scale=0.6, verbose=False)
        print("%s 완료 %.1f분" % (name, (time.time() - t0) / 60), flush=True)
    print("\n전체 완료", flush=True)
