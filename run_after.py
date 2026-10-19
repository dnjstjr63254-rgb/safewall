# -*- coding: utf-8 -*-
"""현재 실험이 끝나면 최신 모델 2개를 이어서 돌린다."""
import subprocess, time, os, sys
sys.stdout.reconfigure(encoding="utf-8")
WAIT = r"C:\Users\AI-KYJ\Desktop\실험실자료\[사업]2026 UROP\개발\실험결과\compare\yolo11s_ms.json"
print("yolo11s_ms 완료 대기...", flush=True)
while not os.path.exists(WAIT):
    time.sleep(120)
time.sleep(60)
print("이어서 시작: yolo26s, mobilenetv4", flush=True)
subprocess.run([sys.executable, "run_compare.py",
    "--models", "yolo26s,timm:mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k",
    "--imgsz", "384", "--batch", "32", "--epochs", "80", "--lr", "1e-4", "--patience", "20", "--workers", "6"])
