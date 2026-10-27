# -*- coding: utf-8 -*-
"""CPU 추론 지연시간 — GPU 없는 운영 환경을 가정한 측정.

GPU 에서는 큰 모델도 병렬로 처리되어 차이가 작지만, CPU 에서는 연산량이
그대로 시간이 된다. 기관 운영 환경에서 GPU 를 전제하기 어려우므로
경량 모델 선정의 실질적 근거를 CPU 기준으로 확인한다.
"""
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("me", os.path.join(HERE, "measure_efficiency.py"))
me = importlib.util.module_from_spec(spec)
sys.argv = ["x"]
try:
    spec.loader.exec_module(me)
except SystemExit:
    pass

MODELS = [("YOLO11s-cls", "yolo11s"),
          ("MobileNetV4", "timm:mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k"),
          ("EfficientNetV2-S", "efficientnet_v2_s"),
          ("CvT-13", "cvt"),
          ("CAFormer-S18", "timm:caformer_s18.sail_in22k_ft_in1k_384"),
          ("ConvNeXt V2-T", "timm:convnextv2_tiny.fcmae_ft_in22k_in1k"),
          ("ConvNeXt-T", "convnext_tiny")]

torch.set_num_threads(os.cpu_count())
x = torch.randn(1, 3, 384, 384)
print("CPU: %d 스레드 · 입력 384x384 · 배치 1\n" % os.cpu_count())
print("%-18s %10s %10s" % ("모델", "ms/장", "GPU 대비"))
res = {}
gpu = {"YOLO11s-cls": 3.20, "MobileNetV4": 4.92, "EfficientNetV2-S": 10.47,
       "CvT-13": 9.24, "CAFormer-S18": 5.89, "ConvNeXt V2-T": 4.66, "ConvNeXt-T": 2.75}
for lab, key in MODELS:
    m = me.build(key).eval()
    with torch.no_grad():
        for _ in range(3): m(x)
        t0 = time.perf_counter()
        for _ in range(15): m(x)
        ms = (time.perf_counter() - t0) / 15 * 1000
    res[lab] = {"cpu_ms": ms, "gpu_ms": gpu[lab], "ratio": ms / gpu[lab]}
    print("%-18s %10.1f %9.1f배" % (lab, ms, ms / gpu[lab]))
    del m

json.dump(res, open(os.path.join(REPO, "실험결과", "compare", "cpu_latency.json"),
                    "w", encoding="utf-8"), ensure_ascii=False, indent=1)
base = res["YOLO11s-cls"]["cpu_ms"]
print("\nYOLO11s-cls 대비 CPU 소요")
for lab in res:
    if lab != "YOLO11s-cls":
        print("  %-18s %.1f배" % (lab, res[lab]["cpu_ms"] / base))
