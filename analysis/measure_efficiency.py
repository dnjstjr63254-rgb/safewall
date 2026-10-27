# -*- coding: utf-8 -*-
"""비교군 7종의 FLOPs · 추론시간 · 모델크기를 같은 조건에서 측정."""
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import torch, torch.nn as nn
import torchvision.models as tvm

IMGSZ, DEV = 384, "cuda"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "실험결과", "compare", "efficiency.json")


def build(name):
    if name == "convnext_tiny":
        return tvm.convnext_tiny()
    if name == "efficientnet_v2_s":
        return tvm.efficientnet_v2_s()
    if name == "cvt":
        from transformers import CvtForImageClassification, CvtConfig
        hf = CvtForImageClassification(CvtConfig.from_pretrained("microsoft/cvt-13", num_labels=4))
        class W(nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return s.m(pixel_values=x).logits
        return W(hf)
    if name.startswith("timm:"):
        import timm
        return timm.create_model(name[5:], pretrained=False, num_classes=4)
    if name in ("yolo11s", "yolov8s"):
        from ultralytics.nn.tasks import ClassificationModel
        core = ClassificationModel({"yolo11s": "yolo11s-cls.yaml",
                                    "yolov8s": "yolov8s-cls.yaml"}[name], nc=4, verbose=False)
        class W(nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x):
                o = s.m(x); return o[1] if isinstance(o, (tuple, list)) else o
        return W(core)
    raise ValueError(name)


def flops_of(m, x):
    try:
        from thop import profile
        f, _ = profile(m, inputs=(x,), verbose=False)
        return f / 1e9
    except ImportError:
        pass
    try:
        from fvcore.nn import FlopCountAnalysis
        return FlopCountAnalysis(m, x).unsupported_ops_warnings(False).uncalled_modules_warnings(False).total() / 1e9
    except ImportError:
        return None


MODELS = [("YOLO11s-cls", "yolo11s"), ("YOLOv8s-cls", "yolov8s"),
          ("ConvNeXt-Tiny", "convnext_tiny"), ("EfficientNetV2-S", "efficientnet_v2_s"),
          ("CvT-13", "cvt"),
          ("ConvNeXt V2-Tiny", "timm:convnextv2_tiny.fcmae_ft_in22k_in1k"),
          ("CAFormer-S18", "timm:caformer_s18.sail_in22k_ft_in1k_384"),
          ("MobileNetV4", "timm:mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k")]

res = {}
x1 = torch.randn(1, 3, IMGSZ, IMGSZ, device=DEV)
x32 = torch.randn(32, 3, IMGSZ, IMGSZ, device=DEV)
print("  %-18s %9s %9s %10s %11s %10s" % ("모델", "Params", "FLOPs(G)", "1장 ms", "배치32 ms", "img/s"))
print("  " + "-" * 72)
for label, key in MODELS:
    m = build(key).to(DEV).eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    size_mb = sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6
    with torch.no_grad():
        fl = flops_of(m, x1)
        for _ in range(10): m(x1)                       # 워밍업
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(100): m(x1)
        torch.cuda.synchronize(); ms1 = (time.perf_counter() - t0) / 100 * 1000
        for _ in range(3): m(x32)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(20): m(x32)
        torch.cuda.synchronize(); ms32 = (time.perf_counter() - t0) / 20 * 1000
    thr = 32 / (ms32 / 1000)
    res[label] = dict(params_M=params, size_MB=size_mb, flops_G=fl, ms_1=ms1, ms_32=ms32, img_s=thr)
    print("  %-18s %8.1fM %9s %9.2f %10.1f %9.0f" % (label, params, "%.1f" % fl if fl else "—", ms1, ms32, thr))
    del m; torch.cuda.empty_cache()
json.dump(res, open(OUT, "w"), indent=1)
print("\n조건: RTX 4080 · FP32 · 입력 384×384 · 100회 평균")
print("저장:", OUT)
