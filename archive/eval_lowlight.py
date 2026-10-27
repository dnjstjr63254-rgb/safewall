# -*- coding: utf-8 -*-
"""저조도 강건성 곡선 — 노출을 단계적으로 낮추며 성능 저하를 측정한다.

같은 이미지·같은 정답에 조도만 변수로 두므로, 조도 효과를 교란 없이 분리할 수 있다.
(공개 데이터에는 동일 구조물의 주간/야간 쌍이 존재하지 않는다 — AI Hub 도로터널
 14개소 중 주야 동시 촬영 0개소. 그래서 통제된 합성이 필요하다.)
"""
from __future__ import annotations
import argparse, sys, logging
from pathlib import Path
import numpy as np, cv2, torch, torch.nn.functional as F, yaml

sys.stdout.reconfigure(encoding="utf-8")
logging.getLogger("ultralytics").setLevel(logging.ERROR)
sys.path.insert(0, ".")
from lowlight import degrade, stats
from transformers import SegformerForSemanticSegmentation
from ultralytics import YOLO

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def iou_of(cm):
    inter = np.diag(cm).astype(float)
    union = cm.sum(1) + cm.sum(0) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segformer", default="runs/segformer_b0/best.pt")
    ap.add_argument("--base", default="nvidia/segformer-b0-finetuned-ade-512-512")
    ap.add_argument("--yolo", default="runs/seg_crack_tiles/weights/best.pt")
    ap.add_argument("--data", default="dataset_semantic_crack")
    ap.add_argument("--ratios", default="1.0,0.8,0.6,0.4,0.2,0.1")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()

    root = Path(args.data)
    names = yaml.safe_load((root / "classes.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names); S = args.size; dev = "cuda"

    ck = torch.load(args.segformer, map_location="cpu", weights_only=False)
    seg = SegformerForSemanticSegmentation.from_pretrained(
        args.base, num_labels=nc, ignore_mismatched_sizes=True)
    seg.load_state_dict(ck["model"]); seg.to(dev).eval()
    yolo = YOLO(args.yolo)

    files = sorted((root / "images" / "val").glob("*.jpg"))[: args.limit]
    GT = {p.stem: cv2.imread(str(root / "masks" / "val" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
          for p in files}
    ratios = [float(x) for x in args.ratios.split(",")]

    print(f"저조도 강건성 — 검증 {len(files):,}장, 노출비율 {ratios}\n")
    hdr = ("  %6s %9s %8s %8s | %10s %10s | %10s %10s"
           % ("노출", "평균밝기", "노이즈", "암부%", "Seg crack", "Seg 결함", "YOLO crack", "YOLO 결함"))
    print(hdr); print("  " + "-" * (len(hdr) - 2))

    for r in ratios:
        rng = np.random.default_rng(0)
        cm_s = np.zeros((nc, nc), np.int64); cm_y = np.zeros((nc, nc), np.int64)
        st = []
        for i in range(0, len(files), 8):
            b = files[i : i + 8]
            low = []
            for p in b:
                im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
                d = degrade(im, r, rng=rng) if r < 1.0 else im
                low.append(d)
            st.append(stats(low[0]))

            x = np.stack([((im[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
                          for im in low])
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                lg = seg(pixel_values=torch.from_numpy(x).to(dev)).logits
            sp = F.interpolate(lg.float(), (S, S), mode="bilinear",
                               align_corners=False).argmax(1).cpu().numpy()

            rs = yolo.predict(low, imgsz=S, conf=0.15, device=0, verbose=False, retina_masks=True)
            for k, (p, rr) in enumerate(zip(b, rs)):
                gt = GT[p.stem]
                np.add.at(cm_s, (gt.ravel(), sp[k].ravel()), 1)
                yp = np.zeros((S, S), np.uint8)
                if rr.masks is not None:
                    cls = rr.boxes.cls.cpu().numpy().astype(int)
                    for mm, c in zip(rr.masks.data.cpu().numpy(), cls):
                        if mm.shape != (S, S):
                            mm = cv2.resize(mm.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
                        yp[mm.astype(bool)] = c + 1
                np.add.at(cm_y, (gt.ravel(), yp.ravel()), 1)

        si, yi = iou_of(cm_s), iou_of(cm_y)
        m = {k: np.mean([s[k] for s in st]) for k in st[0]}
        print("  %5.0f%% %9.1f %8.2f %7.1f%% | %10.3f %10.3f | %10.3f %10.3f"
              % (r * 100, m["평균밝기"], m["노이즈"], m["암부비율"],
                 si[1], np.nanmean(si[1:]), yi[1], np.nanmean(yi[1:])))


if __name__ == "__main__":
    main()
