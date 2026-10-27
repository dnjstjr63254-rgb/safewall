# -*- coding: utf-8 -*-
"""YOLO 인스턴스 분할 + SegFormer 시맨틱 분할 앙상블 평가.

두 모델은 실패 지점이 다르다(실측).
    YOLO      crack 0.372 / reticular 0.018   개체 분리는 되나 얽힌 균열에 약함
    SegFormer crack 0.355 / reticular 0.146   픽셀은 강하나 개체 분리 불가
같은 타일·같은 좌표계라 픽셀 단위로 바로 결합할 수 있다.
"""
from __future__ import annotations
import argparse, sys, logging
from pathlib import Path
import numpy as np, cv2, torch, torch.nn.functional as F, yaml

sys.stdout.reconfigure(encoding="utf-8")
logging.getLogger("ultralytics").setLevel(logging.ERROR)
from ultralytics import YOLO
from transformers import SegformerForSemanticSegmentation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def iou_scores(cm):
    inter = np.diag(cm).astype(float)
    union = cm.sum(1) + cm.sum(0) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="runs/seg_crack_tiles/weights/best.pt")
    ap.add_argument("--segformer", default="runs/segformer_b0/best.pt")
    ap.add_argument("--base", default="nvidia/segformer-b0-finetuned-ade-512-512")
    ap.add_argument("--data", default="dataset_semantic_crack")
    ap.add_argument("--yolo-conf", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.data)
    names = yaml.safe_load((root / "classes.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names)
    dev = "cuda"

    ck = torch.load(args.segformer, map_location="cpu", weights_only=False)
    seg = SegformerForSemanticSegmentation.from_pretrained(
        args.base, num_labels=nc, ignore_mismatched_sizes=True)
    seg.load_state_dict(ck["model"]); seg.to(dev).eval()
    yolo = YOLO(args.yolo)

    files = sorted((root / "images" / "val").glob("*.jpg"))
    if args.limit:
        files = files[: args.limit]
    S = args.size
    methods = ["YOLO 단독", "SegFormer 단독", "합집합", "교집합", "확률 평균", "가중평균(Seg 0.7)"]
    cms = {m: np.zeros((nc, nc), np.int64) for m in methods}
    inst_gain = [0, 0]

    for i in range(0, len(files), 8):
        b = files[i : i + 8]
        imgs = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in b]

        # --- SegFormer: 클래스별 확률맵
        x = np.stack([((im[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
                      for im in imgs])
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            lg = seg(pixel_values=torch.from_numpy(x).to(dev)).logits
        sp = F.interpolate(lg.float(), (S, S), mode="bilinear", align_corners=False).softmax(1).cpu().numpy()

        # --- YOLO: 인스턴스 -> 클래스별 확률맵(최대 신뢰도)
        rs = yolo.predict([str(p) for p in b], imgsz=S, conf=args.yolo_conf,
                          device=0, verbose=False, retina_masks=True)

        for k, (p, r) in enumerate(zip(b, rs)):
            gt = cv2.imread(str(root / "masks" / "val" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
            yp = np.zeros((nc, S, S), np.float32); yp[0] = 0.5      # 배경 기본값
            ninst = 0
            if r.masks is not None:
                cls = r.boxes.cls.cpu().numpy().astype(int)
                cf = r.boxes.conf.cpu().numpy()
                for mm, c, s in zip(r.masks.data.cpu().numpy(), cls, cf):
                    if mm.shape != (S, S):
                        mm = cv2.resize(mm.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
                    m = mm.astype(bool)
                    yp[c + 1][m] = np.maximum(yp[c + 1][m], s)      # +1 = 배경 오프셋
                    ninst += 1
            inst_gain[0] += ninst

            y_lab = yp.argmax(0)
            s_lab = sp[k].argmax(0)
            preds = {
                "YOLO 단독": y_lab,
                "SegFormer 단독": s_lab,
                "합집합": np.where(y_lab > 0, y_lab, s_lab),
                "교집합": np.where((y_lab > 0) & (s_lab > 0), s_lab, 0),
                "확률 평균": (0.5 * yp + 0.5 * sp[k]).argmax(0),
                "가중평균(Seg 0.7)": (0.3 * yp + 0.7 * sp[k]).argmax(0),
            }
            for m, pr in preds.items():
                np.add.at(cms[m], (gt.ravel(), pr.ravel()), 1)
            # 시맨틱 픽셀을 연결성분으로 나눴을 때 되찾는 개체 수
            inst_gain[1] += cv2.connectedComponents((s_lab > 0).astype(np.uint8))[0] - 1

        if (i + 8) % 400 == 0:
            print(f"  {min(i+8, len(files)):,} / {len(files):,}")

    print(f"\n앙상블 평가 — 타일 검증 {len(files):,}장, YOLO conf {args.yolo_conf}\n")
    hdr = "  %-20s" % "방식" + "".join("%12s" % names[c] for c in range(nc)) + "%12s%12s" % ("결함평균", "mIoU")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for m in methods:
        iou = iou_scores(cms[m])
        row = "  %-20s" % m + "".join("%12.3f" % iou[c] for c in range(nc))
        print(row + "%12.3f%12.3f" % (np.nanmean(iou[1:]), np.nanmean(iou)))
    print(f"\n  개체 수: YOLO {inst_gain[0]/len(files):.1f}개/장  "
          f"SegFormer+연결성분 {inst_gain[1]/len(files):.1f}개/장")


if __name__ == "__main__":
    main()
