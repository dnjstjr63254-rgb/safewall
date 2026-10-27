# -*- coding: utf-8 -*-
"""발견율 평가 — conf 스윕.

mAP 는 라벨이 빠진 결함을 찾으면 오탐으로 처벌한다. AI Hub 112 는
이미지마다 라벨링 기준이 달라 그 영향이 크다. 시스템 관점에서는
'결함이 있는 사진을 찾아내는가'(이미지 단위)와
'사진 안 결함을 몇 개나 찾는가'(객체 단위)가 실제 지표다.
"""
import argparse
import os
import sys

import numpy as np


def iou_mat(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    iy = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return np.where(ua > 0, inter / ua, 0)


def load_gt(lab_path, W, H):
    boxes, cls = [], []
    if not os.path.exists(lab_path):
        return np.zeros((0, 4)), np.zeros(0, int)
    for line in open(lab_path):
        t = line.split()
        if len(t) != 5:
            continue
        c = int(t[0])
        cx, cy, w, h = [float(x) for x in t[1:]]
        boxes.append([(cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H])
        cls.append(c)
    return np.array(boxes) if boxes else np.zeros((0, 4)), np.array(cls, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iou", type=float, default=0.3,
                    help="객체 발견 판정 IoU. 라벨 경계가 헐거워 mAP 기본 0.5 보다 낮게 잡는다")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)

    files = sorted(os.listdir(args.images))
    if args.limit:
        files = files[:args.limit]

    CONFS = [0.40, 0.25, 0.15, 0.10, 0.05, 0.02]
    stat = {c: dict(img_hit=0, img_tot=0, obj_hit=0, obj_tot=0, pred=0, tp=0)
            for c in CONFS}

    B = 32
    for i in range(0, len(files), B):
        batch = files[i:i + B]
        paths = [os.path.join(args.images, f) for f in batch]
        res = model.predict(paths, imgsz=args.imgsz, conf=min(CONFS),
                            verbose=False, device=0)
        for f, r in zip(batch, res):
            H, W = r.orig_shape
            gt, _ = load_gt(os.path.join(args.labels, os.path.splitext(f)[0] + ".txt"), W, H)
            pb = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            pc = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
            for c in CONFS:
                keep = pb[pc >= c]
                s = stat[c]
                s["img_tot"] += 1
                s["obj_tot"] += len(gt)
                s["pred"] += len(keep)
                if len(gt) > 0 and len(keep) > 0:
                    m = iou_mat(keep, gt)
                    s["obj_hit"] += int((m.max(axis=0) >= args.iou).sum())
                    s["tp"] += int((m.max(axis=1) >= args.iou).sum())
                    # 이미지 발견 = 예측 중 하나라도 실제 결함과 겹쳐야 인정.
                    # '예측을 냈다'만으로 세면 conf 를 낮출수록 무조건 100% 가 된다.
                    if m.max() >= args.iou:
                        s["img_hit"] += 1
        if (i // B) % 20 == 0:
            print("  %d / %d" % (i + len(batch), len(files)), flush=True)

    print()
    print("발견율 — %s (IoU %.2f, %d장)" % (os.path.basename(args.weights), args.iou, len(files)))
    print()
    print("  %6s %14s %14s %12s %10s" %
          ("conf", "이미지 발견율", "객체 발견율", "Precision", "예측/장"))
    print("  " + "-" * 62)
    for c in CONFS:
        s = stat[c]
        print("  %6.2f %13.1f%% %13.1f%% %11.1f%% %10.1f"
              % (c,
                 s["img_hit"] / max(s["img_tot"], 1) * 100,
                 s["obj_hit"] / max(s["obj_tot"], 1) * 100,
                 s["tp"] / max(s["pred"], 1) * 100,
                 s["pred"] / max(s["img_tot"], 1)))


if __name__ == "__main__":
    main()
