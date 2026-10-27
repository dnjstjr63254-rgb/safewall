# -*- coding: utf-8 -*-
"""리사이즈 모델과 타일 모델을 '원본 해상도' 기준으로 공정 비교한다.

타일 모델은 타일 검증셋에서 평가하면 균열이 크게 보여 유리하다.
실사용은 원본 1920x1080 사진을 올리는 것이므로, 타일 모델도 실제 배포 방식대로
  원본 -> 타일 분할 -> 타일별 추론 -> 원본 좌표로 병합
한 뒤 같은 GT 로 재야 한다.

지표는 중심선 기반을 쓴다. 인스턴스 매칭이 필요 없고, 버퍼 폭 w 에 무관하며,
GT 원형(폴리라인)에 맞는 자이기 때문이다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def tile_origins(W: int, H: int, size: int) -> list[tuple[int, int]]:
    def axis(total: int) -> list[int]:
        if total <= size:
            return [0]
        pos = list(range(0, total - size + 1, size))
        if pos[-1] != total - size:
            pos.append(total - size)
        return pos
    return [(x, y) for y in axis(H) for x in axis(W)]


def gt_mask(label_path: Path, shape: tuple[int, int], ids: set[int]) -> np.ndarray:
    H, W = shape
    m = np.zeros((H, W), np.uint8)
    if not label_path.exists():
        return m.astype(bool)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) < 7 or int(f[0]) not in ids:
            continue
        poly = (np.asarray(f[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
        cv2.fillPoly(m, [poly], 1)
    return m.astype(bool)


def predict_resize(model, path: Path, shape, ids, conf) -> np.ndarray:
    H, W = shape
    r = model.predict(str(path), imgsz=640, conf=conf, device=0,
                      verbose=False, retina_masks=True)[0]
    out = np.zeros((H, W), bool)
    if r.masks is None:
        return out
    cls = r.boxes.cls.cpu().numpy().astype(int)
    for m, c in zip(r.masks.data.cpu().numpy(), cls):
        if c not in ids:
            continue
        out |= cv2.resize(m.astype(np.uint8), (W, H),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def predict_sliced(model, path: Path, shape, ids, conf, size) -> np.ndarray:
    """원본을 타일로 잘라 추론한 뒤 원본 좌표로 병합한다(실배포 방식)."""
    H, W = shape
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    out = np.zeros((H, W), bool)
    if img is None:
        return out
    origins = tile_origins(W, H, size)
    crops = [img[oy:oy + size, ox:ox + size] for ox, oy in origins]
    results = model.predict(crops, imgsz=size, conf=conf, device=0,
                            verbose=False, retina_masks=True)
    for (ox, oy), r in zip(origins, results):
        if r.masks is None:
            continue
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for m, c in zip(r.masks.data.cpu().numpy(), cls):
            if c not in ids:
                continue
            mm = m.astype(bool)
            if mm.shape != (size, size):
                mm = cv2.resize(m.astype(np.uint8), (size, size),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
            out[oy:oy + size, ox:ox + size] |= mm
    return out


def centerline_scores(pred: np.ndarray, gt: np.ndarray, tau: int):
    if not gt.any():
        return None
    sg = skeletonize(gt)
    ng = int(sg.sum())
    if ng == 0:
        return None
    if not pred.any():
        return 0.0, 0.0, 1.0            # P, R, 길이 상대오차(전부 놓침)
    sp = skeletonize(pred)
    np_ = int(sp.sum())
    if np_ == 0:
        return 0.0, 0.0, 1.0
    p = float((ndimage.distance_transform_edt(~sg)[sp] <= tau).mean())
    r = float((ndimage.distance_transform_edt(~sp)[sg] <= tau).mean())
    return p, r, abs(np_ - ng) / ng


def main() -> None:
    ap = argparse.ArgumentParser(description="리사이즈 vs 타일 모델 원본 기준 비교")
    ap.add_argument("--resize-weights", required=True)
    ap.add_argument("--tile-weights", required=True)
    ap.add_argument("--images", default="dataset/images/val")
    ap.add_argument("--labels", default="dataset_w6/labels/val",
                    help="GT 라벨(w=6). 중심선은 w 에 무관하지만 실측값을 쓴다")
    ap.add_argument("--resize-ids", default="0,8",
                    help="리사이즈 모델의 crack, reticular_crack 클래스 id")
    ap.add_argument("--tile-ids", default="0,1")
    ap.add_argument("--gt-ids", default="0,8", help="GT 라벨의 균열 클래스 id")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tau", type=int, default=5)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    ids = {k: {int(x) for x in v.split(",")} for k, v in
           (("resize", args.resize_ids), ("tile", args.tile_ids), ("gt", args.gt_ids))}

    lbl = Path(args.labels)
    files = [p for p in sorted(Path(args.images).glob("*.jpg"))
             if (lbl / f"{p.stem}.txt").exists()]
    # 균열이 실제로 있는 이미지만 평가 대상
    files = [p for p in files
             if any(int(l.split()[0]) in ids["gt"]
                    for l in (lbl / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines()
                    if l.strip())]
    if args.limit:
        files = files[: args.limit]

    print(f"평가 대상: 균열이 있는 원본 검증 이미지 {len(files):,}장")
    print(f"GT: {args.labels}   허용오차 tau={args.tau}px\n")

    m_resize = YOLO(args.resize_weights)
    m_tile = YOLO(args.tile_weights)

    acc = {"리사이즈": [], "타일(병합추론)": []}
    for i, path in enumerate(files, 1):
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        shape = img.shape[:2]
        g = gt_mask(lbl / f"{path.stem}.txt", shape, ids["gt"])
        if not g.any():
            continue

        for tag, pred in (
            ("리사이즈", predict_resize(m_resize, path, shape, ids["resize"], args.conf)),
            ("타일(병합추론)", predict_sliced(m_tile, path, shape, ids["tile"],
                                              args.conf, args.size)),
        ):
            s = centerline_scores(pred, g, args.tau)
            if s:
                acc[tag].append(s)

        if i % 100 == 0:
            print(f"  {i:,} / {len(files):,}")

    print(f"\n  {'모델':<18}{'중심선P':>10}{'중심선R':>10}{'중심선F1':>10}{'길이오차':>10}")
    print("  " + "-" * 58)
    for tag, v in acc.items():
        if not v:
            continue
        a = np.array(v)
        p, r, e = a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        print(f"  {tag:<18}{p:>10.3f}{r:>10.3f}{f1:>10.3f}{e * 100:>9.1f}%")


if __name__ == "__main__":
    main()
