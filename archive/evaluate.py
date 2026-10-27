# -*- coding: utf-8 -*-
"""학습된 YOLO11-Seg 가중치를 계획서 목표에 맞춰 평가한다.

세 층으로 나눠 보고한다.

  1층 표준지표    클래스별 mask AP@0.5 / AP@0.5:0.95 / P / R / F1  + micro·macro
                 -> 계획서 3p "정밀도 80% 이상" 대응. Ultralytics val 을 그대로 씀.

  2층 균열특화    중심선 기반 P/R/F1 @ tau px
                 균열은 가늘어서 IoU 0.5 가 구조적으로 불리하다(6px 폭에서 6px 어긋나면
                 IoU 0.41 로 탈락, 같은 오차에서 면적결함은 0.73 으로 통과).
                 GT 가 원래 폴리라인이므로 중심선 비교가 데이터 원형에 맞다.

  3층 물리량      길이 MAPE
                 -> 계획서 2p "폭과 손상 면적에 대한 정밀한 정량 데이터" 대응.

  부록 부분라벨   이 데이터셋은 이미지당 결함 유형이 1종만 라벨링돼 있다.
                 모델이 라벨 안 달린 다른 결함을 맞게 잡아도 FP 로 처벌된다.
                 그 비율을 따로 세어 strict/lenient 격차로 보고한다.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 중심선으로 평가할 클래스(Polyline 원본)
LINEAR_CLASSES = {"crack", "reticular_crack"}


# ---------------------------------------------------------------- 유틸

def masks_to_binary(masks, shape) -> np.ndarray:
    """Ultralytics 마스크 목록 -> 단일 이진 마스크"""
    out = np.zeros(shape, bool)
    if masks is None:
        return out
    for m in masks:
        mm = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        out |= mm
    return out


def centerline_pr(pred: np.ndarray, gt: np.ndarray, tau: int) -> tuple[float, float, int, int]:
    """중심선 기반 Precision/Recall.

    예측 스켈레톤의 각 점이 GT 스켈레톤에서 tau px 안에 있으면 맞은 것으로 본다(P).
    반대 방향이 R.
    """
    if not pred.any() and not gt.any():
        return np.nan, np.nan, 0, 0
    sp = skeletonize(pred) if pred.any() else np.zeros_like(pred)
    sg = skeletonize(gt) if gt.any() else np.zeros_like(gt)
    np_, ng = int(sp.sum()), int(sg.sum())

    if ng:
        dt_gt = ndimage.distance_transform_edt(~sg)
        p = float((dt_gt[sp] <= tau).mean()) if np_ else 0.0
    else:
        p = 0.0 if np_ else np.nan
    if np_:
        dt_pr = ndimage.distance_transform_edt(~sp)
        r = float((dt_pr[sg] <= tau).mean()) if ng else np.nan
    else:
        r = 0.0 if ng else np.nan
    return p, r, np_, ng


def load_gt(label_path: Path, shape: tuple[int, int], names: dict) -> dict[int, np.ndarray]:
    """YOLO-Seg 라벨 -> {class_id: 이진 마스크}"""
    H, W = shape
    out: dict[int, np.ndarray] = {}
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) < 7:
            continue
        cid = int(f[0])
        poly = (np.asarray(f[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
        m = out.setdefault(cid, np.zeros((H, W), np.uint8))
        cv2.fillPoly(m, [poly], 1)
    return {k: v.astype(bool) for k, v in out.items()}


# ---------------------------------------------------------------- 본체

def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO11-Seg 평가 (계획서 목표 대응)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tau", type=int, default=5, help="중심선 허용오차(px)")
    ap.add_argument("--limit", type=int, default=0, help="0이면 전체")
    ap.add_argument("--device", default="0", help="0 또는 cpu. 학습 중이면 cpu 권장")
    ap.add_argument("--skip-standard", action="store_true",
                    help="1층(Ultralytics val)을 건너뛴다. 스모크 테스트용")
    args = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    root = Path(args.data).resolve().parent
    names = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))["names"]
    inv = {v: k for k, v in names.items()}
    model = YOLO(args.weights)

    # ---------------- 1층: 표준 지표
    if args.skip_standard:
        print("1층 건너뜀 (--skip-standard)")
        res = None
    else:
        print("=" * 78)
        print("1층  표준 지표 (mask AP)")
        print("=" * 78)
        res = model.val(data=str(Path(args.data).resolve()), split=args.split,
                        imgsz=args.imgsz, device=args.device, plots=False, verbose=False,
                        project=str((root.parent / "runs").resolve()),
                        name="evaluate", exist_ok=True)

    if res is not None:
        print(f"\n  {'클래스':<22}{'AP@.5':>9}{'AP@.5:.95':>11}{'P':>8}{'R':>8}{'F1':>8}")
        print("  " + "-" * 66)
        rows = []
        for i, cid in enumerate(res.seg.ap_class_index):
            p, r = float(res.seg.p[i]), float(res.seg.r[i])
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            rows.append((names[int(cid)], float(res.seg.ap50[i]), float(res.seg.ap[i]), p, r, f1))
            print(f"  {names[int(cid)]:<22}{rows[-1][1]:>9.3f}{rows[-1][2]:>11.3f}"
                  f"{p:>8.3f}{r:>8.3f}{f1:>8.3f}")
        print("  " + "-" * 66)
        if rows:
            a = np.array([[x[1], x[2], x[3], x[4], x[5]] for x in rows])
            print(f"  {'macro 평균':<22}" + "".join(f"{v:>9.3f}" if j == 0 else
                  (f"{v:>11.3f}" if j == 1 else f"{v:>8.3f}") for j, v in enumerate(a.mean(0))))
        print(f"\n  micro (전체) : mask P {res.seg.mp:.3f}  R {res.seg.mr:.3f}  "
              f"mAP50 {res.seg.map50:.3f}  mAP50-95 {res.seg.map:.3f}")
        print(f"  추론 속도    : {res.speed['inference']:.1f} ms/장  "
              f"(계획서 목표 500ms)")

    # ---------------- 2·3층: 중심선 + 길이
    img_dir = root / "images" / args.split
    lbl_dir = root / "labels" / args.split
    files = sorted(img_dir.glob("*.jpg"))
    if args.limit:
        files = files[: args.limit]

    print("\n" + "=" * 78)
    print(f"2층  중심선 기반 지표 (균열 계열, tau={args.tau}px)   3층  길이 MAPE")
    print("=" * 78)
    print(f"  대상 {len(files):,}장 추론 중...")

    linear_ids = {inv[n] for n in LINEAR_CLASSES if n in inv}
    acc = defaultdict(list)
    mape = defaultdict(list)
    unlabeled_fp = 0
    total_pred = 0

    for k in range(0, len(files), 16):
        batch = files[k : k + 16]
        preds = model.predict([str(p) for p in batch], imgsz=args.imgsz,
                              conf=args.conf, device=args.device, verbose=False, retina_masks=True)
        for path, pr in zip(batch, preds):
            H, W = pr.orig_shape
            gt = load_gt(lbl_dir / f"{path.stem}.txt", (H, W), names)
            gt_classes = set(gt)

            pcls = pr.boxes.cls.cpu().numpy().astype(int) if pr.boxes is not None else np.empty(0, int)
            total_pred += len(pcls)
            unlabeled_fp += int(sum(1 for c in pcls if c not in gt_classes))

            for cid in linear_ids:
                pm = masks_to_binary(
                    pr.masks.data.cpu().numpy()[pcls == cid] if pr.masks is not None else None,
                    (H, W))
                gm = gt.get(cid, np.zeros((H, W), bool))
                if not pm.any() and not gm.any():
                    continue
                p, r, npx, ngx = centerline_pr(pm, gm, args.tau)
                if not np.isnan(p):
                    acc[(cid, "p")].append(p)
                if not np.isnan(r):
                    acc[(cid, "r")].append(r)
                if ngx:
                    mape[cid].append(abs(npx - ngx) / ngx)
        if (k + 16) % 320 == 0:
            print(f"      {min(k + 16, len(files)):,} / {len(files):,}")

    print(f"\n  {'클래스':<22}{'중심선P':>10}{'중심선R':>10}{'중심선F1':>10}{'길이MAPE':>11}")
    print("  " + "-" * 66)
    for cid in sorted(linear_ids):
        ps, rs = acc[(cid, "p")], acc[(cid, "r")]
        if not ps and not rs:
            continue
        p = float(np.mean(ps)) if ps else 0.0
        r = float(np.mean(rs)) if rs else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        mp = float(np.mean(mape[cid])) * 100 if mape[cid] else float("nan")
        print(f"  {names[cid]:<22}{p:>10.3f}{r:>10.3f}{f1:>10.3f}{mp:>10.1f}%")

    # ---------------- 부록: 부분 라벨링 영향
    print("\n" + "=" * 78)
    print("부록  부분 라벨링 영향")
    print("=" * 78)
    ratio = 100 * unlabeled_fp / total_pred if total_pred else 0
    print(f"  전체 예측 {total_pred:,}개 중 {unlabeled_fp:,}개({ratio:.1f}%)가")
    print(f"  해당 이미지에 라벨이 없는 클래스입니다.")
    print(f"  이 데이터셋은 이미지당 결함 유형을 1종만 라벨링하므로, 이 중 상당수는")
    print(f"  실제로는 맞은 예측인데 FP 로 처벌된 것일 수 있습니다.")
    print(f"  => 위 1층 Precision 은 실제 성능의 하한으로 읽어야 합니다.")


if __name__ == "__main__":
    main()
