# -*- coding: utf-8 -*-
"""1920x1080 이미지를 640x640 타일로 잘라 해상도 손실 없는 학습셋을 만든다.

왜 필요한가
  YOLO 는 기본적으로 입력을 imgsz 로 리사이즈한다. 1920 -> 640 은 3배 축소이고,
  실측 균열 두께 3.75~6px 이 1~2px 로 뭉개진다. 손실 계산은 다시 1/mask_ratio 로
  줄어들어 사실상 신호가 사라진다.

  타일로 자르면 축소가 없다(1:1). 균열이 원본 두께를 유지한다.
      리사이즈:  w * (640/1920) / 4 = w * 0.083   -> w=6 이면 0.50  (끊김)
      타일:      w / 4              = w * 0.25    -> w=6 이면 1.50  (안전)

경계 처리
  타일 격자를 겹치게 잡아(1080 은 640*2 보다 작으므로 자연히 겹친다) 경계에서
  잘린 균열이 옆 타일에서 온전히 보이도록 한다. 잘린 조각은 원본 대비 면적이
  --min-keep 미만이면 버린다(꼬리만 남은 라벨이 노이즈가 되는 것을 막는다).

폴리곤 클리핑
  shapely 없이 처리한다. 타일 크기 캔버스에 폴리곤을 채워 그린 뒤 외곽선을
  되따는 방식으로, 자기교차나 오목 형상도 안전하게 잘린다.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SIMPLIFY_EPS = 0.8
MIN_AREA_PX = 4.0


def tile_origins(W: int, H: int, size: int, stride: int = 0) -> list[tuple[int, int]]:
    """이미지를 덮는 타일 좌상단 좌표. 남는 부분은 끝에 붙여 겹치게 한다."""
    st = stride or size
    def axis(total: int) -> list[int]:
        if total <= size:
            return [0]
        pos = list(range(0, total - size + 1, st))
        if pos[-1] != total - size:
            pos.append(total - size)
        return pos
    return [(x, y) for y in axis(H) for x in axis(W)]


def clip_polygon(poly: np.ndarray, ox: int, oy: int, size: int) -> list[np.ndarray]:
    """폴리곤을 타일 영역으로 자른다. 여러 조각으로 갈릴 수 있어 목록을 반환."""
    shifted = (poly - [ox, oy]).astype(np.int32)
    if shifted[:, 0].max() < 0 or shifted[:, 1].max() < 0:
        return []
    if shifted[:, 0].min() > size or shifted[:, 1].min() > size:
        return []

    canvas = np.zeros((size, size), np.uint8)
    cv2.fillPoly(canvas, [shifted], 1)
    if not canvas.any():
        return []
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA_PX:
            continue
        s = cv2.approxPolyDP(c.astype(np.float32), SIMPLIFY_EPS, True).reshape(-1, 2)
        if len(s) >= 3:
            out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="타일 크롭 데이터셋 생성")
    ap.add_argument("--src-labels", required=True, help="원본 YOLO 라벨 루트 (labels/train 상위)")
    ap.add_argument("--src-images", required=True, help="원본 이미지 루트 (images/train 상위)")
    ap.add_argument("--data", required=True, help="원본 data.yaml (클래스명 참조)")
    ap.add_argument("--dst", default="dataset_tiles")
    ap.add_argument("--size", type=int, default=640, help="원본에서 잘라낼 크기")
    ap.add_argument("--out-size", type=int, default=0,
                    help="저장 크기. size 보다 크면 확대(업스케일)된다. 0이면 size 그대로")
    ap.add_argument("--stride", type=int, default=0,
                    help="타일 간격. 0이면 size(겹침 없음). 작게 주면 타일이 늘어난다")
    ap.add_argument("--classes", default="", help="쉼표 구분. 비우면 전체")
    ap.add_argument("--min-keep", type=float, default=0.25,
                    help="경계에서 잘린 조각을 남길 최소 면적비")
    ap.add_argument("--bg-ratio", type=float, default=0.05,
                    help="객체 없는 타일을 배경으로 남길 비율")
    args = ap.parse_args()

    names = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))["names"]
    inv = {v: k for k, v in names.items()}

    if args.classes:
        want = [c.strip() for c in args.classes.split(",") if c.strip()]
        bad = [c for c in want if c not in inv]
        if bad:
            sys.exit(f"없는 클래스: {bad}\n사용 가능: {sorted(inv)}")
        keep_ids = {inv[c] for c in want}
        remap = {inv[c]: i for i, c in enumerate(want)}
        new_names = want
    else:
        keep_ids = set(names)
        remap = {k: k for k in names}
        new_names = [names[i] for i in sorted(names)]

    src_l, src_i, dst = Path(args.src_labels), Path(args.src_images), Path(args.dst)
    S = args.size
    OUT = args.out_size or S

    print(f"라벨 : {src_l}")
    print(f"이미지: {src_i}")
    print(f"출력 : {dst}   {S}x{S} 크롭 -> {OUT}x{OUT} 저장"
          f"{'  (%.1f배 확대)' % (OUT / S) if OUT != S else ''}")
    print(f"클래스: {', '.join(new_names)}")
    print()

    rng = np.random.default_rng(0)

    for split in ("train", "val"):
        lp_dir, ip_dir = src_l / "labels" / split, src_i / "images" / split
        if not lp_dir.exists():
            continue
        od_i, od_l = dst / "images" / split, dst / "labels" / split
        od_i.mkdir(parents=True, exist_ok=True)
        od_l.mkdir(parents=True, exist_ok=True)

        n_src = n_tile = n_bg = 0
        per = Counter()

        for lp in sorted(lp_dir.glob("*.txt")):
            ip = ip_dir / f"{lp.stem}.jpg"
            if not ip.exists():
                continue

            objs = []
            for line in lp.read_text(encoding="utf-8").splitlines():
                f = line.split()
                if len(f) < 7:
                    continue
                cid = int(f[0])
                if cid not in keep_ids:
                    continue
                objs.append((cid, np.asarray(f[1:], float).reshape(-1, 2)))
            if not objs:
                continue

            img = cv2.imdecode(np.fromfile(str(ip), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            H, W = img.shape[:2]
            n_src += 1

            # 정규화 -> 절대좌표
            abs_objs = [(cid, xy * [W, H]) for cid, xy in objs]
            areas = {i: max(cv2.contourArea(p.astype(np.float32)), 1e-6)
                     for i, (_, p) in enumerate(abs_objs)}

            for ox, oy in tile_origins(W, H, S, args.stride):
                lines = []
                for i, (cid, poly) in enumerate(abs_objs):
                    for piece in clip_polygon(poly, ox, oy, S):
                        if cv2.contourArea(piece.astype(np.float32)) / areas[i] < args.min_keep:
                            continue
                        norm = np.clip(piece / S, 0.0, 1.0)
                        lines.append(f"{remap[cid]} " +
                                     " ".join(f"{v:.6f}" for v in norm.reshape(-1)))
                        per[new_names[remap[cid]]] += 1

                if not lines and rng.random() > args.bg_ratio:
                    continue
                if not lines:
                    n_bg += 1

                stem = f"{lp.stem}_x{ox}y{oy}"
                crop = img[oy:oy + S, ox:ox + S]
                if OUT != S:
                    # 확대해도 정보는 늘지 않지만, 손실 계산 해상도에서 균열이
                    # 차지하는 픽셀이 늘어 학습 신호가 살아남는다.
                    # 정규화 좌표는 균등 배율이라 그대로 유효하다.
                    crop = cv2.resize(crop, (OUT, OUT), interpolation=cv2.INTER_CUBIC)
                cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1] \
                   .tofile(str(od_i / f"{stem}.jpg"))
                (od_l / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                n_tile += 1

            if n_src % 500 == 0:
                print(f"      {split} 원본 {n_src:,}장 -> 타일 {n_tile:,}장")

        print(f"  {split:<6} 원본 {n_src:,}장 -> 타일 {n_tile:,}장 "
              f"(배경 {n_bg:,}장)  객체 {sum(per.values()):,}개")
        print(f"         {dict(per)}")

    spec = {
        "path": str(dst.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(new_names)},
    }
    (dst / "data.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\n완료 : {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
