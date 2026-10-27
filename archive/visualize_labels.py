# -*- coding: utf-8 -*-
"""변환된 YOLO-Seg 라벨을 원본 이미지 위에 겹쳐 그려 육안 검수용 이미지를 만든다.

prepare_dataset.py 가 만든 라벨이 실제로 결함 위치에 맞는지,
Polyline 버퍼링이 균열을 제대로 덮는지 확인하는 용도.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 클래스별 색 (BGR)
PALETTE = [
    (60, 76, 231), (52, 152, 219), (46, 204, 113), (241, 196, 15),
    (155, 89, 182), (26, 188, 156), (231, 76, 60), (149, 165, 166),
    (211, 84, 0), (192, 57, 43),
]


def load_label(path: Path):
    """YOLO-Seg 라벨 파일 -> [(class_id, [[x, y], ...]), ...]  (정규화 좌표)"""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        coords = np.asarray(parts[1:], dtype=np.float64).reshape(-1, 2)
        out.append((int(parts[0]), coords))
    return out


def overlay(image: np.ndarray, objects, names, alpha: float = 0.45) -> np.ndarray:
    H, W = image.shape[:2]
    canvas = image.copy()
    fill = image.copy()
    present = []

    for cls_id, norm in objects:
        color = PALETTE[cls_id % len(PALETTE)]
        polygon = (norm * [W, H]).astype(np.int32)
        cv2.fillPoly(fill, [polygon], color)
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        if cls_id not in present:
            present.append(cls_id)

    canvas = cv2.addWeighted(fill, alpha, canvas, 1 - alpha, 0)

    # 범례
    pad, box, gap = 14, 22, 30
    height = pad * 2 + gap * len(present)
    cv2.rectangle(canvas, (pad, pad), (pad + 330, pad + height), (25, 25, 25), -1)
    for i, cls_id in enumerate(present):
        y = pad * 2 + gap * i
        cv2.rectangle(canvas, (pad + 12, y), (pad + 12 + box, y + box),
                      PALETTE[cls_id % len(PALETTE)], -1)
        count = sum(1 for c, _ in objects if c == cls_id)
        cv2.putText(canvas, f"{names[cls_id]}  x{count}", (pad + 12 + box + 12, y + box - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO-Seg 라벨 육안 검수")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--images", required=True, help="원천 이미지 zip (TS_*.zip)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="preview")
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--min-classes", type=int, default=3,
                    help="이 개수 이상의 클래스가 있는 이미지만 고른다")
    args = ap.parse_args()

    root = Path(args.dataset)
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]

    # 이 데이터셋은 이미지당 결함 유형이 1종이므로, 클래스가 골고루 섞이도록
    # 클래스별로 객체가 가장 많은 이미지를 하나씩 뽑는다.
    label_dir = root / "labels" / args.split
    best_per_class: dict[int, tuple[int, Path, list]] = {}
    for path in sorted(label_dir.glob("*.txt")):
        objects = load_label(path)
        if not objects:
            continue
        for cls_id in {c for c, _ in objects}:
            n = sum(1 for c, _ in objects if c == cls_id)
            if n > best_per_class.get(cls_id, (0,))[0]:
                best_per_class[cls_id] = (n, path, objects)

    picks = [(p, o) for _, p, o in
             sorted(best_per_class.values(), key=lambda t: -t[0])][: args.count]

    if not picks:
        print("라벨이 있는 이미지를 찾지 못했습니다.")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {p.stem: (p, o) for p, o in picks}

    with zipfile.ZipFile(args.images) as zf:
        for entry in zf.namelist():
            stem = Path(entry).stem
            if stem not in wanted:
                continue
            buf = np.frombuffer(zf.read(entry), np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if image is None:
                continue
            _, objects = wanted[stem]
            dst = out_dir / f"{stem}.jpg"
            cv2.imwrite(str(dst), overlay(image, objects, names),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  {dst}  ({len(objects)}개 객체)")
            wanted.pop(stem)
            if not wanted:
                break


if __name__ == "__main__":
    main()
