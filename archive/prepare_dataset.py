# -*- coding: utf-8 -*-
"""
AI Hub 075 「SOC 시설물 균열패턴 이미지 데이터」 -> YOLO11 학습용 변환

설계 원칙
  1. 해상도 독립 : 좌표를 0~1 정규화로 저장. imgsz(640/1280/크롭)를 나중에 바꿔도 재변환 불필요.
  2. 이미지 무손실 : 원본 1920x1080 그대로 추출. YOLO가 학습 시점에 리사이즈하도록 맡김.
  3. 되돌릴 수 있게 : 원본 zip은 건드리지 않음. 산출물만 지우면 언제든 재생성.

Polyline 처리
  AI Hub 명세상 "벽면의 균열이 실금처럼 가늘 경우 polyline"이므로 두께 정보가 없다.
  YOLO-Seg는 닫힌 폴리곤을 요구하므로 BUFFER_PX 만큼 버퍼링한다.
  손실 계산은 imgsz/4 해상도에서 이뤄지므로 w * (imgsz/1920) / 4 >= 0.75 를 만족해야
  마스크가 끊기지 않는다.  imgsz 640 -> w>=9,  1280 -> w>=6.

train/val 분할
  영상 세트(video.name) 단위로 나눈다. 같은 영상의 인접 프레임은 거의 동일하므로
  무작위 분할하면 검증셋으로 데이터가 새어 성능이 부풀려진다.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- 설정

# 라벨 문자열 -> 학습 클래스명. 값을 None 으로 두면 그 클래스는 제외된다.
# 병합하려면 여러 키가 같은 값을 갖게 하면 된다. (예: 'detachment': '박리계열')
CLASS_MAP = {
    "crack":               "crack",
    "reticular crack":     "reticular_crack",
    "detachment":          "detachment",
    "spalling":            "spalling",
    "efflorescence":       "efflorescence",
    "leak":                "leak",
    "rebar":               "rebar",
    "material separation": "material_separation",
    "exhilaration":        "exhilaration",
    "damage":              "damage",
}

# 폴리곤 단순화 강도(px). 클수록 점 수가 줄지만 경계가 뭉툭해진다.
SIMPLIFY_EPS = 1.0
# 인스턴스당 최대 정점 수
MAX_VERTICES = 200
# 이 픽셀 면적 미만의 객체는 버린다(라벨 노이즈 제거)
MIN_AREA_PX = 4.0


# ---------------------------------------------------------------- 기하 변환

def polyline_to_polygon(points: np.ndarray, width_px: int) -> np.ndarray | None:
    """중심선을 width_px 두께로 버퍼링해 닫힌 폴리곤으로 만든다.

    해석적 법선 오프셋은 급격히 꺾이는 구간에서 자기교차를 일으키므로,
    작은 ROI에 래스터화한 뒤 외곽선을 되따는 방식을 쓴다.
    """
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    pad = width_px + 4
    ox, oy = int(x0) - pad, int(y0) - pad
    w = int(x1 - x0) + 2 * pad
    h = int(y1 - y0) + 2 * pad
    if w <= 0 or h <= 0:
        return None

    mask = np.zeros((h, w), np.uint8)
    shifted = (points - [ox, oy]).astype(np.int32)
    cv2.polylines(mask, [shifted], False, 255, thickness=max(1, width_px))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    return contour.reshape(-1, 2).astype(np.float32) + [ox, oy]


def simplify(polygon: np.ndarray) -> np.ndarray:
    """정점 수를 줄인다. MAX_VERTICES 를 넘으면 eps 를 키워가며 재시도."""
    eps = SIMPLIFY_EPS
    out = polygon
    for _ in range(6):
        out = cv2.approxPolyDP(polygon.astype(np.float32), eps, True).reshape(-1, 2)
        if len(out) <= MAX_VERTICES:
            break
        eps *= 2
    return out if len(out) >= 3 else polygon


def to_seg_line(cls_id: int, polygon: np.ndarray, W: int, H: int) -> str | None:
    """YOLO-Seg 라벨 한 줄: <cls> x1 y1 x2 y2 ... (0~1 정규화)"""
    if len(polygon) < 3:
        return None
    xy = polygon.astype(np.float64) / [W, H]
    np.clip(xy, 0.0, 1.0, out=xy)
    coords = " ".join(f"{v:.6f}" for v in xy.reshape(-1))
    return f"{cls_id} {coords}"


def to_obb_line(cls_id: int, points: np.ndarray, W: int, H: int) -> str | None:
    """YOLO-OBB 라벨 한 줄: <cls> x1 y1 x2 y2 x3 y3 x4 y4 (0~1 정규화)"""
    if len(points) < 2:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
    xy = box.astype(np.float64) / [W, H]
    np.clip(xy, 0.0, 1.0, out=xy)
    coords = " ".join(f"{v:.6f}" for v in xy.reshape(-1))
    return f"{cls_id} {coords}"


# ---------------------------------------------------------------- 변환 본체

def read_annotations(label_zip: Path):
    """라벨 zip을 순회하며 (json이름, 이미지이름, W, H, 영상세트, 객체목록) 을 내보낸다."""
    with zipfile.ZipFile(label_zip) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".json")]
        for name in names:
            doc = json.loads(zf.read(name).decode("utf-8-sig"))
            image = doc["image"]
            yield (
                name,
                image["name"],
                image["width"],
                image["height"],
                doc.get("video", {}).get("name", "unknown"),
                image.get("annotations", []),
            )


def split_by_video(records, val_ratio: float, seed: int):
    """영상 세트 단위로 train/val 을 나눈다(프레임 누수 방지)."""
    by_video = defaultdict(list)
    for rec in records:
        by_video[rec[4]].append(rec)

    videos = sorted(by_video)
    random.Random(seed).shuffle(videos)

    # 영상 세트가 소수(옹벽은 13개)이고 크기가 제각각이라, 하나만 넣어도 목표를
    # 크게 넘길 수 있다. 목표를 20% 이상 초과시키는 영상은 건너뛰고 계속 탐색한다.
    target = len(records) * val_ratio
    val_videos, count = set(), 0
    for video in videos:
        n = len(by_video[video])
        if count + n <= target * 1.2:
            val_videos.add(video)
            count += n
    if not val_videos:
        val_videos.add(min(videos, key=lambda v: len(by_video[v])))

    train = [r for r in records if r[4] not in val_videos]
    val = [r for r in records if r[4] in val_videos]
    return train, val, sorted(val_videos)


def build(args) -> None:
    label_zip = Path(args.labels)
    out = Path(args.out)

    print(f"[1/4] 라벨 읽는 중 : {label_zip.name}")
    records = list(read_annotations(label_zip))
    print(f"      이미지 {len(records):,}장")

    if args.val_labels:
        train = records
        val = list(read_annotations(Path(args.val_labels)))
        held_out = []
        print(f"      검증셋은 별도 zip 사용 : {len(val):,}장")
    else:
        train, val, held_out = split_by_video(records, args.val_ratio, args.seed)
        print(f"      영상 세트 단위 분할 -> train {len(train):,} / val {len(val):,}")
        print(f"      검증용 영상 세트 : {', '.join(held_out)}")

    classes = sorted({v for v in CLASS_MAP.values() if v})
    cls_id = {name: i for i, name in enumerate(classes)}

    stats = Counter()
    dropped = Counter()

    for split, rows in (("train", train), ("val", val)):
        seg_dir = out / "labels" / split
        obb_dir = out / "labels_obb" / split
        seg_dir.mkdir(parents=True, exist_ok=True)
        obb_dir.mkdir(parents=True, exist_ok=True)

        print(f"[2/4] 라벨 변환 : {split} ({len(rows):,}장)")
        for i, (_, img_name, W, H, _, objects) in enumerate(rows, 1):
            seg_lines, obb_lines = [], []

            for obj in objects:
                mapped = CLASS_MAP.get(obj.get("label"))
                if not mapped:
                    dropped["클래스 제외"] += 1
                    continue

                pts = np.asarray(obj.get("points", []), dtype=np.float32)
                if len(pts) < 2:
                    dropped["점 부족"] += 1
                    continue

                if obj.get("shape") == "Polyline":
                    polygon = polyline_to_polygon(pts, args.buffer_px)
                    if polygon is None:
                        dropped["버퍼링 실패"] += 1
                        continue
                else:
                    if len(pts) < 3:
                        dropped["점 부족"] += 1
                        continue
                    polygon = pts

                if cv2.contourArea(polygon.astype(np.float32)) < MIN_AREA_PX:
                    dropped["면적 미달"] += 1
                    continue

                polygon = simplify(polygon)
                cid = cls_id[mapped]

                seg = to_seg_line(cid, polygon, W, H)
                obb = to_obb_line(cid, pts, W, H)
                if seg:
                    seg_lines.append(seg)
                    stats[(split, mapped)] += 1
                if obb:
                    obb_lines.append(obb)

            stem = Path(img_name).stem
            (seg_dir / f"{stem}.txt").write_text("\n".join(seg_lines), encoding="utf-8")
            (obb_dir / f"{stem}.txt").write_text("\n".join(obb_lines), encoding="utf-8")

            if i % 2000 == 0:
                print(f"      {i:,} / {len(rows):,}")

    # ---- data.yaml
    spec = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(classes)},
    }
    (out / "data.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    # ---- 이미지 추출
    if args.images:
        extract_images(Path(args.images), out, train, val, args.val_images)

    # ---- 리포트
    print("\n[4/4] 완료")
    print(f"  출력 : {out.resolve()}")
    # w * (imgsz/1920) / 4 >= 0.75  ->  imgsz >= 5760 / w
    print(f"  버퍼 폭 : {args.buffer_px}px  "
          f"(imgsz {5760 / args.buffer_px:.0f} 이상에서 마스크 연결 보장)")
    print(f"\n  {'클래스':<22}{'train':>10}{'val':>10}")
    print("  " + "-" * 42)
    for name in classes:
        print(f"  {name:<22}{stats[('train', name)]:>10,}{stats[('val', name)]:>10,}")
    print("  " + "-" * 42)
    print(f"  {'합계':<22}"
          f"{sum(v for (s, _), v in stats.items() if s == 'train'):>10,}"
          f"{sum(v for (s, _), v in stats.items() if s == 'val'):>10,}")
    if dropped:
        print("\n  제외된 객체")
        for reason, n in dropped.most_common():
            print(f"    {reason:<16}{n:>8,}")


def extract_images(image_zip: Path, out: Path, train, val, val_zip: str | None) -> None:
    """이미지를 원본 해상도 그대로 추출한다(리사이즈하지 않음)."""
    wanted = {"train": {Path(r[1]).name for r in train},
              "val": {Path(r[1]).name for r in val}}

    sources = [(image_zip, "train" if val_zip else None)]
    if val_zip:
        sources.append((Path(val_zip), "val"))

    for src, forced in sources:
        print(f"[3/4] 이미지 추출 : {src.name}")
        with zipfile.ZipFile(src) as zf:
            entries = [n for n in zf.namelist()
                       if n.lower().endswith((".jpg", ".jpeg", ".png"))]
            done = 0
            for entry in entries:
                base = Path(entry).name
                split = forced or next(
                    (s for s in ("train", "val") if base in wanted[s]), None
                )
                if split is None:
                    continue
                dst_dir = out / "images" / split
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / base
                if not dst.exists():
                    dst.write_bytes(zf.read(entry))
                done += 1
                if done % 2000 == 0:
                    print(f"      {done:,} / {len(entries):,}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="AI Hub 075 -> YOLO11-Seg / OBB 변환",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--labels", required=True, help="TL_*.zip (학습 라벨)")
    ap.add_argument("--images", help="TS_*.zip (학습 원천). 생략하면 라벨만 변환")
    ap.add_argument("--val-labels", help="VL_*.zip (검증 라벨). 없으면 train 을 영상 단위로 분할")
    ap.add_argument("--val-images", help="VS_*.zip (검증 원천)")
    ap.add_argument("--out", default="dataset", help="출력 디렉터리")
    ap.add_argument("--buffer-px", type=int, default=12,
                    help="Polyline 버퍼 폭. imgsz 640->12, 1280->6, 크롭학습->6")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
