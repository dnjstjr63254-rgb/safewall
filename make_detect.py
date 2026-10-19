# -*- coding: utf-8 -*-
"""세그멘테이션 폴리곤 라벨 -> 객체 탐지 박스 라벨(YOLO detect 포맷).

    <class> <cx> <cy> <w> <h>   전부 0~1 정규화

폴리곤의 축정렬 외접 사각형(AABB)을 쓴다. 이미지는 하드링크로 공유한다.
"""
from __future__ import annotations
import argparse, os, shutil, sys
from pathlib import Path
import numpy as np, yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MIN_WH = 0.002   # 정규화 기준 최소 변 길이. 너무 얇은 박스는 학습에 해롭다


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    spec = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = spec["names"]

    for split in ("train", "val"):
        sl, si = src / "labels" / split, src / "images" / split
        dl, di = dst / "labels" / split, dst / "images" / split
        if not sl.exists():
            continue
        dl.mkdir(parents=True, exist_ok=True)
        di.mkdir(parents=True, exist_ok=True)
        n = boxes = dropped = 0
        for lp in sorted(sl.glob("*.txt")):
            out = []
            for line in lp.read_text(encoding="utf-8").splitlines():
                f = line.split()
                if len(f) < 7:
                    continue
                xy = np.asarray(f[1:], float).reshape(-1, 2)
                x0, y0 = xy.min(0); x1, y1 = xy.max(0)
                w, h = x1 - x0, y1 - y0
                if w < MIN_WH or h < MIN_WH:
                    dropped += 1
                    continue
                out.append(f"{f[0]} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {w:.6f} {h:.6f}")
            (dl / lp.name).write_text("\n".join(out), encoding="utf-8")
            ip = si / f"{lp.stem}.jpg"
            if ip.exists():
                d = di / ip.name
                if not d.exists():
                    try:
                        os.link(ip, d)
                    except OSError:
                        shutil.copy2(ip, d)
            n += 1; boxes += len(out)
        print(f"  {split:<6} {n:,}장  박스 {boxes:,}개  (너무 얇아 제외 {dropped:,})")

    (dst / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(dst.resolve()), "train": "images/train", "val": "images/val",
         "names": names}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\n완료: {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
