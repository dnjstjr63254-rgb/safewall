# -*- coding: utf-8 -*-
"""YOLO 폴리곤 라벨 -> 시맨틱 분할용 픽셀 라벨맵(PNG).

클래스 규약 (AI Hub 와 동일하게 배경을 클래스 0 으로 둔다)
    0 = normal(배경)
    1 = crack
    2 = reticular_crack
이미지는 하드링크로 연결해 디스크를 추가로 쓰지 않는다.
"""
from __future__ import annotations
import argparse, os, shutil, sys
from pathlib import Path
import numpy as np, cv2, yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_tiles_crack")
    ap.add_argument("--dst", default="dataset_semantic_crack")
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    S = args.size
    new_names = ["normal"] + [names[i] for i in sorted(names)]
    print("클래스:", ", ".join(f"{i}={n}" for i, n in enumerate(new_names)))
    print()

    for split in ("train", "val"):
        li, lm = src / "images" / split, src / "labels" / split
        di, dm = dst / "images" / split, dst / "masks" / split
        di.mkdir(parents=True, exist_ok=True)
        dm.mkdir(parents=True, exist_ok=True)
        n = 0
        area = np.zeros(len(new_names), np.int64)
        for lp in sorted(lm.glob("*.txt")):
            ip = li / f"{lp.stem}.jpg"
            if not ip.exists():
                continue
            m = np.zeros((S, S), np.uint8)               # 0 = 배경
            for line in lp.read_text(encoding="utf-8").splitlines():
                f = line.split()
                if len(f) < 7:
                    continue
                poly = (np.asarray(f[1:], float).reshape(-1, 2) * S).astype(np.int32)
                cv2.fillPoly(m, [poly], int(f[0]) + 1)   # +1 = 배경을 0 으로 밀어냄
            cv2.imwrite(str(dm / f"{lp.stem}.png"), m)
            d = di / ip.name
            if not d.exists():
                try:
                    os.link(ip, d)
                except OSError:
                    shutil.copy2(ip, d)
            area += np.bincount(m.ravel(), minlength=len(new_names))
            n += 1
        pct = 100 * area / max(area.sum(), 1)
        print(f"  {split:<6} {n:,}장")
        for i, nm in enumerate(new_names):
            print(f"         {nm:<18} {pct[i]:6.2f}%")

    (dst / "classes.yaml").write_text(
        yaml.safe_dump({"names": {i: n for i, n in enumerate(new_names)}},
                       allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\n완료: {dst}")


if __name__ == "__main__":
    main()
