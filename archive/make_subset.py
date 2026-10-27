# -*- coding: utf-8 -*-
"""이미 만들어진 YOLO 데이터셋에서 특정 클래스만 뽑아 부분집합을 만든다.

이 데이터셋은 이미지당 결함 유형이 1종만 라벨링돼 있다.
따라서 균열 이미지만 남기면 그 안의 균열은 전부 라벨돼 있는 상태가 되어,
다중 클래스 학습에서 생기던 부분 라벨링 문제가 사라진다.

반대로 다른 결함(누수 등)으로 라벨된 이미지에는 균열이 보여도 라벨이 없다.
그런 이미지를 배경으로 넣으면 "이 균열은 배경"이라고 가르치게 되므로 제외한다.

이미지는 하드링크로 연결하므로 디스크를 추가로 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)          # NTFS 하드링크: 용량 추가 없음
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description="클래스 부분집합 데이터셋 생성")
    ap.add_argument("--src", default="dataset")
    ap.add_argument("--dst", default="dataset_crack")
    ap.add_argument("--classes", required=True,
                    help="쉼표 구분. 예: crack,reticular_crack")
    ap.add_argument("--merge", action="store_true",
                    help="지정 클래스를 하나로 합친다(단일 클래스 학습)")
    ap.add_argument("--merge-name", default="crack")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    inv = {v: k for k, v in names.items()}

    want = [c.strip() for c in args.classes.split(",") if c.strip()]
    missing = [c for c in want if c not in inv]
    if missing:
        sys.exit(f"원본에 없는 클래스: {missing}\n사용 가능: {sorted(inv)}")

    keep_ids = {inv[c] for c in want}
    if args.merge:
        new_names = [args.merge_name]
        remap = {inv[c]: 0 for c in want}
    else:
        new_names = want
        remap = {inv[c]: i for i, c in enumerate(want)}

    print(f"원본 : {src}")
    print(f"대상 : {dst}")
    print(f"클래스 : {' + '.join(want)}"
          f"{' -> ' + args.merge_name + ' (병합)' if args.merge else ''}")
    print()

    for split in ("train", "val"):
        s_img, s_lbl = src / "images" / split, src / "labels" / split
        d_img, d_lbl = dst / "images" / split, dst / "labels" / split
        if not s_lbl.exists():
            continue
        d_img.mkdir(parents=True, exist_ok=True)
        d_lbl.mkdir(parents=True, exist_ok=True)

        total = kept = objs = 0
        per = {c: 0 for c in new_names}

        for lp in s_lbl.glob("*.txt"):
            total += 1
            lines = []
            for line in lp.read_text(encoding="utf-8").splitlines():
                f = line.split()
                if len(f) < 7:
                    continue
                cid = int(f[0])
                if cid not in keep_ids:
                    continue
                lines.append(" ".join([str(remap[cid])] + f[1:]))
                per[new_names[remap[cid]]] += 1

            if not lines:                     # 균열이 없는 이미지는 통째로 제외
                continue

            ip = s_img / f"{lp.stem}.jpg"
            if not ip.exists():
                continue
            (d_lbl / lp.name).write_text("\n".join(lines), encoding="utf-8")
            link_or_copy(ip, d_img / ip.name)
            kept += 1
            objs += len(lines)

        pct = 100 * kept / total if total else 0
        print(f"  {split:<6} {total:>6,}장 중 {kept:>6,}장 유지 ({pct:4.1f}%)  객체 {objs:>6,}개")
        print(f"         {per}")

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
