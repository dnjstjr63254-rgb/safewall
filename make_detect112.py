# -*- coding: utf-8 -*-
"""AI Hub 112 (COCO JSON + TIFF) -> YOLO 탐지 형식 변환.

zip 을 풀지 않고 직접 읽는다. 풀면 452GB 가 되지만 JPEG 로 바꾸면 24GB 다.
zip 단위로 병렬 처리한다 — 워커마다 자기 zip 안에서 순차 읽기라 디스크에 friendly.
"""
import argparse
import csv
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np

SRC = r"E:\UROP\데이터\112.건물 균열 탐지드론 개발을 위한 이미지\01.데이터"
DST = r"E:\UROP\dataset112"

# attributes.class 문자열 -> 클래스 인덱스.
# 'Efflorescene' 은 원본 데이터의 철자 그대로다 (c 누락).
CLASSES = {
    "ConcreteCrack": 0,
    "Spalling": 1,
    "Efflorescene": 2,
    "Exposure": 3,
}
NAMES = ["crack", "spalling", "efflorescence", "rebar_exposure"]

# 결함 종류별 zip 파일명 키워드 -> 라벨 zip 을 찾는 데 쓴다
KEYWORDS = ["박리", "백태누수", "철근노출", "콘크리트균열"]

IMG_EXT = (".tiff", ".tif", ".jpg", ".jpeg", ".png")
MAX_SIDE = 1280
JPEG_Q = 95
FULL_W, FULL_H = 2560, 1440


def label_zip_for(split_dir, keyword):
    """같은 split 의 라벨 zip 중 해당 결함 것을 찾는다."""
    ldir = os.path.join(split_dir, "라벨링데이터_240326_add")
    for f in sorted(os.listdir(ldir)):
        if f.lower().endswith(".zip") and keyword in f:
            return os.path.join(ldir, f)
    return None


def read_retry(zip_path, holder, entry, tries=4):
    """USB 드라이브가 순간적으로 끊겨도 zip 을 다시 열고 재시도한다.

    holder[0] 에 열린 ZipFile 을 담아두고, 실패하면 새로 열어 교체한다.
    """
    last = None
    for i in range(tries):
        try:
            return holder[0].read(entry)
        except (OSError, zipfile.BadZipFile) as e:
            last = e
            time.sleep(2 * (i + 1))
            try:
                holder[0].close()
            except Exception:
                pass
            try:
                holder[0] = zipfile.ZipFile(zip_path)
            except Exception:
                pass
    raise last


def convert_one(task):
    zip_path, label_path, split, limit = task
    cv2.setNumThreads(1)

    izh = [zipfile.ZipFile(zip_path)]
    lzh = [zipfile.ZipFile(label_path)]
    label_names = set(lzh[0].namelist())

    img_dir = os.path.join(DST, "images", split)
    lab_dir = os.path.join(DST, "labels", split)

    # 이어하기 판정은 images 아래 모든 하위폴더를 본다.
    # 재선정으로 이미지가 val/_pool 로 옮겨져 있어도 재변환하지 않기 위함.
    existing = set()
    root = os.path.join(DST, "images")
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            existing.update(os.path.splitext(f)[0] for f in os.listdir(p))

    entries = [x for x in izh[0].namelist() if x.lower().endswith(IMG_EXT)]
    if limit:
        entries = entries[:limit]

    rows = []
    stat = {"ok": 0, "skip": 0, "no_label": 0, "wrong_size": 0,
            "no_box": 0, "clipped": 0, "dropped_cls": 0, "io_fail": 0}

    for entry in entries:
        base = os.path.splitext(os.path.basename(entry))[0]
        out_img = os.path.join(img_dir, base + ".jpg")
        out_lab = os.path.join(lab_dir, base + ".txt")
        done = base in existing

        jname = base + ".json"
        if jname not in label_names:
            stat["no_label"] += 1
            continue

        try:
            meta = json.loads(read_retry(label_path, lzh, jname))
        except Exception:
            stat["io_fail"] += 1
            continue
        im_info = meta["images"][0]
        W, H = im_info["width"], im_info["height"]
        if (W, H) != (FULL_W, FULL_H):
            stat["wrong_size"] += 1
            continue

        lines = []
        facility = ""
        for a in meta.get("annotations", []):
            attr = a.get("attributes", {})
            if not facility:
                facility = attr.get("facility", "")
            cid = CLASSES.get(attr.get("class"))
            if cid is None:
                stat["dropped_cls"] += 1
                continue
            x, y, w, h = a["bbox"]
            x0, y0 = max(0.0, float(x)), max(0.0, float(y))
            x1, y1 = min(float(W), x + w), min(float(H), y + h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            if (x0, y0, x1, y1) != (x, y, x + w, y + h):
                stat["clipped"] += 1
            cx = (x0 + x1) / 2 / W
            cy = (y0 + y1) / 2 / H
            bw = (x1 - x0) / W
            bh = (y1 - y0) / H
            lines.append("%d %.6f %.6f %.6f %.6f" % (cid, cx, cy, bw, bh))

        if not lines:
            stat["no_box"] += 1
            continue

        # 라벨 파싱은 0.6ms 라 이어하기 때도 돌린다 — meta.csv 를 온전하게 남기려면
        # 건너뛴 이미지의 facility 도 알아야 한다. 비싼 건 이미지 읽기(240ms)뿐이다.
        if done:
            stat["skip"] += 1
            cls_present = sorted({int(l.split()[0]) for l in lines})
            rows.append([base, split, facility, len(lines),
                         " ".join(str(c) for c in cls_present)])
            continue

        try:
            raw = read_retry(zip_path, izh, entry)
        except Exception:
            stat["io_fail"] += 1
            continue
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            stat["io_fail"] += 1       # 손상된 TIFF
            continue
        scale = MAX_SIDE / max(img.shape[1], img.shape[0])
        if scale < 1.0:
            img = cv2.resize(img, (int(round(img.shape[1] * scale)),
                                   int(round(img.shape[0] * scale))),
                             interpolation=cv2.INTER_AREA)

        # 라벨을 먼저 쓰면 중간에 죽었을 때 이미지 없는 라벨이 남는다.
        # 이미지 -> 라벨 순서라야 '둘 다 있으면 완료' 판정이 성립한다.
        cv2.imwrite(out_img, img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        with open(out_lab, "w") as f:
            f.write("\n".join(lines) + "\n")

        cls_present = sorted({int(l.split()[0]) for l in lines})
        rows.append([base, split, facility, len(lines),
                     " ".join(str(c) for c in cls_present)])
        stat["ok"] += 1

    return os.path.basename(zip_path), stat, rows


def convert_safe(task):
    """zip 하나가 죽어도 나머지 18개는 계속 간다."""
    try:
        return convert_one(task), None
    except Exception as e:
        return (os.path.basename(task[0]), {}, []), "%s: %s" % (type(e).__name__, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="zip 당 처리할 이미지 수 (0=전체)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    for split in ("train", "val"):
        os.makedirs(os.path.join(DST, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DST, "labels", split), exist_ok=True)

    tasks = []
    for split_name, split in (("1.Training", "train"), ("2.Validation", "val")):
        sd = os.path.join(SRC, split_name)
        idir = os.path.join(sd, "원천데이터")
        for f in sorted(os.listdir(idir)):
            if not f.lower().endswith(".zip"):
                continue
            kw = next((k for k in KEYWORDS if k in f), None)
            if kw is None:
                print("  건너뜀 (결함 미상):", f)
                continue
            lp = label_zip_for(sd, kw)
            if lp is None:
                print("  건너뜀 (라벨 zip 없음):", f)
                continue
            tasks.append((os.path.join(idir, f), lp, split, args.limit))

    print("zip %d개 처리 시작 (워커 %d)" % (len(tasks), args.workers), flush=True)
    t0 = time.time()

    total = {"ok": 0, "skip": 0, "no_label": 0, "wrong_size": 0,
             "no_box": 0, "clipped": 0, "dropped_cls": 0, "io_fail": 0}
    all_rows = []
    failed = []
    with Pool(args.workers) as pool:
        for i, ((name, stat, rows), err) in enumerate(pool.imap_unordered(convert_safe, tasks), 1):
            if err:
                failed.append((name, err))
                print("  [%2d/%d] %-40s  실패: %s" % (i, len(tasks), name, err), flush=True)
                continue
            for k in total:
                total[k] += stat.get(k, 0)
            all_rows.extend(rows)
            print("  [%2d/%d] %-40s %6d장 (이어하기 %d)  (%.1f분 경과)"
                  % (i, len(tasks), name, stat["ok"], stat["skip"],
                     (time.time() - t0) / 60), flush=True)

    with open(os.path.join(DST, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "split", "facility", "n_box", "classes"])
        w.writerows(all_rows)

    with open(os.path.join(DST, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("path: %s\n" % DST)
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        for i, n in enumerate(NAMES):
            f.write("  %d: %s\n" % (i, n))

    print()
    print("변환 완료  %.1f분" % ((time.time() - t0) / 60))
    print("  성공            %7d장" % total["ok"])
    print("  이어하기 건너뜀   %7d장" % total["skip"])
    print("  라벨 없음        %7d장" % total["no_label"])
    print("  해상도 불일치     %7d장  (512x512 등)" % total["wrong_size"])
    print("  유효 박스 없음    %7d장" % total["no_box"])
    print("  읽기/디코딩 실패  %7d장" % total["io_fail"])
    print("  경계 클리핑      %7d박스" % total["clipped"])
    print("  제외 클래스 박스  %7d개  (SteelDefect/PaintDamage)" % total["dropped_cls"])
    if failed:
        print()
        print("  ** 실패한 zip %d개 — 다시 실행하면 이어서 처리됩니다" % len(failed))
        for n, e in failed:
            print("     %-40s %s" % (n, e))
    print()
    print("출력:", DST)


if __name__ == "__main__":
    main()
