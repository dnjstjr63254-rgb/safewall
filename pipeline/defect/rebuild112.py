# -*- coding: utf-8 -*-
"""중복 제거 + 라벨 병합 후 데이터셋 재구성.

같은 사진이 결함 zip 마다 다른 접두어(101/102/103/104)로 중복 수록돼 있었다.
사본마다 일부 결함만 라벨링된 경우가 있어, 대표 1장에 라벨을 합쳐 붙인다.
"""
import collections
import csv
import json
import os
import random

D = r"E:\UROP\dataset112"
NAMES = ["crack", "spalling", "efflorescence", "rebar_exposure"]
VAL_R = 0.2
rnd = random.Random(0)


def main():
    merged = json.load(open(os.path.join(D, "_merged.json")))

    # 대표 stem -> (현재 split, 병합 박스)
    reps = {}
    all_members = {}
    for h, (rep, boxes) in merged.items():
        reps[rep[1]] = (rep[0], boxes)
    hashes = json.load(open(os.path.join(D, "_hash.json")))
    for h, mem in hashes.items():
        for split, stem in mem:
            all_members[stem] = h

    print("고유 대표 이미지 %d장 / 전체 파일 %d장" % (len(reps), len(all_members)))

    # ---- 선정 ----
    cls_of = {s: tuple(sorted({b[0] for b in bx})) for s, (sp, bx) in reps.items()}
    avail = collections.Counter()
    for cs in cls_of.values():
        for c in cs:
            avail[c] += 1
    REBAR = 3
    target = {0: 12500, 1: 12500, 2: 12500, REBAR: avail[REBAR]}
    print("목표:", {NAMES[k]: v for k, v in target.items()})

    cnt = collections.Counter()
    sel = []
    # 철근노출 포함 이미지는 전량 필수 — 가용량 전부를 목표로 잡았기 때문
    must = [s for s, cs in cls_of.items() if REBAR in cs]
    for s in must:
        sel.append(s)
        for c in cls_of[s]:
            cnt[c] += 1
    rest = [s for s in cls_of if REBAR not in cls_of[s] and cls_of[s]]
    rest.sort(key=lambda s: (-len(cls_of[s]), rnd.random()))
    for s in rest:
        cs = cls_of[s]
        if all(cnt[c] < target[c] for c in cs):
            sel.append(s)
            for c in cs:
                cnt[c] += 1

    print("선정 %d장" % len(sel))
    for i, n in enumerate(NAMES):
        print("  %-16s %6d장" % (n, cnt[i]))

    # ---- 80:20 층화 분할 (클래스 조합 단위) ----
    by = collections.defaultdict(list)
    for s in sel:
        by[cls_of[s]].append(s)
    train, val = [], []
    for k in sorted(by):
        v = by[k]
        rnd.shuffle(v)
        nv = int(round(len(v) * VAL_R))
        val.extend(v[:nv])
        train.extend(v[nv:])
    want = {s: "train" for s in train}
    want.update({s: "val" for s in val})

    # ---- 파일 배치 ----
    for sub in ("images", "labels"):
        for d in ("train", "val", "_pool", "_dup"):
            os.makedirs(os.path.join(D, sub, d), exist_ok=True)

    loc = {}
    for d in ("train", "val", "_pool", "_dup", "_broken"):
        p = os.path.join(D, "images", d)
        if os.path.isdir(p):
            for f in os.listdir(p):
                loc[os.path.splitext(f)[0]] = d

    moved = 0
    for stem, cur in loc.items():
        if cur == "_broken":
            continue
        if stem in reps:
            tgt = want.get(stem, "_pool")
        else:
            tgt = "_dup"          # 대표가 아닌 사본
        if tgt == cur:
            continue
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            a = os.path.join(D, sub, cur, stem + ext)
            b = os.path.join(D, sub, tgt, stem + ext)
            if os.path.exists(a):
                os.replace(a, b)
        moved += 1
    print("파일 이동 %d건" % moved)

    # ---- 대표 이미지의 라벨을 병합본으로 덮어쓰기 ----
    rewritten = 0
    for stem, (sp, boxes) in reps.items():
        tgt = want.get(stem, "_pool")
        p = os.path.join(D, "labels", tgt, stem + ".txt")
        if not os.path.exists(p):
            continue
        with open(p, "w") as f:
            for b in boxes:
                f.write("%d %.6f %.6f %.6f %.6f\n" % tuple(b))
        rewritten += 1
    print("라벨 병합본 기록 %d건" % rewritten)

    # ---- meta.csv 갱신 ----
    rows = list(csv.DictReader(open(os.path.join(D, "meta.csv"), encoding="utf-8")))
    lut = {"_pool": "pool", "_dup": "dup", "_broken": "broken"}
    for r in rows:
        s = r["stem"]
        t = want.get(s) if s in reps else ("_dup" if s in all_members else None)
        if s in reps and s not in want:
            t = "_pool"
        r["split"] = lut.get(t, t) if t else "missing"
        if s in reps:
            r["classes"] = " ".join(str(c) for c in cls_of[s])
            r["n_box"] = str(len(reps[s][1]))
    with open(os.path.join(D, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "split", "facility", "n_box", "classes"])
        w.writeheader()
        w.writerows(rows)

    # ---- 해시가 train/val 에 걸치는지 최종 확인 ----
    where = {}
    for d in ("train", "val"):
        for f in os.listdir(os.path.join(D, "images", d)):
            where[os.path.splitext(f)[0]] = d
    cross = 0
    for h, mem in hashes.items():
        ds = {where[s] for _, s in mem if s in where}
        if len(ds) > 1:
            cross += 1
    print()
    print("해시가 train/val 양쪽에 걸친 그룹: %d개" % cross)


if __name__ == "__main__":
    main()
