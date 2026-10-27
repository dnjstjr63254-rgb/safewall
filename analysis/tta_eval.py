# -*- coding: utf-8 -*-
"""TTA — 추론 시 여러 변형을 평균해 성능이 오르는지 확인한다.

학습을 다시 하지 않고 추론만 바꾸므로 비용이 거의 없다.
균열은 방향성이 있는 결함이라 좌우·상하 반전이 유효한지 함께 본다.
"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
from PIL import Image
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
W = os.path.join(REPO, "실험결과", "cls2_base", "weights", "best.pt")
VAL = r"C:\UROP112_cls2\val"
SZ = 384


def load(path, mode, scale=1.0):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = int(min(w, h) / scale)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((SZ, SZ), Image.BILINEAR)
    if mode == "hflip": im = im.transpose(Image.FLIP_LEFT_RIGHT)
    elif mode == "vflip": im = im.transpose(Image.FLIP_TOP_BOTTOM)
    return torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)


def main():
    m = YOLO(W).model.float().cuda().eval()
    names = YOLO(W).names
    files, y = [], []
    for i, c in names.items():
        fs = sorted(glob.glob(os.path.join(VAL, c, "*.jpg")))
        files += fs; y += [i] * len(fs)
    y = np.array(y)
    print("검증 %d장\n" % len(y))

    VIEWS = [("원본", "none", 1.0), ("좌우반전", "hflip", 1.0),
             ("상하반전", "vflip", 1.0), ("확대1.15", "none", 1.15)]
    P = {}
    for label, mode, sc in VIEWS:
        out = []
        for k in range(0, len(files), 64):
            batch = torch.stack([load(f, mode, sc) for f in files[k:k + 64]]).cuda()
            with torch.no_grad():
                o = m(batch)
                if isinstance(o, (tuple, list)): o = o[1]
                out.append(torch.softmax(o, 1).cpu().numpy())
        P[label] = np.concatenate(out)
        print("%-10s 단독 Top-1 %.4f" % (label, (P[label].argmax(1) == y).mean()))

    print()
    combos = [("원본",), ("원본", "좌우반전"), ("원본", "좌우반전", "상하반전"),
              ("원본", "좌우반전", "확대1.15"), ("원본", "좌우반전", "상하반전", "확대1.15")]
    res = {}
    base = None
    for c in combos:
        avg = np.mean([P[k] for k in c], 0)
        acc = float((avg.argmax(1) == y).mean())
        pred = avg.argmax(1)
        f1 = []
        for k in range(len(names)):
            tp = ((pred == k) & (y == k)).sum()
            pr = tp / max((pred == k).sum(), 1); rc = tp / max((y == k).sum(), 1)
            f1.append(2 * pr * rc / max(pr + rc, 1e-9))
        mf1 = float(np.mean(f1))
        if base is None: base = acc
        res[" + ".join(c)] = {"top1": acc, "macro_f1": mf1}
        print("%-38s Top-1 %.4f (%+.2f%%p)  macroF1 %.4f" % (
            " + ".join(c), acc, (acc - base) * 100, mf1))

    json.dump(res, open(os.path.join(REPO, "실험결과", "cls2_base", "tta.json"),
                        "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n저장: 실험결과/cls2_base/tta.json")


if __name__ == "__main__":
    main()
