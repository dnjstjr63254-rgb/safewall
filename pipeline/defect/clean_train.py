# -*- coding: utf-8 -*-
"""학습셋 라벨 정제 — Confident Learning 으로 의심 표본을 걸러낸다.

검증셋은 손대지 않는다. 비교가 성립하려면 평가 기준이 같아야 한다.
Ultralytics predict 는 호출마다 데이터로더 워커를 다수 띄워 메모리를 크게 쓰므로,
torch 모델을 직접 호출해 단일 프로세스로 처리한다.
"""
import glob, json, os, shutil, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from cleanlab.filter import find_label_issues

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))       # 저장소 루트
W = os.path.join(REPO, "실험결과", "cls2_base", "weights", "best.pt")
SRC = r"C:\UROP112_cls2"
DST = r"C:\UROP112_clean"
SZ, BS = 384, 64
KO = {"crack": "균열", "efflorescence": "백태누수", "rebar_exposure": "철근노출", "spalling": "박리"}


def load(p):
    im = Image.open(p).convert("RGB")
    w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((SZ, SZ), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)


def main():
    y0 = YOLO(W); names = y0.names
    net = y0.model.float().cuda().eval()
    files, y = [], []
    for i, c in names.items():
        fs = sorted(glob.glob(os.path.join(SRC, "train", c, "*.jpg")))
        files += fs; y += [i] * len(fs)
    y = np.array(y)
    print("학습셋 %d장 — 예측" % len(y), flush=True)

    P = []; t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(files), BS):
            x = torch.stack([load(f) for f in files[k:k + BS]]).cuda()
            o = net(x)
            if isinstance(o, (tuple, list)): o = o[1]
            P.append(torch.softmax(o, 1).cpu().numpy())
            if (k // BS) % 80 == 0:
                print("  %5d / %d   %.0f초" % (k, len(files), time.time() - t0), flush=True)
    P = np.concatenate(P).astype(np.float64); P /= P.sum(1, keepdims=True)
    print("  예측 완료 %.0f초\n" % (time.time() - t0), flush=True)

    idx = find_label_issues(labels=y, pred_probs=P, filter_by="prune_by_noise_rate")
    keep = ~idx
    print("의심 %d장 제거 (%.1f%%) → 학습셋 %d장" % (idx.sum(), idx.mean() * 100, keep.sum()))
    for i, c in names.items():
        s = y == i
        print("  %-8s %5d → %5d  (−%.1f%%)" % (KO[c], s.sum(), (s & keep).sum(),
                                               (s & idx).sum() / s.sum() * 100))

    if os.path.exists(DST): shutil.rmtree(DST)
    for c in names.values():
        os.makedirs(os.path.join(DST, "train", c), exist_ok=True)
    for f, k, lab in zip(files, keep, y):
        if k: os.link(f, os.path.join(DST, "train", names[lab], os.path.basename(f)))
    shutil.copytree(os.path.join(SRC, "val"), os.path.join(DST, "val"), copy_function=os.link)
    print("\n생성:", DST, "(하드링크 — 디스크 추가 사용 없음)")
    json.dump({"removed": int(idx.sum()), "kept": int(keep.sum()), "rate": float(idx.mean())},
              open(os.path.join(REPO, "실험결과", "cls2_base", "train_clean.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
