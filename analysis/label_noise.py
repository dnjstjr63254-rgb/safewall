# -*- coding: utf-8 -*-
"""라벨 잡음 추정 — Confident Learning (Northcutt et al. 2021).

모델의 예측 확률과 주어진 라벨을 대조해 '라벨이 잘못 붙었을 가능성이 높은' 표본을
가려낸다. 분류 성능 상한이 모델 구조가 아니라 라벨 품질에 의해 결정되는지 확인한다.
"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from ultralytics import YOLO
from cleanlab.filter import find_label_issues

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
W = os.path.join(REPO, "실험결과", "cls2_base", "weights", "best.pt")
VAL = r"C:\UROP112_cls2\val"
KO = {"crack": "균열", "efflorescence": "백태누수", "rebar_exposure": "철근노출", "spalling": "박리"}


def main():
    m = YOLO(W)
    names = m.names
    files, y = [], []
    for i, c in names.items():
        fs = sorted(glob.glob(os.path.join(VAL, c, "*.jpg")))
        files += fs; y += [i] * len(fs)
    y = np.array(y)

    P = []
    for k in range(0, len(files), 64):
        for r in m.predict(files[k:k + 64], imgsz=384, verbose=False, device=0):
            P.append(r.probs.data.cpu().numpy())
    P = np.stack(P).astype(np.float64)
    P = P / P.sum(1, keepdims=True)

    idx = find_label_issues(labels=y, pred_probs=P, filter_by="prune_by_noise_rate",
                            return_indices_ranked_by="self_confidence")
    rate = len(idx) / len(y)
    print("검증 %d장 중 라벨 의심 %d장 = %.1f%%" % (len(y), len(idx), rate * 100))
    print("추정 상한(1 - 잡음률) = %.4f    실측 최고 성능 0.8074" % (1 - rate))

    print("\n유형별 라벨 의심 비율")
    out = {}
    for i, c in names.items():
        n = (y == i).sum(); k = ((y[idx] == i).sum())
        out[KO[c]] = {"n": int(n), "issues": int(k), "rate": float(k / n)}
        print("  %-8s %5d장 중 %4d장  %5.1f%%" % (KO[c], n, k, k / n * 100))

    print("\n의심 표본의 모델 예측 분포 (주어진 라벨 → 모델 예측)")
    pred = P.argmax(1)
    pair = {}
    for t in idx:
        key = "%s→%s" % (KO[names[int(y[t])]], KO[names[int(pred[t])]])
        pair[key] = pair.get(key, 0) + 1
    for k, v in sorted(pair.items(), key=lambda x: -x[1])[:6]:
        print("  %-18s %4d건 (%.1f%%)" % (k, v, v / len(idx) * 100))

    json.dump({"n": int(len(y)), "issues": int(len(idx)), "rate": float(rate),
               "implied_ceiling": float(1 - rate), "per_class": out,
               "top_pairs": dict(sorted(pair.items(), key=lambda x: -x[1])[:8])},
              open(os.path.join(REPO, "실험결과", "cls2_base", "label_noise.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
