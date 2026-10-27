# -*- coding: utf-8 -*-
"""기준 대 CBAM 유의성 검정 — 표본별 예측을 짝지어 비교한다.

혼동 행렬만으로는 '같은 사진에서 두 모델이 어떻게 달랐는지'를 알 수 없어
검정이 불가능하다. 표본별 기록으로 McNemar 검정과 부트스트랩을 수행한다.
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
def load(n):
    d = json.load(open(os.path.join(REPO, "실험결과", "compare", n + ".json"), encoding="utf-8"))
    return np.array(d["val_pred"]), np.array(d["val_true"]), d["classes"]

pa, ya, cls = load("yolo11s")
pb, yb, _ = load("yolo11s_cbam")
assert (ya == yb).all(), "검증 표본 순서가 다름"
y = ya; n = len(y)
oka, okb = pa == y, pb == y
print("표본 %d장" % n)
print("기준  Top-1 %.4f" % oka.mean())
print("CBAM  Top-1 %.4f   차이 %+.4f (%+.2f%%p)\n" % (okb.mean(), okb.mean()-oka.mean(), (okb.mean()-oka.mean())*100))

# McNemar — 짝지은 이항 검정
b = int((oka & ~okb).sum())   # 기준만 맞음
c = int((~oka & okb).sum())   # CBAM만 맞음
p_mc = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
print("McNemar  기준만 맞음 %d · CBAM만 맞음 %d · 둘 다 맞음 %d" % (b, c, int((oka & okb).sum())))
print("         p = %.4f  →  %s\n" % (p_mc, "유의" if p_mc < 0.05 else "유의하지 않음"))

def macro_f1(pred, true):
    f = []
    for k in range(len(cls)):
        tp = ((pred == k) & (true == k)).sum()
        pr = tp / max((pred == k).sum(), 1); rc = tp / max((true == k).sum(), 1)
        f.append(2*pr*rc/max(pr+rc, 1e-9))
    return float(np.mean(f))

fa, fb = macro_f1(pa, y), macro_f1(pb, y)
print("기준  macro F1 %.4f" % fa)
print("CBAM  macro F1 %.4f   차이 %+.4f (%+.2f%%p)" % (fb, fb-fa, (fb-fa)*100))

rng = np.random.default_rng(0)
diff = np.empty(2000)
for i in range(2000):
    s = rng.integers(0, n, n)
    diff[i] = macro_f1(pb[s], y[s]) - macro_f1(pa[s], y[s])
lo, hi = np.percentile(diff, [2.5, 97.5])
p_boot = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
print("부트스트랩 2000회  95%% 신뢰구간 [%+.4f, %+.4f]  p = %.4f" % (lo, hi, p_boot))
print("                  →  %s" % ("유의" if lo*hi > 0 else "0을 포함, 유의하지 않음"))

json.dump({"n": n, "top1": {"base": float(oka.mean()), "cbam": float(okb.mean())},
           "mcnemar": {"b": b, "c": c, "p": float(p_mc)},
           "macro_f1": {"base": fa, "cbam": fb, "ci95": [float(lo), float(hi)], "p": p_boot},
           "rerun_variation_top1": 0.8048 - 0.8001},
          open(os.path.join(REPO, "실험결과", "compare", "significance.json"), "w",
               encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n저장: 실험결과/compare/significance.json")
