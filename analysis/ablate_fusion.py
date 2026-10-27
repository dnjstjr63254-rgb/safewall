# -*- coding: utf-8 -*-
"""판정 절제 — 두 축 중 하나만 쓰면 무엇을 잃는가.

결합의 효과를 보이려면 '매트릭스가 정의대로 계산된다'가 아니라
'한 축을 빼면 판정이 쓸모를 잃는다'를 보여야 한다.
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
G = pd.read_csv(os.path.join(REPO, "실험결과", "risk", "test_grades.csv"),
                index_col="time", parse_dates=True)
OUT = os.path.join(REPO, "실험결과", "risk")
LAB = {0: "관심", 1: "주의", 2: "경계", 3: "심각"}
VUL = {0: "없음", 1: "경미", 2: "심각"}

# 단독 판정: 그 축의 최고 단계를 최고 등급에 대응시킨다 (각 축이 쓸 수 있는 최대 정보)
DEFECT_ONLY = {0: 0, 1: 2, 2: 3}          # 취약성 → 등급 (시간 불변)
HAZARD_ONLY = {0: 0, 1: 2, 2: 3}          # 외력   → 등급 (시설물 불변)

n = len(G)
haz = G["hazard"].values
rows = []
for v in (0, 1, 2):
    d_only = np.full(n, DEFECT_ONLY[v])
    h_only = np.array([HAZARD_ONLY[h] for h in haz])
    fused = G["grade_v%d" % v].values
    rows.append((v, d_only, h_only, fused))

print("=== 최고 등급('심각') 발령 시간 비율")
print("%-8s %12s %12s %12s" % ("취약성", "결함 단독", "수위 단독", "결합"))
tab = {}
for v, d, h, f in rows:
    r = (float((d == 3).mean()), float((h == 3).mean()), float((f == 3).mean()))
    tab[VUL[v]] = {"defect_only": r[0], "hazard_only": r[1], "fused": r[2]}
    print("%-8s %11.1f%% %11.1f%% %11.1f%%" % (VUL[v], r[0] * 100, r[1] * 100, r[2] * 100))

print("\n=== 상위 등급('경계' 이상) 발령 시간 비율")
for v, d, h, f in rows:
    print("%-8s %11.1f%% %11.1f%% %11.1f%%" % (
        VUL[v], (d >= 2).mean() * 100, (h >= 2).mean() * 100, (f >= 2).mean() * 100))

# 분해 능력: 시설물 간 / 시점 간 구분
print("\n=== 분해 능력")
D = np.stack([r[1] for r in rows]); H = np.stack([r[2] for r in rows]); F = np.stack([r[3] for r in rows])
def sep_site(M):   # 같은 시각에 시설물 간 등급이 갈리는 비율
    return float((M.max(0) != M.min(0)).mean())
def sep_time(M):   # 같은 시설물에서 시간에 따라 등급이 변하는지
    return float(np.mean([len(np.unique(M[i])) > 1 for i in range(M.shape[0])]))
res = {}
for nm, M in (("결함 단독", D), ("수위 단독", H), ("결합", F)):
    res[nm] = {"site": sep_site(M), "time": sep_time(M)}
    print("  %-8s  시설물 간 구분 %5.1f%%   시점 간 변화 %s" % (
        nm, sep_site(M) * 100, "있음" if sep_time(M) > 0 else "없음"))

# 중첩 시점 포착: 취약성 심각 & 외력 상승 이 동시 성립하는 시각
overlap = (haz >= 1)
f_sev = F[2] == 3
print("\n=== 중첩 시점(취약성 심각 ∧ 외력 상승) 포착")
print("  중첩 시각 %d시간 (%.1f%%)" % (overlap.sum(), overlap.mean() * 100))
print("  결합 판정이 '심각'으로 포착: %d / %d  (%.1f%%)" % (
    (f_sev & overlap).sum(), overlap.sum(), (f_sev & overlap).sum() / overlap.sum() * 100))
print("  결합 판정의 '심각' 중 중첩이 아닌 것: %d" % (f_sev & ~overlap).sum())

json.dump({"hours": int(n), "severe_rate": tab, "separation": res,
           "overlap_hours": int(overlap.sum()),
           "overlap_captured": float((f_sev & overlap).sum() / overlap.sum()),
           "false_severe": int((f_sev & ~overlap).sum())},
          open(os.path.join(OUT, "fusion_ablation.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n저장:", os.path.join(OUT, "fusion_ablation.json"))
