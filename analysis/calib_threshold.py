# -*- coding: utf-8 -*-
"""상승 임계값 보정 — 경보 빈도와 포착 성능의 균형점을 찾는다.

현재 0.3 m 는 전체 기간의 18.1% 를 '상승'으로 판정해 과민하다.
임계값을 올리면 경보는 줄지만 실제 상승 구간을 놓칠 수 있으므로,
빈도와 포착률을 함께 보고 운영 가능한 값을 정한다.
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
G = pd.read_csv(os.path.join(REPO, "실험결과", "risk", "test_grades.csv"),
                index_col="time", parse_dates=True)
ATTN = 4.5
rise_pred = (G["peak"] - G["current"]).values        # 예측 상승폭
cur = G["current"].values
act6 = G["actual_t6"].values                          # 6시간 뒤 실제 수위
peak = G["peak"].values
ok = ~np.isnan(act6)

print("시험 구간 %d시간 (결측 %d 제외)\n" % (len(G), (~ok).sum()))
print("%6s %10s %8s %10s %10s %10s" %
      ("임계값", "상승 판정", "사건수", "실제포착", "오경보율", "평균 지속"))

rows = {}
for th in (0.2, 0.3, 0.5, 0.8, 1.0, 1.5):
    sel = (rise_pred >= th) | (peak >= ATTN)          # 운영 규칙 그대로
    # 실제로 6시간 뒤 수위가 그만큼 오른 경우를 '진짜 상승'으로 본다
    truth = ((act6 - cur) >= th) | (act6 >= ATTN)
    s, t = sel[ok], truth[ok]
    tp = int((s & t).sum()); fp = int((s & ~t).sum()); fn = int((~s & t).sum())
    pod = tp / max(tp + fn, 1)                        # 포착률
    far = fp / max(tp + fp, 1)                        # 오경보율
    grp = (s != np.r_[False, s[:-1]]).cumsum()[s]
    n_ev = len(np.unique(grp)); dur = s.sum() / max(n_ev, 1)
    rows["%.1f" % th] = {"rate": float(s.mean()), "events": n_ev,
                         "pod": float(pod), "far": float(far), "mean_hours": float(dur)}
    print("%5.1fm %9.1f%% %8d %9.1f%% %9.1f%% %8.1f h" %
          (th, s.mean() * 100, n_ev, pod * 100, far * 100, dur))

print("\n취약성 '심각' 시설물의 최고 등급 발령 비율")
for th in (0.3, 0.5, 0.8, 1.0):
    sel = (rise_pred >= th) | (peak >= ATTN)
    print("  %.1f m → %.1f%%  (연간 약 %.0f일)" % (th, sel.mean() * 100, sel.mean() * 365))

json.dump(rows, open(os.path.join(REPO, "실험결과", "risk", "threshold_calib.json"),
                     "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n저장: 실험결과/risk/threshold_calib.json")
