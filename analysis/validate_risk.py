# -*- coding: utf-8 -*-
"""통합 위험 판정 검증 — 2024-07 수위 상승 사례 재현 + 시험구간 전체 등급 분포.

운영 중인 시스템과 같은 모델(PatchTST 5시드 앙상블)·같은 판정 규칙(risk.py)을 쓴다.
결함 측은 취약성 3단계를 가정 입력으로 두어 매트릭스 동작을 분리해 본다.
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                        # 저장소 루트
sys.path.insert(0, os.path.join(REPO, "app"))
import risk
from models import Hydro

OUT = os.path.join(REPO, "실험결과", "risk")
os.makedirs(OUT, exist_ok=True)
COLS = ["paldang_rf", "paldang_wl", "jamsu_wl", "haengju_wl"]
LOOK = 96


def forecast_series(df, hyd, times):
    """각 시각마다 직전 96h 로 1/3/6h 예측. → DataFrame"""
    V = df[COLS].values.astype(np.float32)
    pos = {t: i for i, t in enumerate(df.index)}
    rows = []
    for t in times:
        i = pos[t]
        if i < LOOK or np.isnan(V[i - LOOK:i]).any():
            continue
        h1, h3, h6 = hyd.forecast(V[i - LOOK:i])
        rows.append(dict(time=t, current=float(V[i - 1, 3]), h1=h1, h3=h3, h6=h6))
    return pd.DataFrame(rows).set_index("time")


def grade_rows(fc, actual):
    """예측 → 외력 등급 → 취약성 3단계별 종합 등급."""
    out = []
    for t, r in fc.iterrows():
        w = risk.WaterForecast(r.current, r.h1, r.h3, r.h6, t)
        h, h_why = risk.hazard(w)
        row = dict(time=t, current=r.current, h6=r.h6, peak=max(r.h1, r.h3, r.h6),
                   hazard=h, hazard_label=risk.HAZ_LABEL[h], why=h_why,
                   actual_t6=actual.get(t + pd.Timedelta(hours=6), np.nan))
        for v in (0, 1, 2):
            row["grade_v%d" % v] = risk.MATRIX[v][h]
        out.append(row)
    return pd.DataFrame(out).set_index("time")


def main():
    df = pd.read_csv(os.path.join(REPO, "hydro", "hydro_1H_processed.csv"),
                     index_col="time", parse_dates=True)
    te = df[df.split == "test"]
    actual = df["haengju_wl"]
    hyd = Hydro()
    print("앙상블 %d개 로드" % len(hyd.nets), flush=True)

    # ---- 사례: 2024-07 최고 수위 전후 ----
    ev = df.loc["2024-07-14":"2024-07-26"]
    g = grade_rows(forecast_series(df, hyd, ev.index), actual)
    g.to_csv(os.path.join(OUT, "case_2024_07.csv"), encoding="utf-8-sig")

    peak_t = actual.loc["2024-07-14":"2024-07-26"].idxmax()
    peak_v = actual.loc[peak_t]
    print("\n=== 사례 2024-07  실제 최고 %.2f m @ %s ===" % (peak_v, peak_t))
    first = {}
    for v in (0, 1, 2):
        up = g[g["grade_v%d" % v] >= 2]
        if len(up):
            first[v] = up.index[0]
            print("  취약성 %-2s → '경계' 이상 최초 %s  (실제 정점 %.1fh 전)" % (
                risk.VUL_LABEL[v], first[v], (peak_t - first[v]).total_seconds() / 3600))
        else:
            print("  취약성 %-2s → '경계' 이상 없음" % risk.VUL_LABEL[v])
    att = g[g.peak >= risk.ATTN_LEVEL_M]
    if len(att):
        real = actual.loc["2024-07-14":"2024-07-26"]
        real_cross = real[real >= risk.ATTN_LEVEL_M]
        print("  관심수위(4.5m) 예측 최초 %s / 실제 최초 %s  → 리드타임 %.1fh" % (
            att.index[0], real_cross.index[0],
            (real_cross.index[0] - att.index[0]).total_seconds() / 3600) if len(real_cross) else "")

    # ---- 시험구간 전체 등급 분포 ----
    gt = grade_rows(forecast_series(df, hyd, te.index), actual)
    gt.to_csv(os.path.join(OUT, "test_grades.csv"), encoding="utf-8-sig")
    n = len(gt)
    print("\n=== 시험구간 등급 분포 (%d시간, %s ~ %s) ===" % (n, gt.index[0].date(), gt.index[-1].date()))
    print("  외력 등급: " + "  ".join("%s %d (%.1f%%)" % (risk.HAZ_LABEL[h], (gt.hazard == h).sum(),
                                                       (gt.hazard == h).mean() * 100) for h in (0, 1, 2)))
    print("\n  %-8s %s" % ("취약성", "  ".join("%-12s" % risk.GRADE_LABEL[k] for k in range(4))))
    dist = {}
    for v in (0, 1, 2):
        c = gt["grade_v%d" % v]
        dist[risk.VUL_LABEL[v]] = {risk.GRADE_LABEL[k]: int((c == k).sum()) for k in range(4)}
        print("  %-8s %s" % (risk.VUL_LABEL[v],
                             "  ".join("%5d (%4.1f%%)" % ((c == k).sum(), (c == k).mean() * 100) for k in range(4))))

    json.dump({"case_peak": {"time": str(peak_t), "level_m": float(peak_v)},
               "first_alert": {risk.VUL_LABEL[k]: str(v) for k, v in first.items()},
               "test_hours": int(n),
               "hazard_dist": {risk.HAZ_LABEL[h]: int((gt.hazard == h).sum()) for h in (0, 1, 2)},
               "grade_dist": dist},
              open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n저장:", OUT)


if __name__ == "__main__":
    main()
