# -*- coding: utf-8 -*-
"""수문 시계열 전처리 — 결측 보간, 시간순 분할, 정규화.

정규화 통계는 학습 구간에서만 구해 검증·시험에 적용한다 (미래 정보 누출 방지).
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))       # 저장소 루트
H = os.path.join(REPO, "hydro")
df = pd.read_csv(os.path.join(H, "hydro_1H_raw.csv"), index_col="time", parse_dates=True)
COLS = ["paldang_rf", "paldang_wl", "jamsu_wl", "haengju_wl"]
df = df[COLS]

# ---- 결측 ----
print("결측 처리 전:", {c: int(df[c].isna().sum()) for c in COLS})
# 강수량 결측은 '비 안 옴'이 아니라 '관측 안 됨'이지만 0.3% 라 0 으로 두는 것이 안전
df["paldang_rf"] = df["paldang_rf"].fillna(0.0)
# 수위: 6시간 이내 공백은 선형 보간, 그 이상은 남겨서 윈도우 생성 시 제외
for c in ("paldang_wl", "jamsu_wl", "haengju_wl"):
    df[c] = df[c].interpolate(limit=6, limit_area="inside")
print("결측 처리 후:", {c: int(df[c].isna().sum()) for c in COLS})
long_gap = df.isna().any(axis=1).sum()
print("6시간 초과 공백 시점 (윈도우에서 제외): %d" % long_gap)

# ---- 시간순 분할 70/15/15 ----
n = len(df)
i_tr, i_va = int(n * 0.70), int(n * 0.85)
split = pd.Series("test", index=df.index)
split.iloc[:i_tr] = "train"; split.iloc[i_tr:i_va] = "val"
df["split"] = split
print()
for s in ("train", "val", "test"):
    d = df[df.split == s]
    print("  %-5s %s ~ %s  %6d시점  홍수기(6~9월) %d년" %
          (s, d.index.min().date(), d.index.max().date(), len(d),
           d[d.index.month.isin([6, 7, 8, 9])].index.year.nunique()))

# ---- 정규화 (train 통계만) ----
tr = df[df.split == "train"]
mu = tr[COLS].mean(); sd = tr[COLS].std()
for c in COLS:
    df[c + "_z"] = (df[c] - mu[c]) / sd[c]
json.dump({"mean": mu.to_dict(), "std": sd.to_dict(), "cols": COLS,
           "split_idx": {"train_end": i_tr, "val_end": i_va}},
          open(os.path.join(H, "scaler.json"), "w"), indent=1)

df.to_csv(os.path.join(H, "hydro_1H_processed.csv"), encoding="utf-8-sig")
print()
print("정규화 기준 (train)")
for c in COLS: print("  %-12s 평균 %7.3f  표준편차 %6.3f" % (c, mu[c], sd[c]))

# ---- 행주대교 수위 분포 — 예측 대상 특성 ----
h = df["haengju_wl"].dropna()
print()
print("행주대교 수위 (예측 대상)")
print("  평시(10~5월) 중앙 %.2f m   홍수기(6~9월) 중앙 %.2f m   홍수기 95%% %.2f m   최대 %.2f m" %
      (h[~h.index.month.isin([6,7,8,9])].median(), h[h.index.month.isin([6,7,8,9])].median(),
       h[h.index.month.isin([6,7,8,9])].quantile(.95), h.max()))
print("  1시간 변화량 절대값  중앙 %.3f m   95%% %.3f m   최대 %.3f m" %
      (h.diff().abs().median(), h.diff().abs().quantile(.95), h.diff().abs().max()))
print()
print("저장: hydro_1H_processed.csv, scaler.json")
