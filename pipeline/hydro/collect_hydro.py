# -*- coding: utf-8 -*-
"""한강홍수통제소 API 로 과거 시간단위 수문자료 수집.

1H 는 1회 최대 1년이라 연도별로 나눠 호출한다. 결측은 NaN 으로 두고
전처리 단계에서 처리한다 (여기서는 원본 그대로 저장).
"""
import json, os, sys, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))       # 저장소 루트
KEY = open(os.path.join(REPO, "hydro", "key.txt"), encoding="utf-8").read().strip()
OUT = os.path.join(REPO, "hydro")

STATIONS = [  # (역할, 종류, 코드, 값필드, 컬럼명)
    ("팔당 강수량",   "rainfall",   "10174020", "rf", "paldang_rf"),
    ("팔당대교 수위", "waterlevel", "1018610",  "wl", "paldang_wl"),
    ("잠수교 수위",   "waterlevel", "1018680",  "wl", "jamsu_wl"),
    ("행주대교 수위", "waterlevel", "1019630",  "wl", "haengju_wl"),
]
YEARS = range(2015, 2026)     # 2015 ~ 2025


def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(3)


def fetch(kind, code, field, year):
    s, e = "%d01010000" % year, "%d12312300" % year
    d = get("https://api.hrfco.go.kr/%s/%s/list/1H/%s/%s/%s.json" % (KEY, kind, code, s, e))
    rows = d.get("content", [])
    out = {}
    for r in rows:
        v = str(r.get(field, "")).strip()
        out[r["ymdhm"]] = float(v) if v not in ("", "-", "null") else float("nan")
    return out


def main():
    frames = {}
    for role, kind, code, field, col in STATIONS:
        series = {}
        for y in YEARS:
            t0 = time.time()
            try:
                part = fetch(kind, code, field, y)
            except Exception as ex:
                print("  %s %d  실패: %s" % (role, y, ex), flush=True); part = {}
            series.update(part)
            n_ok = sum(1 for v in part.values() if v == v)
            print("  %-12s %d  %5d행  유효 %5d  (%.1fs)" % (role, y, len(part), n_ok, time.time() - t0), flush=True)
            time.sleep(0.5)
        frames[col] = pd.Series(series, name=col)
        print()

    df = pd.concat(frames.values(), axis=1)
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df = df.sort_index()
    # 시간축을 연속으로 채워 빠진 시각도 NaN 행으로 드러나게 한다
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    df.index.name = "time"

    p = os.path.join(OUT, "hydro_1H_raw.csv")
    df.to_csv(p, encoding="utf-8-sig")
    print("=" * 60)
    print("기간   %s ~ %s" % (df.index.min(), df.index.max()))
    print("시점   %d 개  (연속 시간축)" % len(df))
    print()
    print("  %-14s %8s %8s %7s" % ("컬럼", "유효", "결측", "결측률"))
    for c in df.columns:
        miss = df[c].isna().sum()
        print("  %-14s %8d %8d %6.1f%%" % (c, len(df) - miss, miss, miss / len(df) * 100))
    print()
    print("  %-14s %8s %8s %8s" % ("컬럼", "최소", "중앙", "최대"))
    for c in df.columns:
        print("  %-14s %8.2f %8.2f %8.2f" % (c, df[c].min(), df[c].median(), df[c].max()))
    print()
    print("저장:", p)


if __name__ == "__main__":
    main()
