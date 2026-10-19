# -*- coding: utf-8 -*-
"""한강홍수통제소 API 에서 최근 96시간을 받아 예측 입력 윈도우를 만든다."""
import json, os, urllib.request
from datetime import datetime, timedelta
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = open(os.path.join(ROOT, "hydro", "key.txt"), encoding="utf-8").read().strip()

STATIONS = [("rainfall", "10174020", "rf"),      # 팔당 강수
            ("waterlevel", "1018610", "wl"),     # 팔당대교
            ("waterlevel", "1018680", "wl"),     # 잠수교
            ("waterlevel", "1019630", "wl")]     # 행주대교
LOOK = 96


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_window(now=None):
    """→ (window (96,4) 원단위, 시각 목록, 결측 보간 수). 최근값 기준 96시간."""
    now = now or datetime.now().replace(minute=0, second=0, microsecond=0)
    start = now - timedelta(hours=LOOK + 6)             # 여유 있게 받아서 자른다
    s, e = start.strftime("%Y%m%d%H00"), now.strftime("%Y%m%d%H00")
    cols = []
    for kind, code, field in STATIONS:
        d = _get("https://api.hrfco.go.kr/%s/%s/list/1H/%s/%s/%s.json" % (KEY, kind, code, s, e))
        ser = {}
        for r in d.get("content", []):
            v = str(r.get(field, "")).strip()
            ser[r["ymdhm"]] = float(v) if v not in ("", "-") else np.nan
        cols.append(ser)
    # 공통 시각축: 가장 최근 관측 시각부터 96개
    keys = sorted(set().union(*[c.keys() for c in cols]))[-LOOK:]
    W = np.full((len(keys), 4), np.nan, np.float32)
    for j, ser in enumerate(cols):
        for i, k in enumerate(keys):
            W[i, j] = ser.get(k, np.nan)
    # 결측: 강수는 0, 수위는 앞뒤 값으로 선형 보간
    filled = int(np.isnan(W).sum())
    W[:, 0] = np.nan_to_num(W[:, 0], nan=0.0)
    for j in range(1, 4):
        c = W[:, j]; idx = np.arange(len(c)); ok = ~np.isnan(c)
        if ok.sum() >= 2:
            c[~ok] = np.interp(idx[~ok], idx[ok], c[ok])
        W[:, j] = c
    if len(keys) < LOOK:
        raise RuntimeError("최근 %d시간 자료가 %d개뿐" % (LOOK, len(keys)))
    times = [datetime.strptime(k, "%Y%m%d%H") for k in keys]
    return W, times, filled
