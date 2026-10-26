# -*- coding: utf-8 -*-
"""위험 판정 — 구조 취약성 + 외력(수위) → 종합 등급.

재난 위험 = 취약성과 위해의 조합이라는 관점을 3×3 매트릭스로 구현한다.
두 축을 곱하지 않고 등급의 합을 최고 등급에서 포화시킨다 — 곱셈은
한 축이 0이면 결과가 0이 되어 결함 없는 시설물의 침수 위험과
평상 수위에서 진행 중인 열화가 모두 무시되기 때문이다.
결함 진단은 수동 촬영이라 시점이 오래되면 한 단계 보수적으로 본다.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

CLASSES = ["crack", "spalling", "efflorescence", "rebar_exposure"]
KO = {"crack": "균열", "spalling": "박리", "efflorescence": "백태누수", "rebar_exposure": "철근노출"}

# 취약성 등급
VUL_NONE, VUL_MINOR, VUL_SEVERE = 0, 1, 2
VUL_LABEL = {0: "없음", 1: "경미", 2: "심각"}   # 시설물안전법 안전등급 A·B / C / D·E 에 대응
# 외력 등급
HAZ_NORMAL, HAZ_RISING, HAZ_OVER = 0, 1, 2
HAZ_LABEL = {0: "평상", 1: "관심수위 도달", 2: "주의보수위 초과"}   # 한강홍수통제소 기준수위 용어
# 종합 등급 — 「재난 및 안전관리 기본법」 제38조 제2항
GRADE_LABEL = {0: "관심", 1: "주의", 2: "경계", 3: "심각"}   # 재난안전법 제38조 제2항 위기경보 4단계

# 3×3 매트릭스 [취약성][외력]
MATRIX = [
    [0, 1, 2],   # 결함 없음
    [1, 2, 3],   # 결함 경미
    [2, 3, 3],   # 결함 심각
]

# 판정 기준 — 운영하면서 조정. 주의 수위는 홍수통제소 기준으로 교체할 것.
CONF_TH = 0.50          # 결함 '있음' 판정 신뢰도
MULTI_TH = 0.30         # 복수 결함 집계 신뢰도
STALE_DAYS = 7          # 진단 신선도 한계
RISE_TH_M = 0.30        # '상승' 판정: 6h 예측 − 현재
# 행주대교(1019630) 공식 기준수위 — 한강홍수통제소 관측소 제원 (attwl / wrnwl / almwl / srswl)
ATTN_LEVEL_M = 4.5      # 관심
WARN_LEVEL_M = 7.2      # 주의보
ALARM_LEVEL_M = 9.0     # 경보
SEVERE_LEVEL_M = 10.9   # 심각

ACTIONS = {
    0: [("상시", "정기 점검 주기 유지")],
    1: [("이번 주", "육안 점검 권고 — 신규 결함·변화 여부 확인"),
        ("수위 상승 시", "재촬영 후 재판정")],
    2: [("24시간 내", "현장 확인 — 배수구 막힘, 기울기, 신규 균열"),
        ("수위 정점 전", "2시간 간격 재촬영"),
        ("대응 준비", "통제 인원·장비 대기")],
    3: [("즉시", "보도·차도 통행 통제, 전면 5 m 이내 접근 금지"),
        ("1시간 내", "현장 육안 확인 — 배면 배수, 기울기 변화"),
        ("6시간 내", "수위 정점 통과까지 2시간 간격 재촬영"),
        ("수위 하강 후", "정밀 안전진단 의뢰, 철근 노출부 단면 손실률 측정")],
}


@dataclass
class Diagnosis:
    """결함 진단 결과 한 건."""
    probs: dict                         # {class: prob}
    at: datetime
    top: str = field(init=False)
    def __post_init__(self):
        self.top = max(self.probs, key=self.probs.get)


@dataclass
class WaterForecast:
    current: float
    h1: float
    h3: float
    h6: float
    at: datetime


def vulnerability(d: Diagnosis, now: datetime):
    """진단 → (등급, 근거 문장, 신선도 보정 여부)"""
    if d is None:
        return VUL_MINOR, "진단 기록 없음 — 경미로 가정", True
    p = d.probs
    present = [c for c in CLASSES if p.get(c, 0) >= CONF_TH]
    multi = [c for c in CLASSES if p.get(c, 0) >= MULTI_TH]
    if any(c in present for c in ("spalling", "rebar_exposure")) or len(multi) >= 3:
        lv = VUL_SEVERE
    elif present:
        lv = VUL_MINOR
    else:
        lv = VUL_NONE
    names = " + ".join(KO[c] for c in present) if present else "확인된 결함 없음"
    why = "%s (신뢰도 %.2f)" % (names, p.get(d.top, 0))
    stale = (now - d.at) > timedelta(days=STALE_DAYS)
    if stale and lv < VUL_SEVERE:
        lv += 1
        why += " · 진단 %d일 경과로 한 단계 보수적 판정" % (now - d.at).days
    return lv, why, stale


def hazard(w: WaterForecast):
    """수위 예측 → (등급, 근거 문장)"""
    if w is None:
        return HAZ_RISING, "수위 자료 없음 — 상승으로 가정"
    peak = max(w.h1, w.h3, w.h6)
    if peak >= WARN_LEVEL_M:
        return HAZ_OVER, "현재 %.2f m → 최대 %.2f m 예측, 주의보 수위 %.1f m 초과" % (w.current, peak, WARN_LEVEL_M)
    if peak >= ATTN_LEVEL_M:
        return HAZ_RISING, "현재 %.2f m → 최대 %.2f m 예측, 관심 수위 %.1f m 도달" % (w.current, peak, ATTN_LEVEL_M)
    if peak - w.current >= RISE_TH_M:
        return HAZ_RISING, "현재 %.2f m → 6시간 뒤 %.2f m, %.2f m 상승 예측" % (w.current, w.h6, w.h6 - w.current)
    return HAZ_NORMAL, "현재 %.2f m, 관심 수위 %.1f m 미만" % (w.current, ATTN_LEVEL_M)


def assess(d: Diagnosis, w: WaterForecast, now: datetime = None):
    """종합 판정. 화면에 그대로 뿌릴 수 있는 dict 를 돌려준다."""
    now = now or datetime.now()
    v, v_why, stale = vulnerability(d, now)
    h, h_why = hazard(w)
    g = MATRIX[v][h]
    return {
        "grade": g, "grade_label": GRADE_LABEL[g],
        "vulnerability": v, "vulnerability_label": VUL_LABEL[v], "vulnerability_why": v_why,
        "hazard": h, "hazard_label": HAZ_LABEL[h], "hazard_why": h_why,
        "stale": stale,
        "actions": [{"when": a, "what": b} for a, b in ACTIONS[g]],
        "matrix": MATRIX, "cell": [v, h],
    }


def reinspection_priority(sites, now: datetime = None):
    """수위 상승 시 어느 시설물부터 재촬영할지.

    위험 순위가 아니라 불확실성 순위다. 오늘 찍은 '심각'은 상태가 이미
    최신이라 다시 찍어도 새로 알 것이 없고, 한 번도 안 찍은 시설물은
    심각일 수도 있는데 아무도 모른다. 그래서 경과일이 주 기준이고
    취약성은 경과일이 같을 때 순서를 가른다.
    """
    now = now or datetime.now()
    rows = []
    for s in sites:                       # s: {"name", "diagnosis": Diagnosis|None}
        d = s.get("diagnosis")
        v, _, stale = vulnerability(d, now)
        age = (now - d.at).days if d else 999
        score = min(age, 30) + v * 10     # 경과일이 주 기준, 취약성은 동률 분리
        rows.append({"name": s["name"], "vulnerability_label": VUL_LABEL[v], "age_days": age,
                     "stale": stale, "score": score})
    rows.sort(key=lambda r: -r["score"])
    return rows
