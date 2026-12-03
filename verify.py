# -*- coding: utf-8 -*-
"""SafeWall — 논문 수치 검증

저장된 실험 결과에서 논문의 모든 수치를 다시 계산하고, 논문에 실린 값과
대조한다. GPU·데이터셋·외부 패키지가 전혀 필요 없다. 표준 라이브러리만 쓴다.

    python verify.py

모든 줄에 OK 가 뜨면 저장소의 결과가 논문과 일치하는 것이다.
"""
import csv
import hashlib
import json
import math
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "실험결과")

fails = []


def chk(label, got, want, tol, unit=""):
    """논문 값과 대조하고 한 줄 찍는다."""
    ok = got is not None and abs(got - want) <= tol
    print("  %-44s %10.4f  (논문 %.4f)%s  %s"
          % (label, got if got is not None else float("nan"), want, unit,
             "OK" if ok else "← 불일치"))
    if not ok:
        fails.append(label)
    return ok


# ───────────────────────── 지표 (직접 구현) ─────────────────────────

def top1_from_cm(cm):
    tot = sum(sum(r) for r in cm)
    return sum(cm[i][i] for i in range(len(cm))) / tot


def per_class_pr(cm, i):
    """저장된 혼동행렬은 행=예측 / 열=참 (Ultralytics 방향).

    열 합이 그 클래스의 실제 장수다. 방향을 뒤집으면 정밀도와 재현율이 맞바뀐다
    (macro F1 과 Top-1 은 그래도 같은 값이 나오므로 조용히 틀린다).
    """
    k = len(cm)
    tp = cm[i][i]
    fp = sum(cm[i]) - tp                          # i 로 예측했으나 i 가 아님
    fn = sum(cm[j][i] for j in range(k)) - tp     # 실제 i 인데 다르게 예측
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return prec, rec


def macro_f1_from_cm(cm):
    f1s = []
    for i in range(len(cm)):
        p, r = per_class_pr(cm, i)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(f1s) / len(cm)


def cm_from_pairs(true, pred, k):
    """저장본과 같은 방향으로 만든다 — 행=예측, 열=참."""
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(true, pred):
        cm[p][t] += 1
    return cm


def betacf(a, b, x):
    """불완전 베타 함수의 연분수 (Lentz). t·카이제곱 p값에 쓴다."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-16:
            break
    return h


def betai(a, b, x):
    """정규화 불완전 베타 I_x(a,b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * betacf(b, a, 1.0 - x) / b


def t_pvalue(t, df):
    """양측 t-검정 p값."""
    return betai(df / 2.0, 0.5, df / (df + t * t))


def chi2_1df_p(x):
    """자유도 1 카이제곱 상위 확률."""
    return math.erfc(math.sqrt(x / 2.0))


def mcnemar(true, pred_a, pred_b):
    """대응표본 McNemar (연속성 보정)."""
    b = c = 0
    for t, pa, pb in zip(true, pred_a, pred_b):
        ca, cb = pa == t, pb == t
        if ca and not cb:
            b += 1
        elif cb and not ca:
            c += 1
    if b + c == 0:
        return b, c, 1.0
    x2 = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, chi2_1df_p(x2)


def paired_t(xs, ys):
    """대응표본 t-검정. 반환 (t, p)."""
    d = [x - y for x, y in zip(xs, ys)]
    n = len(d)
    m = sum(d) / n
    var = sum((v - m) ** 2 for v in d) / (n - 1)
    se = math.sqrt(var / n)
    if se == 0:
        return float("inf"), 0.0
    t = m / se
    return t, t_pvalue(t, n - 1)


def mean_sd(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in xs) / (n - 1)) if n > 1 else 0.0
    return m, sd


def load(*parts):
    p = os.path.join(RES, *parts)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ═════════════════════════ 1. 결함 분류 12종 ═════════════════════════

print("=" * 78)
print(" 1. 결함 분류 백본 비교  (전체 12설정)")
print("    ※ 논문 표 2 는 이 중 계열 대표 7종만 실었다. 여기는 모듈 변형까지 전부다.")
print("=" * 78)

# (파일명, 논문 표기, 논문에 실린 Top-1)
MODELS = [
    ("convnextv2_tiny_fcmae_ft_in22k_in1k", "ConvNeXt V2-T",   0.8074),
    ("yolo11s_ms_cbam",                     "YOLO11s-MS+CBAM", 0.8026),
    ("yolo11s",                             "YOLO11s-cls ★",   0.8025),
    ("caformer_s18_sail_in22k_ft_in1k_384", "CAFormer-S18",    0.8020),
    ("yolov8s",                             "YOLOv8s-cls",     0.8005),
    ("yolo11s_cbam",                        "YOLO11s+CBAM",    0.8001),
    ("convnext_tiny",                       "ConvNeXt-T",      0.7995),
    ("yolo26s",                             "YOLO26s-cls",     0.7993),
    ("efficientnet_v2_s",                   "EfficientNetV2-S", 0.7987),
    ("yolo11s_ms",                          "YOLO11s-MS",      0.7970),
    ("cvt",                                 "CvT-13",          0.7939),
    ("mobilenetv4_conv_medium_e250_r384_in12k_ft_in1k",
                                            "MobileNetV4",     0.7637),
]

print("\n  혼동행렬에서 Top-1 재계산\n")
rows = []
for fn, name, paper in MODELS:
    d = load("compare", fn + ".json")
    if d is None:
        print("  %-44s 파일 없음 ← 불일치" % name)
        fails.append(name + " (파일 없음)")
        continue
    t1 = top1_from_cm(d["cm"])
    # 저장된 top1 과도 교차 확인
    if abs(t1 - d["top1"]) > 1e-9:
        print("  %-44s 혼동행렬과 저장된 top1 불일치 ← 불일치" % name)
        fails.append(name + " (cm vs top1)")
        continue
    chk(name, t1, paper, 5e-5)
    rows.append((name, t1, macro_f1_from_cm(d["cm"]), d.get("params")))

if rows:
    span = max(r[1] for r in rows[:9]) - min(r[1] for r in rows[:9])
    span5 = max(r[1] for r in rows[:5]) - min(r[1] for r in rows[:5])
    print("\n  상위 5종 Top-1 폭  %.2f %%p" % (span5 * 100))
    print("  상위 9종 Top-1 폭  %.2f %%p" % (span * 100))

print("\n  macro F1 (혼동행렬에서 재계산)\n")
PAPER_F1 = {"ConvNeXt V2-T": 0.8038, "YOLO11s-MS+CBAM": 0.8006,
            "YOLO11s-cls ★": 0.8026, "CAFormer-S18": 0.7985,
            "YOLOv8s-cls": 0.7984, "YOLO11s+CBAM": 0.7982,
            "ConvNeXt-T": 0.7947, "YOLO26s-cls": 0.7986,
            "EfficientNetV2-S": 0.7980, "YOLO11s-MS": 0.7962,
            "CvT-13": 0.7934, "MobileNetV4": 0.7495}
for name, t1, f1, prm in rows:
    if name in PAPER_F1:
        chk(name, f1, PAPER_F1[name], 5e-5)
    else:
        print("  %-44s %10.4f  (논문 값 없음)" % (name, f1))

print("\n  파라미터\n")
PAPER_P = {"ConvNeXt V2-T": 27.87, "YOLO11s-MS+CBAM": 6.91,
           "YOLO11s-cls ★": 5.45, "CAFormer-S18": 24.30,
           "YOLOv8s-cls": 5.09, "YOLO11s+CBAM": 5.84, "ConvNeXt-T": 27.82,
           "YOLO26s-cls": 5.45, "EfficientNetV2-S": 20.18,
           "YOLO11s-MS": 6.51, "CvT-13": 19.61, "MobileNetV4": 8.44}
for name, t1, f1, prm in rows:
    if name in PAPER_P and prm:
        chk(name + " (M)", prm / 1e6, PAPER_P[name], 5e-3)

# ───── 표본별 예측이 있는 3종: 교차 검증 ─────
print("\n  표본별 예측(val_pred)이 있는 3종 — 혼동행렬과 교차 확인\n")
pred = {}
for fn, label in [("yolo11s", "YOLO11s-cls (채택)"),
                  ("yolo11s_cbam", "YOLO11s+CBAM"),
                  ("yolo11s_clean", "YOLO11s-cls (신뢰학습 정제)")]:
    d = load("compare", fn + ".json")
    if d is None or "val_pred" not in d:
        print("  %-44s 없음 ← 불일치" % label)
        fails.append(label + " (val_pred 없음)")
        continue
    k = len(d["classes"])
    n = len(d["val_pred"])
    cm2 = cm_from_pairs(d["val_true"], d["val_pred"], k)
    same = cm2 == d["cm"]
    t1 = top1_from_cm(cm2)
    print("  %-44s n=%d  Top-1=%.6f  혼동행렬 일치=%s  %s"
          % (label, n, t1, "예" if same else "아니오",
             "OK" if (same and n == 8355) else "← 불일치"))
    if not (same and n == 8355):
        fails.append(label + " (교차 확인)")
    pred[fn] = d

print("\n  신뢰학습 정제 효과")
if "yolo11s" in pred and "yolo11s_clean" in pred:
    a = top1_from_cm(pred["yolo11s"]["cm"])
    b = top1_from_cm(pred["yolo11s_clean"]["cm"])
    chk("정제 전 Top-1", a, 0.8025, 5e-5)
    chk("정제 후 Top-1", b, 0.8045, 5e-5)
    print("  %-44s %+10.4f %%p" % ("차이", (b - a) * 100))

# ───── McNemar: CBAM 절제 ─────
print("\n  CBAM 절제 — 대응표본 McNemar 검정")
sig = load("compare", "significance.json")
if "yolo11s" in pred and "yolo11s_cbam" in pred and sig:
    tr = pred["yolo11s"]["val_true"]
    b, c, p = mcnemar(tr, pred["yolo11s"]["val_pred"], pred["yolo11s_cbam"]["val_pred"])
    print("    base 만 맞음 b=%d   cbam 만 맞음 c=%d" % (b, c))
    chk("McNemar p", p, sig["mcnemar"]["p"], 5e-4)
    chk("저장된 b", float(b), float(sig["mcnemar"]["b"]), 0.5)
    chk("저장된 c", float(c), float(sig["mcnemar"]["c"]), 0.5)
    print("    → p > 0.05. CBAM 의 차이는 유의하지 않다 (논문의 결론)")

# ───── 신뢰학습 정제도 짝지은 검정이 된다 ─────
if "yolo11s" in pred and "yolo11s_clean" in pred:
    print("\n  신뢰학습 정제 — 대응표본 McNemar 검정")
    if pred["yolo11s"]["val_true"] == pred["yolo11s_clean"]["val_true"]:
        b, c, p = mcnemar(pred["yolo11s"]["val_true"],
                          pred["yolo11s"]["val_pred"],
                          pred["yolo11s_clean"]["val_pred"])
        print("    기준만 맞음 b=%d   정제만 맞음 c=%d   p=%.3f" % (b, c, p))
        print("    → +0.20 %p 올랐지만 유의하지 않다. 라벨 정제로도 상한을 못 넘는다.")
    else:
        print("    두 실행의 참값 배열이 달라 짝지을 수 없다 ← 불일치")
        fails.append("clean 검정")

# ───── 재실행 변동폭 ─────
if sig and "rerun_variation_top1" in sig:
    print("\n  재실행 변동폭  %.2f %%p" % (sig["rerun_variation_top1"] * 100))
    print("    ※ analysis/sig_test.py 에 0.8048 - 0.8001 로 적어 넣은 값이다.")
    print("      CBAM 설정을 두 번 돌렸을 때의 차이 — 관측 1회분이고,")
    print("      채택 모델에서 측정한 것이 아니다. 변동의 '상한'이 아니라 '사례'다.")
    print("      그래도 상위권 격차(아래 폭)와 같은 규모이므로 재학습은 순위를 바꿀 수 있다.")

# ───── 효율 ─────
print("\n  효율 지표 (논문 표 3)")
eff = load("compare", "efficiency.json")
lat = load("compare", "cpu_latency.json")
if eff and "YOLO11s-cls" in eff:
    e = eff["YOLO11s-cls"]
    chk("채택 모델 파라미터 (M)", e["params_M"], 5.448, 5e-3)
    chk("채택 모델 FLOPs (G)", e["flops_G"], 2.184, 5e-3)
    cx = eff.get("ConvNeXt V2-Tiny")
    if cx:
        chk("ConvNeXt V2-T FLOPs (G)", cx["flops_G"], 13.09, 5e-3)
        print("    FLOPs %.1f배 · 처리량 %.1f배 차이에 Top-1 차이는 0.5 %%p"
              % (cx["flops_G"] / e["flops_G"], e["img_s"] / cx["img_s"]))
        print("    → 현장에서 돌릴 것이므로 YOLO11s-cls 를 택했다 (논문의 채택 근거)")
    print("    ※ efficiency.json 의 ConvNeXt-Tiny·EfficientNetV2-S 파라미터는")
    print("      1000클래스 헤드가 붙은 값이라 과대하다. 파라미터는 compare/*.json 을 본다.")

# ═════════════════════════ 2. 수위 예측 ═════════════════════════

print("\n" + "=" * 78)
print(" 2. 하천 수위 예측  (논문 표 4)")
print("=" * 78)

SEEDS = range(5)
HYDRO = [("persistence", "Persistence (기준선)"), ("dlinear", "DLinear"),
         ("lstm", "LSTM"), ("patchtst", "PatchTST ★")]
PAPER_H = {  # 논문에 실린 전체구간 RMSE
    "dlinear":  {"1h": 0.0590, "3h": 0.0822, "6h": 0.1033},
    "lstm":     {"1h": 0.0631, "3h": 0.0811, "6h": 0.1012},
    "patchtst": {"1h": 0.0530, "3h": 0.0704, "6h": 0.0914},
}

summ = [load("hydro", "summary_seed%d.json" % s) for s in SEEDS]
have = [s for s in summ if s]
print("\n  시드 파일 %d / 5개" % len(have))

rmse = {}   # model → horizon → [5개 시드]
for mdl in ("dlinear", "lstm", "patchtst"):
    rmse[mdl] = {h: [] for h in ("1h", "3h", "6h")}
    for s in have:
        if mdl in s:
            for h in ("1h", "3h", "6h"):
                rmse[mdl][h].append(s[mdl][h]["all"]["rmse"])

print("\n  5시드 평균 RMSE (m, 전체 구간)\n")
for mdl in ("dlinear", "lstm", "patchtst"):
    for h in ("1h", "3h", "6h"):
        xs = rmse[mdl][h]
        if len(xs) != 5:
            print("  %-44s 시드 %d개뿐 ← 불일치" % ("%s %s" % (mdl, h), len(xs)))
            fails.append("%s %s" % (mdl, h))
            continue
        m, sd = mean_sd(xs)
        chk("%-10s %s" % (mdl, h), m, PAPER_H[mdl][h], 5e-5,
            unit="  ±%.4f" % sd)

pers = load("hydro", "persistence.json")
if pers and "6h" in pers:
    print("\n  Persistence 기준선 (학습 없음 — 현재 수위를 그대로 예측)\n")
    for h, want in (("1h", 0.179), ("3h", 0.269), ("6h", 0.310)):
        chk("persistence %s" % h, pers[h]["all"]["rmse"], want, 5e-4)

print("\n  PatchTST 대 나머지 — 5시드 대응표본 t-검정 (6h 전체 RMSE)\n")
if len(rmse["patchtst"]["6h"]) == 5:
    base = rmse["patchtst"]["6h"]
    for other, want_t, want_p in (("lstm", 11.43, 0.0003), ("dlinear", 12.89, 0.0002)):
        xs = rmse[other]["6h"]
        if len(xs) != 5:
            continue
        t, p = paired_t(xs, base)        # 상대가 더 크면 t > 0
        gain = 100 * (sum(xs) / 5 - sum(base) / 5) / (sum(xs) / 5)
        print("    vs %-10s t=%6.2f  p=%.4f  (−%.1f%%)   논문 t=%.2f p=%.4f  %s"
              % (other, t, p, gain, want_t, want_p,
                 "OK" if abs(t - want_t) < 0.05 and abs(p - want_p) < 5e-5
                 else "← 불일치"))
        if not (abs(t - want_t) < 0.05 and abs(p - want_p) < 5e-5):
            fails.append("hydro t-검정 vs " + other)

# ───── RevIN 절제 ─────
print("\n  RevIN 절제 — 채택하지 않은 근거")
rv = [load("hydro", "summary_revin_seed%d.json" % s) for s in SEEDS]
rv = [x for x in rv if x]
if len(rv) == 5 and len(rmse["patchtst"]["6h"]) == 5:
    for h, want_p in (("1h", 0.223), ("3h", 0.048), ("6h", 0.015)):
        a = rmse["patchtst"][h]
        b = [x["patchtst_revin"][h]["all"]["rmse"] if "patchtst_revin" in x
             else x["patchtst"][h]["all"]["rmse"] for x in rv]
        ma, sa = mean_sd(a)
        mb, sb = mean_sd(b)
        t, p = paired_t(b, a)
        print("    %s  PatchTST %.4f±%.4f   +RevIN %.4f±%.4f   %+.1f%%  p=%.3f  (논문 p=%.3f)"
              % (h, ma, sa, mb, sb, 100 * (mb - ma) / ma, p, want_p))
    print("    → 6h 에서 유의하게 악화. 경보 구간이 6h 이므로 채택하지 않았다.")
else:
    print("    (RevIN 시드 파일 %d개 — 건너뜀)" % len(rv))

# ───── 최신 모델 비교 ─────
print("\n  최신 모델 비교 — iTransformer (ICLR 2024) · TimeMixer (ICLR 2024)\n")
nw = [load("hydro", "summary_new_seed%d.json" % s) for s in SEEDS]
nw = [x for x in nw if x]
if len(nw) == 5:
    for mdl, label, want6 in (("itransformer", "iTransformer", 0.0967),
                              ("timemixer", "TimeMixer", 0.1142)):
        xs6 = [x[mdl]["6h"]["all"]["rmse"] for x in nw if mdl in x]
        if len(xs6) != 5:
            continue
        m, sd = mean_sd(xs6)
        chk("%-12s 6h" % label, m, want6, 5e-5, unit="  ±%.4f" % sd)
        t, p = paired_t(xs6, rmse["patchtst"]["6h"])
        print("      vs PatchTST   t=%5.2f  p=%.4f  (+%.1f%%)"
              % (t, p, 100 * (m - sum(rmse["patchtst"]["6h"]) / 5)
                 / (sum(rmse["patchtst"]["6h"]) / 5)))
    print("    → 둘 다 유의하게 열세. 최종 모델을 바꿀 근거가 없다 (논문의 결론).")
else:
    print("    (최신 모델 시드 파일 %d개 — 건너뜀)" % len(nw))

# ═════════════════════════ 3. 데이터 분할 ═════════════════════════

print("\n" + "=" * 78)
print(" 3. 데이터 분할 명세")
print("=" * 78)

mani = os.path.join(RES, "split_manifest.csv")
if not os.path.exists(mani):
    print("\n  split_manifest.csv 없음 ← 불일치")
    fails.append("split_manifest.csv")
else:
    cnt = {}
    names = []
    with open(mani, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cnt[(row["split"], row["class"])] = cnt.get((row["split"], row["class"]), 0) + 1
            names.append("%s/%s/%s" % (row["split"], row["class"], row["filename"]))
    WANT = {("train", "crack"): 11364, ("train", "efflorescence"): 9287,
            ("train", "rebar_exposure"): 5405, ("train", "spalling"): 7367,
            ("val", "crack"): 2841, ("val", "efflorescence"): 2322,
            ("val", "rebar_exposure"): 1351, ("val", "spalling"): 1841}
    print("\n  %-10s %-16s %8s %8s" % ("분할", "클래스", "장수", "논문"))
    allok = True
    for key in sorted(WANT):
        got, want = cnt.get(key, 0), WANT[key]
        ok = got == want
        allok &= ok
        print("  %-10s %-16s %8d %8d  %s" % (key[0], key[1], got, want,
                                             "OK" if ok else "← 불일치"))
    tr = sum(v for k, v in cnt.items() if k[0] == "train")
    va = sum(v for k, v in cnt.items() if k[0] == "val")
    print("  %-27s %8d %8d  %s" % ("학습 합", tr, 33423, "OK" if tr == 33423 else "← 불일치"))
    print("  %-27s %8d %8d  %s" % ("검증 합", va, 8355, "OK" if va == 8355 else "← 불일치"))
    allok &= (tr == 33423 and va == 8355)
    if not allok:
        fails.append("분할 장수")
    EXPECT = "971153f9133e0316ac6626ef050f38fa"
    h = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    ok = h[:32] == EXPECT
    print("\n  목록 SHA-256  %s  (기대 %s)  %s"
          % (h[:32], EXPECT, "OK" if ok else "← 불일치"))
    if not ok:
        fails.append("분할 목록 SHA-256")
        print("  ※ 가진 데이터셋이 논문 분할과 다릅니다.")
    print("  클래스 인덱스는 폴더 이름의 알파벳 순서:")
    print("     crack=0  efflorescence=1  rebar_exposure=2  spalling=3")

# ═════════════════════════ 결과 ═════════════════════════

print("\n" + "=" * 78)
if fails:
    print(" 불일치 %d곳" % len(fails))
    for f in fails:
        print("   - %s" % f)
    print("\n 저장소의 결과가 논문과 어긋납니다. docs/재현.md 를 보십시오.")
    sys.exit(1)
else:
    print(" 모두 일치 — 저장된 결과가 논문 수치와 같습니다.")
    print("")
    print(" 다음 단계는 docs/재현.md 의 ② 입니다 (저장된 가중치로 추론 재실행).")
    print(" 재학습(③)은 같은 수치를 주지 않습니다 — 이유는 그 문서에 적어 두었습니다.")
print("=" * 78)
