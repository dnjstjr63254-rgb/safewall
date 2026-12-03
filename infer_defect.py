# -*- coding: utf-8 -*-
"""SafeWall — 저장된 가중치로 검증셋 추론 재실행 (재현 ② 단계)

배포 분류 모델의 Top-1 을 다시 측정한다. 추론은 결정적이므로 같은 가중치·같은
입력이면 같은 값이 나온다.

    python infer_defect.py --data C:/UROP112_cls2

전처리·배치·클래스 순서를 pipeline/defect/run_compare.py 의 평가부와 똑같이
맞춰 두었다. 이게 어긋나면 수치가 안 맞는다.

※ 논문 표 2 의 0.8025 는 이 경로로 재현할 수 없다 — 그 실험(run_compare.py)은
  가중치를 저장하지 않았다. 자세한 것은 docs/재현.md 참조.
  표 2 는 python verify.py 로 저장된 결과에서 재계산한다.
"""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["crack", "efflorescence", "rebar_exposure", "spalling"]
DEPLOY = os.path.join("실험결과", "cls2_base", "weights", "best.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="데이터셋 경로. 아래에 train/ 과 val/ 이 있어야 한다")
    ap.add_argument("--weights", default=DEPLOY, help="가중치 .pt")
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fp32", action="store_true",
                    help="혼합정밀도를 끈다. GPU 가 달라도 값이 덜 흔들린다")
    ap.add_argument("--device", default=None, help="cuda 또는 cpu (기본: 있으면 cuda)")
    ap.add_argument("--out", default=None, help="결과 JSON 저장 경로")
    ap.add_argument("--limit", type=int, default=0,
                    help="이 장수만 돌린다. 환경 점검용 — 수치는 의미 없다")
    ap.add_argument("--norm", default="auto", choices=["auto", "none", "imagenet"],
                    help="정규화. Ultralytics 체크포인트는 none, "
                         "run_compare.py 계열은 imagenet (기본 auto 가 알아서 고른다)")
    args = ap.parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
    except ImportError as e:
        sys.exit("torch / torchvision 이 필요합니다: %s" % e)

    val_dir = os.path.join(args.data, "val")
    if not os.path.isdir(val_dir):
        sys.exit("검증 폴더가 없습니다: %s" % val_dir)

    wt = args.weights if os.path.isabs(args.weights) else os.path.join(HERE, args.weights)
    if not os.path.exists(wt):
        sys.exit("가중치가 없습니다: %s\n  (별도로 전달받아야 하는 파일입니다 — docs/재현.md)" % wt)

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("장치 %s   가중치 %s" % (dev, os.path.basename(wt)))

    # ── 전처리는 체크포인트를 학습시킨 쪽에 맞춰야 한다 ──
    #
    # 여기가 가장 틀리기 쉬운 곳이다. 두 실험이 서로 다른 정규화를 쓴다.
    #
    #   Ultralytics 분류 (cls2_base, 배포 모델)
    #       Resize(384) → CenterCrop(384) → ToTensor()
    #       정규화 없음 (mean=0, std=1 — 그냥 [0,1] 스케일)
    #
    #   run_compare.py (논문 표 2, torchvision·timm·HF 모델들)
    #       Resize(437) → CenterCrop(384) → ToTensor()
    #       → ImageNet 정규화 (mean .485/.456/.406, std .229/.224/.225)
    #
    # Ultralytics 체크포인트에 ImageNet 정규화를 씌우면 Top-1 이 0.81 → 0.62 로
    # 떨어진다. 조용히 틀리지 않게 --norm 으로 명시하게 해 두었다.
    if args.norm == "auto":
        # 이 스크립트는 체크포인트를 YOLO() 로 읽는다 = Ultralytics 산물이므로
        # 정규화를 하지 않는 쪽이 맞다.
        args.norm = "none"
    if args.norm == "imagenet":
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        resize = int(args.imgsz * 1.14)
    else:
        mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        resize = args.imgsz
    print("전처리  Resize(%d) → CenterCrop(%d)  정규화=%s"
          % (resize, args.imgsz, args.norm))
    va = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(args.imgsz),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    ds = datasets.ImageFolder(val_dir, va)
    if ds.classes != ORDER:
        sys.exit("클래스 순서가 다릅니다.\n  찾은 것 %s\n  있어야 할 것 %s" % (ds.classes, ORDER))
    print("검증 %d장   클래스 %s" % (len(ds), ds.classes))
    if len(ds) != 8355:
        print("  ※ 논문 검증셋은 8,355장입니다. 분할이 다릅니다 —"
              " 실험결과/split_manifest.csv 로 맞추십시오.")
    ld = DataLoader(ds, args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=(dev == "cuda"))

    # ── 모델 ──
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics 가 필요합니다:  pip install ultralytics")
    m = YOLO(wt).model.to(dev).eval()

    k = len(ORDER)
    cm = [[0] * k for _ in range(k)]      # 행=예측, 열=참 (저장본과 같은 방향)
    pred_all, true_all = [], []
    ok = n = 0
    amp = (dev == "cuda" and not args.fp32)

    with torch.no_grad():
        for bi, (x, y) in enumerate(ld):
            x = x.to(dev, non_blocking=True)
            if amp:
                with torch.amp.autocast("cuda"):
                    p = m(x)
            else:
                p = m(x)
            if isinstance(p, (list, tuple)):
                p = p[0]
            p = p.argmax(1).cpu()
            ok += (p == y).sum().item()
            n += len(y)
            pred_all += p.tolist()
            true_all += y.tolist()
            for t, q in zip(y.tolist(), p.tolist()):
                cm[q][t] += 1
            if bi % 50 == 0:
                print("  %5d / %d   누적 Top-1 %.4f" % (n, len(ds), ok / n), flush=True)
            if args.limit and n >= args.limit:
                print("  --limit %d 도달 — 중단 (환경 점검용)" % args.limit)
                break

    top1 = ok / n

    def f1_of(i):
        tp = cm[i][i]
        fp = sum(cm[i]) - tp
        fn = sum(cm[j][i] for j in range(k)) - tp
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        return (2 * P * R / (P + R) if P + R else 0.0), P, R

    print("\n" + "=" * 62)
    print(" Top-1      %.6f   (%d / %d)" % (top1, ok, n))
    f1s = []
    print("\n %-16s %8s %8s %8s %8s" % ("클래스", "F1", "정밀도", "재현율", "실제"))
    for i, c in enumerate(ORDER):
        f1, P, R = f1_of(i)
        f1s.append(f1)
        print(" %-16s %8.4f %8.4f %8.4f %8d"
              % (c, f1, P, R, sum(cm[j][i] for j in range(k))))
    print("\n macro F1   %.6f" % (sum(f1s) / k))

    print("\n 혼동행렬 (행=예측, 열=참)")
    print("        " + "".join("%10s" % c[:9] for c in ORDER))
    for i, c in enumerate(ORDER):
        print(" %-7s" % c[:7] + "".join("%10d" % v for v in cm[i]))

    # ── 배포 모델이면 알려진 값과 대조 ──
    if args.limit:
        print("\n ※ --limit 로 %d장만 돌렸습니다. 이 수치는 비교용이 아닙니다." % n)
        print("   클래스 폴더 순서대로 읽으므로 앞쪽 몇백 장은 전부 crack 입니다 —")
        print("   여기서 나온 Top-1 은 전체 성능과 무관합니다. 환경 점검용일 뿐입니다.")
    elif os.path.normpath(wt).endswith(os.path.normpath(DEPLOY)):
        REC = 0.8146
        d = (top1 - REC) * 100
        print("\n 배포 모델 기록값 %.4f 과의 차이  %+.4f %%p" % (REC, d))
        if abs(d) > 1.0:
            print("\n" + "!" * 62)
            print(" 기록값과 %.1f %%p 벌어졌습니다. 재현이 아니라 설정 문제입니다." % abs(d))
            print(" 거의 항상 전처리 불일치입니다 — 지금 정규화는 '%s' 입니다." % args.norm)
            print(" Ultralytics 체크포인트에 ImageNet 정규화를 씌우면 20 %p 떨어집니다.")
            print(" --norm none 으로 돌려 보십시오. (docs/재현.md 의 전처리 절 참고)")
            print("!" * 62)
        else:
            print(" → 기록값과 일치합니다.")
        print(" ※ 논문 표 2 의 0.8025 는 다른 실험의 값입니다 (docs/재현.md).")
    if amp:
        print("\n ※ 혼합정밀도로 돌렸습니다. GPU 가 다르면 마지막 자리가 흔들립니다.")
        print("   정확히 맞춰야 하면 --fp32 로 다시 돌리십시오.")
    print("=" * 62)

    out = args.out or os.path.join(HERE, "실험결과", "_재현_추론.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"weights": os.path.basename(wt), "data": args.data,
                   "imgsz": args.imgsz, "batch": args.batch, "amp": amp,
                   "device": dev, "n": n, "top1": top1,
                   "macro_f1": sum(f1s) / k, "cm": cm, "classes": ORDER,
                   "cm_orientation": "row=pred, col=true",
                   "val_pred": pred_all, "val_true": true_all},
                  f, ensure_ascii=False)
    print(" 저장: %s" % out)


if __name__ == "__main__":
    main()
