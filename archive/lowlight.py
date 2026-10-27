# -*- coding: utf-8 -*-
"""주간 옹벽 이미지를 저조도로 물리 기반 열화시킨다.

왜 단순히 어둡게 하면 안 되는가
  저조도가 어려운 진짜 이유는 '어둡다'가 아니라 '광자가 적어 신호대잡음비가 낮다'는 것이다.
  밝기만 곱하면 노이즈까지 같이 줄어들어 실제 야간보다 훨씬 쉬운 이미지가 된다.
  균열은 폭 3~6px 의 미세한 명암 차이라 SNR 저하에 특히 취약하다.

파이프라인 (저조도 복원 문헌의 표준 역방향 모델)
  1. sRGB -> 선형 (감마 해제)      실제 광량 공간으로 되돌린다
  2. 노출 비율 r 을 곱한다          셔터를 덜 열었을 때
  3. 샷 노이즈(포아송)              광자 수가 줄면 상대 잡음이 sqrt 로 커진다
  4. 리드 노이즈(가우시안)          센서 전자회로 잡음. 광량과 무관하게 일정
  5. 선형 -> sRGB (감마 재적용)

  r 만 바꾸면 조도 단계가 만들어지고, 라벨은 그대로 쓸 수 있다.
  같은 이미지에 조도만 변수이므로 조도 효과를 교란 없이 분리할 수 있다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

GAMMA = 2.2


def degrade(img: np.ndarray, ratio: float, read_sigma: float = 3.0,
            full_well: float = 2000.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """이미지를 노출 비율 ratio 로 저조도화한다.

    ratio=1.0 이면 원본, 0.2 면 노출을 1/5 로 줄인 것에 해당한다.
    full_well 은 포화 광자 수. 작을수록 샷 노이즈가 두드러진다.
    read_sigma 는 8bit 스케일 기준 리드 노이즈 표준편차.
    """
    if rng is None:
        rng = np.random.default_rng()
    if ratio >= 1.0:
        return img.copy()

    lin = (img.astype(np.float32) / 255.0) ** GAMMA      # sRGB -> 선형
    lin *= ratio                                          # 노출 감소

    photons = rng.poisson(lin * full_well).astype(np.float32) / full_well   # 샷 노이즈
    photons += rng.normal(0.0, read_sigma / 255.0, photons.shape).astype(np.float32)  # 리드 노이즈

    out = np.clip(photons, 0.0, 1.0) ** (1.0 / GAMMA)     # 선형 -> sRGB
    return (out * 255.0).astype(np.uint8)


def stats(img: np.ndarray) -> dict:
    """실제 야간 촬영본과 대조하기 위한 기술 통계."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 국소 표준편차의 중앙값을 노이즈 지표로 쓴다(평탄 영역이 많을수록 잡음에 민감)
    blur = cv2.GaussianBlur(g, (0, 0), 2.0)
    noise = float(np.median(np.abs(g - blur)))
    return {
        "평균밝기": float(g.mean()),
        "대비(표준편차)": float(g.std()),
        "노이즈": noise,
        "암부비율": float((g < 40).mean() * 100),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="저조도 합성")
    ap.add_argument("--src", required=True, help="원본 이미지 디렉터리")
    ap.add_argument("--dst", help="출력 디렉터리. 생략하면 통계만 출력")
    ap.add_argument("--ratio", type=float, default=0.4)
    ap.add_argument("--read-sigma", type=float, default=3.0)
    ap.add_argument("--full-well", type=float, default=2000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    files = sorted(Path(args.src).glob("*.jpg"))
    if args.limit:
        files = files[: args.limit]
    rng = np.random.default_rng(args.seed)

    if args.dst:
        out = Path(args.dst)
        out.mkdir(parents=True, exist_ok=True)

    acc = []
    for i, p in enumerate(files, 1):
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        low = degrade(img, args.ratio, args.read_sigma, args.full_well, rng)
        acc.append(stats(low))
        if args.dst:
            cv2.imencode(".jpg", low, [cv2.IMWRITE_JPEG_QUALITY, 95])[1] \
               .tofile(str(out / p.name))
        if i % 1000 == 0:
            print(f"  {i:,} / {len(files):,}")

    if acc:
        keys = acc[0].keys()
        print(f"\n노출비율 {args.ratio}  ({len(acc):,}장)")
        for k in keys:
            print(f"  {k:<14} {np.mean([a[k] for a in acc]):8.2f}")


if __name__ == "__main__":
    main()
