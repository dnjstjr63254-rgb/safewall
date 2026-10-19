# -*- coding: utf-8 -*-
"""원본 | 정답 | 예측 을 나란히 붙여 육안 검수용 그림을 만든다.

선행연구(Sci Rep 2025)가 수직/경사/복잡 세 유형으로 정성 비교한 형식을 따르되,
균열 주축 각도로 유형을 자동 분류해 표본을 고른다.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def _load_font(size: int = 26):
    """OpenCV 는 한글을 못 그리므로 PIL 용 한글 폰트를 찾는다."""
    for c in ('C:/Windows/Fonts/malgun.ttf', 'C:/Windows/Fonts/NanumGothic.ttf',
              'C:/Windows/Fonts/gulim.ttc'):
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default()


_FONT = _load_font()

GT_COLOR   = (80, 200, 80)     # 초록 = 정답
PRED_COLOR = (60, 76, 231)     # 빨강 = 예측


def load_gt(p: Path, S: int, cid: int = 0):
    m = np.zeros((S, S), np.uint8)
    polys = []
    for line in p.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) < 7 or int(f[0]) != cid:
            continue
        q = (np.asarray(f[1:], float).reshape(-1, 2) * S).astype(np.int32)
        cv2.fillPoly(m, [q], 1); polys.append(q)
    return m.astype(bool), polys


def orientation(polys) -> str:
    """모든 균열 정점의 주축 각도로 유형을 분류한다."""
    if not polys:
        return "none"
    pts = np.vstack(polys).astype(float)
    c = pts - pts.mean(0)
    m20, m02, m11 = (c[:, 0] ** 2).sum(), (c[:, 1] ** 2).sum(), (c[:, 0] * c[:, 1]).sum()
    deg = abs(np.degrees(0.5 * np.arctan2(2 * m11, m20 - m02)))
    deg = deg if deg <= 90 else 180 - deg
    if len(polys) >= 8:
        return "복잡(다수 교차)"
    return "수평" if deg < 30 else ("경사" if deg < 60 else "수직")


def panel(img, mask, title, color, alpha=0.45):
    out = img.copy()
    fill = img.copy()
    fill[mask] = color
    out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 46), (25, 25, 25), -1)
    pil = Image.fromarray(out[:, :, ::-1])
    ImageDraw.Draw(pil).text((14, 10), title, font=_FONT, fill=(245, 245, 245))
    return np.array(pil)[:, :, ::-1].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/seg_crack_tiles/weights/best.pt")
    ap.add_argument("--data", default="dataset_tiles_crack")
    ap.add_argument("--out", default="preview_pred")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--scan", type=int, default=700)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    root = Path(args.data)
    files = sorted((root / "images" / "val").glob("*.jpg"))[: args.scan]
    lbl = root / "labels" / "val"

    # 유형별로 균열이 가장 많은 타일을 하나씩 고른다
    want = ["수직", "경사", "수평", "복잡(다수 교차)"]
    best: dict[str, tuple[int, Path]] = {}
    for p in files:
        g, polys = load_gt(lbl / f"{p.stem}.txt", args.size)
        if not g.any():
            continue
        k = orientation(polys)
        if k in want and len(polys) > best.get(k, (0, None))[0]:
            best[k] = (len(polys), p)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for k in want:
        if k not in best:
            print(f"  {k}: 해당 표본 없음"); continue
        n, p = best[k]
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        g, _ = load_gt(lbl / f"{p.stem}.txt", args.size)

        r = model.predict(str(p), imgsz=args.size, conf=args.conf,
                          device=0, verbose=False, retina_masks=True)[0]
        pr = np.zeros((args.size, args.size), bool)
        ninst = 0
        if r.masks is not None:
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for mm, c in zip(r.masks.data.cpu().numpy(), cls):
                if c != 0:
                    continue
                if mm.shape != (args.size, args.size):
                    mm = cv2.resize(mm.astype(np.uint8), (args.size, args.size),
                                    interpolation=cv2.INTER_NEAREST)
                pr |= mm.astype(bool); ninst += 1

        inter = (pr & g).sum(); union = (pr | g).sum()
        iou = inter / union if union else 0.0
        rec = inter / g.sum() if g.sum() else 0.0

        strip = np.hstack([
            panel(img, np.zeros_like(g), f"원본  [{k}]", (0, 0, 0), 0.0),
            panel(img, g, f"정답  균열 {n}개", GT_COLOR),
            panel(img, pr, f"예측  {ninst}개  IoU {iou:.2f}  Recall {rec:.2f}", PRED_COLOR),
        ])
        dst = out / f"{k.split('(')[0]}_{p.stem}.jpg"
        cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(dst))
        print(f"  {k:<14} 정답 {n:2d}개 / 예측 {ninst:2d}개  IoU {iou:.3f}  Recall {rec:.3f}  -> {dst.name}")


if __name__ == "__main__":
    main()
