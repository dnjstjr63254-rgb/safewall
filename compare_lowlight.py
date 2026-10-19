# -*- coding: utf-8 -*-
"""저조도 증강 학습의 효과 — 조도별 성능 곡선을 두 모델로 비교한다."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, cv2, torch, torch.nn.functional as F, yaml

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")
from lowlight import degrade
from transformers import SegformerForSemanticSegmentation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load(ckpt, base, nc, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = SegformerForSemanticSegmentation.from_pretrained(base, num_labels=nc,
                                                         ignore_mismatched_sizes=True)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="runs/segformer_b0/best.pt")
    ap.add_argument("--ll-model", default="runs/segformer_b0_lowlight/best.pt")
    ap.add_argument("--tv-model", default="runs/segformer_b0_tversky/best.pt")
    ap.add_argument("--hf", default="nvidia/segformer-b0-finetuned-ade-512-512")
    ap.add_argument("--data", default="dataset_semantic_crack")
    ap.add_argument("--ratios", default="1.0,0.6,0.4,0.2,0.1")
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args()

    root = Path(args.data)
    names = yaml.safe_load((root / "classes.yaml").read_text(encoding="utf-8"))["names"]
    nc = len(names); S = 640; dev = "cuda"
    models = {"기준(Dice)": load(args.base_model, args.hf, nc, dev),
              "Tversky": load(args.tv_model, args.hf, nc, dev),
              "저조도증강": load(args.ll_model, args.hf, nc, dev)}

    files = sorted((root / "images" / "val").glob("*.jpg"))[: args.limit]
    GT = {p.stem: cv2.imread(str(root / "masks" / "val" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
          for p in files}
    ratios = [float(x) for x in args.ratios.split(",")]

    print(f"저조도 강건성 비교 — 검증 {len(files):,}장  (값 = 결함평균 IoU)\n")
    hdr = "  %8s" % "노출" + "".join("%16s" % k for k in models)
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    base_row = {}
    for r in ratios:
        rng = np.random.default_rng(0)
        cms = {k: np.zeros((nc, nc), np.int64) for k in models}
        for i in range(0, len(files), 8):
            b = files[i : i + 8]
            low = []
            for p in b:
                im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
                low.append(degrade(im, r, rng=rng) if r < 1.0 else im)
            x = torch.from_numpy(np.stack(
                [((im[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
                 for im in low])).to(dev)
            for k, m in models.items():
                with torch.no_grad(), torch.autocast("cuda", torch.float16):
                    lg = m(pixel_values=x).logits
                pr = F.interpolate(lg.float(), (S, S), mode="bilinear",
                                   align_corners=False).argmax(1).cpu().numpy()
                for j, p in enumerate(b):
                    np.add.at(cms[k], (GT[p.stem].ravel(), pr[j].ravel()), 1)
        vals = {}
        for k in models:
            cm = cms[k]; inter = np.diag(cm).astype(float)
            union = cm.sum(1) + cm.sum(0) - inter
            vals[k] = np.nanmean(np.where(union > 0, inter / np.maximum(union, 1), np.nan)[1:])
        if r == 1.0:
            base_row = dict(vals)
        line = "  %7.0f%%" % (r * 100)
        for k in models:
            d = 100 * (vals[k] / base_row[k] - 1) if base_row.get(k) else 0
            line += "%10.3f(%+3.0f%%)" % (vals[k], d) if r < 1.0 else "%16.3f" % vals[k]
        print(line)


if __name__ == "__main__":
    main()
