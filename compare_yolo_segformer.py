# -*- coding: utf-8 -*-
"""YOLO 와 SegFormer 를 완전히 같은 자로 비교한다.
   같은 타일 검증셋 · 같은 GT · 같은 이진 마스크 지표 · 같은 이미지 발견율 정의."""
import sys, logging, argparse
from pathlib import Path
import numpy as np, cv2, torch, torch.nn.functional as F

sys.stdout.reconfigure(encoding='utf-8')
logging.getLogger('ultralytics').setLevel(logging.ERROR)
from ultralytics import YOLO
from transformers import SegformerForSemanticSegmentation

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int, default=500)
ap.add_argument('--batch', type=int, default=4)
args = ap.parse_args()

S = 640; dev = 'cuda'
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)
root = Path('dataset_tiles_crack')
files = sorted((root / 'images' / 'val').glob('*.jpg'))[:args.limit]
lbl = root / 'labels' / 'val'

GT = {}
for p in files:
    g = np.zeros((S, S), np.uint8)
    for l in (lbl / f'{p.stem}.txt').read_text(encoding='utf-8').splitlines():
        f = l.split()
        if len(f) < 7 or int(f[0]) != 0:
            continue
        cv2.fillPoly(g, [(np.asarray(f[1:], float).reshape(-1, 2) * S).astype(np.int32)], 1)
    GT[p.stem] = g.astype(bool)

ck = torch.load('runs/segformer_b0/best.pt', map_location='cpu', weights_only=False)
seg = SegformerForSemanticSegmentation.from_pretrained(
    'nvidia/segformer-b0-finetuned-ade-512-512', num_labels=3, ignore_mismatched_sizes=True)
seg.load_state_dict(ck['model']); seg.to(dev).eval()
yolo = YOLO('runs/seg_crack_tiles/weights/best.pt')


def score(pred_fn):
    TP = FP = FN = 0; ih = it = 0
    for i in range(0, len(files), args.batch):
        b = files[i:i + args.batch]
        for p, q in zip(b, pred_fn(b)):
            g = GT[p.stem]
            if not g.any():
                continue
            TP += int((q & g).sum()); FP += int((q & ~g).sum()); FN += int((~q & g).sum())
            it += 1; ih += 1 if q.any() else 0
    P = TP / (TP + FP) if TP + FP else 0
    R = TP / (TP + FN) if TP + FN else 0
    return TP / (TP + FP + FN), (2 * P * R / (P + R) if P + R else 0), P, R, ih / it


def seg_pred(b):
    x = np.stack([((cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                    .astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for p in b])
    with torch.no_grad(), torch.autocast('cuda', torch.float16):
        lg = seg(pixel_values=torch.from_numpy(x).to(dev)).logits
    a = F.interpolate(lg.float(), (S, S), mode='bilinear', align_corners=False).argmax(1).cpu().numpy()
    return [(m == 1) for m in a]


def yolo_pred_factory(conf):
    def f(b):
        rs = yolo.predict([str(p) for p in b], imgsz=S, conf=conf, device=0,
                          verbose=False, retina_masks=True)
        out = []
        for r in rs:
            q = np.zeros((S, S), bool)
            if r.masks is not None:
                cl = r.boxes.cls.cpu().numpy().astype(int)
                for mm, c in zip(r.masks.data.cpu().numpy(), cl):
                    if c != 0:
                        continue
                    if mm.shape != (S, S):
                        mm = cv2.resize(mm.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
                    q |= mm.astype(bool)
            out.append(q)
        return out
    return f


print('YOLO vs SegFormer — 같은 조건 (타일 검증 %d장, crack 이진 마스크)' % len(files))
print()
print('  %-30s %8s %8s %8s %8s %12s' % ('모델', 'IoU', 'F1', 'P', 'R', '이미지발견율'))
print('  ' + '-' * 80)
for tag, fn in (('YOLO11l-Seg (27.6M) conf.25', yolo_pred_factory(0.25)),
                ('YOLO11l-Seg (27.6M) conf.15', yolo_pred_factory(0.15)),
                ('YOLO11l-Seg (27.6M) conf.05', yolo_pred_factory(0.05)),
                ('SegFormer-B0 (3.71M)', seg_pred)):
    I, Fs, P, R, ir = score(fn)
    print('  %-30s %8.3f %8.3f %8.3f %8.3f %11.1f%%' % (tag, I, Fs, P, R, 100 * ir))
