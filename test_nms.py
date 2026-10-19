# -*- coding: utf-8 -*-
"""NMS IoU 임계값이 균열 검출에 미치는 영향.
균열은 서로 교차해 박스가 크게 겹친다(박스 채움률 25% 실측).
NMS 가 겹친 박스를 중복으로 보고 지우면 교차 균열이 통째로 억제된다."""
import sys, logging
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
logging.getLogger('ultralytics').setLevel(logging.ERROR)
from ultralytics import YOLO

files = sorted(Path('dataset_tiles_crack/images/val').glob('*.jpg'))[:300]
lbl = Path('dataset_tiles_crack/labels/val')
GT = {}
for p in files:
    g = np.zeros((640, 640), np.uint8)
    for l in (lbl / f'{p.stem}.txt').read_text(encoding='utf-8').splitlines():
        f = l.split()
        if len(f) < 7 or int(f[0]) != 0:
            continue
        cv2.fillPoly(g, [(np.asarray(f[1:], float).reshape(-1, 2) * 640).astype(np.int32)], 1)
    GT[p.stem] = g.astype(bool)
m = YOLO('runs/seg_crack_tiles/weights/best.pt')


def run(conf, iou):
    TP = FP = FN = 0; ninst = 0
    for i in range(0, len(files), 4):
        b = files[i:i + 4]
        rs = m.predict([str(x) for x in b], imgsz=640, conf=conf, iou=iou, max_det=300,
                       device=0, verbose=False, retina_masks=True)
        for p, r in zip(b, rs):
            g = GT[p.stem]
            if not g.any():
                continue
            q = np.zeros((640, 640), bool)
            if r.masks is not None:
                cl = r.boxes.cls.cpu().numpy().astype(int)
                for mm, c in zip(r.masks.data.cpu().numpy(), cl):
                    if c != 0:
                        continue
                    q |= cv2.resize(mm.astype(np.uint8), (640, 640),
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
                    ninst += 1
            TP += int((q & g).sum()); FP += int((q & ~g).sum()); FN += int((~q & g).sum())
    P = TP / (TP + FP) if TP + FP else 0
    R = TP / (TP + FN) if TP + FN else 0
    return TP / (TP + FP + FN), (2 * P * R / (P + R) if P + R else 0), P, R, ninst / len(files)


print('NMS IoU 임계값 효과 (균열, 타일 검증 %d장)' % len(files))
print()
print('  %5s %5s %8s %8s %8s %8s %11s' % ('conf', 'nms', 'IoU', 'F1', 'P', 'R', '인스턴스/장'))
print('  ' + '-' * 62)
for conf, iou in ((0.25, 0.70), (0.25, 0.90), (0.25, 0.98),
                  (0.15, 0.70), (0.15, 0.90), (0.15, 0.98)):
    I, F, P, R, n = run(conf, iou)
    mark = ' <- 기본' if (conf == 0.25 and iou == 0.70) else ''
    print('  %5.2f %5.2f %8.3f %8.3f %8.3f %8.3f %11.1f%s' % (conf, iou, I, F, P, R, n, mark))
