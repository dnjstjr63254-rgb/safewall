# -*- coding: utf-8 -*-
"""처음 보는 옹벽에서의 발견율.

runs/seg_ongbyeok_i640 은 영상 세트 단위로 분할해 학습한 모델로,
GRW020 / GRW061 / GRW062 세 옹벽을 한 번도 보지 않았다.
플랫폼에서 새 옹벽 사진이 올라오는 상황이 정확히 이 조건이다.
"""
import sys, logging
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
logging.getLogger('ultralytics').setLevel(logging.ERROR)
from ultralytics import YOLO

UNSEEN = ('GRW020', 'GRW061', 'GRW062')   # 그 모델이 학습에서 제외한 옹벽
CRACK = 0
m = YOLO('runs/seg_ongbyeok_i640/weights/best.pt')
lbl = Path('dataset/labels/train')          # 공식 분할 재구축 후 train 에 들어가 있음
img = Path('dataset/images/train')

def collect(pred):
    out = []
    for p in sorted(img.glob('*.jpg')):
        if not pred(p.stem):
            continue
        t = lbl / f'{p.stem}.txt'
        if not t.exists():
            continue
        inst = []
        for l in t.read_text(encoding='utf-8').splitlines():
            f = l.split()
            if len(f) < 7 or int(f[0]) != CRACK:
                continue
            inst.append(np.asarray(f[1:], float).reshape(-1, 2))
        if inst:
            out.append((p, inst))
        if len(out) >= 400:
            break
    return out

unseen = collect(lambda s: s.startswith(UNSEEN))
seen   = collect(lambda s: not s.startswith(UNSEEN))
print('처음 본 옹벽 %d장 / 학습에 쓴 옹벽 %d장' % (len(unseen), len(seen)))

def run(data, conf):
    ih = it = oh = ot = 0
    for i in range(0, len(data), 8):
        b = data[i:i + 8]
        rs = m.predict([str(p) for p, _ in b], imgsz=640, conf=conf,
                       device=0, verbose=False, retina_masks=True)
        for (p, inst), r in zip(b, rs):
            H, W = r.orig_shape
            q = np.zeros((H, W), bool)
            if r.masks is not None:
                cl = r.boxes.cls.cpu().numpy().astype(int)
                for mm, c in zip(r.masks.data.cpu().numpy(), cl):
                    if c != CRACK:
                        continue
                    if mm.shape != (H, W):
                        mm = cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                    q |= mm.astype(bool)
            it += 1
            if q.any():
                ih += 1
            for poly in inst:
                g = np.zeros((H, W), np.uint8)
                cv2.fillPoly(g, [(poly * [W, H]).astype(np.int32)], 1)
                g = g.astype(bool)
                ot += 1
                if (q & g).sum() >= 0.10 * g.sum():
                    oh += 1
    return ih / it, oh / ot

print()
print('  %6s %28s %28s' % ('conf', '학습에 쓴 옹벽', '처음 보는 옹벽'))
print('  %6s %14s %13s %14s %13s' % ('', '이미지', '객체', '이미지', '객체'))
print('  ' + '-' * 64)
for c in (0.25, 0.15, 0.10, 0.05):
    si, so = run(seen, c)
    ui, uo = run(unseen, c)
    print('  %6.2f %13.1f%% %12.1f%% %13.1f%% %12.1f%%'
          % (c, 100 * si, 100 * so, 100 * ui, 100 * uo))
