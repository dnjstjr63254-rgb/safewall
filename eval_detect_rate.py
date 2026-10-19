# -*- coding: utf-8 -*-
"""발견율(검출률) 측정 — 안전점검 시스템의 실질 지표.

세 층위로 나눠 잰다.
  1) 이미지 단위  : 결함이 있는 사진에서 결함을 찾아냈는가        <- 실무에서 말하는 '발견율'
  2) 객체 단위    : 결함 하나하나를 찾아냈는가 (GT 와 겹치면 발견)
  3) 픽셀 단위    : 결함 픽셀 중 몇 %를 덮었는가 (기존에 보던 값)

미검(놓침)이 허용되지 않는 도메인이므로 conf 를 낮춰 운용하는 것이 정석이다.
"""
import sys, logging
from pathlib import Path
import numpy as np, cv2
sys.stdout.reconfigure(encoding='utf-8')
logging.getLogger('ultralytics').setLevel(logging.ERROR)
from ultralytics import YOLO

S = 640
root = Path('dataset_tiles_crack')
files = sorted((root / 'images' / 'val').glob('*.jpg'))[:900]
lbl = root / 'labels' / 'val'

GT = {}
for p in files:
    inst = []
    for l in (lbl / f'{p.stem}.txt').read_text(encoding='utf-8').splitlines():
        f = l.split()
        if len(f) < 7 or int(f[0]) != 0:
            continue
        m = np.zeros((S, S), np.uint8)
        cv2.fillPoly(m, [(np.asarray(f[1:], float).reshape(-1, 2) * S).astype(np.int32)], 1)
        inst.append(m.astype(bool))
    GT[p.stem] = inst

m = YOLO('runs/seg_crack_tiles/weights/best.pt')

def run(conf):
    img_tot = img_hit = 0
    obj_tot = obj_hit = 0
    px_tp = px_fn = px_fp = 0
    for i in range(0, len(files), 8):
        b = files[i:i + 8]
        rs = m.predict([str(x) for x in b], imgsz=S, conf=conf, device=0,
                       verbose=False, retina_masks=True)
        for p, r in zip(b, rs):
            inst = GT[p.stem]
            if not inst:
                continue
            q = np.zeros((S, S), bool)
            if r.masks is not None:
                cl = r.boxes.cls.cpu().numpy().astype(int)
                for mm, c in zip(r.masks.data.cpu().numpy(), cl):
                    if c != 0:
                        continue
                    if mm.shape != (S, S):
                        mm = cv2.resize(mm.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
                    q |= mm.astype(bool)
            img_tot += 1
            if q.any():
                img_hit += 1
            for g in inst:
                obj_tot += 1
                # 그 결함 영역의 10% 이상을 덮으면 '발견'으로 본다
                if (q & g).sum() >= 0.10 * g.sum():
                    obj_hit += 1
            g_all = np.logical_or.reduce(inst)
            px_tp += int((q & g_all).sum()); px_fn += int((~q & g_all).sum())
            px_fp += int((q & ~g_all).sum())
    return (img_hit / img_tot, obj_hit / obj_tot,
            px_tp / (px_tp + px_fn), px_tp / (px_tp + px_fp) if px_tp + px_fp else 0)

print('균열 발견율 — 타일 검증 %d장, YOLO11l-Seg' % len(files))
print()
print('  %6s %14s %14s %14s %12s' % ('conf', '이미지 발견율', '객체 발견율', '픽셀 Recall', '픽셀 Precision'))
print('  ' + '-' * 66)
for c in (0.40, 0.25, 0.15, 0.10, 0.05, 0.02):
    a, b_, cc, d = run(c)
    mark = '  <- 80% 충족' if a >= 0.80 and b_ >= 0.80 else ''
    print('  %6.2f %13.1f%% %13.1f%% %13.1f%% %11.1f%%%s'
          % (c, 100 * a, 100 * b_, 100 * cc, 100 * d, mark))
