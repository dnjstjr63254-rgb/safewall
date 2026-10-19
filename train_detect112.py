# -*- coding: utf-8 -*-
"""AI Hub 112 박스 탐지 학습.

전체 시설물(Building/wall/Bridge/Other)로 학습하고 옹벽(wall)으로 평가한다.
075 에서 다양성 부족이 최대 병목으로 확인됐기 때문에 학습은 전체로 가고,
계획서가 옹벽 과제이므로 보고 수치는 옹벽 기준으로 낸다.
"""
import argparse
import csv
import os
import shutil

DST = r"E:\UROP\dataset112"
PROJECT = r"E:\UROP\실험결과"          # 절대경로 — Ultralytics 전역 설정을 건드리지 않는다


def build_wall_val():
    """meta.csv 를 읽어 옹벽(wall) 이미지만 모은 검증 세트를 만든다.

    이미지는 하드링크라 용량을 추가로 쓰지 않는다.
    """
    meta = os.path.join(DST, "meta.csv")
    if not os.path.exists(meta):
        print("meta.csv 가 없습니다 — 변환이 끝나야 만들 수 있습니다.")
        return None

    wall_img = os.path.join(DST, "images", "val_wall")
    wall_lab = os.path.join(DST, "labels", "val_wall")
    for d in (wall_img, wall_lab):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    n = 0
    with open(meta, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != "val" or row["facility"] != "wall":
                continue
            stem = row["stem"]
            si = os.path.join(DST, "images", "val", stem + ".jpg")
            sl = os.path.join(DST, "labels", "val", stem + ".txt")
            if not (os.path.exists(si) and os.path.exists(sl)):
                continue
            try:
                os.link(si, os.path.join(wall_img, stem + ".jpg"))
                os.link(sl, os.path.join(wall_lab, stem + ".txt"))
            except OSError:
                shutil.copy2(si, os.path.join(wall_img, stem + ".jpg"))
                shutil.copy2(sl, os.path.join(wall_lab, stem + ".txt"))
            n += 1

    yml = os.path.join(DST, "data_wall.yaml")
    with open(yml, "w", encoding="utf-8") as f:
        f.write("path: %s\n" % DST)
        f.write("train: images/train\n")
        f.write("val: images/val_wall\n")
        f.write("names:\n")
        for i, nm in enumerate(["crack", "spalling", "efflorescence", "rebar_exposure"]):
            f.write("  %d: %s\n" % (i, nm))
    print("옹벽 검증셋 %d장 -> %s" % (n, yml))
    return yml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="s640")
    ap.add_argument("--data", default="")
    ap.add_argument("--wall-val", action="store_true",
                    help="검증을 옹벽만으로 (기본은 전체 val)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="", help="'ram' 또는 'disk' (기본 사용 안 함)")
    ap.add_argument("--project", default=PROJECT,
                    help="결과 저장 경로. 외장 드라이브를 뺄 예정이면 내장으로 지정할 것")
    ap.add_argument("--patience", type=int, default=30,
                    help="이 에폭 수만큼 개선이 없으면 조기 종료")
    args = ap.parse_args()

    data = args.data
    if not data:
        if args.wall_val:
            data = build_wall_val()
        else:
            # 학습 중 검증은 val_small(5,000장 층화표본)로 한다.
            # 공식 val 16,736장을 매 에폭 돌리면 100에폭에 2.3시간이 검증에만 든다.
            # 최종 보고는 전체 val 로 따로 낸다 (data.yaml).
            data = os.path.join(DST, "data_train.yaml")
    if data is None:
        return

    workers = args.workers
    if args.cache == "ram" and workers > 0:
        # Windows 는 데이터로더 워커를 spawn 으로 띄우며 데이터셋 객체를 통째로
        # 피클링해 복사한다. RAM 캐시가 들어있으면 워커 수만큼 캐시가 복제돼
        # MemoryError 가 난다. 캐시가 RAM 에 있으면 디스크 대기가 없으니 워커도 불필요하다.
        print("cache=ram 이므로 workers 를 %d -> 0 으로 낮춥니다 (Windows spawn 복제 방지)"
              % workers)
        workers = 0

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        cache=args.cache if args.cache else False,
        optimizer="auto",
        seed=0,
        deterministic=False,

        # --- 증강: 플랫폼 실사용 조건을 겨냥해 기본값에서 조정 ---
        scale=0.75,        # 사용자가 임의 거리에서 촬영 -> 스케일 불일치 대비 (기본 0.5)
        hsv_v=0.5,         # 조도 변화 (기본 0.4)
        degrees=5.0,       # 손으로 찍으면 수평이 안 맞음 (기본 0.0)
        close_mosaic=15,   # 마지막 15에폭 mosaic 해제 -> 박스 정확도 회복 (기본 10)
        fliplr=0.5,
        flipud=0.0,        # 백태누수는 중력 방향으로 흐른다 — 상하반전은 없는 패턴
    )

    print()
    print("학습 완료:", os.path.join(PROJECT, args.name))


if __name__ == "__main__":
    main()
