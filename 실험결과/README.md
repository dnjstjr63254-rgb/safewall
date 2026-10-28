# 실험 결과 폴더 안내

AI Hub 112 데이터 · 비전 모듈 실험 전체. 각 폴더의 `results.csv`(에폭별 지표)와 `weights/best.pt`가 원본 근거.

## 탐지 (박스) — 전환 근거

| 폴더 | 실험 | 핵심 결과 |
|---|---|---|
| `s640` | 4클래스 통합 탐지, 입력 640 | mAP50 0.1437 |
| `s1280` | 4클래스 통합 탐지, 입력 1280 (48에폭 중단) | mAP50 0.1403 → 해상도 무관 |
| `crack_only` | 균열 단독 탐지 | mAP50 0.1345 (통합 0.102 → +32%) |
| `only_spalling` | 박리 단독 탐지 | mAP50 0.1387 (통합 0.091 → +52%) |
| `only_efflorescence` | 백태누수 단독 탐지 | mAP50 0.0940 (통합 0.082 → +15%) |
| `only_rebar_exposure` | 철근노출 단독 탐지 | mAP50 0.3106 (통합 0.298 → +4%) |
| `overfit` | 300장 train=val 암기 시험, 증강 없음 | mAP50 0.9746 → 구현 오류 아님 |

**결론**: 박스 경계가 임의적이라 탐지 부적합. 경계가 명확한 철근노출만 3배 높음. 분류로 전환.

## 분류 — 채택 방향

| 폴더 | 실험 | Top-1 | macro F1 |
|---|---|---:|---:|
| `cls224` | YOLO11s-cls, 224, 기본 증강 | 0.7910 | 0.781 |
| `cls384_base` | 384 + 증강 강화 + dropout | 0.8086 | 0.797 |
| `cls384_cbam` | + CBAM 3개 | 0.8120 | — |
| `cls384_ms` | + 다중스케일 융합 헤드 | 0.8142 | — |
| `cls384_ms_cbam` | + CBAM + 다중스케일 | 0.8143 | — |
| `cls2_base` | **기준 구조 + 데이터 41,778장 + 가중손실** | **0.8146** | **0.8118** |
| `cls2_ms` | 다중스케일 + 데이터 41,778장 + 가중손실 | 0.8129 | — |
| `multilabel` | sigmoid 다중라벨 (복수결함 이미지 포함) | 0.7756 (단일) | 0.7629 |

**최종 배포 모델**: `cls2_base/weights/best.pt`
**결론**: 구조·데이터·다중라벨 모두 오차 범위(±0.6%p) → 상한은 라벨 품질.

`cls224_val`, `cls224_val2`, `cls384_val`, `cls2_val`은 위 모델들의 검증 재실행 산출물(혼동행렬 확인용).

## compare/ — 백본 공정 비교 (파이프라인 통일)

동일 데이터 41,778장 · 384 · AdamW 1e-4 · 가중손실 · patience 20. `*.json`에 best top1과 혼동행렬.

| 파일 | 모델 | 연도 | Params | Top-1 |
|---|---|---|---:|---:|
| `convnextv2_tiny_*.json` | ConvNeXt V2-Tiny | 2023 | 27.9M | 0.8074 |
| `caformer_s18_*.json` | CAFormer-S18 | 2023 | 24.3M | 0.8020 |
| `yolo11s.json` | **YOLO11s-cls** | 2024 | **5.5M** | 0.8025 |
| `convnext_tiny.json` | ConvNeXt-Tiny | 2022 | 27.8M | 0.7995 |
| `yolo26s.json` | YOLO26s-cls | 2025 | 5.4M | 0.7993 |
| `efficientnet_v2_s.json` | EfficientNetV2-S | 2021 | 20.2M | 0.7987 |
| `yolo11s_ms.json` | YOLO11s 다중스케일 | 2024 | 6.5M | 0.7970 |
| `cvt.json` | CvT-13 (AI Hub 계열) | 2021 | 19.6M | 0.7939 |
| `mobilenetv4_*.json` | MobileNetV4-M — **학습 불안정, 표에서 제외** | 2024 | 8.4M | (0.7637) |

`efficiency.json` — FLOPs · 추론시간 · 처리량 (RTX 4080, FP32, 384, 배치 32)

**결론**: 상위 다섯이 0.87%p 폭에 수렴(측정 불확실성과 같은 규모). YOLO11s는 ConvNeXt V2보다 Top-1 0.49%p 낮은 대신 FLOPs 1/6, 처리량 8.5배.

## 주의

- `cls2_base` 0.8146은 Ultralytics 파이프라인 값. 공정 비교표에는 같은 루프의 `compare/yolo11s.json`(0.8025)을 씀.
- 각 폴더의 `args.yaml`은 학습 당시 경로(`C:\UROP\runs112`)를 기록. resume 시에만 문제.
