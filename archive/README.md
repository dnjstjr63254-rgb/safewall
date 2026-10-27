# archive — 접은 길

여기 있는 코드는 **시스템에 들어가지 않았다.** 지우지 않고 남겨 둔 이유는,
왜 지금 구조가 됐는지가 여기에 있기 때문이다.

## 탐지·분할 — 왜 버렸나

처음 목표는 "결함이 **어디** 있는지"까지 박스나 마스크로 내는 것이었다.
mAP 가 실용 수준에 한참 못 미쳤고, 원인을 다섯 축으로 통제 실험해 좁혔다.

| 의심 | 실험 | 결과 |
|---|---|---|
| 해상도가 부족한가 | 640 → 1280 | 0.1437 → 0.1403. **아니다** |
| 클래스가 섞여서인가 | 4클래스 통합 → 단독 학습 | 균열 +32%, 박리 +52%, 백태 +15%, 철근노출 +4% |
| 코드가 틀렸나 | 300장 암기 시험 (train=val, 증강 없음) | mAP50 0.9746. **아니다** |
| 작은 결함이 잘려서인가 | 1920×1080 → 640 타일 분할 | 원본 해상도 기준 공정 비교에서 개선 없음 |
| 저조도라서인가 | 조도 단계별 열화 + 증강 학습 | 조도와 무관하게 낮음 |

철근노출만 단독 mAP 0.3106 으로 3배 높았다. 철근노출은 경계가 눈에 보이지만,
**균열은 연속 선형 결함이라 "어디까지가 하나인지"가 정의되지 않는다.**
주석자마다 박스를 다르게 치니 모델이 맞출 과녁이 없다.

그래서 "어디"를 포기하고 "무엇"만 판정하는 분류로 바꿨다. 위험 판정에는
결함 유형만 있으면 충분하다.

```
make_detect.py  make_semantic.py  make_subset.py  make_tiles.py   데이터 변환
train_detect.py  train_detect112.py  train_seg.py  train_dice.py  탐지·분할 학습
train_segformer.py  compare_yolo_segformer.py  ensemble_eval.py   SegFormer 비교/앙상블
sliced_eval.py  test_nms.py  evaluate.py                          평가 방식 실험
eval_detect_rate.py  eval_unseen_wall.py                          발견율 측정
lowlight.py  eval_lowlight.py  compare_lowlight.py                저조도 강건성
visualize_labels.py  viz_predict.py                               육안 검수
run_single.py                                                     결함별 단독 탐지
prepare_dataset.py                                                초기 파이프라인 (미사용)
```

## 다중 라벨 분류 — 왜 버렸나

`train_multilabel.py`. 한 사진에 결함이 둘 이상인데 라벨이 하나뿐이라 모델이
옳게 봐도 오답 처리되는 문제를, sigmoid + BCE 로 각 결함을 독립 판정해
풀어 보려 했다. 단일 라벨 기준 0.7756 으로 오히려 낮았다 (채택 모델 0.8020).

라벨 잡음이 원인이라는 진단은 맞았지만, 학습 방식을 바꾸는 것으로는 안 풀린다.
데이터 자체를 다시 라벨링해야 한다.
