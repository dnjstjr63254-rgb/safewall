# SafeWall

시설물 사진으로 결함을 분류하고, 행주대교 수위 예측을 결합해 시설물별 위험 등급을 보여주는 웹 앱입니다.

## 1. 저장소 받기

Git과 Python을 설치한 다음, 터미널에서 실행합니다. 아래 명령은 Windows PowerShell 기준입니다.

```powershell
git clone https://github.com/dnjstjr63254-rgb/safewall.git
cd safewall
```

## 2. 저장된 결과 확인하기

```powershell
python verify.py
```

마지막에 `모두 일치`가 표시되면 저장된 실험 결과의 검증이 끝난 것입니다. 이 단계에는 Python만 필요합니다.

## 3. 웹 앱 실행하기

1. 별도로 받은 `SafeWall_재현_2026.zip`을 풀고, 압축 안의 `SafeWall_재현/`에서 아래 가중치를 저장소의 같은 경로로 복사합니다. ZIP이 없다면 저장소 관리자에게 가중치를 요청하세요. `hydro/scaler.json`은 저장소에 포함되어 있습니다.

   ```text
   실험결과/cls2_base/weights/best.pt
   실험결과/hydro/patchtst_seed0.pt
   실험결과/hydro/patchtst_seed1.pt
   실험결과/hydro/patchtst_seed2.pt
   실험결과/hydro/patchtst_seed3.pt
   실험결과/hydro/patchtst_seed4.pt
   ```

2. [한강홍수통제소 Open API](https://api.hrfco.go.kr)에서 인증키를 발급받아 `hydro/key.txt`에 키만 한 줄로 저장합니다. 이 파일은 Git에서 제외됩니다.
3. 저장소 루트에서 가상환경을 만들고 서버를 실행합니다.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe run_app.py
   ```

4. 브라우저에서 [http://127.0.0.1:8000](http://127.0.0.1:8000)을 엽니다. 시설물을 선택하고 사진을 올려 결함 진단과 종합 위험 등급을 확인합니다. 수위 화면에서는 현재 관측값과 1·3·6시간 뒤 예측을 확인할 수 있습니다.

## 4. 추론과 학습을 다시 실행하기

검증 데이터로 추론을 다시 실행하려면 [재현 안내](docs/재현.md)의 ②에 있는 데이터 준비와 실행 절차를 따릅니다. 모델을 처음부터 학습하려면 [재현 안내](docs/재현.md)의 재학습 절차와 [실험 기록](docs/실험기록.md)의 학습 설정을 확인하세요. 재학습 수치는 실행 환경과 난수에 따라 달라질 수 있습니다.
