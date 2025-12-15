# Subway Air Quality MVP (Local, Streamlit)

**목표**: 30분 후 PM2.5와 종합위험도(S_total)를 간단 예측하고, Streamlit 대시보드 + 챗봇으로
"지금 공기청정기/환기를 틀어야 하나?"를 알려주는 로컬 MVP입니다. 배포 없이 로컬에서 실행합니다.

## 빠른 시작
```bash
# (가상환경 권장) 필요한 패키지 설치
pip install -r requirements.txt

# 1) 샘플 데이터 생성
python src/make_sample_data.py

# 2) 학습 (RandomForest baseline)
python src/train.py

# 3) 앱 실행
streamlit run app.py
```

## 구조
```
subway_air_mvp/
├── app.py                 # Streamlit 메인 (탭 기반)
├── pages/
│   ├── 1_Dashboard.py     # 현재/예측/알림 뷰
│   ├── 2_Chatbot.py       # 자연어 Q&A (규칙+모델 기반)
│   └── 3_Admin.py         # 임계치, 룰 설정
├── src/
│   ├── make_sample_data.py# 샘플 데이터 생성기
│   ├── features.py        # 특징공학/지표계산(S_air/S_total 등)
│   ├── model.py           # 예측 함수 (load/predict)
│   └── train.py           # 모델 학습 스크립트
├── data/
│   ├── measurements.csv   # 시계열 원천
│   └── model.pkl          # 학습된 모델 (train.py 실행 후)
└── requirements.txt
```

## 개념
- **S_air**: 최근 3시간 평균/표준편차/최댓값을 WHO 15㎍/㎥로 정규화 후 가중합(0.4/0.3/0.3)  
- **S_struct**: 역 구조 위험도 (예시: 심도/PSD 위험도 가중)  
- **S_total**: `0.6*S_air + 0.4*S_struct`
- **알림 규칙**(예시):
  - `pm25_pred ≥ 35` 또는 `S_total_pred ≥ 0.65`
  - `Δpm25_pred ≥ +8` (급상승)
  - 혼잡 상위 분위수일 때 임계 하향 보정

필요 시, LSTM 등으로 교체 가능 (데이터 축적 후).
