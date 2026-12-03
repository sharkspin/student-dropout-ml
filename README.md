# 신입생 중도탈락 조기 발견: 상담 100자리를 누구에게 줄까

학생지원센터가 **1학년 1학기 성적이 나온 시점에** 중도탈락 위험이 큰 신입생 100명을 골라 상담하도록 돕는 분류 모델을 만든다.
1순위 지표는 **Precision@100** (상위 100명 중 실제 탈락 학생 비율)이다.

- 주제 카드: [docs/topic_card.md](docs/topic_card.md)
- 데이터 카드: [docs/data_card.md](docs/data_card.md)
- AI 활용 기록: [ai_log.md](ai_log.md)

## 데이터

UCI Machine Learning Repository, *Predict Students' Dropout and Academic Success* (CC BY 4.0).
원본 `data/raw/data.csv` 가 저장소에 들어 있다. 새로 받으려면:

```bash
curl -L -o data/raw/dropout.zip "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
unzip -o data/raw/dropout.zip -d data/raw
```

## 실행 방법

```bash
python3 -m pip install -r requirements.txt
python3 src/01_split.py       # Train / Valid / Test 만들기 (data/*.csv)
python3 src/02_preprocess.py  # 전처리 규칙과 누수 검사 출력
python3 src/03_eda.py         # 탐색 그래프 2개 (figures/*.png)
python3 src/04_compare.py     # 기준선 2개 + 모델 4개 → scoreboard.csv, 순위표 그래프
python3 src/05_analysis.py    # 과적합·임계값·혼동행렬·중요도 그래프와 틀린 사례
```

## 나와야 하는 숫자

| 확인할 것 | 값 |
| --- | --- |
| Train / Valid / Test 행 수 | 2,654 / 885 / 885 |
| 탈락 비율 | 0.3214 / 0.3209 / 0.3209 |
| 전처리 후 열 수 | 123 |
| 파생 열 결측(Train) · 채운 값 | 115행 · 0.8571 |
| Valid Precision@100 (로지스틱 회귀 / 사람 규칙) | 0.97 / 0.92 |
| Valid AUC (로지스틱 회귀) | 0.904 |
| 결정트리 Valid AUC 최고 | 깊이 5, 0.881 |
| 상위 100명 혼동행렬 (TN, FP, FN, TP) | 598, 3, 187, 97 |

## 폴더

```text
CLAUDE.md          Claude Code 가 지키는 프로젝트 규칙
ai_log.md          요청·예상·결과 기록
data/raw/          원본 데이터
data/              분할 결과 (실행하면 생김)
src/               01 분할 → 02 전처리 → 03 탐색 그래프 → 04 모델 비교 → 05 분석
scoreboard.csv     모델 순위표 (Valid)
figures/           그래프
docs/              주제 카드, 데이터 카드, 최종 모델 선택 이유
report/            보고서 초안
```
