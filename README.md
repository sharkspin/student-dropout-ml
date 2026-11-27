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
```

## 나와야 하는 숫자

| 확인할 것 | 값 |
| --- | --- |
| Train / Valid / Test 행 수 | 2,654 / 885 / 885 |
| 탈락 비율 | 0.3214 / 0.3209 / 0.3209 |
| 전처리 후 열 수 | 123 |
| 파생 열 결측(Train) · 채운 값 | 115행 · 0.8571 |

## 폴더

```text
CLAUDE.md          Claude Code 가 지키는 프로젝트 규칙
ai_log.md          요청·예상·결과 기록
data/raw/          원본 데이터
data/              분할 결과 (실행하면 생김)
src/               01 분할 → 02 전처리 → 03 탐색 그래프
figures/           그래프
docs/              주제 카드, 데이터 카드
report/            보고서 초안
```
