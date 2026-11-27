"""1단계: 원본 데이터를 불러와 정답을 0/1로 바꾸고 Train / Valid / Test 로 나눈다.

- 정답: Target 이 'Dropout'(중도탈락)이면 1, 'Enrolled'(재학)·'Graduate'(졸업)면 0
- 비율: Train 60% / Valid 20% / Test 20%, 정답 비율이 세 묶음에서 같도록 층화(stratify)
- 이 파일은 test.csv 를 '만들기'만 하고 읽지 않는다.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "data.csv"
OUT = ROOT / "data"


def load_raw() -> pd.DataFrame:
    # 원본은 세미콜론(;)으로 구분되고, 첫 열 이름 앞에 BOM 문자가 붙어 있다.
    df = pd.read_csv(RAW, sep=";", encoding="utf-8-sig")
    # 'Daytime/evening attendance\t' 처럼 열 이름 끝에 탭이 붙은 경우가 있어 공백을 지운다.
    df.columns = [c.strip() for c in df.columns]
    df["dropout"] = (df["Target"] == "Dropout").astype(int)
    return df.drop(columns=["Target"])


def main() -> None:
    df = load_raw()
    # 먼저 Test 20% 를 떼어 낸다.
    rest, test = train_test_split(
        df, test_size=0.2, stratify=df["dropout"], random_state=RANDOM_STATE
    )
    # 남은 80% 중 25% 를 Valid 로 → 전체의 20%
    train, valid = train_test_split(
        rest, test_size=0.25, stratify=rest["dropout"], random_state=RANDOM_STATE
    )
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:5}: {len(part):5}행, 탈락 비율 {part['dropout'].mean():.4f}")


if __name__ == "__main__":
    main()
