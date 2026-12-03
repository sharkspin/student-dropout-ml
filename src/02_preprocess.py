"""2단계: 전처리 규칙. 모델 코드는 이 파일의 build_preprocessor() 를 Pipeline 앞에 붙여 쓴다.

핵심 규칙
1) 결정 시점(1학기 종료) 이후 정보인 2학기 열 6개는 특성에서 뺀다. → 미래 정보 누수 방지
2) 결측 채우기 값(중앙값·최빈값)과 표준화 기준(평균·표준편차)은 Train 에서만 구한다.
   Pipeline 안에 넣었기 때문에 .fit(Train) 을 할 때만 기준값이 정해지고,
   Valid / Test 에는 그 기준값을 '적용'만 한다.
3) 이 파일을 직접 실행하면 위 규칙이 지켜졌는지 검사한다(Train·Valid 만 사용).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TARGET = "dropout"

# 결정 시점 이후에 생기는 열 → 사용 금지
LEAK_COLUMNS = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]

# 숫자처럼 보이지만 실제로는 '코드 번호'인 열 → 원-핫 인코딩
CATEGORICAL = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]

# 0/1 로 이미 정리된 열 → 그대로 통과
BINARY = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]

# 크기가 의미 있는 숫자 열 → 결측은 Train 중앙값으로 채우고 표준화
NUMERIC = [
    "Application order", "Previous qualification (grade)", "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)",
    "Unemployment rate", "Inflation rate", "GDP",
    "approved_ratio_1st",  # 파생 열
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """파생 열을 만든다. 한 학생의 값만으로 계산하므로 다른 행 정보가 섞이지 않는다.

    approved_ratio_1st = 1학기 통과 과목 수 / 1학기 신청 과목 수
    - 신청 과목이 많은 학과와 적은 학과를 같은 잣대로 비교하려고 만든다.
    - 신청 과목이 0이면 비율을 정의할 수 없어 결측(NaN)으로 두고, 뒤에서 Train 중앙값으로 채운다.
    """
    df = df.copy()
    enrolled = df["Curricular units 1st sem (enrolled)"]
    approved = df["Curricular units 1st sem (approved)"]
    df["approved_ratio_1st"] = np.where(enrolled > 0, approved / enrolled.where(enrolled > 0), np.nan)
    return df


def load_split(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """train 또는 valid 를 불러와 (특성, 정답) 으로 돌려준다. test 는 여기서 막는다."""
    if name not in ("train", "valid"):
        raise ValueError("test.csv 는 '최종 판정' 때 따로 한 번만 읽는다.")
    df = add_features(pd.read_csv(DATA / f"{name}.csv"))
    return df[CATEGORICAL + BINARY + NUMERIC], df[TARGET]


def build_preprocessor(drop: tuple = ()) -> ColumnTransformer:
    """drop 에 열 이름을 넣으면 그 열을 빼고 전처리기를 만든다(비교 실험용)."""
    numeric = Pipeline([
        # add_indicator=True: Train 에서 결측이 있던 열마다 '원래 비어 있었음(1/0)' 열을 하나 더 만든다.
        # 1학기 신청 과목 0명(Train 115명)의 탈락률은 38%로 평균(32%)과 비슷하고,
        # 통과 비율이 0인 학생(91%)과는 전혀 다르다. 그래서 0으로 채우지 않고
        # 중앙값으로 채우되, 비어 있었다는 사실은 표시 열로 남긴다.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # Train 에서 10번 미만 나온 코드와 Train 에 없던 코드는 '드문 값' 한 칸으로 묶는다.
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                 sparse_output=False)),
    ])
    keep = lambda cols: [c for c in cols if c not in drop]
    return ColumnTransformer([
        ("num", numeric, keep(NUMERIC)),
        ("cat", categorical, keep(CATEGORICAL)),
        ("bin", "passthrough", keep(BINARY)),
    ])


def main() -> None:
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("valid")
    print(f"특성 열 수(원-핫 전): {X_tr.shape[1]}  (2학기 열 {len(LEAK_COLUMNS)}개 제외, 파생 1개 포함)")
    assert not set(LEAK_COLUMNS) & set(X_tr.columns), "2학기 열이 섞여 있다!"

    pre = build_preprocessor().fit(X_tr)          # 기준값은 여기서, Train 으로만 정해진다
    Z_tr, Z_va = pre.transform(X_tr), pre.transform(X_va)
    print(f"원-핫 후 열 수: {Z_tr.shape[1]}  | Train {Z_tr.shape}, Valid {Z_va.shape}")

    # 검사 1: 파생 열 결측 수와 채운 값이 Train 중앙값인지
    n_na = X_tr["approved_ratio_1st"].isna().sum()
    fill = pre.named_transformers_["num"].named_steps["impute"].statistics_[NUMERIC.index("approved_ratio_1st")]
    print(f"[검사1] 파생 열 결측: Train {n_na}행, Valid {X_va['approved_ratio_1st'].isna().sum()}행 "
          f"| 채운 값 {fill:.4f} = Train 중앙값 {X_tr['approved_ratio_1st'].median():.4f}")

    # 검사 2: 표준화 평균이 Train 평균과 같은지 (전체 데이터 평균이면 누수)
    scaler_mean = pre.named_transformers_["num"].named_steps["scale"].mean_
    i = NUMERIC.index("Admission grade")
    print(f"[검사2] 입학 점수 표준화 평균 {scaler_mean[i]:.4f} = Train 평균 {X_tr['Admission grade'].mean():.4f}"
          f" (Valid 평균은 {X_va['Admission grade'].mean():.4f})")
    print(f"        변환 후 Train 평균 {Z_tr[:, i].mean():.4f}, Valid 평균 {Z_va[:, i].mean():.4f} (Valid 는 0이 아니어야 정상)")

    # 검사 3: 정답과 너무 강하게 붙은 열이 있는지 (Train 만 사용)
    corr = X_tr[NUMERIC + BINARY].assign(y=y_tr.values).corr()["y"].drop("y").abs().sort_values(ascending=False)
    print("[검사3] 탈락과 상관이 큰 열 상위 5개 (0.9 넘으면 누수 의심)")
    print(corr.head(5).round(3).to_string())


if __name__ == "__main__":
    main()
