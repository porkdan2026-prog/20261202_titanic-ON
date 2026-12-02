"""以隨機森林預測 Titanic 乘客生存機率的 Streamlit 示範程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "titanic_cleaned.csv"

NUMERIC_COLUMNS = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_COLUMNS = ["sex", "embarked"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
TARGET_COLUMN = "survived"


@st.cache_resource(show_spinner="正在讀取資料並訓練隨機森林模型…")
def load_and_train(csv_path: str, file_timestamp: int):
    """讀取清理後 CSV，建立前處理流程並訓練模型。"""
    # file_timestamp 作為快取參數；CSV 更新後便會重新訓練模型。
    del file_timestamp
    data = pd.read_csv(csv_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(missing_columns)}")

    # 數值欄位以中位數補值；文字欄位先補最常見類別，再轉為 one-hot 特徵。
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(data[FEATURE_COLUMNS], data[TARGET_COLUMN].astype(int))
    return model


def main() -> None:
    """顯示輸入表單，並在送出時回報生存預測。"""
    st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
    st.title("🚢 Titanic 乘客生存預測")
    st.write("輸入乘客資料，使用隨機森林模型估計生存結果。")

    if not CSV_PATH.exists():
        st.error("找不到 titanic_cleaned.csv。請先執行 `python prepare_data.py` 產生資料檔。")
        st.stop()

    try:
        model = load_and_train(str(CSV_PATH), CSV_PATH.stat().st_mtime_ns)
    except Exception as error:
        st.error(f"讀取 CSV 或訓練模型時發生問題：{error}")
        st.stop()

    st.caption("模型使用清理後的 seaborn Titanic 資料集訓練。預測僅供教學示範。")

    with st.form("passenger_form"):
        st.subheader("乘客資料")
        col1, col2 = st.columns(2)

        with col1:
            pclass = st.selectbox("艙等", options=[1, 2, 3], format_func=lambda value: f"{value} 等艙")
            sex = st.selectbox("性別", options=["female", "male"], format_func=lambda value: "女性" if value == "female" else "男性")
            age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            fare = st.number_input("船票費用", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

        with col2:
            sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
            embarked = st.selectbox(
                "登船港口",
                options=["S", "C", "Q"],
                format_func=lambda value: {"S": "Southampton（南安普敦）", "C": "Cherbourg（瑟堡）", "Q": "Queenstown（皇后鎮）"}[value],
            )

        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        passenger = pd.DataFrame(
            [
                {
                    "pclass": pclass,
                    "sex": sex,
                    "age": age,
                    "sibsp": sibsp,
                    "parch": parch,
                    "fare": fare,
                    "embarked": embarked,
                }
            ]
        )
        prediction = int(model.predict(passenger)[0])
        survival_probability = float(model.predict_proba(passenger)[0][1])

        if prediction == 1:
            st.success(f"預測結果：可能生存（生存機率 {survival_probability:.1%}）")
        else:
            st.warning(f"預測結果：可能未能生存（生存機率 {survival_probability:.1%}）")


if __name__ == "__main__":
    main()
