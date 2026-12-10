# app.py — Streamlit-демо предсказания оттока
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Churn Predictor", layout="centered")

CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

BIN_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
MULTI_COLS = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "Contract", "PaymentMethod"]
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges",
            "NumAddons", "AvgMonthlyCharge", "ChargeDiff", "IsNewMonthToMonth"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df = df.drop(columns=["customerID"], errors="ignore")
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    for c in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[c] = df[c].map({"Yes": 1, "No": 0})
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["NumAddons"] = (df[ADDON_COLS] == "Yes").sum(axis=1)
    df["AvgMonthlyCharge"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["ChargeDiff"] = df["MonthlyCharges"] - df["AvgMonthlyCharge"]
    df["IsNewMonthToMonth"] = (
        (df["tenure"] <= 6) & (df["Contract"] == "Month-to-month")
    ).astype(int)
    return df


@st.cache_resource
def train():
    df = add_features(clean(pd.read_csv(CSV)))
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False,
                                               drop="first"))]), MULTI_COLS),
        ("bin", "passthrough", BIN_COLS),
    ])
    Xtr = pre.fit_transform(X)
    model = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05,
        auto_class_weights="Balanced", verbose=0,
        random_state=42, eval_metric="AUC",
    ).fit(Xtr, y)
    return model, pre


model, pre = train()

st.title("Предсказание оттока клиента телекома")
st.caption("Финальная модель: CatBoost + FE (Balanced). "
           "Test ROC-AUC = 0.8467, Recall = 0.8048.")

with st.form("client"):
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.slider("Стаж (месяцы)", 0, 72, 12)
        monthly = st.number_input("Месячный платёж ($)", 0.0, 200.0, 70.0)
        total = st.number_input("Всего уплачено ($)", 0.0, 10000.0, 800.0)
        contract = st.selectbox("Контракт",
                                ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Интернет", ["DSL", "Fiber optic", "No"])
    with c2:
        gender = st.selectbox("Пол", ["Male", "Female"])
        partner = st.selectbox("Партнёр", ["Yes", "No"])
        dependents = st.selectbox("Иждивенцы", ["Yes", "No"])
        phone = st.selectbox("Телефония", ["Yes", "No"])
        payment = st.selectbox("Платёж", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
    submitted = st.form_submit_button("Предсказать")

if submitted:
    raw = {
        "gender": gender, "SeniorCitizen": 0,
        "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone,
        "MultipleLines": "No", "InternetService": internet,
        "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": contract, "PaperlessBilling": "Yes",
        "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    row = add_features(clean(pd.DataFrame([raw])))
    proba = model.predict_proba(pre.transform(row))[0, 1]

    st.metric("Вероятность оттока", f"{proba:.1%}")
    if proba >= 0.5:
        st.error("Клиент склонен к оттоку — рекомендуется удержание "
                 "(онбординг, проверка качества связи, оффер).")
    else:
        st.success("Клиент, вероятно, останется.")