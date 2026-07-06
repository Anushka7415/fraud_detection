"""
Bank Transaction Fraud Detection Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide", page_icon="🛡️")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def engineer_features(df, amount_col, time_col, account_col):
    d = df.copy()

    # Parse timestamp if possible
    if time_col and time_col != "None":
        d[time_col] = pd.to_datetime(d[time_col], errors="coerce")
        d["_hour"] = d[time_col].dt.hour
        d["_dayofweek"] = d[time_col].dt.dayofweek
        d["_is_night"] = d["_hour"].apply(lambda h: 1 if (pd.notna(h) and (h < 6 or h >= 22)) else 0)
    else:
        d["_hour"] = 0
        d["_dayofweek"] = 0
        d["_is_night"] = 0

    d["_amount"] = pd.to_numeric(d[amount_col], errors="coerce").fillna(0)

    # Per-account stats (how unusual is this txn for this account)
    if account_col and account_col != "None":
        grp = d.groupby(account_col)["_amount"]
        d["_acc_mean"] = grp.transform("mean")
        d["_acc_std"] = grp.transform("std").fillna(0)
        d["_amount_z"] = (d["_amount"] - d["_acc_mean"]) / d["_acc_std"].replace(0, np.nan)
        d["_amount_z"] = d["_amount_z"].fillna(0)
        d["_txn_count_acc"] = grp.transform("count")
    else:
        d["_amount_z"] = (d["_amount"] - d["_amount"].mean()) / (d["_amount"].std() or 1)
        d["_txn_count_acc"] = 1

    d["_amount_log"] = np.log1p(d["_amount"].clip(lower=0))

    return d


FEATURE_COLS = ["_amount", "_amount_log", "_amount_z", "_hour", "_dayofweek", "_is_night", "_txn_count_acc"]


def run_unsupervised(d, contamination):
    X = d[FEATURE_COLS].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    model.fit(Xs)
    raw_score = -model.score_samples(Xs)  # higher = more anomalous
    d["_risk_score"] = (raw_score - raw_score.min()) / (raw_score.max() - raw_score.min() + 1e-9)
    pred = model.predict(Xs)
    d["_flagged"] = np.where(pred == -1, 1, 0)
    return d


def run_supervised(d, label_col):
    X = d[FEATURE_COLS].fillna(0)
    y = d[label_col].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y if y.nunique() > 1 else None
    )
    clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    d["_risk_score"] = clf.predict_proba(X)[:, 1]
    d["_flagged"] = clf.predict(X)

    y_pred_test = clf.predict(X_test)
    report = classification_report(y_test, y_pred_test, output_dict=True, zero_division=0)
    try:
        auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
    except Exception:
        auc = None
    cm = confusion_matrix(y_test, y_pred_test)
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    return d, report, auc, cm, importances


# ---------------------------------------------------------------------------
# Sidebar - Upload & config
# ---------------------------------------------------------------------------

st.sidebar.title("🛡️ Fraud Dashboard Setup")
uploaded = st.sidebar.file_uploader("Upload transaction CSV", type=["csv"])

st.title("Bank Transaction Fraud Detection Dashboard")

if not uploaded:
    st.info("👈 Upload a transaction CSV file from the sidebar to get started.")
    st.markdown("""
    **Expected type of data:** any transaction-level CSV with at least an amount column.
    Optional but useful columns: timestamp, account/customer id, and a fraud label
    (0/1 or Yes/No) if you have historical labels.

    A `sample_data.csv` is included alongside this app if you want to try it first.
    """)
    st.stop()

df = load_csv(uploaded)
st.sidebar.success(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

cols = ["None"] + list(df.columns)
amount_col = st.sidebar.selectbox("Amount column", cols, index=cols.index("amount") if "amount" in cols else 0)
time_col = st.sidebar.selectbox("Timestamp column (optional)", cols,
                                 index=cols.index("timestamp") if "timestamp" in cols else 0)
account_col = st.sidebar.selectbox("Account / Customer ID column (optional)", cols,
                                    index=cols.index("account_id") if "account_id" in cols else 0)
label_col = st.sidebar.selectbox("Known fraud label column (optional, 0/1)", cols,
                                  index=cols.index("is_fraud") if "is_fraud" in cols else 0)

if amount_col == "None":
    st.error("Please select a valid amount column to proceed.")
    st.stop()

contamination = st.sidebar.slider("Expected fraud rate (unsupervised only)", 0.01, 0.20, 0.05, 0.01)

# ---------------------------------------------------------------------------
# Feature engineering + model
# ---------------------------------------------------------------------------

data = engineer_features(df, amount_col, time_col, account_col)

use_supervised = label_col != "None" and data[label_col].nunique() <= 2

report = auc = cm = importances = None
if use_supervised:
    st.sidebar.markdown("**Mode:** Supervised (RandomForest) — labels detected ✅")
    data, report, auc, cm, importances = run_supervised(data, label_col)
else:
    st.sidebar.markdown("**Mode:** Unsupervised (Isolation Forest) — no labels found")
    data = run_unsupervised(data, contamination)

# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------

total_txn = len(data)
flagged = int(data["_flagged"].sum())
flagged_amount = data.loc[data["_flagged"] == 1, "_amount"].sum()
total_amount = data["_amount"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Transactions", f"{total_txn:,}")
k2.metric("Flagged as Fraud", f"{flagged:,}", f"{flagged/total_txn*100:.1f}%")
k3.metric("Amount at Risk", f"{flagged_amount:,.2f}")
k4.metric("Total Transaction Volume", f"{total_amount:,.2f}")

st.divider()

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

c1, c2 = st.columns(2)

with c1:
    st.subheader("Risk Score Distribution")
    fig = px.histogram(data, x="_risk_score", nbins=40, color=data["_flagged"].map({0: "Normal", 1: "Flagged"}),
                        labels={"_risk_score": "Risk Score", "color": "Status"})
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("Amount Distribution: Normal vs Flagged")
    fig2 = px.box(data, x=data["_flagged"].map({0: "Normal", 1: "Flagged"}), y="_amount",
                   labels={"x": "Status", "_amount": "Amount"})
    st.plotly_chart(fig2, use_container_width=True)

if time_col != "None":
    st.subheader("Transactions Over Time")
    ts = data.copy()
    ts["_date"] = ts[time_col].dt.date
    daily = ts.groupby(["_date"]).agg(
        total=("_amount", "count"),
        flagged=("_flagged", "sum")
    ).reset_index()
    fig3 = px.line(daily, x="_date", y=["total", "flagged"],
                    labels={"value": "Count", "_date": "Date", "variable": "Series"})
    st.plotly_chart(fig3, use_container_width=True)

if use_supervised and importances is not None:
    st.subheader("Model Feature Importance")
    fig4 = px.bar(importances, orientation="h", labels={"value": "Importance", "index": "Feature"})
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Model Performance (Test Set)")
    p1, p2 = st.columns(2)
    with p1:
        st.write("Classification Report")
        st.dataframe(pd.DataFrame(report).transpose())
    with p2:
        if auc is not None:
            st.metric("ROC-AUC", f"{auc:.3f}")
        st.write("Confusion Matrix")
        st.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))

st.divider()

# ---------------------------------------------------------------------------
# Flagged transactions table
# ---------------------------------------------------------------------------

st.subheader("🚩 Top Flagged Transactions")
show_cols = [c for c in df.columns] + ["_risk_score", "_flagged"]
flagged_df = data[data["_flagged"] == 1].sort_values("_risk_score", ascending=False)
st.dataframe(flagged_df[show_cols].rename(columns={"_risk_score": "risk_score", "_flagged": "flagged"}),
             use_container_width=True)

csv_out = flagged_df[show_cols].to_csv(index=False).encode("utf-8")
st.download_button("Download Flagged Transactions CSV", csv_out, "flagged_transactions.csv", "text/csv")

with st.expander("View Full Scored Dataset"):
    full_cols = [c for c in df.columns] + ["_risk_score", "_flagged"]
    st.dataframe(data[full_cols].rename(columns={"_risk_score": "risk_score", "_flagged": "flagged"}),
                 use_container_width=True)
