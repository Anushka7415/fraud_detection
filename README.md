# Bank Transaction Fraud Detection Dashboard

A Streamlit dashboard that scores uploaded transaction CSVs for fraud risk using ML.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

This opens the dashboard in your browser (usually `http://localhost:8501`).

## How to use

1. Upload a transaction CSV in the sidebar (or try `sample_data.csv` included here).
2. Map your columns: which one is the **amount**, **timestamp**, **account/customer id**,
   and — if you have historical fraud labels (0/1) — the **label column**.
3. The app automatically picks the model:
   - **If you have a label column** → trains a supervised RandomForest classifier
     and shows accuracy, ROC-AUC, confusion matrix, and feature importance.
   - **If you don't** → uses an unsupervised Isolation Forest to flag anomalies,
     with an adjustable expected fraud rate slider.
4. View KPIs, risk score distribution, amount comparisons, transactions over time,
   and a table of the top flagged transactions.
5. Download the flagged transactions as CSV.

## Files

- `app.py` — the Streamlit dashboard
- `requirements.txt` — Python dependencies
- `sample_data.csv` — 2,000 synthetic transactions (60 labeled as fraud) for testing

## Notes on the model

Features engineered per transaction:
- Transaction amount (raw + log-scaled)
- Deviation (z-score) of amount from that account's historical average
- Hour of day, day of week, whether it's a "night" transaction
- Transaction frequency for that account

You can extend this easily — e.g. add merchant-category risk, device/IP mismatch,
geolocation distance between consecutive transactions, or velocity checks
(number of transactions in the last N minutes).
