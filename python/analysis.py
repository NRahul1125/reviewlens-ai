"""AI Review Intelligence — Olist customer reviews.
Problem: analysts cannot manually read tens of thousands of reviews.
AI/NLP classifies sentiment, groups complaint topics, and an ML model
flags orders at risk of a 1-2 star review, so action is faster.
"""
import json, re, time, unicodedata
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "olist-ecommerce" / "data" / "raw"
start = time.time()

reviews = pd.read_csv(RAW / "olist_order_reviews_dataset.csv")
orders = pd.read_csv(RAW / "olist_orders_dataset.csv")
customers = pd.read_csv(RAW / "olist_customers_dataset.csv")
items = pd.read_csv(RAW / "olist_order_items_dataset.csv")

# One latest review per order, delivered orders only
reviews["review_creation_date"] = pd.to_datetime(reviews["review_creation_date"])
reviews = reviews.sort_values("review_creation_date").drop_duplicates("order_id", keep="last")
orders = orders[orders["order_status"] == "delivered"].copy()
for c in ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]:
    orders[c] = pd.to_datetime(orders[c])
orders["delay_days"] = (orders["order_delivered_customer_date"].dt.normalize()
                        - orders["order_estimated_delivery_date"].dt.normalize()).dt.days
orders["delivery_days"] = (orders["order_delivered_customer_date"]
                           - orders["order_purchase_timestamp"]).dt.total_seconds() / 86400
orders["is_late"] = (orders["delay_days"] > 0).astype(int)
orders["month"] = orders["order_purchase_timestamp"].dt.to_period("M").astype(str)

item_agg = items.groupby("order_id").agg(price=("price", "sum"), freight=("freight_value", "sum"),
                                         items=("order_item_id", "count")).reset_index()
df = (reviews.merge(orders, on="order_id")
      .merge(customers[["customer_id", "customer_state"]], on="customer_id")
      .merge(item_agg, on="order_id", how="left"))
df["text"] = (df["review_comment_title"].fillna("") + " " + df["review_comment_message"].fillna("")).str.strip()
text_df = df[df["text"].str.len() >= 3].copy()
df["sentiment"] = pd.cut(df["review_score"], [0, 2, 3, 5], labels=["negative", "neutral", "positive"])
text_df["sentiment"] = pd.cut(text_df["review_score"], [0, 2, 3, 5], labels=["negative", "neutral", "positive"])

# --- 1. AI sentiment model: TF-IDF + Logistic Regression (positive vs negative text) ---
binary = text_df[text_df["sentiment"].isin(["positive", "negative"])].copy()
X_train, X_test, y_train, y_test = train_test_split(
    binary["text"], (binary["sentiment"] == "positive").astype(int),
    test_size=0.2, random_state=42, stratify=(binary["sentiment"] == "positive"))
sentiment_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_features=20000)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
sentiment_model.fit(X_train, y_train)
pred = sentiment_model.predict(X_test)
sentiment_accuracy = accuracy_score(y_test, pred)
sentiment_f1 = f1_score(y_test, pred)

# --- 2. Complaint topics: Portuguese keyword groups over negative reviews ---
def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
TOPICS = {
    "Late / not delivered": ["atras", "nao chegou", "não chegou", "entrega", "prazo", "demora", "recebi"],
    "Product quality / damaged": ["quebrad", "defeito", "danific", "qualidade", "estragad", "nao funciona", "não funciona"],
    "Wrong / missing item": ["errado", "diferente", "faltando", "incompleto", "trocaram"],
    "Refund / cancellation": ["reembolso", "estorno", "cancel", "devolu", "dinheiro de volta"],
    "Price / freight": ["frete", "caro", "preco", "preço"],
    "Support / no response": ["atendimento", "resposta", "contato", "ninguem", "ninguém"],
}
neg = text_df[text_df["sentiment"] == "negative"].copy()
neg["norm_text"] = neg["text"].map(norm)
topic_rows = []
for topic, keys in TOPICS.items():
    keys_n = [norm(k) for k in keys]
    mask = neg["norm_text"].apply(lambda t: any(k in t for k in keys_n))
    topic_rows.append({"topic": topic, "negative_reviews": int(mask.sum()),
                       "share_of_negative_text_pct": round(mask.mean() * 100, 1),
                       "avg_review": round(neg.loc[mask, "review_score"].mean(), 2) if mask.any() else None})
topics = pd.DataFrame(topic_rows).sort_values("negative_reviews", ascending=False)

# --- 3. ML risk model: predict 1-2 star review from order features ---
risk = df.dropna(subset=["delay_days", "delivery_days", "price"]).copy()
risk["low_review"] = (risk["review_score"] <= 2).astype(int)
features_num = ["delay_days", "delivery_days", "is_late", "price", "freight", "items"]
features_cat = ["customer_state"]
X = risk[features_num + features_cat]; y = risk["low_review"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), features_num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), features_cat)])
risk_model = Pipeline([("pre", pre),
                       ("clf", RandomForestClassifier(n_estimators=200, max_depth=10,
                                                      class_weight="balanced", random_state=42, n_jobs=-1))])
risk_model.fit(Xtr, ytr)
risk_proba = risk_model.predict_proba(Xte)[:, 1]
risk_auc = roc_auc_score(yte, risk_proba)
# Top-decile capture: of orders flagged riskiest 10%, how many truly gave low review
flag = pd.Series(risk_proba).rank(pct=True) >= 0.9
top_decile_precision = yte.reset_index(drop=True)[flag].mean()
low_capture = yte.reset_index(drop=True)[flag].sum() / yte.sum()

monthly = (df[df["month"].between("2017-01", "2018-08")]
           .groupby("month").agg(orders=("order_id", "count"), avg_review=("review_score", "mean"),
                                 negative_pct=("sentiment", lambda s: (s == "negative").mean() * 100),
                                 late_pct=("is_late", lambda s: s.mean() * 100)).reset_index())

elapsed = time.time() - start
# Manual baseline assumption, stated openly: 30 seconds to read+classify one review
manual_hours = len(text_df) * 30 / 3600
results = {
    "delivered_orders_with_review": int(len(df)),
    "text_reviews_analysed": int(len(text_df)),
    "sentiment_counts": df["sentiment"].value_counts().to_dict(),
    "sentiment_model_accuracy": round(float(sentiment_accuracy), 4),
    "sentiment_model_f1": round(float(sentiment_f1), 4),
    "risk_model_auc": round(float(risk_auc), 4),
    "top_decile_flagged_low_review_pct": round(float(top_decile_precision * 100), 1),
    "low_reviews_captured_in_top_decile_pct": round(float(low_capture * 100), 1),
    "pipeline_seconds": round(elapsed, 1),
    "manual_baseline_hours_at_30s_per_review": round(manual_hours, 1),
}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "results.json").write_text(json.dumps(results, indent=2))
topics.to_csv(ROOT / "reports" / "complaint_topics.csv", index=False)
monthly.to_csv(ROOT / "reports" / "monthly_sentiment.csv", index=False)
print(json.dumps(results, indent=2))
print(topics.to_string(index=False))
