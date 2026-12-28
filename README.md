# ReviewLens AI

**Know why customers are unhappy. In seconds.**

Free tool for everyone — sellers, restaurants, apps, hotels, anyone with customer reviews.
Upload a reviews CSV and AI instantly shows sentiment, top complaint topics, an insight, and the worst reviews to act on first. No sign-up, no data skills needed.

**Live site:** https://reviewlens-ai-two.vercel.app/

## How it works
1. Upload any reviews CSV (text column: `review` / `text` / `comment`, optional `rating`), or try the sample.
2. AI reads every review, marks happy/unhappy, and groups complaints: delivery, quality, wrong item, refund, price, support.
3. Dashboard shows your #1 problem first, with charts and the most negative reviews.

## The analysis behind it
Built and validated on the Olist Brazilian e-commerce dataset (Kaggle):
- 40,279 text reviews analysed
- Sentiment model (TF-IDF + Logistic Regression): **93.2% accuracy, F1 0.95**
- Top complaint: delivery — **50.1%** of negative reviews
- Low-review risk model (Random Forest): **AUC 0.75**, flagging the riskiest 10% of orders captures 41% of 1–2 star reviews
- Manual reading at 30s/review ≈ 336 hours; AI pipeline ≈ 26 seconds

## Run locally
- Website: open `index.html` in a browser.
- Streamlit version: `pip install -r requirements.txt && streamlit run app.py`
- Full analysis: `python python/analysis.py` (expects Olist raw CSVs in `../olist-ecommerce/data/raw/`)

## Tools
Python · Pandas · Scikit-learn · TF-IDF · Logistic Regression · Random Forest · HTML/CSS/JS

Made by [Nakidi Rahul](https://github.com/NRahul1125) · [LinkedIn](https://linkedin.com/in/nakidi-rahul)
