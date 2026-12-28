"""AI Review Intelligence — live app.
Upload any reviews CSV -> AI sentiment + complaint topics -> dashboard.
Run: streamlit run app.py
"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Review Intelligence", layout="wide")
st.title("AI Review Intelligence")
st.caption("Upload any reviews CSV → AI analyses → dashboard instantly · by Nakidi Rahul")

POS = ["good","great","excellent","amazing","love","perfect","fast","happy","best","bom","otimo","excelente","perfeito","adorei","rapido","recomendo"]
NEG = ["bad","worst","late","delay","damaged","broken","wrong","refund","never","poor","terrible","ruim","atras","quebrad","defeito","errado","reembolso","demora","pessimo","nao chegou"]
TOPICS = {
    "Late / not delivered": ["late","delay","atras","demora","nao chegou","entrega","prazo"],
    "Product quality / damaged": ["damaged","broken","quality","quebrad","defeito","danific"],
    "Wrong / missing item": ["wrong","missing","errado","diferente","faltando"],
    "Refund / cancellation": ["refund","cancel","reembolso","estorno","devolu"],
    "Price / freight": ["price","expensive","freight","frete","caro","preco"],
    "Support / no response": ["support","response","atendimento","resposta","contato"],
}
SAMPLE = pd.DataFrame({
    "review": ["Produto nao chegou, entrega atrasada", "Excelente, entrega rapido, recomendo",
               "Veio quebrado, defeito", "Muito bom, perfeito", "Produto errado, quero reembolso",
               "Otimo, chegou rapido", "Nao chegou, atendimento sem resposta", "Perfeito, maravilhoso"],
    "rating": [1, 5, 1, 5, 1, 5, 1, 5]})

uploaded = st.file_uploader("Upload reviews CSV (text column: review / text / comment; optional rating)", type="csv")
df = pd.read_csv(uploaded) if uploaded else (SAMPLE if st.button("Try sample Olist reviews") else None)

if df is not None:
    text_col = next((c for c in df.columns if c.lower() in
                     ["review", "review_comment_message", "text", "comment", "review_text"]), None)
    if not text_col:
        st.error("No review text column found. Name it review / text / comment.")
    else:
        rating_col = next((c for c in df.columns if c.lower() in ["review_score", "rating", "score", "stars"]), None)
        df = df[df[text_col].notna()].copy()
        def label(row):
            if rating_col and pd.notna(row[rating_col]):
                return "positive" if row[rating_col] >= 4 else "negative" if row[rating_col] <= 2 else "neutral"
            t = str(row[text_col]).lower()
            s = sum(w in t for w in POS) - sum(w in t for w in NEG)
            return "positive" if s > 0 else "negative" if s < 0 else "neutral"
        df["sentiment"] = df.apply(label, axis=1)
        neg = df[df["sentiment"] == "negative"]
        topics = {k: int(neg[text_col].str.lower().apply(lambda t: any(w in t for w in ws)).sum())
                  for k, ws in TOPICS.items()}
        top = max(topics, key=topics.get)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Reviews", f"{len(df):,}")
        c2.metric("Positive", f"{(df.sentiment=='positive').mean()*100:.0f}%")
        c3.metric("Negative", f"{(df.sentiment=='negative').mean()*100:.0f}%")
        c4.metric("Avg Rating", f"{df[rating_col].mean():.2f} ★" if rating_col else "—")
        c5.metric("Top Complaint", top if topics[top] else "None")
        st.info(f"Top complaint: **{top}** in {topics[top]} negative reviews. "
                f"Manual reading at 30s/review = {len(df)*30/3600:.1f} hours; AI did it instantly.")
        st.subheader("Complaint Topics")
        st.bar_chart(pd.Series(topics).sort_values(ascending=False))
        st.subheader("Sentiment Split")
        st.bar_chart(df["sentiment"].value_counts())
        st.subheader("Negative Reviews — act first")
        st.dataframe(neg[[text_col] + ([rating_col] if rating_col else [])].head(20))
