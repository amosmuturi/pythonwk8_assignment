# Part 4: Streamlit App
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Load cleaned dataset
@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv")
    # Minimal cleaning
    if "publish_time" in df.columns:
        df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
        df["year"] = df["publish_time"].dt.year
    return df

df = load_data()

# --- Streamlit Layout ---
st.title("CORD-19 Data Explorer")
st.write("Interactive exploration of COVID-19 research papers (metadata.csv)")

# Show a preview of the data
if st.checkbox("Show raw data"):
    st.dataframe(df.head(50))

# Filter by year range
if "year" in df.columns:
    min_year, max_year = int(df["year"].min()), int(df["year"].max())
    year_range = st.slider("Select year range", min_year, max_year, (2020, 2021))
    df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]

# Publications over time
if "year" in df.columns:
    year_counts = df["year"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(year_counts.index, year_counts.values, marker="o", color="blue")
    ax.set_title("Publications Over Time")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Publications")
    st.pyplot(fig)

# Top publishing journals
if "journal" in df.columns:
    st.subheader("Top Publishing Journals")
    top_journals = df["journal"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax, palette="viridis")
    ax.set_title("Top 10 Journals")
    ax.set_xlabel("Number of Publications")
    ax.set_ylabel("Journal")
    st.pyplot(fig)

# Word Cloud of titles
if "title" in df.columns:
    st.subheader("Word Cloud of Paper Titles")
    text = " ".join(df["title"].dropna().astype(str).tolist())
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

# Sources of papers
if "source_x" in df.columns:
    st.subheader("Top Sources of Papers")
    top_sources = df["source_x"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=top_sources.values, y=top_sources.index, ax=ax, palette="magma")
    ax.set_title("Top 10 Sources")
    ax.set_xlabel("Number of Papers")
    ax.set_ylabel("Source")
    st.pyplot(fig)

st.success("✅ Data exploration complete! Use the controls above to filter and explore.")
