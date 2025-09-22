# Part 1: Load and Explore the Dataset

import pandas as pd

# Load metadata.csv (make sure it's in the same folder)
try:
    df = pd.read_csv("metadata.csv")
except FileNotFoundError:
    print("❌ metadata.csv file not found. Please place it in the same directory.")
    exit()

# Display first few rows
print("First 5 rows:")
print(df.head())

# Explore structure
print("\nDataset Info:")
print(df.info())

print("\nShape of dataset (rows, columns):")
print(df.shape)

# Missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Basic statistics (numerical columns only)
print("\nBasic statistics for numerical columns:")
print(df.describe())


# Part 2: Data Cleaning and Preparation

# Convert publish_time to datetime
if "publish_time" in df.columns:
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    # Extract year for time-based analysis
    df["year"] = df["publish_time"].dt.year
else:
    print("⚠️ Column 'publish_time' not found in dataset.")

# Create a new column: abstract word count
if "abstract" in df.columns:
    df["abstract_word_count"] = df["abstract"].fillna("").apply(lambda x: len(str(x).split()))
else:
    print("⚠️ Column 'abstract' not found in dataset.")

# Handle missing values (example: drop rows where title or publish_time is missing)
important_cols = ["title", "publish_time"]
df_clean = df.dropna(subset=important_cols)

print("\n✅ Data cleaned. New shape after dropping rows with missing title/publish_time:")
print(df_clean.shape)

# Show summary of years
if "year" in df_clean.columns:
    print("\nPublication years summary:")
    print(df_clean["year"].value_counts().sort_index())

# Part 3: Data Analysis and Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

plt.style.use("seaborn-v0_8")

# 1. Publications over time (line chart)
if "year" in df_clean.columns:
    year_counts = df_clean["year"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.plot(year_counts.index, year_counts.values, marker="o", color="blue")
    plt.title("Publications Over Time")
    plt.xlabel("Year")
    plt.ylabel("Number of Publications")
    plt.grid(True)
    plt.show()

# 2. Top publishing journals (bar chart)
if "journal" in df_clean.columns:
    top_journals = df_clean["journal"].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_journals.values, y=top_journals.index, palette="viridis")
    plt.title("Top 10 Publishing Journals")
    plt.xlabel("Number of Publications")
    plt.ylabel("Journal")
    plt.show()

# 3. Word Cloud of paper titles
if "title" in df_clean.columns:
    text = " ".join(df_clean["title"].dropna().astype(str).tolist())
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud of Paper Titles")
    plt.show()

# 4. Distribution of papers by source (bar chart)
if "source_x" in df_clean.columns:
    source_counts = df_clean["source_x"].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=source_counts.values, y=source_counts.index, palette="magma")
    plt.title("Top 10 Sources of Papers")
    plt.xlabel("Number of Papers")
    plt.ylabel("Source")
    plt.show()
