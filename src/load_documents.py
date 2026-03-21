# src/load_documents.py
# Loads the news CSV from Project 1 and converts
# each article into a LangChain Document object

import pandas as pd
import glob
import os
from langchain_core.documents import Document


def load_news_documents(data_folder="data"):
    """
    Finds the most recent CSV in the data/ folder and
    converts each row into a LangChain Document.
    """
    # Find all CSVs in the data folder
    csv_files = glob.glob(os.path.join(data_folder, "*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV files found in data/ folder. "
            "Copy a CSV from Project 1's data/ folder first."
        )

    # Use the most recent CSV file
    latest_csv = max(csv_files, key=os.path.getmtime)
    print(f"Loading: {latest_csv}")

    df = pd.read_csv(latest_csv)
    print(f"Found {len(df)} articles")

    documents = []
    for _, row in df.iterrows():
        # Combine fields into one rich text block per article
        content = f"""
Title: {row.get('title', '')}
Source: {row.get('source', '')}
Published: {row.get('published_at', '')}
Sentiment: {row.get('sentiment', '')}
Confidence: {row.get('confidence', '')}
Key Topics: {row.get('key_topics', '')}
Summary: {row.get('summary', '')}
URL: {row.get('url', '')}
""".strip()

        # Metadata lets us filter later
        metadata = {
            "title": str(row.get("title", "")),
            "sentiment": str(row.get("sentiment", "")),
            "source": str(row.get("source", "")),
            "url": str(row.get("url", ""))
        }

        documents.append(Document(page_content=content, metadata=metadata))

    return documents