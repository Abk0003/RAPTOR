import os
from pathlib import Path
from io import StringIO
import requests
import pandas as pd

OPENPHISH_FEED = "https://openphish.com/feed.txt"
MAJESTIC_FEED = "https://downloads.majestic.com/majestic_million.csv"
N_LEGIT = int(os.getenv("N_LEGIT", 10_000))
DATA_DIR = Path("data")

def fetch_text(url, timeout=15):
    resp = requests.get(url, headers={"User-Agent": "phish-detector/0.1"}, timeout=timeout)
    resp.raise_for_status()
    return resp.text

def collect_phishing():
    print("fetching phishing URLs from OpenPhish...")
    text = fetch_text(OPENPHISH_FEED)
    urls = [u.strip() for u in text.splitlines() if u.strip()]
    df = pd.DataFrame({"url": urls, "label": 1})
    df = df.drop_duplicates()
    print(f"collected {len(df)} phishing URLs")
    return df

def collect_legitimate():
    print("fetching legitimate domains from Majestic Million...")
    text = fetch_text(MAJESTIC_FEED)
    df = pd.read_csv(StringIO(text))
    # handle possible column name variations
    domain_col = [c for c in df.columns if c.lower() == "domain"]
    if not domain_col:
        raise ValueError("Domain column not found in Majestic CSV")
    legitimate = df[[domain_col[0]]].rename(columns={domain_col[0]: "url"})
    legitimate["label"] = 0
    legitimate["url"] = "https://" + legitimate["url"].astype(str).str.strip()
    legitimate = legitimate.head(N_LEGIT).drop_duplicates()
    print(f"collected {len(legitimate)} legitimate domains")
    return legitimate

def save_data(phishing_df, legitimate_df):
    raw_dir = DATA_DIR / "raw"
    processed_dir = DATA_DIR / "processed"
    embeddings_dir = DATA_DIR / "embeddings"
    for d in (raw_dir, processed_dir, embeddings_dir):
        d.mkdir(parents=True, exist_ok=True)

    phishing_df.to_csv(raw_dir / "phishing.csv", index=False, encoding="utf-8")
    legitimate_df.to_csv(raw_dir / "legitimate.csv", index=False, encoding="utf-8")

    combined = pd.concat([phishing_df, legitimate_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    combined.to_csv(raw_dir / "combined.csv", index=False, encoding="utf-8")

    print("\ndataset summary:")
    print(f"phishing URLs:    {len(phishing_df)}")
    print(f"legitimate URLs:  {len(legitimate_df)}")
    print(f"total:            {len(combined)}")
    print("\nsaved to data/raw/")

def main():
    try:
        phishing_df = collect_phishing()
        legitimate_df = collect_legitimate()
    except Exception as e:
        print(f"data collection failed: {e}")
        return
    save_data(phishing_df, legitimate_df)

if __name__ == "__main__":
    main()