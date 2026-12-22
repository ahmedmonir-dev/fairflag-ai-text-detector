# Cleaning.py
# Purpose: Clean + preprocess a two-column dataset (text, generated) for AI-vs-Human detection,
#          run full EDA on features, compute correlations with label, standardize/bin features,
#          and save cleaned dumps and artifacts. (No tokenization here.)

import os
import re
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import pointbiserialr

# 0) Config
# Raw input and cleaned datasets live in data/; EDA reports and plots go to artifacts/eda/.
DATA_DIR = os.environ.get("DATA_DIR", "data")
IN_CSV = os.path.join(DATA_DIR, "AI_Human.csv")
OUT_DIR = os.path.join(os.environ.get("ARTIFACTS_DIR", "artifacts"), "eda")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Output files
CLEAN_DUMP = os.path.join(DATA_DIR, "AI_Human_Cleaned.csv")
FEATURES_DUMP = os.path.join(DATA_DIR, "AI_Human_Features.csv")
FEATURES_STD_DUMP = os.path.join(DATA_DIR, "AI_Human_Features_Standardized.csv")
MISSING_DUMP = os.path.join(OUT_DIR, "missing_values.csv")
DESC_DUMP = os.path.join(OUT_DIR, "feature_describe.csv")
CORR_DUMP = os.path.join(OUT_DIR, "feature_pointbiserial_corr.csv")
MI_DUMP = os.path.join(OUT_DIR, "feature_mutual_info.csv")
META_DUMP = os.path.join(OUT_DIR, "prep_metadata.json")

MIN_TEXT_LEN = 1  # filter out rows with empty/near-empty text post-clean

# 1) Load
df = pd.read_csv(IN_CSV)

# Basic checks
assert "text" in df.columns, "Input must contain a 'text' column."  # text data
assert "generated" in df.columns, "Input must contain a 'generated' column (0/1)."  # label column

# Ensure labels are ints 0/1
if df["generated"].dtype not in (np.int64, np.int32, int, np.int8, np.int16):
    df["generated"] = df["generated"].astype(int)


# 2) Clean text (light normalization)
def clean_text(t: str) -> str:
    t = str(t)
    t = t.lower()
    t = re.sub(r"<[^>]+>", " ", t)  # strip HTML tags
    t = re.sub(r"http\S+|www\S+", " ", t)  # URLs
    t = re.sub(r"\S+@\S+\.\S+", " ", t)  # emails
    t = re.sub(r"[\r\n\t]+", " ", t)  # control whitespace
    t = re.sub(r"\s+", " ", t)  # collapse spaces
    return t.strip()


# Drop obvious NA, then clean
df = df.dropna(subset=["text"])
df["clean_text"] = df["text"].apply(clean_text)

# Drop duplicates on cleaned text
before = len(df)
df = df.drop_duplicates(subset=["clean_text"]).copy()
after = len(df)

# Filter near-empty
df["text_length"] = df["clean_text"].str.len()
df = df[df["text_length"] >= MIN_TEXT_LEN].copy()


# 3) Derived features
def sentence_count(s: str) -> int:
    # naive split by punctuation
    parts = re.split(r"[.!?]+", s)
    return int(sum(1 for p in parts if p.strip()))  # count non-empty parts


def count_pattern(s: str, pattern: str) -> int:
    return len(re.findall(pattern, s))  # count occurrences of regex pattern


def safe_div(a, b):
    return (a / b) if b else 0.0  # avoid div-by-zero


def unique_word_count(s: str) -> int:
    words = [w for w in s.split() if w]
    return len(set(words))  # unique words


def stopword_count(s: str) -> int:
    words = [w for w in s.split() if w]
    return sum(1 for w in words if w in ENGLISH_STOP_WORDS)  # count stopwords


# core counts
df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()))  # Word count
df["avg_word_len"] = df.apply(
    lambda r: safe_div(r["text_length"], r["word_count"]), axis=1
)  # Avg word length
df["sentence_count"] = df["clean_text"].apply(sentence_count)  # Sentence count

# character class features
df["digit_count"] = df["clean_text"].apply(lambda x: sum(ch.isdigit() for ch in x))  # digits count
df["upper_count"] = df["text"].apply(
    lambda x: sum(ch.isupper() for ch in str(x))
)  # uppercase count (from original text)
df["punct_count"] = df["clean_text"].apply(
    lambda x: count_pattern(x, r"[^\w\s]")
)  # punctuation count

# ratios
df["digit_ratio"] = df.apply(
    lambda r: safe_div(r["digit_count"], r["text_length"]), axis=1
)  # digits / chars
df["upper_ratio"] = df.apply(
    lambda r: safe_div(r["upper_count"], max(1, len(str(r["text"])))), axis=1
)  # uppercase / chars (orig text)
df["punct_ratio"] = df.apply(
    lambda r: safe_div(r["punct_count"], r["text_length"]), axis=1
)  # punctuation / chars
df["sent_per_100w"] = df.apply(
    lambda r: 100 * safe_div(r["sentence_count"], r["word_count"]), axis=1
)  # sentences per 100 words

# lexical diversity
df["unique_words"] = df["clean_text"].apply(unique_word_count)  # unique word count
df["type_token_ratio"] = df.apply(
    lambda r: safe_div(r["unique_words"], r["word_count"]), axis=1
)  # TTR

# stopwords
df["stopword_count"] = df["clean_text"].apply(stopword_count)  # stopword count
df["stopword_ratio"] = df.apply(
    lambda r: safe_div(r["stopword_count"], r["word_count"]), axis=1
)  # stopwords / words

df["very_short_flag"] = (df["word_count"] < 3).astype(int)  # very short texts

# 4) EDA summaries (prints + CSVs)
# Missing values report
missing = (
    df.isna().sum().sort_values(ascending=False).rename("missing_count").to_frame()
)  # count missing
missing["missing_ratio"] = (missing["missing_count"] / len(df)).round(6)  # ratio
missing.to_csv(MISSING_DUMP, index=True)

print("\n=== DATA INFO ===")
print(df.info())

print("\n=== LABEL BALANCE ===")
print(df["generated"].value_counts(dropna=False))
print(df["generated"].value_counts(normalize=True).round(4))

desc_cols = [
    "text_length",
    "word_count",
    "avg_word_len",
    "sentence_count",
    "digit_count",
    "upper_count",
    "punct_count",
    "digit_ratio",
    "upper_ratio",
    "punct_ratio",
    "sent_per_100w",
    "unique_words",
    "type_token_ratio",
    "stopword_count",
    "stopword_ratio",
]
desc = df[desc_cols].describe().T
desc.to_csv(DESC_DUMP)
print("\n=== FEATURE DESCRIBE (saved) ===")
print(desc)

# 5) Correlation with label (numeric features only)
numeric_cols = desc_cols  # all engineered numeric features
corr_rows = []
for col in numeric_cols:
    try:
        r, p = pointbiserialr(df[col].values, df["generated"].values)
        corr_rows.append({"feature": col, "pointbiserial_r": float(r), "p_value": float(p)})
    except Exception as e:
        corr_rows.append({"feature": col, "pointbiserial_r": np.nan, "p_value": np.nan})
corr_df = pd.DataFrame(corr_rows).sort_values("pointbiserial_r", ascending=False)
corr_df.to_csv(CORR_DUMP, index=False)
print("\n=== POINT-BISERIAL CORRELATIONS WITH LABEL (saved) ===")
print(corr_df.head(10))

# Mutual information (nonparametric importance)
X_mi = df[numeric_cols].fillna(0.0).values
y = df["generated"].values
try:
    mi_vals = mutual_info_classif(X_mi, y, discrete_features=False, random_state=42)
    mi_df = pd.DataFrame({"feature": numeric_cols, "mutual_info": mi_vals}).sort_values(
        "mutual_info", ascending=False
    )
    mi_df.to_csv(MI_DUMP, index=False)
    print("\n=== MUTUAL INFORMATION (saved) ===")
    print(mi_df.head(10))
except Exception as e:
    print("Mutual information skipped:", e)

# 6) Standardization + (optional) binning
features_df = df[numeric_cols].copy()
scaler = StandardScaler()
features_std = scaler.fit_transform(features_df.fillna(0.0).values)
features_std_df = pd.DataFrame(
    features_std, columns=[f"{c}_z" for c in numeric_cols], index=df.index
)

# binning for two interpretable features
# try:
#     df["text_length_decile"] = pd.qcut(df["text_length"], q=10, labels=False, duplicates="drop")
#     df["word_count_decile"] = pd.qcut(df["word_count"], q=10, labels=False, duplicates="drop")
# except Exception as e:
#     print("Binning skipped:", e)

# 7) Save cleaned dataset + features
# Minimal cleaned dump (meets “dump of the cleaned dataset”)
clean_cols = ["clean_text", "generated"]
df[clean_cols].to_csv(CLEAN_DUMP, index=False)

# Full features table (raw numeric features + label)
full_feat = pd.concat([df[["generated"]], features_df], axis=1)
full_feat.to_csv(FEATURES_DUMP, index=False)

# Standardized features (z-scored)
std_feat_out = pd.concat([df[["generated"]], features_std_df], axis=1)
std_feat_out.to_csv(FEATURES_STD_DUMP, index=False)


# 8) Plots (saved to artifacts/plots)
def save_hist(series: pd.Series, title: str, xlabel: str, fname: str, bins=50):
    plt.figure()
    series.hist(bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, fname))
    plt.close()


def save_box_by_label(series: pd.Series, label: pd.Series, title: str, xlabel: str, fname: str):
    plt.figure()
    data = [series[label == 0], series[label == 1]]
    plt.boxplot(data, labels=["Human(0)", "AI(1)"], showfliers=False)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("value")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, fname))
    plt.close()


# Label balance
plt.figure()
df["generated"].value_counts().sort_index().plot(kind="bar")
plt.title("Label Distribution (0=Human, 1=AI)")
plt.xlabel("generated")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "label_distribution.png"))
plt.close()

# A few key histograms
save_hist(df["text_length"], "Text Lengths", "characters", "hist_text_length.png")
save_hist(df["word_count"], "Word Counts", "words", "hist_word_count.png")
save_hist(df["avg_word_len"], "Average Word Length", "chars/word", "hist_avg_word_len.png")
save_hist(df["sentence_count"], "Sentence Counts", "sentences", "hist_sentence_count.png")
save_hist(df["type_token_ratio"], "Type-Token Ratio", "ratio", "hist_type_token_ratio.png")
save_hist(df["stopword_ratio"], "Stopword Ratio", "ratio", "hist_stopword_ratio.png")

# Boxplots vs label for separability intuition
for col in [
    "text_length",
    "word_count",
    "avg_word_len",
    "sentence_count",
    "type_token_ratio",
    "stopword_ratio",
    "digit_ratio",
    "punct_ratio",
    "sent_per_100w",
]:
    save_box_by_label(df[col], df["generated"], f"{col} by Label", col, f"box_{col}_by_label.png")

# 9) Metadata
meta = {
    "input_rows": int(before),
    "rows_after_dedup": int(after),
    "final_rows": int(len(df)),
    "class_balance": df["generated"].value_counts(normalize=True).to_dict(),
    "cleaning_steps": [
        "lowercasing",
        "strip HTML tags",
        "remove URLs and emails",
        "normalize whitespace",
        "drop NA text rows",
        "drop duplicates on cleaned text",
        f"filter texts with length < {MIN_TEXT_LEN}",
    ],
    "engineered_features": numeric_cols,
    "standardized_features_suffix": "_z",
    "binned_features": ["text_length_decile", "word_count_decile"],
    "artifacts": {
        "clean_dump": os.path.abspath(CLEAN_DUMP),
        "features_dump": os.path.abspath(FEATURES_DUMP),
        "features_standardized_dump": os.path.abspath(FEATURES_STD_DUMP),
        "missing_values_csv": os.path.abspath(MISSING_DUMP),
        "feature_describe_csv": os.path.abspath(DESC_DUMP),
        "pointbiserial_corr_csv": os.path.abspath(CORR_DUMP),
        "mutual_info_csv": os.path.abspath(MI_DUMP),
        "plots_dir": os.path.abspath(PLOTS_DIR),
    },
}
with open(META_DUMP, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("\n=== SAVED ARTIFACTS ===")
for k, v in meta["artifacts"].items():
    print(f"- {k}: {v}")

print("\nDone. (No tokenization performed.)")
