import os
import re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime

# ==============================
# Config
# ==============================
file_path = "/Users/sujiththota/Downloads/Python/Research/emotion_scores_per_profile/emotion_scores_depressed_user_elsdraeger.xlsx"
OUTPUT_ROOT = Path("/Users/sujiththota/Downloads/Python/Research/visualizations/depressed_user_viz")  # change if you like
SHOW_PLOTS = False  # True = also display; False = only save
FIG_DPI = 150

# ==============================
# Helpers
# ==============================
def extract_profile_from_excel_path(p: str, df: pd.DataFrame) -> str:
    """
    Primary: everything after 'user_' in the Excel filename (before extension).
      e.g., emotion_scores_happy_user_benny.engel_.xlsx -> benny.engel_
    Fallbacks (if file has no 'user_'):
      1) Try df columns that might contain a username/profile
      2) Parent folder name
      3) Excel stem name
    """
    path = Path(p)
    stem = path.stem

    m = re.search(r"user_(.+)$", stem, flags=re.IGNORECASE)
    if m:
        profile = m.group(1)
    else:
        # common column candidates
        for col in ["Profile", "Profile Name", "Username", "User", "Account", "Handle"]:
            if col in df.columns and pd.notna(df[col]).any():
                profile = str(df[col].dropna().iloc[0])
                break
        else:
            # parent folder name if not root, else stem
            profile = path.parent.name if path.parent.name else stem

    # sanitize to be a safe folder name
    profile = re.sub(r"[^\w\-. ]+", "_", str(profile)).strip("_")
    return profile or "unknown_profile"

def save_dir_for_profile(profile: str) -> Path:
    outdir = OUTPUT_ROOT / profile
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir

def save_fig(out_dir: Path, filename: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"{filename}.png"
    plt.tight_layout()
    plt.savefig(fp, dpi=FIG_DPI, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

# ==============================
# Load the Excel file
# ==============================
df = pd.read_excel(file_path)

# Clean column names
df.rename(columns=lambda x: x.strip().replace('-', '').strip(), inplace=True)

# Extract timestamp from filename in "Media Name"
def extract_timestamp(filename):
    try:
        date_time_part = filename.split("_UTC")[0]
        date, time = date_time_part.split("_")
        time = time.replace("-", ":")
        return datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M:%S")
    except Exception as e:
        # print(f"Error processing filename '{filename}': {e}")
        return None

# Apply timestamp extraction
df['Timestamp'] = df['Media Name'].apply(extract_timestamp)
df = df.dropna(subset=['Timestamp'])
df_sorted = df.sort_values(by='Timestamp').copy()
df_sorted.set_index('Timestamp', inplace=True)

# Figure output folder (per profile)
profile = extract_profile_from_excel_path(file_path, df)
out_dir = save_dir_for_profile(profile)

# Emotion columns
emotion_columns = ['Happiness', 'Sadness', 'Fear', 'Disgust', 'Anger', 'Surprise']

# Clean and convert emotion columns to numeric
for col in emotion_columns:
    df_sorted[col] = pd.to_numeric(df_sorted[col], errors='coerce')

# Drop rows where all emotion scores are NaN
df_sorted.dropna(subset=emotion_columns, how='all', inplace=True)

# ==============================
# 1) Naive Rolling Average Plot
# ==============================
rolling_avg = df_sorted[emotion_columns].rolling(window=5, min_periods=1).mean()

plt.figure(figsize=(12, 6))
for emotion in emotion_columns:
    plt.plot(rolling_avg.index, rolling_avg[emotion], label=emotion, linewidth=2)

diagnosis_date = pd.to_datetime("2021-11-30")
plt.axvline(diagnosis_date, color='purple', linestyle='--', linewidth=2, label='Diagnosis Date')
plt.title(f"Smoothed Emotion Trends (5-Post Rolling Avg) — {profile}")
plt.xlabel("Time")
plt.ylabel("Emotion Score")
plt.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
plt.grid(True)
plt.xticks(rotation=45)
save_fig(out_dir, f"{profile}_rolling_avg")

# ==============================
# 2) Weekly Emotion Intensity Heatmap
# ==============================
weekly_avg = df_sorted[emotion_columns].resample('W').mean()

plt.figure(figsize=(12, 5))
sns.heatmap(weekly_avg.T, cmap='coolwarm', annot=False, fmt=".2f")
plt.title(f"Weekly Emotion Intensity Heatmap — {profile}")
plt.xlabel("Week")
plt.ylabel("Emotion")
save_fig(out_dir, f"{profile}_weekly_heatmap")

# ==============================
# 3) Raw Emotion Trend Plot (Optional)
# ==============================
plt.figure(figsize=(12, 6))
for emotion in emotion_columns:
    if emotion in df_sorted.columns:
        plt.plot(df_sorted.index, df_sorted[emotion], label=emotion, linestyle='--', alpha=0.5)

plt.title(f"Raw Emotion Trends Over Time — {profile}")
plt.xlabel("Time")
plt.ylabel("Emotion Score")
plt.axvline(diagnosis_date, color='purple', linestyle='--', linewidth=2, label='Diagnosis Date')
plt.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
plt.grid(True)
plt.xticks(rotation=45)
save_fig(out_dir, f"{profile}_raw_trends")

# ==============================
# 4) Dominant Emotion Plot
# ==============================
df_sorted['Dominant Emotion'] = df_sorted[emotion_columns].idxmax(axis=1)

plt.figure(figsize=(10, 4))
df_sorted['Dominant Emotion'].value_counts().plot(kind='bar', color='skyblue')
plt.title(f"Most Frequent Dominant Emotions — {profile}")
plt.xlabel("Emotion")
plt.ylabel("Count")
plt.grid(True)
save_fig(out_dir, f"{profile}_dominant_emotion_counts")

# ==============================
# 5) Positive vs Negative Emotion Trend
# ==============================
df_sorted['Positive'] = df_sorted['Happiness'] + df_sorted['Surprise']
df_sorted['Negative'] = df_sorted['Sadness'] + df_sorted['Fear'] + df_sorted['Anger'] + df_sorted['Disgust']

plt.figure(figsize=(12, 5))
plt.plot(df_sorted.index, df_sorted['Positive'].rolling(5, min_periods=1).mean(), label='Positive', color='green')
plt.plot(df_sorted.index, df_sorted['Negative'].rolling(5, min_periods=1).mean(), label='Negative', color='red')
plt.axvline(diagnosis_date, color='purple', linestyle='--', linewidth=2, label='Diagnosis Date')
plt.title(f"Positive vs Negative Trend (5-Post Rolling Avg) — {profile}")
plt.xlabel("Time")
plt.ylabel("Aggregated Score")
plt.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
plt.grid(True)
plt.xticks(rotation=45)
save_fig(out_dir, f"{profile}_pos_vs_neg")

# ==============================
# 6) Emotion Volatility (Std Dev)
# ==============================
emotion_std = df_sorted[emotion_columns].rolling(window=5, min_periods=1).std()

plt.figure(figsize=(12, 5))
emotion_std.plot(ax=plt.gca())
plt.title(f"Emotion Volatility (Std Dev) — {profile}")
plt.xlabel("Time")
plt.ylabel("Volatility")
plt.grid(True)
plt.xticks(rotation=45)
plt.legend(loc='upper right')
save_fig(out_dir, f"{profile}_volatility_std")

# ==============================
# 7) Radar Chart for Average Emotion Profile
# ==============================
avg_scores = df_sorted[emotion_columns].mean()
angles = np.linspace(0, 2 * np.pi, len(emotion_columns), endpoint=False).tolist()
scores = avg_scores.tolist()
scores += scores[:1]
angles += angles[:1]

plt.figure(figsize=(6, 6))
ax = plt.subplot(111, polar=True)
ax.plot(angles, scores, linewidth=2)
ax.fill(angles, scores, alpha=0.25)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(emotion_columns)
plt.title(f"Average Emotion Profile (Radar) — {profile}")
save_fig(out_dir, f"{profile}_radar_avg_profile")

print(f"Saved all figures to: {out_dir}")
