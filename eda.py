# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------
# CREATE OUTPUT FOLDER
# -----------------------------
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv('data/netflix_titles.csv')

print("\nFirst 5 rows:\n", df.head())

# -----------------------------
# BASIC INFO
# -----------------------------
print("\nDataset Info:\n")
print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nStatistical Summary:\n")
print(df.describe(include='all'))

# -----------------------------
# DATA CLEANING
# -----------------------------
df['director'] = df['director'].fillna('Unknown')
df['cast'] = df['cast'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')

df['date_added'] = df['date_added'].str.strip()
df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

df = df.dropna(subset=['date_added'])
df = df.drop_duplicates()

df['year_added'] = df['date_added'].dt.year

# -----------------------------
# EDA VISUALIZATIONS
# -----------------------------
sns.set()

# 1. Movies vs TV Shows
plt.figure()
sns.countplot(x='type', data=df)
plt.title("Movies vs TV Shows")
plt.savefig("outputs/type_distribution.png")
plt.close()

# 2. Content trend over years
plt.figure()
df['year_added'].value_counts().sort_index().plot(kind='line')
plt.title("Content Added Over Years")
plt.savefig("outputs/year_trend.png")
plt.close()

# 3. Top Countries
plt.figure()
df['country'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Countries")
plt.savefig("outputs/top_countries.png")
plt.close()

# 4. Ratings distribution
plt.figure()
sns.countplot(y='rating', data=df, order=df['rating'].value_counts().index)
plt.title("Ratings Distribution")
plt.savefig("outputs/ratings.png")
plt.close()

# 5. Genre analysis
plt.figure()
genres = df['listed_in'].str.split(', ', expand=True).stack()
genres.value_counts().head(10).plot(kind='bar')
plt.title("Top Genres")
plt.savefig("outputs/genres.png")
plt.close()

# -----------------------------
# CORRELATION ANALYSIS
# -----------------------------
plt.figure()
numeric_df = df.select_dtypes(include=['int64'])
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation.png")
plt.close()

# -----------------------------
# INSIGHTS
# -----------------------------
print("\n🔍 KEY INSIGHTS:")

print("Total Content:", len(df))
print("Movies:", len(df[df['type'] == 'Movie']))
print("TV Shows:", len(df[df['type'] == 'TV Show']))

print("\nTop Countries:\n", df['country'].value_counts().head())

print("\nTop Genres:\n", genres.value_counts().head())

print("\nEDA Completed. Outputs saved in 'outputs/' folder.")