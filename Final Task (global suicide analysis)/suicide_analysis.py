import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/suicide_rates.csv")

print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())

df = df.dropna()

df.columns = df.columns.str.strip()

country_suicides = df.groupby('country')['suicides_no'].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(12,6))

sns.barplot(
    x=country_suicides.values,
    y=country_suicides.index
)

plt.title("Top 10 Countries by Suicide Count")
plt.xlabel("Total Suicides")
plt.ylabel("Country")

plt.tight_layout()
plt.show()

yearly = df.groupby('year')['suicides_no'].sum()

plt.figure(figsize=(12,6))

plt.plot(yearly.index, yearly.values)

plt.title("Global Suicide Trend Over Years")
plt.xlabel("Year")
plt.ylabel("Total Suicides")

plt.grid(True)
plt.show()

gender_data = df.groupby('sex')['suicides_no'].sum()

plt.figure(figsize=(6,6))

plt.pie(
    gender_data.values,
    labels=gender_data.index,
    autopct='%1.1f%%'
)

plt.title("Suicides by Gender")

plt.show()

age_data = df.groupby('age')['suicides_no'].sum()

plt.figure(figsize=(12,6))

sns.barplot(
    x=age_data.index,
    y=age_data.values
)

plt.title("Suicides by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Total Suicides")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10,6))

sns.scatterplot(
    x=df['gdp_per_capita ($)'],
    y=df['suicides/100k pop']
)

plt.title("GDP Per Capita vs Suicide Rate")
plt.xlabel("GDP Per Capita")
plt.ylabel("Suicides per 100k Population")

plt.show()

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()

print("\nKey Insights:")

print("1. Some countries show significantly higher suicide counts.")
print("2. Male suicide rates are generally higher than female.")
print("3. Certain age groups are more vulnerable.")
print("4. Suicide trends vary over years.")
print("5. Economic indicators may correlate with suicide rates.")