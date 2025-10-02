import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

df = pd.read_csv("/content/Hotel_bookings_final.csv")
df.info()
df.describe()

df.isnull().sum()

df.drop_duplicates(inplace=True)

for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

df.isnull().sum()

date_cols = ['booking_date', 'check_in_date', 'check_out_date']
for col in date_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')

df['booking_month'] = df['booking_date'].dt.month
df['stay_length'] = (df['check_out_date'] - df['check_in_date']).dt.days
df['is_cancelled'] = np.where(df['booking_status'].str.lower() == "cancelled", 1, 0)

df['weekend_stay'] = np.where(df['check_in_date'].dt.weekday >= 5, 1, 0)

if 'coupon_used' in df.columns:
    df['coupon_flag'] = np.where(df['coupon_used'] > 0, 1, 0)

print("\n--- Data Info ---")
print(df.info())

print("\n--- Null Values ---")
print(df.isnull().sum())

print("\n--- Sample Data ---")
print(df.head())

cancel_rate = df['is_cancelled'].mean()
print(f"Overall Cancellation Rate: {cancel_rate:.2%}")

avg_stay = df['stay_length'].mean()
print(f"Average Stay Length: {avg_stay:.1f} nights")

cancel_by_month = df.groupby('booking_month')['is_cancelled'].mean()
print("\nCancellation Rate by Month:\n", cancel_by_month)

fig, ax = plt.subplots(1, 3, figsize=(15,5))
sns.countplot(data=df, x="booking_month", ax=ax[0])
ax[0].set_title("Bookings per Month")

sns.histplot(df['stay_length'], bins=20, kde=True, ax=ax[1])
ax[1].set_title("Distribution of Stay Length")

sns.barplot(x="weekend_stay", y="is_cancelled", data=df, ax=ax[2])
ax[2].set_title("Cancellation Rate: Weekend vs Weekday")

plt.tight_layout()
plt.show()

df.to_csv("Hotel_bookings_cleaned.csv", index=False)
print("\n Cleaned dataset saved as 'Hotel_bookings_cleaned.csv'")
