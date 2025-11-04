import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1️⃣ Veri setini yükle
df = pd.read_csv("CarPrice_Assignment.csv")
print(df.head())

# 2️⃣ Genel bilgi ve istatistikler
print("\n--- Veri Bilgisi ---")
print(df.info())

print("\n--- Tanımlayıcı İstatistikler ---")
print(df.describe())

print("\n--- Eksik Veri Sayısı ---")
print(df.isnull().sum())

# 3️⃣ Görselleştirme
plt.figure(figsize=(8,5))
sns.histplot(df['price'], bins=30, kde=True, color='blue')
plt.title('Araç Fiyatı Dağılımı')
plt.xlabel('Fiyat ($)')
plt.ylabel('Frekans')
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm', annot=False)
plt.title('Korelasyon Matrisi')
plt.show()

plt.figure(figsize=(6,5))
sns.scatterplot(x='enginesize', y='price', data=df)
plt.title('Engine Size vs Price')
plt.xlabel('Motor Hacmi')
plt.ylabel('Fiyat ($)')
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X = df[['enginesize', 'horsepower', 'curbweight', 'carwidth']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error (MSE):", mse)
print("R^2 Score:", r2)

import matplotlib.pyplot as plt

plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6)
plt.title('Gerçek vs Tahmin Edilen Fiyatlar')
plt.xlabel('Gerçek Fiyat ($)')
plt.ylabel('Tahmin Edilen Fiyat ($)')
plt.show()

import numpy as np

# Fiyat sütununa log dönüşümü uyguluyoruz
df['log_price'] = np.log(df['price'])

y = df['log_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred_log = model.predict(X_test)

mse_log = mean_squared_error(y_test, y_pred_log)
r2_log = r2_score(y_test, y_pred_log)

print("Log Dönüşümlü Model")
print("MSE:", mse_log)
print("R²:", r2_log)

plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred_log, color='green', alpha=0.6)
plt.title('Gerçek (Log) vs Tahmin Edilen (Log) Fiyatlar')
plt.xlabel('Gerçek Log(Fiyat)')
plt.ylabel('Tahmin Log(Fiyat)')
plt.show()
