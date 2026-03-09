import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# cargar dataset
df = pd.read_csv("dataset_financiero.csv")

print("DATASET FINANCIERO")
print(df.head())

# variables
X = df[["precio_apertura","precio_cierre","volumen"]]
y = df["tendencia"]

# dividir datos
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# modelo ML
modelo = DecisionTreeClassifier()

modelo.fit(X_train, y_train)

# predicción
y_pred = modelo.predict(X_test)

print("\nAccuracy del modelo")
print(accuracy_score(y_test, y_pred))

# gráfico
df["precio_cierre"].plot(title="Tendencia de precios")
plt.show()
