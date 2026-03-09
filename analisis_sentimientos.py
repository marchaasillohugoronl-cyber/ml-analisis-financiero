# =========================================
# ANALISIS DE SENTIMIENTOS CON NLP
# Proyecto Machine Learning
# =========================================

# LIBRERIAS
import pandas as pd
import spacy

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# =========================================
# CARGAR MODELO NLP
# =========================================

nlp = spacy.load("es_core_news_sm")


# =========================================
# FUNCION LIMPIEZA DE TEXTO
# =========================================

def limpiar_texto(texto):

    doc = nlp(texto.lower())

    tokens = [
        token.lemma_
        for token in doc
        if not token.is_punct and not token.is_stop
    ]

    return " ".join(tokens)


# =========================================
# CARGAR DATASET
# =========================================

df = pd.read_csv("dataset_opiniones.csv")

print("\nDATASET CARGADO\n")
print(df.head())


# =========================================
# LIMPIAR TEXTO
# =========================================

df["texto_limpio"] = df["texto"].apply(limpiar_texto)


# =========================================
# VARIABLES
# =========================================

X = df["texto_limpio"]
y = df["sentimiento"]


# =========================================
# TF-IDF
# =========================================

vectorizer = TfidfVectorizer()

X_vector = vectorizer.fit_transform(X)


# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_vector,
    y,
    test_size=0.3,
    random_state=42
)


# =========================================
# MODELO MACHINE LEARNING
# =========================================

modelo = MultinomialNB()

modelo.fit(X_train, y_train)


# =========================================
# PREDICCION
# =========================================

pred = modelo.predict(X_test)


# =========================================
# EVALUACION DEL MODELO
# =========================================

print("\nAccuracy del modelo:")
print(accuracy_score(y_test, pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, pred))


# =========================================
# RESULTADOS
# =========================================

print("\nRESULTADOS DEL MODELO:\n")

for texto, resultado in zip(df["texto"].iloc[y_test.index], pred):

    if resultado == 1:
        sentimiento = "POSITIVO"
    else:
        sentimiento = "NEGATIVO"

    print(texto, "->", sentimiento)


# =========================================
# PROBAR CON NUEVOS TEXTOS
# =========================================

nuevos = [
    "La empresa tuvo excelentes ganancias",
    "El mercado tuvo pérdidas importantes",
    "Estoy muy satisfecho con la inversión",
    "La compañía tuvo un desempeño terrible"
]

print("\nPREDICCIONES NUEVAS:\n")

nuevos_limpios = [limpiar_texto(t) for t in nuevos]

nuevos_vector = vectorizer.transform(nuevos_limpios)

pred_nuevos = modelo.predict(nuevos_vector)

for texto, p in zip(nuevos, pred_nuevos):

    if p == 1:
        resultado = "POSITIVO"
    else:
        resultado = "NEGATIVO"

    print(texto, "->", resultado)
