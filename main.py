import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Veri setini oku
df = pd.read_csv("spam.csv")

print("Veri Setinin İlk 5 Satırı:")
print(df.head())

# Girdi ve hedef değişken
X = df["message"]
y = df["label"]

# Eğitim ve test verisine ayır
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Metinleri sayısal veriye çevir
vectorizer = CountVectorizer()
X_train_count = vectorizer.fit_transform(X_train)
X_test_count = vectorizer.transform(X_test)

# Model oluştur ve eğit
model = MultinomialNB()
model.fit(X_train_count, y_train)

# Tahmin yap
y_pred = model.predict(X_test_count)

# Başarıyı ölç
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy, 2))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Yeni mesaj tahmini
new_messages = [
    "Congratulations! You won a free phone",
    "Can we meet after class?",
    "Claim your reward now",
    "Don't forget the assignment deadline"
]

new_messages_count = vectorizer.transform(new_messages)
predictions = model.predict(new_messages_count)

print("\nYeni Mesaj Tahminleri:")
for message, prediction in zip(new_messages, predictions):
    print(f"Message: {message} --> Prediction: {prediction}")