# EliteTech_Task4
!pip install scikit-learn pandas matplotlib seaborn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
data = {
    "text": [
        "Win money now!!!",
        "Hello, how are you?",
        "Claim your free prize",
        "Let's meet tomorrow",
        "Congratulations you won a lottery",
        "Important update regarding your account",
        "Free entry in a contest",
        "Are we still meeting today?",
        "Click here to win cash",
        "Project deadline is tomorrow"
    ],
    "label": [
        "spam", "ham", "spam", "ham", "spam",
        "ham", "spam", "ham", "spam", "ham"
    ]
}

df = pd.DataFrame(data)
df
# Convert labels to numeric
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['text']
y = df['label_num']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
vectorizer = TfidfVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham','Spam'],
            yticklabels=['Ham','Spam'])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
def predict_spam(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return "Spam" if pred == 1 else "Ham"

# Try your own
print(predict_spam("Congratulations! You won a free iPhone"))
print(predict_spam("Hey, are we meeting today?"))
