import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def train_mlp():
    df = pd.read_csv("../data/embeddings.csv")

    X = df.drop('label', axis=1)
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # =========================
    # 🔹 MLP Model
    # =========================
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        max_iter=300
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n===== MLP on Embeddings =====")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Macro F1:", f1_score(y_test, y_pred, average='macro'))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # save model
    joblib.dump(model, "../models/mlp_embeddings.pkl")
    joblib.dump(scaler, "../models/mlp_scaler.pkl")

    print("MLP model saved!")


if __name__ == "__main__":
    train_mlp()