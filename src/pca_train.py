import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def train_with_pca(path):
    df = pd.read_csv(path)

    X = df.drop(['label', 'filename'], axis=1)
    y = df['label']

    # same split as before
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # scaling (IMPORTANT before PCA)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # =========================
    # 🔹 APPLY PCA
    # =========================
    pca = PCA(n_components=0.95)  # keep 95% variance

    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    print("Original features:", X_train.shape[1])
    print("Reduced features:", X_train_pca.shape[1])

    # =========================
    # 🔹 Train Model
    # =========================
    model = RandomForestClassifier(n_estimators=200)
    model.fit(X_train_pca, y_train)

    y_pred = model.predict(X_test_pca)

    # =========================
    # 🔹 Metrics
    # =========================
    print("\n===== PCA Results =====")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Macro F1:", f1_score(y_test, y_pred, average='macro'))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    train_with_pca('../data/features_30_sec.csv')