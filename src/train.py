import pandas as pd
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# =========================
# 🔹 TASK 1B(i): 30-sec dataset
# =========================
def train_on_dataset(path):
    df = pd.read_csv(path)

    X = df.drop(['label', 'filename'], axis=1)
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 🔹 Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    # 🔹 Model 2: Random Forest
    rf = RandomForestClassifier(n_estimators=200)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    print("\n=30-sec Dataset Results ")

    print("\n-> Logistic Regression")
    print("Accuracy:", accuracy_score(y_test, y_pred_lr))
    print("Macro F1:", f1_score(y_test, y_pred_lr, average='macro'))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))

    print("\n-> Random Forest")
    print("Accuracy:", accuracy_score(y_test, y_pred_rf))
    print("Macro F1:", f1_score(y_test, y_pred_rf, average='macro'))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))


# =========================
# 🔹 Helper: Majority Voting 
def majority_vote(preds):
    return Counter(preds).most_common(1)[0][0]


# =========================
# 🔹 TASK 1B(ii): 3-sec dataset with voting
# =========================
def train_3sec_with_voting(path):
    df = pd.read_csv(path)

    X = df.drop(['label', 'filename'], axis=1)
    y = df['label']
    filenames = df['filename']

    X_train, X_test, y_train, y_test, f_train, f_test = train_test_split(
        X, y, filenames, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # =====================
    # 🔹 Model 1: Logistic Regression
    # =====================
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    preds_lr = lr.predict(X_test)

    # =====================
    # 🔹 Model 2: Random Forest
    # =====================
    rf = RandomForestClassifier(n_estimators=200)
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_test)

    # =====================
    # 🔹 Voting Function
    # =====================
    def aggregate(preds):
        song_preds = {}
        song_true = {}

        for pred, true, fname in zip(preds, y_test, f_test):
            if fname not in song_preds:
                song_preds[fname] = []
                song_true[fname] = true

            song_preds[fname].append(pred)

        final_preds = []
        final_true = []

        for fname in song_preds:
            final_preds.append(majority_vote(song_preds[fname]))
            final_true.append(song_true[fname])

        return final_true, final_preds

    # 🔹 Aggregate both models
    y_true_lr, y_pred_lr = aggregate(preds_lr)
    y_true_rf, y_pred_rf = aggregate(preds_rf)

    # =====================
    # 🔹 Print Results
    # =====================
    print("\n= 3-sec Dataset Results (Voting)")

    print("\n--- Logistic Regression ---")
    print("Accuracy:", accuracy_score(y_true_lr, y_pred_lr))
    print("Macro F1:", f1_score(y_true_lr, y_pred_lr, average='macro'))
    print("Confusion Matrix:\n", confusion_matrix(y_true_lr, y_pred_lr))

    print("\n--- Random Forest ---")
    print("Accuracy:", accuracy_score(y_true_rf, y_pred_rf))
    print("Macro F1:", f1_score(y_true_rf, y_pred_rf, average='macro'))
    print("Confusion Matrix:\n", confusion_matrix(y_true_rf, y_pred_rf))

# =========================
# 🔹 MAIN EXECUTION
# =========================
if __name__ == "__main__":

    print("Running Task 1...\n")

    # 🔹 30-sec dataset
    train_on_dataset('../data/features_30_sec.csv')

    print("\n" + "-"*50 + "\n")

    # 🔹 3-sec dataset
    train_3sec_with_voting('../data/features_3_sec.csv')