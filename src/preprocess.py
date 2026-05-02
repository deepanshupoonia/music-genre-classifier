import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

def load_data(path):
    df = pd.read_csv(path)
    X = df.drop(['label', 'filename'], axis=1)
    y = df['label']
    return X, y

def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    joblib.dump(scaler, '../models/scaler.pkl')
    return X_train, X_test