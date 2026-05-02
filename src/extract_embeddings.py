import os
import librosa
import numpy as np
import pandas as pd

DATA_PATH = "../data/audio_files"

def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=30)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    return mfcc_mean


def build_dataset():
    features = []
    labels = []

    for genre in os.listdir(DATA_PATH):
        genre_path = os.path.join(DATA_PATH, genre)

        if not os.path.isdir(genre_path):
            continue

        for file in os.listdir(genre_path):
            file_path = os.path.join(genre_path, file)

            try:
                emb = extract_features(file_path)
                features.append(emb)
                labels.append(genre)
            except:
                continue

    df = pd.DataFrame(features)
    df['label'] = labels

    df.to_csv("../data/embeddings.csv", index=False)
    print("Embeddings dataset created!")


if __name__ == "__main__":
    build_dataset()