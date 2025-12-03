# src/data_exploration.py
"""
Load Pima Indians Diabetes CSV, clean, split (70/15/15), scale, save splits.
Assumes CSV is at: data/archive/diabetes.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

CSV_PATH = os.path.join('data', 'archive', 'diabetes.csv')
RNG = 42

def load_pima(path=CSV_PATH):
    # common Pima column names (if CSV uses header)
    df = pd.read_csv(path)
    # If CSV lacks header, you can provide names:
    # names = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
    # df = pd.read_csv(path, names=names)
    return df

def clean_impute(df):
    # In Pima dataset, zeros in certain columns are invalid -> treat as missing
    cols_with_zero_missing = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    for c in cols_with_zero_missing:
        if c in df.columns:
            # replace 0 with NaN
            df[c] = df[c].replace(0, np.nan)
            # impute with median
            df[c].fillna(df[c].median(), inplace=True)
    return df

def main():
    print("Loading CSV:", CSV_PATH)
    df = load_pima()
    print("Raw shape:", df.shape)
    df = clean_impute(df)
    print("After cleaning, null counts:\n", df.isna().sum())

    # feature/target
    if 'Outcome' not in df.columns:
        raise ValueError("CSV must contain 'Outcome' column.")
    X = df.drop(columns=['Outcome']).values
    y = df['Outcome'].values

    # scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # splits: 70 / 15 / 15
    X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y, test_size=0.30, stratify=y, random_state=RNG)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RNG)

    print("Shapes -> train/val/test:", X_train.shape, X_val.shape, X_test.shape)
    # save artifacts
    np.save('X_train.npy', X_train)
    np.save('X_val.npy', X_val)
    np.save('X_test.npy', X_test)
    np.save('y_train.npy', y_train)
    np.save('y_val.npy', y_val)
    np.save('y_test.npy', y_test)
    joblib.dump(scaler, 'scaler.joblib')

    print("Saved scaler.joblib and numpy splits to project root.")

if __name__ == '__main__':
    main()
