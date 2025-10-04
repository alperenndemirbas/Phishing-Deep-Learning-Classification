import numpy as np
import pandas as pd

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def scale_data(df):
    df = df.drop(columns=["id"])

    from sklearn.preprocessing import StandardScaler

    continuous_cols = [col for col in df if df[col].nunique() > 3]

    ss = StandardScaler()

    df[continuous_cols] = ss.fit_transform(df[continuous_cols])

    categorical_cols = [col for col in df if df[col].nunique() == 3]
    df = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols, drop_first=False)
    return df

def split_data(df, target_col):
    x = df.drop(columns=[target_col])
    y = df[target_col]
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    return x, y

def train_model(x, y):
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    import os

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model = Sequential()
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
   metrics=["accuracy"]
    )

    history = model.fit(
    x_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(x_test, y_test),
    verbose=1
    )

    os.makedirs("models", exist_ok=True)
    model.save("models/model.keras")
    return history