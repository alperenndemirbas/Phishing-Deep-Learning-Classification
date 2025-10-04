from train import load_data, scale_data, split_data, train_model

def main():
    df = load_data("/home/alperendmrbs/projects/phishing-deep-learning-classification/data/Phishing_Legitimate_full.csv")
    df = scale_data(df)
    x, y = split_data(df, target_col="CLASS_LABEL")
    history = train_model(x, y)
    val_acc = history.history['val_accuracy'][-1]
    print(f"Son doğrulama doğruluğu (accuracy): {val_acc:.4f}")

if __name__ == "__main__":
    main()