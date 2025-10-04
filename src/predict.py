import pandas as pd
from train import scale_data
from tensorflow.keras.models import load_model

def predict_new(sample_path):
    """
    Loads new data, preprocesses it, loads the trained model, and makes predictions.
    Args:
        sample_path (str): Path to the CSV file containing new samples (features only, no labels).
    """
    # Load new data
    df = pd.read_csv(sample_path)
    df = scale_data(df)
    x = df  # Only features are used for prediction

    # Load the trained model
    model = load_model("models/model.keras")

    # Make predictions
    predictions = model.predict(x)
    # Print results
    for i, pred in enumerate(predictions):
        print(f"Row {i}: Predicted class: {int(pred > 0.5)} (probability: {pred[0]:.4f})")

if __name__ == "__main__":
    # Example: specify the path to your new data file
    predict_new("/home/alperendmrbs/projects/phishing-deep-learning-classification/data/new_samples.csv")