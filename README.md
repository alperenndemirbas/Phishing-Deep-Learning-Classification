# Phishing Deep Learning Classification

This project aims to detect phishing attacks using a deep learning-based classifier.

## Features

- Developed with Python and TensorFlow/Keras.
- Data preprocessing, scaling, and categorical encoding.
- Deep learning model training and validation.
- Reporting of training results and accuracy.
- Saving the trained model for future use.
- Prediction script for making inference on new data.

## Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/alperenndemirbas/Phishing-Deep-Learning-Classification.git
    cd phishing-deep-learning-classification
    ```

2. Create a virtual environment and install dependencies:
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

3. Add your dataset to `data/Phishing_Legitimate_full.csv`.

## Usage

### Training

Run the main script to train the model and display validation accuracy:
```bash
python src/main.py
```

### Prediction

To make predictions on new data (features only, no labels), use:
```bash
python src/predict.py
```
Make sure your new data file (e.g., `data/new_samples.csv`) has the same features as the training data.

## Project Structure

- `src/` : Source code
    - `main.py` : Model training and evaluation
    - `train.py` : Data processing and model definition
    - `predict.py` : Load trained model and predict new samples
- `data/` : Dataset files (CSV)
- `models/` : Saved models
- `requirements.txt` : Python dependencies
- `.gitignore` : Files and folders to exclude from git

## Contributing

Feel free to open issues or submit pull requests for improvements.

## License

This project is licensed under the MIT License.