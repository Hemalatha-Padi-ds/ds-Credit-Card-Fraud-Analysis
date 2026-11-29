import os
import sys
import joblib
import pandas as pd
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))
from src.models.logistic_regression import train_logistic_regression
from src.models.knn import train_knn
TRAIN_PATH = ROOT_DIR / "data" / "processed" / "creditcard_balanced.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
def main():
    train_df = pd.read_csv(TRAIN_PATH)
    X_train = train_df.drop("Class", axis=1)
    y_train = train_df["Class"]
    print("Training dataset loaded!")
    print("Dataset shape:", X_train.shape)
    lr_model = train_logistic_regression(
        X_train,
        y_train
    )
    knn_model = train_knn(
        X_train,
        y_train
    )
    joblib.dump(
        lr_model,
        MODEL_DIR / "logistic_regression.pkl"
    )
    joblib.dump(
        knn_model,
        MODEL_DIR / "knn.pkl"
    )
    print("\nModels saved successfully!")
    print("Saved files:")
    print(os.listdir(MODEL_DIR))
if __name__ == "__main__":
    main()
"""Training dataset loaded!
Dataset shape: (453204, 30)
C:\Users\P HEMALATHA\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\sklearn\linear_model\_logistic.py:599: ConvergenceWarning: lbfgs failed to converge after 1000 iteration(s) (status=1):
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT

Increase the number of iterations to improve the convergence (max_iter=1000).
You might also want to scale the data as shown in:
    https://scikit-learn.org/stable/modules/preprocessing.html
Please also refer to the documentation for alternative solver options:
    https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
  n_iter_i = _check_optimize_result(
Logistic Regression training completed!
KNN training completed!

Models saved successfully!
Saved files:
['knn.pkl', 'logistic_regression.pkl', 'scaler.pkl']
"""