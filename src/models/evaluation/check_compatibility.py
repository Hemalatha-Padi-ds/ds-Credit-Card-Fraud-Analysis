
import joblib
import pandas as pd

from pathlib import Path


# ==========================================
# PROJECT ROOT DIRECTORY
# ==========================================
ROOT_DIR = Path(__file__).resolve().parents[3]

print("PROJECT ROOT:", ROOT_DIR)


# ==========================================
# DATASET PATHS
# ==========================================

TRAIN_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "creditcard_balanced.csv"
)

TEST_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "creditcard_test.csv"
)


# ==========================================
# MODEL PATHS
# ==========================================

MODEL_DIR = ROOT_DIR / "models"


# ==========================================
# CHECK FILE EXISTENCE
# ==========================================

print("\nCHECKING FILE PATHS")

for path in [
    TRAIN_PATH,
    TEST_PATH,
    MODEL_DIR / "logistic_regression.pkl",
    MODEL_DIR / "knn.pkl",
    MODEL_DIR / "scaler.pkl"
]:

    print(path)

    if not path.exists():

        raise FileNotFoundError(
            f"\nRequired file not found: {path}"
        )


# ==========================================
# LOAD DATASETS
# ==========================================

print("\nLOADING DATASETS")

train_df = pd.read_csv(TRAIN_PATH)

test_df = pd.read_csv(TEST_PATH)

print("Training dataset:", train_df.shape)

print("Testing dataset:", test_df.shape)


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

print("\nLOADING MODELS")

lr_model = joblib.load(
    MODEL_DIR / "logistic_regression.pkl"
)

knn_model = joblib.load(
    MODEL_DIR / "knn.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "scaler.pkl"
)


# ==========================================
# SEPARATE FEATURES
# ==========================================

X_train = train_df.drop(
    "Class",
    axis=1
)

X_test = test_df.drop(
    "Class",
    axis=1
)


# ==========================================
# FEATURE COMPATIBILITY
# ==========================================

print("\nFEATURE COMPATIBILITY")

print("Training features:", X_train.shape[1])

print("Testing features:", X_test.shape[1])

print("Logistic Regression:", lr_model.n_features_in_)

print("KNN:", knn_model.n_features_in_)

print("Scaler:", scaler.n_features_in_)


print("\nTRAIN AND TEST COLUMN ORDER:")

print(
    list(X_train.columns) == list(X_test.columns)
)


# ==========================================
# SCALER INFORMATION
# ==========================================

print("\nSCALER INFORMATION")

if hasattr(scaler, "feature_names_in_"):

    print(
        "Scaler feature names:",
        list(scaler.feature_names_in_)
    )

else:

    print(
        "Scaler does not contain feature names."
    )


# ==========================================
# FEATURE STATISTICS
# ==========================================

print("\nTRAINING DATA STATISTICS")

print(
    X_train.describe().round(3)
)


print("\nTEST DATA STATISTICS")

print(
    X_test.describe().round(3)
)


# ==========================================
# FINAL CHECK
# ==========================================

print("\nFINAL RESULT")

if (
    X_train.shape[1]
    == X_test.shape[1]
    == lr_model.n_features_in_
    == knn_model.n_features_in_
    == scaler.n_features_in_
):

    print("Feature counts match.")

else:

    print("WARNING: Feature counts do not match!")


print("\nCOMPATIBILITY CHECK COMPLETED")
