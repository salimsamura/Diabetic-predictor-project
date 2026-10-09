"""
Diabetes prediction module

Based on your diabetes preprocessing and XGBoost notebooks.

Expected saved files:
    diabetes_model
    scaler

Encoding:
    Male = 1, Female = 0
    Yes = 1, No = 0

Predictions:
    0 = Negative
    1 = Positive

New data must contain Age in original years, not scaled values.
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


# ============================================================
# CUSTOM SCALER — MATCHES YOUR TRAINING NOTEBOOK
# ============================================================

class CustomScaler(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        columns,
        copy=True,
        with_mean=True,
        with_std=True
    ):
        self.columns = columns
        self.copy = copy
        self.with_mean = with_mean
        self.with_std = with_std

        self.scaler = StandardScaler(
            copy=copy,
            with_mean=with_mean,
            with_std=with_std
        )

        self.mean_ = None
        self.var_ = None

    def fit(self, X, y=None):
        self.scaler.fit(X[self.columns], y)

        self.mean_ = np.mean(X[self.columns], axis=0)
        self.var_ = np.var(X[self.columns], axis=0)

        return self

    def transform(self, X, y=None, copy=None):
        original_order = X.columns

        scaled_columns = pd.DataFrame(
            self.scaler.transform(X[self.columns]),
            columns=self.columns,
            index=X.index
        )

        other_columns = X.loc[
            :, ~X.columns.isin(self.columns)
        ]

        return pd.concat(
            [other_columns, scaled_columns],
            axis=1
        )[original_order]


# ============================================================
# LOAD A CUSTOM SCALER SAVED FROM A NOTEBOOK
# ============================================================

class _CustomUnpickler(pickle.Unpickler):

    def find_class(self, module, name):
        if module == "__main__" and name == "CustomScaler":
            return CustomScaler

        return super().find_class(module, name)


def _load_pickle(path):
    # Only load pickle files you created or trust.
    with open(path, "rb") as file:
        return _CustomUnpickler(file).load()


# ============================================================
# DIABETES MODEL CLASS
# ============================================================

class DiabetesModel:

    MODEL_FEATURES = [
        "Age",
        "Gender",
        "Polyuria",
        "Polydipsia",
        "sudden weight loss",
        "weakness",
        "Polyphagia",
        "Genital thrush",
        "visual blurring",
        "Itching",
        "Irritability",
        "delayed healing",
        "partial paresis",
        "muscle stiffness",
        "Alopecia",
        "Obesity"
    ]

    def __init__(
        self,
        model_file="diabetes_model",
        scaler_file="scaler",
        base_dir=None
    ):
        # In a notebook, use the current working folder.
        # In a .py module, use the module's folder.
        if base_dir is None:
            module_file = globals().get("__file__")

            base_dir = (
                os.path.dirname(os.path.abspath(module_file))
                if module_file
                else os.getcwd()
            )

        self.model = _load_pickle(
            os.path.join(base_dir, model_file)
        )

        self.scaler = _load_pickle(
            os.path.join(base_dir, scaler_file)
        )

        # Confirm that this is the Age-only scaler.
        if list(self.scaler.columns) != ["Age"]:
            raise ValueError(
                "Expected a CustomScaler fitted on Age only."
            )

        if not hasattr(self.scaler.scaler, "mean_"):
            raise ValueError("The saved scaler has not been fitted.")

        if set(self.model.classes_) != {0, 1}:
            raise ValueError("Expected model classes 0 and 1.")

        # Prefer feature order stored by the trained model.
        self.feature_columns = list(
            getattr(
                self.model,
                "feature_names_in_",
                self.MODEL_FEATURES
            )
        )

        if (
            len(self.feature_columns) != len(self.MODEL_FEATURES)
            or set(self.feature_columns) != set(self.MODEL_FEATURES)
        ):
            raise ValueError(
                "The model does not contain the expected 16 features."
            )

        if self.model.n_features_in_ != len(self.feature_columns):
            raise ValueError("The model feature count does not match.")

        self.raw_data = None
        self.preprocessed_data = None
        self.scaled_data = None
        self.data_with_predictions = None

    # ========================================================
    # LOAD A DATAFRAME OR CSV
    # ========================================================

    @staticmethod
    def _read_data(data):
        if isinstance(data, (str, os.PathLike)):
            df = pd.read_csv(data)

        elif isinstance(data, pd.DataFrame):
            df = data.copy()

        else:
            raise TypeError(
                "data must be a pandas DataFrame or CSV file path."
            )

        if df.empty:
            raise ValueError("The dataset contains no records.")

        if df.columns.duplicated().any():
            raise ValueError("Duplicate column names are not allowed.")

        return df

    # ========================================================
    # VALIDATE AND ENCODE CATEGORIES
    # ========================================================

    @staticmethod
    def _encode(series, mapping, column):
        normalized = (
            series.astype("string")
            .str.strip()
            .str.lower()
        )

        encoded = normalized.map(mapping)

        if encoded.isna().any():
            invalid = series.loc[encoded.isna()].unique().tolist()

            raise ValueError(
                f"Missing or unexpected values in '{column}': "
                f"{invalid}"
            )

        return encoded.astype(int)

    # ========================================================
    # PREPROCESS NEW DATA
    # ========================================================

    def preprocess(self, data):
        # Clear stored results before preparing another dataset.
        self.raw_data = None
        self.preprocessed_data = None
        self.scaled_data = None
        self.data_with_predictions = None

        df = self._read_data(data)

        missing = [
            column for column in self.feature_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(missing)
            )

        # Excludes class and any extra columns from model inputs.
        X = df.loc[:, self.feature_columns].copy()

        # Age must remain in original years at input.
        X["Age"] = pd.to_numeric(X["Age"], errors="coerce")

        if (
            X["Age"].isna().any()
            or not np.isfinite(X["Age"]).all()
            or (X["Age"] <= 0).any()
        ):
            raise ValueError(
                "Age must contain positive, finite numbers in years."
            )

        # Accept either raw labels or already encoded values.
        gender_mapping = {
            "male": 1,
            "female": 0,
            "1": 1,
            "0": 0,
            "1.0": 1,
            "0.0": 0
        }

        symptom_mapping = {
            "yes": 1,
            "no": 0,
            "1": 1,
            "0": 0,
            "1.0": 1,
            "0.0": 0
        }

        X["Gender"] = self._encode(
            X["Gender"],
            gender_mapping,
            "Gender"
        )

        for column in self.feature_columns:
            if column not in ["Age", "Gender"]:
                X[column] = self._encode(
                    X[column],
                    symptom_mapping,
                    column
                )

        # Apply the scaler saved during training.
        # Do not fit the scaler again on new records.
        scaled = self.scaler.transform(X)
        scaled = scaled.loc[:, self.feature_columns]

        self.raw_data = df.copy()
        self.preprocessed_data = X.copy()
        self.scaled_data = scaled.copy()

        return scaled

    # ========================================================
    # PREDICT POSITIVE-CLASS PROBABILITY
    # ========================================================

    def predict_proba(self, data):
        X = self.preprocess(data)

        positive_column = list(self.model.classes_).index(1)

        probabilities = self.model.predict_proba(
            X
        )[:, positive_column]

        return pd.Series(
            probabilities,
            index=X.index,
            name="Positive Probability"
        )

    # ========================================================
    # CHECK THE THRESHOLD
    # ========================================================

    @staticmethod
    def _check_threshold(threshold):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

    # ========================================================
    # PREDICT CLASS
    # ========================================================

    def predict(self, data, threshold=0.50):
        self._check_threshold(threshold)

        probabilities = self.predict_proba(data)

        return pd.Series(
            (probabilities.to_numpy() >= threshold).astype(int),
            index=probabilities.index,
            name="Prediction"
        )

    # ========================================================
    # RETURN ORIGINAL DATA WITH PREDICTIONS
    # ========================================================

    def predict_dataframe(self, data, threshold=0.50):
        self._check_threshold(threshold)

        original = self._read_data(data)
        probabilities = self.predict_proba(original).to_numpy()

        predictions = (
            probabilities >= threshold
        ).astype(int)

        result = original.copy()

        result["Positive Probability"] = probabilities
        result["Prediction"] = predictions
        result["Predicted Class"] = np.where(
            predictions == 1,
            "Positive",
            "Negative"
        )

        self.data_with_predictions = result.copy()

        return result


# Optional shorter class name
diabetes_model = DiabetesModel