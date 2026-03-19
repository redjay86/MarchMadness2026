from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "matchups_train.csv"
MODEL_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "model.pkl"
CURRENT_SEASON = dt.date.today().year
PREDICTION_INPUT_PATH = PROCESSED_DIR / f"matchups_{CURRENT_SEASON}.csv"
PREDICTION_OUTPUT_PATH = PROCESSED_DIR / f"predictions_{CURRENT_SEASON}.csv"

FEATURE_COLUMNS = [
    "points_per_game_diff",
    "opp_points_diff",
    "fg_pct_diff",
    "three_pt_pct_diff",
    "ft_pct_diff",
    "rebounds_diff",
    "assists_diff",
    "turnovers_diff",
    "win_pct_diff",
]


def load_training_data(processed_data_path: Path = PROCESSED_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load processed matchups and return features + target."""
    if not processed_data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at {processed_data_path}")

    dataset = pd.read_csv(processed_data_path)

    required = FEATURE_COLUMNS + ["target"]
    missing = [column for column in required if column not in dataset.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    X = dataset[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())

    y = pd.to_numeric(dataset["target"], errors="coerce").fillna(0).astype(int)

    base_rows = len(X)
    logging.info("Training rows before symmetric augmentation: %s", base_rows)

    original = X.copy()
    original["target"] = y.values

    reversed_matchups = (-X).copy()
    reversed_matchups["target"] = 1 - y.values

    augmented = pd.concat([original, reversed_matchups], ignore_index=True)
    augmented = augmented.sample(frac=1.0, random_state=42).reset_index(drop=True)

    X_augmented = augmented[FEATURE_COLUMNS].copy()
    y_augmented = augmented["target"].astype(int).copy()

    logging.info("Training rows after symmetric augmentation: %s", len(X_augmented))
    return X_augmented, y_augmented


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> CalibratedClassifierCV:
    """Tune hyperparameters, then train and calibrate a baseline XGBoost classifier."""
    param_grid = {
        "max_depth": [2, 3, 4],
        "learning_rate": [0.01, 0.03, 0.05],
        "n_estimators": [150, 250, 400],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
        "reg_lambda": [1, 2, 5],
        "reg_alpha": [0, 0.5, 1],
        "min_child_weight": [1, 3, 5],
    }

    search = RandomizedSearchCV(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        param_grid,
        n_iter=25,
        scoring="neg_log_loss",
        cv=3,
        verbose=1,
        n_jobs=-1,
        random_state=42,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    logging.info("Best random-search params: %s", search.best_params_)
    logging.info("Best random-search CV neg_log_loss: %.6f", search.best_score_)

    calibrated_model = CalibratedClassifierCV(
        estimator=best_model,
        method="isotonic",
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)
    logging.info("Calibration step complete (method=isotonic, cv=5)")
    return calibrated_model


def evaluate_model(model: CalibratedClassifierCV, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[float, float]:
    """Compute accuracy and log loss on the holdout split."""
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    loss = log_loss(y_test, probabilities)
    return accuracy, loss


def load_prediction_features(prediction_path: Path = PREDICTION_INPUT_PATH) -> pd.DataFrame:
    """Load current-season matchup features for inference."""
    if not prediction_path.exists():
        raise FileNotFoundError(f"Prediction dataset not found at {prediction_path}")

    prediction_df = pd.read_csv(prediction_path)
    missing = [column for column in FEATURE_COLUMNS if column not in prediction_df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns in prediction dataset: {missing}")

    prediction_df[FEATURE_COLUMNS] = prediction_df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    prediction_df[FEATURE_COLUMNS] = prediction_df[FEATURE_COLUMNS].fillna(prediction_df[FEATURE_COLUMNS].median())
    return prediction_df


def score_current_season_matchups(model: CalibratedClassifierCV, prediction_df: pd.DataFrame) -> pd.DataFrame:
    """Predict Team A win probabilities for current-season candidate matchups."""
    probabilities = model.predict_proba(prediction_df[FEATURE_COLUMNS])[:, 1]
    output_df = prediction_df[["season", "team_a", "team_b"]].copy()
    output_df["team_a_win_probability"] = probabilities
    output_df["team_b_win_probability"] = 1.0 - probabilities
    return output_df.sort_values("team_a_win_probability", ascending=False).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("Loading processed dataset from %s", PROCESSED_DATA_PATH)
    X, y = load_training_data()

    if y.nunique() < 2:
        raise ValueError("Target contains only one class. Rebuild matchups to include both outcomes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    logging.info("Training XGBoost model on %s samples", len(X_train))
    model = train_model(X_train, y_train)

    accuracy, loss = evaluate_model(model, X_test, y_test)
    logging.info("Accuracy: %.4f", accuracy)
    logging.info("Log loss: %.4f", loss)

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT_PATH)
    logging.info("Saved calibrated model to %s", MODEL_OUTPUT_PATH)

    if PREDICTION_INPUT_PATH.exists():
        prediction_df = load_prediction_features(PREDICTION_INPUT_PATH)
        prediction_output = score_current_season_matchups(model, prediction_df)
        prediction_output.to_csv(PREDICTION_OUTPUT_PATH, index=False)
        logging.info("Saved %s matchup predictions to %s", CURRENT_SEASON, PREDICTION_OUTPUT_PATH)
    else:
        logging.warning("No %s prediction file found at %s", CURRENT_SEASON, PREDICTION_INPUT_PATH)


if __name__ == "__main__":
    main()
