from __future__ import annotations

import datetime as dt
import logging
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
LEGACY_PROCESSED_DATA_PATH = PROCESSED_DIR / "matchups.csv"
TRAIN_DATA_PATH = PROCESSED_DIR / "matchups_train.csv"
CURRENT_TEAMS_PATH = PROCESSED_DIR / "current_teams.csv"
RANDOM_SEED = 42
CURRENT_SEASON = dt.date.today().year

FEATURE_DIFF_COLUMNS = [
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


def load_and_combine_raw_data(raw_data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load all season CSV files and combine them into one DataFrame."""
    csv_paths = sorted(raw_data_dir.glob("season_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No raw season files found in {raw_data_dir}")

    frames = []
    for csv_path in csv_paths:
        season_df = pd.read_csv(csv_path)
        season_df["source_file"] = csv_path.name
        frames.append(season_df)
        logging.info("Loaded %s rows from %s", len(season_df), csv_path.name)

    combined = pd.concat(frames, ignore_index=True)

    numeric_columns = [
        "wins",
        "losses",
        "points_per_game",
        "opp_points_per_game",
        "fg_pct",
        "three_pt_pct",
        "ft_pct",
        "rebounds_per_game",
        "assists_per_game",
        "turnovers_per_game",
    ]
    combined[numeric_columns] = combined[numeric_columns].apply(pd.to_numeric, errors="coerce")

    games_played = combined["wins"] + combined["losses"]
    combined["win_pct"] = np.where(games_played > 0, combined["wins"] / games_played, np.nan)

    combined = combined.dropna(subset=["team_name", "season"]).copy()

    fill_columns = numeric_columns + ["win_pct"]
    combined[fill_columns] = combined[fill_columns].fillna(combined[fill_columns].median())

    return combined


def season_matchups(season_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Randomly pair teams within a season and generate matchup-level features."""
    if len(season_df) < 2:
        return pd.DataFrame(columns=["season", "team_a", "team_b", *FEATURE_DIFF_COLUMNS, "target"])

    shuffled = season_df.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)
    n_pairs = len(shuffled) // 2

    matchup_rows = []
    for idx in range(n_pairs):
        team_a = shuffled.iloc[idx * 2]
        team_b = shuffled.iloc[idx * 2 + 1]

        points_diff = team_a["points_per_game"] - team_b["points_per_game"]
        opp_points_diff = team_a["opp_points_per_game"] - team_b["opp_points_per_game"]
        fg_pct_diff = team_a["fg_pct"] - team_b["fg_pct"]
        three_pt_pct_diff = team_a["three_pt_pct"] - team_b["three_pt_pct"]
        ft_pct_diff = team_a["ft_pct"] - team_b["ft_pct"]
        rebounds_diff = team_a["rebounds_per_game"] - team_b["rebounds_per_game"]
        assists_diff = team_a["assists_per_game"] - team_b["assists_per_game"]
        turnovers_diff = team_a["turnovers_per_game"] - team_b["turnovers_per_game"]
        win_pct_diff = team_a["win_pct"] - team_b["win_pct"]

        # Use a smooth probabilistic rule so synthetic outcomes are not fully deterministic.
        edge_score = (
            3.0 * win_pct_diff
            + 0.08 * points_diff
            - 0.08 * opp_points_diff
            + 1.6 * fg_pct_diff
            + 1.2 * three_pt_pct_diff
            + 1.0 * ft_pct_diff
            + 0.04 * rebounds_diff
            + 0.03 * assists_diff
            - 0.03 * turnovers_diff
        )
        win_probability = 1.0 / (1.0 + np.exp(-edge_score))
        target = int(rng.random() < win_probability)

        matchup_rows.append(
            {
                "season": int(team_a["season"]),
                "team_a": team_a["team_name"],
                "team_b": team_b["team_name"],
                "points_per_game_diff": points_diff,
                "opp_points_diff": opp_points_diff,
                "fg_pct_diff": fg_pct_diff,
                "three_pt_pct_diff": three_pt_pct_diff,
                "ft_pct_diff": ft_pct_diff,
                "rebounds_diff": rebounds_diff,
                "assists_diff": assists_diff,
                "turnovers_diff": turnovers_diff,
                "win_pct_diff": win_pct_diff,
                "target": target,
            }
        )

    return pd.DataFrame(matchup_rows)


def season_prediction_matchups(season_df: pd.DataFrame) -> pd.DataFrame:
    """Build all-vs-all feature rows for current-season bracket prediction."""
    if len(season_df) < 2:
        return pd.DataFrame(columns=["season", "team_a", "team_b", *FEATURE_DIFF_COLUMNS])

    season_df = season_df.sort_values("team_name").reset_index(drop=True)
    matchup_rows = []

    for idx_a, idx_b in combinations(range(len(season_df)), 2):
        team_a = season_df.iloc[idx_a]
        team_b = season_df.iloc[idx_b]

        matchup_rows.append(
            {
                "season": int(team_a["season"]),
                "team_a": team_a["team_name"],
                "team_b": team_b["team_name"],
                "points_per_game_diff": team_a["points_per_game"] - team_b["points_per_game"],
                "opp_points_diff": team_a["opp_points_per_game"] - team_b["opp_points_per_game"],
                "fg_pct_diff": team_a["fg_pct"] - team_b["fg_pct"],
                "three_pt_pct_diff": team_a["three_pt_pct"] - team_b["three_pt_pct"],
                "ft_pct_diff": team_a["ft_pct"] - team_b["ft_pct"],
                "rebounds_diff": team_a["rebounds_per_game"] - team_b["rebounds_per_game"],
                "assists_diff": team_a["assists_per_game"] - team_b["assists_per_game"],
                "turnovers_diff": team_a["turnovers_per_game"] - team_b["turnovers_per_game"],
                "win_pct_diff": team_a["win_pct"] - team_b["win_pct"],
            }
        )

    prediction_df = pd.DataFrame(matchup_rows)
    prediction_df[FEATURE_DIFF_COLUMNS] = prediction_df[FEATURE_DIFF_COLUMNS].apply(pd.to_numeric, errors="coerce")
    prediction_df[FEATURE_DIFF_COLUMNS] = prediction_df[FEATURE_DIFF_COLUMNS].fillna(prediction_df[FEATURE_DIFF_COLUMNS].median())
    return prediction_df


def build_matchup_dataset(team_stats: pd.DataFrame, random_seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create synthetic matchups for each season and return one modeling dataset."""
    rng = np.random.default_rng(random_seed)

    all_matchups = []
    for season, season_df in team_stats.groupby("season"):
        season_df = season_df.reset_index(drop=True)
        matchup_df = season_matchups(season_df, rng)
        if matchup_df.empty:
            logging.warning("Skipping season %s due to insufficient teams", season)
            continue

        logging.info("Built %s synthetic matchups for season %s", len(matchup_df), int(season))
        all_matchups.append(matchup_df)

    if not all_matchups:
        raise ValueError("No matchups generated. Check raw inputs.")

    dataset = pd.concat(all_matchups, ignore_index=True)

    dataset[FEATURE_DIFF_COLUMNS] = dataset[FEATURE_DIFF_COLUMNS].apply(pd.to_numeric, errors="coerce")
    dataset[FEATURE_DIFF_COLUMNS] = dataset[FEATURE_DIFF_COLUMNS].fillna(dataset[FEATURE_DIFF_COLUMNS].median())
    dataset["target"] = pd.to_numeric(dataset["target"], errors="coerce").fillna(0).astype(int)

    return dataset


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("Loading raw season files from %s", RAW_DATA_DIR)
    combined_team_stats = load_and_combine_raw_data()
    logging.info("Combined team-level dataset shape: %s", combined_team_stats.shape)

    historical_team_stats = combined_team_stats[combined_team_stats["season"] < CURRENT_SEASON].copy()
    current_team_stats = combined_team_stats[combined_team_stats["season"] == CURRENT_SEASON].copy()

    if historical_team_stats.empty:
        raise ValueError("No historical seasons found to train on. Check raw season files.")

    matchup_dataset = build_matchup_dataset(historical_team_stats)
    logging.info("Historical training matchup dataset shape: %s", matchup_dataset.shape)

    if current_team_stats.empty:
        logging.warning("No %s team rows found. Prediction matchup file will not be created.", CURRENT_SEASON)
        prediction_dataset = pd.DataFrame(columns=["season", "team_a", "team_b", *FEATURE_DIFF_COLUMNS])
    else:
        prediction_dataset = season_prediction_matchups(current_team_stats)
        logging.info("Current-season (%s) prediction matchup dataset shape: %s", CURRENT_SEASON, prediction_dataset.shape)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Keep legacy output path for compatibility while writing explicit train/predict splits.
    matchup_dataset.to_csv(LEGACY_PROCESSED_DATA_PATH, index=False)
    logging.info("Saved legacy processed training dataset to %s", LEGACY_PROCESSED_DATA_PATH)

    matchup_dataset.to_csv(TRAIN_DATA_PATH, index=False)
    logging.info("Saved split training dataset to %s", TRAIN_DATA_PATH)

    if not current_team_stats.empty:
        current_team_stats.to_csv(CURRENT_TEAMS_PATH, index=False)
        logging.info("Saved current-season team stats to %s", CURRENT_TEAMS_PATH)

    if not prediction_dataset.empty:
        prediction_path = PROCESSED_DIR / f"matchups_{CURRENT_SEASON}.csv"
        prediction_dataset.to_csv(prediction_path, index=False)
        logging.info("Saved current-season prediction dataset to %s", prediction_path)


if __name__ == "__main__":
    main()
