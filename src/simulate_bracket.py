from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from train_model import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "data" / "model.pkl"
CURRENT_TEAMS_PATH = PROCESSED_DIR / "current_teams.csv"
BRACKET_PATH = PROCESSED_DIR / "bracket.csv"
SIMULATION_RESULTS_PATH = PROCESSED_DIR / "simulation_results.csv"
BEST_BRACKET_PATH = PROCESSED_DIR / "best_bracket.csv"

DEFAULT_SIMULATIONS = 10_000
DEFAULT_RANDOM_SEED = 42
PROBABILITY_CLIP_MIN = 0.05
PROBABILITY_CLIP_MAX = 0.95

TOURNAMENT_ROUNDS = [
    "round_of_64",
    "round_of_32",
    "sweet_16",
    "elite_8",
    "final_four",
    "championship",
]

ADVANCEMENT_TARGET = {
    "round_of_64": "round_of_32",
    "round_of_32": "sweet_16",
    "sweet_16": "elite_8",
    "elite_8": "final_four",
}

# Enforce Final Four side mapping: East vs South, West vs Midwest.
FINAL_FOUR_REGION_ORDER = ["East", "South", "West", "Midwest"]

TEAM_STAT_COLUMNS = [
    "points_per_game",
    "opp_points_per_game",
    "fg_pct",
    "three_pt_pct",
    "ft_pct",
    "rebounds_per_game",
    "assists_per_game",
    "turnovers_per_game",
    "win_pct",
]


def normalize_team_name(name: str) -> str:
    """Normalize team names for reliable lookups across files."""
    cleaned = re.sub(r"\s+", " ", str(name or "")).strip().lower()
    cleaned = cleaned.replace("&", "and")
    cleaned = cleaned.replace("st.", "state")
    cleaned = re.sub(r"[^a-z0-9 ]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_seed(seed_value: object) -> int:
    """Extract a numeric seed if possible, otherwise return a large fallback."""
    match = re.search(r"\d+", str(seed_value))
    return int(match.group()) if match else 999


def region_sort_tuple(region_value: object) -> tuple[int, str]:
    """Sort known regions by Final Four side and keep unknown regions stable at the end."""
    region_text = str(region_value or "").strip()
    order_lookup = {name.lower(): idx for idx, name in enumerate(FINAL_FOUR_REGION_ORDER)}
    return (order_lookup.get(region_text.lower(), len(FINAL_FOUR_REGION_ORDER)), region_text.lower())


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load a trained calibrated model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")

    model = joblib.load(model_path)
    return model


def load_current_team_stats(current_teams_path: Path = CURRENT_TEAMS_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load current-season team stats and return cleaned data + global median fallback."""
    if not current_teams_path.exists():
        raise FileNotFoundError(
            f"Current-season team stats not found at {current_teams_path}. "
            "Run build_dataset.py to generate data/processed/current_teams.csv."
        )

    teams_df = pd.read_csv(current_teams_path)
    required = {
        "team_name",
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
    }
    missing = sorted(required - set(teams_df.columns))
    if missing:
        raise ValueError(f"Missing required columns in current teams file: {missing}")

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
    teams_df[numeric_columns] = teams_df[numeric_columns].apply(pd.to_numeric, errors="coerce")

    if "win_pct" not in teams_df.columns:
        games_played = teams_df["wins"] + teams_df["losses"]
        teams_df["win_pct"] = np.where(games_played > 0, teams_df["wins"] / games_played, np.nan)
    else:
        teams_df["win_pct"] = pd.to_numeric(teams_df["win_pct"], errors="coerce")

    fill_columns = TEAM_STAT_COLUMNS
    teams_df[fill_columns] = teams_df[fill_columns].fillna(teams_df[fill_columns].median())

    teams_df["team_key"] = teams_df["team_name"].map(normalize_team_name)
    teams_df = teams_df.dropna(subset=["team_key"]).drop_duplicates(subset=["team_key"], keep="first")
    teams_df = teams_df.set_index("team_key", drop=False)

    fallback_stats = teams_df[TEAM_STAT_COLUMNS].median()
    return teams_df, fallback_stats


def build_initial_games(bracket_df: pd.DataFrame) -> list[tuple[str, str]]:
    """Build Round of 64 games from bracket structure, with flexible input formats."""
    initial_games: list[tuple[str, str]] = []

    if {"matchup_id", "matchup_slot"}.issubset(bracket_df.columns):
        sortable = bracket_df.copy()
        sortable["region_sort"] = sortable["region"].map(lambda value: region_sort_tuple(value)[0])
        sortable["matchup_id_num"] = sortable["matchup_id"].map(parse_seed)
        sortable["matchup_slot_num"] = sortable["matchup_slot"].map(parse_seed)

        grouped = sortable.sort_values(
            ["region_sort", "region", "matchup_id_num", "matchup_slot_num"]
        ).groupby(["region", "matchup_id"], sort=False)
        for (region, matchup_id), group in grouped:
            teams = group["team_name"].dropna().tolist()
            if len(teams) != 2:
                logging.warning(
                    "Skipping invalid matchup (region=%s, matchup_id=%s) with %s teams", region, matchup_id, len(teams)
                )
                continue
            initial_games.append((teams[0], teams[1]))
        return initial_games

    if "initial_matchup" in bracket_df.columns:
        sortable = bracket_df.copy()
        sortable["region_sort"] = sortable["region"].map(lambda value: region_sort_tuple(value)[0])
        sortable["initial_matchup_num"] = sortable["initial_matchup"].astype(str).str.extract(r"(\d+)", expand=False).fillna("999").astype(int)
        sortable["seed_num"] = sortable["seed"].map(parse_seed)

        grouped = sortable.sort_values(
            ["region_sort", "region", "initial_matchup_num", "seed_num"]
        ).groupby(["region", "initial_matchup"], sort=False)
        for (region, matchup_code), group in grouped:
            teams = group["team_name"].dropna().tolist()
            if len(teams) != 2:
                logging.warning(
                    "Skipping invalid initial_matchup (region=%s, code=%s) with %s teams",
                    region,
                    matchup_code,
                    len(teams),
                )
                continue
            initial_games.append((teams[0], teams[1]))
        return initial_games

    # Fallback: infer opening matchups from seed order per region.
    seed_order = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
    seed_rank = {seed: rank for rank, seed in enumerate(seed_order)}

    for region in sorted(bracket_df["region"].dropna().unique(), key=region_sort_tuple):
        region_df = bracket_df[bracket_df["region"] == region]
        sorted_region = region_df.assign(
            seed_num=region_df["seed"].map(parse_seed),
        ).sort_values(by=["seed_num"], key=lambda series: series.map(lambda s: seed_rank.get(s, 999)))

        region_teams = sorted_region["team_name"].dropna().tolist()
        if len(region_teams) % 2 != 0:
            logging.warning("Region %s has odd team count (%s); last team receives opening bye", region, len(region_teams))

        for idx in range(0, len(region_teams) - 1, 2):
            initial_games.append((region_teams[idx], region_teams[idx + 1]))

    return initial_games


def load_bracket(bracket_path: Path = BRACKET_PATH) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Load bracket CSV and return metadata plus ordered opening-round games."""
    if not bracket_path.exists():
        raise FileNotFoundError(f"Bracket file not found at {bracket_path}")

    bracket_df = pd.read_csv(bracket_path)
    required = {"team_name", "seed", "region"}
    missing = sorted(required - set(bracket_df.columns))
    if missing:
        raise ValueError(f"Missing required columns in bracket file: {missing}")

    bracket_df["team_name"] = bracket_df["team_name"].astype(str).str.strip()
    bracket_df["team_key"] = bracket_df["team_name"].map(normalize_team_name)
    bracket_df = bracket_df.dropna(subset=["team_name", "team_key"])

    initial_games = build_initial_games(bracket_df)
    if not initial_games:
        raise ValueError(
            "No initial matchup pairs were created from bracket.csv. "
            "Provide either matchup_id + matchup_slot, initial_matchup, or a seed-ordered bracket."
        )

    return bracket_df, initial_games


def build_feature_vector(team_a_stats: pd.Series, team_b_stats: pd.Series) -> pd.DataFrame:
    """Build one-row model feature vector using Team A - Team B differences."""
    feature_row = {
        "points_per_game_diff": team_a_stats["points_per_game"] - team_b_stats["points_per_game"],
        "opp_points_diff": team_a_stats["opp_points_per_game"] - team_b_stats["opp_points_per_game"],
        "fg_pct_diff": team_a_stats["fg_pct"] - team_b_stats["fg_pct"],
        "three_pt_pct_diff": team_a_stats["three_pt_pct"] - team_b_stats["three_pt_pct"],
        "ft_pct_diff": team_a_stats["ft_pct"] - team_b_stats["ft_pct"],
        "rebounds_diff": team_a_stats["rebounds_per_game"] - team_b_stats["rebounds_per_game"],
        "assists_diff": team_a_stats["assists_per_game"] - team_b_stats["assists_per_game"],
        "turnovers_diff": team_a_stats["turnovers_per_game"] - team_b_stats["turnovers_per_game"],
        "win_pct_diff": team_a_stats["win_pct"] - team_b_stats["win_pct"],
    }
    return pd.DataFrame([feature_row], columns=FEATURE_COLUMNS)


def get_team_stats_row(
    team_name: str,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    warned_missing: set[str],
) -> pd.Series:
    """Fetch one team stats row, falling back to median values when unavailable."""
    team_key = normalize_team_name(team_name)
    if team_key in team_stats_df.index:
        return team_stats_df.loc[team_key]

    if team_name not in warned_missing:
        logging.warning("Missing stats for team '%s'. Using median fallback values.", team_name)
        warned_missing.add(team_name)

    fallback_row = pd.Series({"team_name": team_name, "team_key": team_key})
    for column in TEAM_STAT_COLUMNS:
        fallback_row[column] = fallback_stats[column]
    return fallback_row


def predict_team_a_win_probability(
    model: Any,
    team_a: str,
    team_b: str,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    warned_missing: set[str],
    probability_cache: dict[tuple[str, str], float],
) -> float:
    """Predict Team A win probability for a single matchup."""
    key = (normalize_team_name(team_a), normalize_team_name(team_b))
    if key in probability_cache:
        return probability_cache[key]

    team_a_stats = get_team_stats_row(team_a, team_stats_df, fallback_stats, warned_missing)
    team_b_stats = get_team_stats_row(team_b, team_stats_df, fallback_stats, warned_missing)

    features = build_feature_vector(team_a_stats, team_b_stats)
    probability = float(model.predict_proba(features)[0, 1])
    probability = float(np.clip(probability, PROBABILITY_CLIP_MIN, PROBABILITY_CLIP_MAX))

    probability_cache[key] = probability
    return probability


def simulate_game(
    team_a: str,
    team_b: str,
    model: Any,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    rng: np.random.Generator,
    warned_missing: set[str],
    probability_cache: dict[tuple[str, str], float],
    deterministic: bool = False,
) -> tuple[str, float]:
    """Simulate one game and return winner plus Team A win probability."""
    prob_a_wins = predict_team_a_win_probability(
        model=model,
        team_a=team_a,
        team_b=team_b,
        team_stats_df=team_stats_df,
        fallback_stats=fallback_stats,
        warned_missing=warned_missing,
        probability_cache=probability_cache,
    )

    if deterministic:
        winner = team_a if prob_a_wins >= 0.5 else team_b
    else:
        winner = team_a if rng.random() < prob_a_wins else team_b

    return winner, prob_a_wins


def simulate_round(
    teams_in_round: list[str],
    round_name: str,
    model: Any,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    rng: np.random.Generator,
    warned_missing: set[str],
    probability_cache: dict[tuple[str, str], float],
    deterministic: bool = False,
) -> tuple[list[str], list[dict[str, object]]]:
    """Simulate one tournament round and return winners plus game-level details."""
    winners: list[str] = []
    results: list[dict[str, object]] = []

    for game_idx in range(0, len(teams_in_round), 2):
        team_a = teams_in_round[game_idx]

        if game_idx + 1 >= len(teams_in_round):
            # Rare fallback for malformed brackets with odd team counts.
            winners.append(team_a)
            results.append(
                {
                    "round": round_name,
                    "game_number": game_idx // 2 + 1,
                    "team_a": team_a,
                    "team_b": "",
                    "team_a_win_probability": 1.0,
                    "winner": team_a,
                }
            )
            continue

        team_b = teams_in_round[game_idx + 1]
        winner, prob_a_wins = simulate_game(
            team_a=team_a,
            team_b=team_b,
            model=model,
            team_stats_df=team_stats_df,
            fallback_stats=fallback_stats,
            rng=rng,
            warned_missing=warned_missing,
            probability_cache=probability_cache,
            deterministic=deterministic,
        )

        winners.append(winner)
        results.append(
            {
                "round": round_name,
                "game_number": game_idx // 2 + 1,
                "team_a": team_a,
                "team_b": team_b,
                "team_a_win_probability": prob_a_wins,
                "winner": winner,
            }
        )

    return winners, results


def simulate_tournament(
    initial_games: list[tuple[str, str]],
    model: Any,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    rng: np.random.Generator,
    warned_missing: set[str],
    probability_cache: dict[tuple[str, str], float],
    deterministic: bool = False,
) -> tuple[str, dict[str, list[str]], list[dict[str, object]]]:
    """Simulate the full bracket and return champion, round winners, and game results."""
    teams_in_round = [team for game in initial_games for team in game]
    round_winners: dict[str, list[str]] = {}
    game_results: list[dict[str, object]] = []

    for round_name in TOURNAMENT_ROUNDS:
        if len(teams_in_round) <= 1:
            break

        teams_in_round, round_results = simulate_round(
            teams_in_round=teams_in_round,
            round_name=round_name,
            model=model,
            team_stats_df=team_stats_df,
            fallback_stats=fallback_stats,
            rng=rng,
            warned_missing=warned_missing,
            probability_cache=probability_cache,
            deterministic=deterministic,
        )
        round_winners[round_name] = teams_in_round.copy()
        game_results.extend(round_results)

    champion = teams_in_round[0] if teams_in_round else ""
    return champion, round_winners, game_results


def initialize_probability_table(teams: list[str]) -> pd.DataFrame:
    """Create a zero-initialized table used to aggregate Monte Carlo outcomes."""
    table = pd.DataFrame({"team_name": sorted(set(teams))})
    table["round_of_32_prob"] = 0.0
    table["sweet_16_prob"] = 0.0
    table["elite_8_prob"] = 0.0
    table["final_four_prob"] = 0.0
    table["championship_prob"] = 0.0
    return table


def run_monte_carlo(
    initial_games: list[tuple[str, str]],
    model: Any,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    simulations: int,
    random_seed: int,
) -> pd.DataFrame:
    """Run many tournament simulations and return round-advancement probabilities."""
    if simulations < DEFAULT_SIMULATIONS:
        raise ValueError(f"Simulations must be at least {DEFAULT_SIMULATIONS}")

    teams = [team for game in initial_games for team in game]
    results_df = initialize_probability_table(teams)
    results_df = results_df.set_index("team_name")

    rng = np.random.default_rng(random_seed)
    warned_missing: set[str] = set()
    probability_cache: dict[tuple[str, str], float] = {}

    for simulation_idx in range(simulations):
        champion, round_winners, _ = simulate_tournament(
            initial_games=initial_games,
            model=model,
            team_stats_df=team_stats_df,
            fallback_stats=fallback_stats,
            rng=rng,
            warned_missing=warned_missing,
            probability_cache=probability_cache,
            deterministic=False,
        )

        for played_round, target_column in ADVANCEMENT_TARGET.items():
            for team in round_winners.get(played_round, []):
                if team in results_df.index:
                    results_df.loc[team, f"{target_column}_prob"] += 1.0

        if champion in results_df.index:
            results_df.loc[champion, "championship_prob"] += 1.0

        if (simulation_idx + 1) % 1_000 == 0:
            logging.info("Completed %s/%s tournament simulations", simulation_idx + 1, simulations)

    probability_columns = [
        "round_of_32_prob",
        "sweet_16_prob",
        "elite_8_prob",
        "final_four_prob",
        "championship_prob",
    ]
    results_df[probability_columns] = results_df[probability_columns] / float(simulations)

    return results_df.reset_index().sort_values("championship_prob", ascending=False).reset_index(drop=True)


def build_best_bracket(
    initial_games: list[tuple[str, str]],
    model: Any,
    team_stats_df: pd.DataFrame,
    fallback_stats: pd.Series,
    random_seed: int,
) -> pd.DataFrame:
    """Generate one deterministic bracket by always selecting the higher-probability team."""
    rng = np.random.default_rng(random_seed)
    warned_missing: set[str] = set()
    probability_cache: dict[tuple[str, str], float] = {}

    _, _, game_results = simulate_tournament(
        initial_games=initial_games,
        model=model,
        team_stats_df=team_stats_df,
        fallback_stats=fallback_stats,
        rng=rng,
        warned_missing=warned_missing,
        probability_cache=probability_cache,
        deterministic=True,
    )

    best_bracket_df = pd.DataFrame(game_results)
    if best_bracket_df.empty:
        return best_bracket_df

    best_bracket_df["team_b_win_probability"] = 1.0 - best_bracket_df["team_a_win_probability"]
    best_bracket_df["winner_probability"] = np.where(
        best_bracket_df["winner"] == best_bracket_df["team_a"],
        best_bracket_df["team_a_win_probability"],
        best_bracket_df["team_b_win_probability"],
    )
    return best_bracket_df


def save_outputs(simulation_results: pd.DataFrame, best_bracket: pd.DataFrame) -> None:
    """Save simulation outputs to disk."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    simulation_results.to_csv(SIMULATION_RESULTS_PATH, index=False)
    best_bracket.to_csv(BEST_BRACKET_PATH, index=False)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Monte Carlo NCAA bracket simulator using a trained XGBoost model")
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS, help="Number of tournament simulations")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH, help="Path to trained calibrated model.pkl")
    parser.add_argument("--teams-path", type=Path, default=CURRENT_TEAMS_PATH, help="Path to current_teams.csv")
    parser.add_argument("--bracket-path", type=Path, default=BRACKET_PATH, help="Path to bracket.csv")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    logging.info("Loading trained model from %s", args.model_path)
    model = load_model(args.model_path)

    logging.info("Loading current-season teams from %s", args.teams_path)
    team_stats_df, fallback_stats = load_current_team_stats(args.teams_path)

    logging.info("Loading bracket structure from %s", args.bracket_path)
    _, initial_games = load_bracket(args.bracket_path)
    logging.info("Loaded %s Round of 64 opening games", len(initial_games))

    simulation_results = run_monte_carlo(
        initial_games=initial_games,
        model=model,
        team_stats_df=team_stats_df,
        fallback_stats=fallback_stats,
        simulations=args.simulations,
        random_seed=args.seed,
    )

    print("Top 10 teams by championship probability:")
    print(simulation_results.head(10).to_string(index=False))

    best_bracket = build_best_bracket(
        initial_games=initial_games,
        model=model,
        team_stats_df=team_stats_df,
        fallback_stats=fallback_stats,
        random_seed=args.seed,
    )

    save_outputs(simulation_results, best_bracket)
    logging.info("Saved simulation results to %s", SIMULATION_RESULTS_PATH)
    logging.info("Saved best bracket to %s", BEST_BRACKET_PATH)


if __name__ == "__main__":
    main()
