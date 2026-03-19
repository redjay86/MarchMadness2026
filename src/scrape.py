from __future__ import annotations

import datetime as dt
import logging
import re
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

BASE_URLS = [
    "https://www.sports-reference.com/cbb/seasons/men/{year}-school-stats.html",
    "https://www.sports-reference.com/cbb/seasons/{year}.html",
    "https://www.sports-reference.com/cbb/seasons/men/{year}.html",
]
RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
YEARS_TO_SCRAPE = 15
REQUEST_TIMEOUT_SECONDS = 30
REQUEST_DELAY_SECONDS = 1.0
MAX_REQUEST_RETRIES = 5
BASE_RETRY_SLEEP_SECONDS = 2.0

OUTPUT_COLUMNS = [
    "team_name",
    "season",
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


def get_seasons_to_scrape(years_to_scrape: int = YEARS_TO_SCRAPE) -> Iterable[int]:
    """Return the most recent seasons, including the current year."""
    current_year = dt.date.today().year
    return range(current_year, current_year - years_to_scrape, -1)


def clean_team_name(name: str) -> str:
    """Remove rankings and symbols from team names."""
    cleaned = re.sub(r"\s+", " ", name or "").strip()
    cleaned = re.sub(r"^#?\(?\d+\)?\s+", "", cleaned)
    cleaned = re.sub(r"\(\d+\)", "", cleaned)
    cleaned = re.sub(r"[*†‡]+$", "", cleaned).strip()
    return cleaned


def to_number(value: str, as_int: bool = False) -> float | int | None:
    """Convert a table string value to numeric, safely."""
    if value is None:
        return None

    value = value.strip()
    if value == "":
        return None

    try:
        number = float(value)
    except ValueError:
        return None

    if as_int:
        return int(number)
    return number


def safe_per_game(total_value: float | int | None, games: float | int | None) -> float | None:
    """Convert totals into per-game stats; return None when denominator is invalid."""
    if total_value is None or games is None or games == 0:
        return None
    return float(total_value) / float(games)


def find_per_game_table(soup: BeautifulSoup) -> BeautifulSoup | None:
    """Find the team per-game stats table, including tables hidden in comments."""
    table_ids = ["basic_school_stats", "basic_team_stats", "per_game-team"]

    for table_id in table_ids:
        table = soup.find("table", id=table_id)
        if table is not None:
            return table

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        if "table" not in comment:
            continue
        comment_soup = BeautifulSoup(comment, "html.parser")
        for table_id in table_ids:
            table = comment_soup.find("table", id=table_id)
            if table is not None:
                return table

    return None


def get_cell_text(row: BeautifulSoup, data_stat: str) -> str | None:
    cell = row.find("td", {"data-stat": data_stat})
    if cell is None:
        cell = row.find("th", {"data-stat": data_stat})
    if cell is None:
        return None
    return cell.get_text(strip=True)


def fetch_html_with_retries(session: requests.Session, url: str) -> str:
    """Request a URL with retries and basic backoff for rate limits/transient errors."""
    last_exception: Exception | None = None

    for attempt in range(1, MAX_REQUEST_RETRIES + 1):
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                try:
                    sleep_seconds = float(retry_after) if retry_after is not None else BASE_RETRY_SLEEP_SECONDS * attempt
                except ValueError:
                    sleep_seconds = BASE_RETRY_SLEEP_SECONDS * attempt
                logging.warning("Rate limited at %s (attempt %s/%s). Sleeping %.1fs", url, attempt, MAX_REQUEST_RETRIES, sleep_seconds)
                time.sleep(sleep_seconds)
                continue

            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_exception = exc
            if attempt == MAX_REQUEST_RETRIES:
                break

            sleep_seconds = BASE_RETRY_SLEEP_SECONDS * attempt
            logging.warning(
                "Request failed for %s (attempt %s/%s): %s. Retrying in %.1fs",
                url,
                attempt,
                MAX_REQUEST_RETRIES,
                exc,
                sleep_seconds,
            )
            time.sleep(sleep_seconds)

    if last_exception is not None:
        raise last_exception

    raise RuntimeError(f"Failed to fetch URL after retries: {url}")


def parse_season_stats(html: str, season: int) -> pd.DataFrame:
    """Parse a season page into the required output schema."""
    soup = BeautifulSoup(html, "html.parser")
    table = find_per_game_table(soup)

    if table is None:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    rows = []
    tbody = table.find("tbody")
    if tbody is None:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    for row in tbody.find_all("tr"):
        if "thead" in (row.get("class") or []):
            continue

        school_cell = row.find("td", {"data-stat": "school_name"}) or row.find("th", {"data-stat": "school_name"})
        if school_cell is None:
            school_cell = row.find("td", {"data-stat": "school"}) or row.find("th", {"data-stat": "school"})
        school_link = school_cell.find("a") if school_cell is not None else None
        team_name_raw = school_link.get_text(strip=True) if school_link is not None else get_cell_text(row, "school_name")
        if team_name_raw is None:
            team_name_raw = get_cell_text(row, "school")
        team_name = clean_team_name(team_name_raw or "")
        if not team_name:
            continue

        games_played = to_number(get_cell_text(row, "g"), as_int=True)
        points = to_number(get_cell_text(row, "pts"))
        opp_points = to_number(get_cell_text(row, "opp_pts"))
        rebounds = to_number(get_cell_text(row, "trb"))
        assists = to_number(get_cell_text(row, "ast"))
        turnovers = to_number(get_cell_text(row, "tov"))

        record = {
            "team_name": team_name,
            "season": season,
            "wins": to_number(get_cell_text(row, "wins"), as_int=True),
            "losses": to_number(get_cell_text(row, "losses"), as_int=True),
            "points_per_game": safe_per_game(points, games_played),
            "opp_points_per_game": safe_per_game(opp_points, games_played),
            "fg_pct": to_number(get_cell_text(row, "fg_pct")),
            "three_pt_pct": to_number(get_cell_text(row, "fg3_pct")),
            "ft_pct": to_number(get_cell_text(row, "ft_pct")),
            "rebounds_per_game": safe_per_game(rebounds, games_played),
            "assists_per_game": safe_per_game(assists, games_played),
            "turnovers_per_game": safe_per_game(turnovers, games_played),
        }
        rows.append(record)

    season_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    season_df = season_df.dropna(subset=["team_name"]).drop_duplicates(subset=["team_name"], keep="first")
    return season_df


def scrape_season(season: int, session: requests.Session) -> pd.DataFrame:
    """Scrape a single season from Sports Reference."""
    for url_template in BASE_URLS:
        url = url_template.format(year=season)
        logging.info("Scraping season %s: %s", season, url)

        response_html = fetch_html_with_retries(session, url)

        season_df = parse_season_stats(response_html, season)
        if not season_df.empty:
            return season_df

    logging.warning("Could not locate team stats table for season %s at known URLs", season)
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def save_season_csv(df: pd.DataFrame, season: int, output_dir: Path = RAW_DATA_DIR) -> Path:
    """Persist one season's team stats as CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"season_{season}.csv"
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (compatible; MarchMadness2026Bot/1.0; +https://example.com/bot)",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )

    total_rows = 0
    for season in get_seasons_to_scrape():
        try:
            season_df = scrape_season(season, session)
            if season_df.empty:
                logging.warning("No data parsed for season %s", season)
                continue

            output_path = save_season_csv(season_df, season)
            total_rows += len(season_df)
            logging.info("Saved %s rows to %s", len(season_df), output_path)
        except requests.RequestException as exc:
            logging.error("Request failed for season %s: %s", season, exc)
        except Exception as exc:  # pragma: no cover - defensive logging
            logging.exception("Unexpected error for season %s: %s", season, exc)

        time.sleep(REQUEST_DELAY_SECONDS)

    logging.info("Scrape complete. Total rows saved: %s", total_rows)


if __name__ == "__main__":
    main()
