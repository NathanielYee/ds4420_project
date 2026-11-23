"""Build game hitter and pitcher data for the Mets notebook"""

import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from zipfile import ZipFile

from data_io import ROOT, RAW, download_file, cached_json, save_csv
from build_mets_pregame import write_mets_pregame


PROCESSED = ROOT / "data/processed"
YEARS = range(2022, 2026)
LINEUP = ["start_l1", "start_l2", "start_l3", "start_l4", "start_l5",
          "start_l6", "start_l7", "start_l8", "start_l9"]
NAMES = ["start_name1", "start_name2", "start_name3", "start_name4", "start_name5",
         "start_name6", "start_name7", "start_name8", "start_name9"]
FIELDS = [
    "season", "date", "game_id", "team", "opponent", "home", "ballpark",
    "starting_pitcher", "opposing_starting_pitcher", "runs_scored",
    "runs_allowed", "result",
] + LINEUP + NAMES

BATTING = {
    "plate_appearances": ("b_pa", "plateAppearances"),
    "at_bats": ("b_ab", "atBats"), "hits": ("b_h", "hits"),
    "doubles": ("b_d", "doubles"), "triples": ("b_t", "triples"),
    "home_runs": ("b_hr", "homeRuns"), "walks": ("b_w", "baseOnBalls"),
    "hit_by_pitch": ("b_hbp", "hitByPitch"), "sacrifice_flies": ("b_sf", "sacFlies"),
    "strikeouts": ("b_k", "strikeOuts"), "runs": ("b_r", "runs"),
    "runs_batted_in": ("b_rbi", "rbi"),
}
PITCHING = {
    "outs": ("p_ipouts", "outs"), "batters_faced": ("p_bfp", "battersFaced"),
    "hits_allowed": ("p_h", "hits"), "home_runs_allowed": ("p_hr", "homeRuns"),
    "walks_allowed": ("p_w", "baseOnBalls"), "hit_batters": ("p_hbp", "hitBatsmen"),
    "strikeouts": ("p_k", "strikeOuts"), "runs_allowed": ("p_r", "runs"),
    "earned_runs": ("p_er", "earnedRuns"), "games_started": ("p_gs", "gamesStarted"),
}
REGISTER = RAW / "chadwick_register.zip"
REGISTER_URL = "https://github.com/chadwickbureau/register/archive/refs/heads/master.zip"
SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2026&gameType=R"


def build_2026():
    """Get both team rows for each completed 2026 regular season game"""
    schedule = cached_json(SCHEDULE_URL, RAW / "2026_schedule.json")
    games = {}
    
    for day in schedule["dates"]:
        for game in day["games"]:
            if game["gameType"] == "R" and game["status"]["detailedState"] in ("Final", "Completed Early"):
                games[game["gamePk"]] = game
    
    # Save box scores locally so another run can reuse them
    box_dir = RAW / "2026_boxscores"
    box_dir.mkdir(exist_ok=True)

    rows = []
    for game in games.values():
        rows.extend(game_rows(game))
    assert len(rows) == 2 * len(games)
    return rows


def game_rows(game):
    """Turn one MLB box score into a home row and an away row"""
    game_id = game["gamePk"]
    box_dir = RAW / "2026_boxscores"
    url = f"https://statsapi.mlb.com/api/v1/game/{game_id}/boxscore"
    box = cached_json(url, box_dir / f"{game_id}.json")
    
    rows = []
    
    for side, other in (("home", "away"), ("away", "home")):
        team = box["teams"][side]
        opponent = box["teams"][other]
        starters = {}
        for player in team["players"].values():
            # Initializing so that hitters have batting orders 
            batting_order = player.get("battingOrder", "")
            if batting_order.endswith("00") and not player["gameStatus"]["isSubstitute"]:
                position = int(batting_order[:-2])
                starters[position] = player
        
        assert len(starters) == 9 and all(i in starters for i in range(1, 10))
        assert team["pitchers"] and opponent["pitchers"]
        
        runs = game["teams"][side]["score"]
        allowed = game["teams"][other]["score"]
        
        assert runs == team["teamStats"]["batting"]["runs"]
        assert allowed == opponent["teamStats"]["batting"]["runs"]
        
        if runs > allowed:
            result = "W"
        elif runs < allowed:
            result = "L"
        else:
            result = "T"

        row = {
            "season": 2026, "date": game["officialDate"], "game_id": f"mlbam:{game_id}",
            "team": team["team"]["teamCode"].upper(),
            "opponent": opponent["team"]["teamCode"].upper(),
            "home": int(side == "home"), "ballpark": f'mlbam:{game["venue"]["id"]}',
            "starting_pitcher": f'mlbam:{team["pitchers"][0]}',
            "opposing_starting_pitcher": f'mlbam:{opponent["pitchers"][0]}',
            "runs_scored": runs, "runs_allowed": allowed,
            "result": result,
        }
        
        for position in range(1, 10):
            player = starters[position]["person"]
            row[f"start_l{position}"] = f'mlbam:{player["id"]}'
            row[f"start_name{position}"] = player["fullName"]
        
        rows.append(row)
    return rows


def player_lookup():
    """Match Retrosheet player IDs to the MLB IDs used in 2026"""
    download_file(REGISTER_URL, REGISTER)
    mapping, names = {}, {}
    
    with ZipFile(REGISTER) as archive:
        assert archive.testzip() is None, "Corrupt Chadwick register archive"
        for member in archive.namelist():
            if "/people-" not in member or not member.endswith(".csv"):
                continue
            for player in read_csv(archive, member):
                mlbam, retro = player["key_mlbam"], player["key_retro"]
                if mlbam:
                    names[f"mlbam:{mlbam}"] = f'{player["name_first"]} {player["name_last"]}'.strip()
                    if retro:
                        mapping[retro] = f"mlbam:{mlbam}"
    return mapping, names


def download(year):
    """Keep a local copy of one year of Retrosheet game logs"""
    url = f"https://www.retrosheet.org/downloads/{year}/{year}csvs.zip"
    path = RAW / f"{year}csvs.zip"
    download_file(url, path)
    
    return path, url


def read_csv(archive, name):
    """Read a CSV stored inside a zip file one row at a time"""
    with archive.open(name) as stream:
        for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
            yield row


def build_year(year, path):
    """Build one row per team and game from Retrosheet logs"""
    with ZipFile(path) as archive:
        assert archive.testzip() is None, f"Corrupt archive: {path}"
        games = {}
        for game in read_csv(archive, f"{year}gameinfo.csv"):
            if game["gametype"] == "regular":
                games[game["gid"]] = game
        teams = {}
        for row in read_csv(archive, f"{year}teamstats.csv"):
            if row["gametype"] != "regular" or row["stattype"] != "value":
                continue
            key = row["gid"], row["team"]
            assert key not in teams, f"Duplicate team-game: {key}"
            teams[key] = row

    assert len(teams) == 2 * len(games), f"Missing team-game in {year}"
    rows = []
    for gid, game in games.items():
        visitor = game["visteam"]
        home = game["hometeam"]
        assert visitor != home
        assert (gid, visitor) in teams and (gid, home) in teams
        # Each game needs one visiting team row and one home team row
        for is_home in (0, 1):
            if is_home:
                team, opponent = home, visitor
                score, allowed = game["hruns"], game["vruns"]
            else:
                team, opponent = visitor, home
                score, allowed = game["vruns"], game["hruns"]
            source = teams[gid, team]
            lineup = [source[field] for field in LINEUP]
            assert all(lineup), f"Incomplete lineup: {gid} {team}"
            assert len(set(lineup)) == 9, f"Repeated starter: {gid} {team}"
            assert source["b_r"] == score, f"Run mismatch: {gid} {team}"
            assert source["start_f1"] and teams[gid, opponent]["start_f1"]
            runs, against = int(score), int(allowed)
            if runs > against:
                result = "W"
            elif runs < against:
                result = "L"
            else:
                result = "T"
            row = {
                "season": year,
                "date": f'{game["date"][:4]}-{game["date"][4:6]}-{game["date"][6:]}',
                "game_id": gid,
                "team": team,
                "opponent": opponent,
                "home": is_home,
                "ballpark": game["site"],
                "starting_pitcher": source["start_f1"],
                "opposing_starting_pitcher": teams[gid, opponent]["start_f1"],
                "runs_scored": runs,
                "runs_allowed": against,
                "result": result,
            }
            for field in LINEUP:
                row[field] = source[field]
            rows.append(row)
    return rows


def historical_player_stats(year, kind, mapping, names, stats):
    """Read batting or pitching totals from one year of Retrosheet logs"""
    rows = []
    with ZipFile(RAW / f"{year}csvs.zip") as archive:
        for source in read_csv(archive, f"{year}{kind}.csv"):
            if source["gametype"] != "regular" or source["stattype"] != "value":
                continue
            retro_id = source["id"]
            assert retro_id in mapping, f"No MLB ID for {retro_id}"
            player_id = mapping[retro_id]
            row = {
                "season": year, "date": f'{source["date"][:4]}-{source["date"][4:6]}-{source["date"][6:]}',
                "game_id": source["gid"], "team": source["team"],
                "player_id": player_id, "player_name": names[player_id],
            }
            for column, source_columns in stats.items():
                row[column] = source[source_columns[0]]
            rows.append(row)
    return rows


def mlb_player_stats(game, kind, stats):
    """Read batting or pitching totals from a 2026 MLB box score"""
    game_id = game["game_id"]
    box = cached_json(f"https://statsapi.mlb.com/api/v1/game/{game_id[6:]}/boxscore",
                      RAW / "2026_boxscores" / f"{game_id[6:]}.json")
    rows = []
    for side in ("home", "away"):
        team = box["teams"][side]
        for player in team["players"].values():
            game_stats = player["stats"].get(kind, {})
            if not game_stats:
                continue
            row = {
                "season": 2026, "date": game["date"], "game_id": game_id,
                "team": team["team"]["teamCode"].upper(),
                "player_id": f'mlbam:{player["person"]["id"]}',
                "player_name": player["person"]["fullName"],
            }
            for column, source_columns in stats.items():
                row[column] = game_stats.get(source_columns[1], 0)
            rows.append(row)
    return rows


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    # Load the 2022 to 2025 team games and record where their data came from
    rows, sources = [], []
    for year in YEARS:
        path, url = download(year)
        year_rows = build_year(year, path)
        rows.extend(year_rows)
        sources.append({
            "year": year,
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "downloaded_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "team_games": len(year_rows),
            "mets_games": sum(row["team"] == "NYN" for row in year_rows),
        })
    rows.sort(key=lambda row: (row["date"], row["game_id"], row["home"]))
    mets = [row for row in rows if row["team"] == "NYN"]
    assert len(rows) == sum(item["team_games"] for item in sources)
    assert len(mets) == sum(item["mets_games"] for item in sources)
    # Use one type of player ID in every season before adding 2026
    mapping, names = player_lookup()
    for row in rows:
        for field in ["starting_pitcher", "opposing_starting_pitcher"] + LINEUP:
            assert row[field] in mapping, f"No MLB ID for {row[field]}"
            row[field] = mapping[row[field]]
        for position in range(1, 10):
            player_id = row[f"start_l{position}"]
            assert player_id in names, f"No name for {player_id}"
            row[f"start_name{position}"] = names[player_id]
    rows.extend(build_2026())
    rows.sort(key=lambda row: (row["date"], row["game_id"], row["home"]))
    assert len({(row["game_id"], row["team"]) for row in rows}) == len(rows)
    save_csv(ROOT / "all_team_games_2022_2026_mlbam.csv", rows, FIELDS)
    # 2021 batting totals provide fallbacks for hitters at the start of 2022
    fallback_path, fallback_url = download(2021)
    batting_2021 = historical_player_stats(2021, "batting", mapping, names, BATTING)
    batting_rows = []
    pitching_rows = []
    for year in YEARS:
        batting_rows.extend(historical_player_stats(year, "batting", mapping, names, BATTING))
        pitching_rows.extend(historical_player_stats(year, "pitching", mapping, names, PITCHING))
    for game in rows:
        # Each 2026 game has two team rows so use the home row to process it once
        if game["season"] == 2026 and game["home"] == 1:
            batting_rows.extend(mlb_player_stats(game, "batting", BATTING))
            pitching_rows.extend(mlb_player_stats(game, "pitching", PITCHING))
    assert len({(row["game_id"], row["team"], row["player_id"]) for row in batting_rows}) == len(batting_rows)
    assert len({(row["game_id"], row["team"], row["player_id"]) for row in pitching_rows}) == len(pitching_rows)
    write_mets_pregame(rows, batting_rows, batting_2021)
    player_fields = ["season", "date", "game_id", "team", "player_id", "player_name"] + list(PITCHING)
    save_csv(ROOT / "player_pitching_2022_2026.csv", pitching_rows, player_fields)
    # These files record the source data used to rebuild the CSVs
    (PROCESSED / "2026_source_manifest.json").write_text(json.dumps({
        "schedule_url": SCHEDULE_URL,
        "schedule_sha256": hashlib.sha256((RAW / "2026_schedule.json").read_bytes()).hexdigest(),
        "boxscore_url_pattern": "https://statsapi.mlb.com/api/v1/game/{gamePk}/boxscore",
        "team_games": sum(row["season"] == 2026 for row in rows),
    }, indent=2) + "\n")
    (PROCESSED / "source_manifest.json").write_text(
        json.dumps({"source": "Retrosheet daily CSV logs", "archives": sources,
                    "pregame_fallback_archive": {"url": fallback_url,
                        "sha256": hashlib.sha256(fallback_path.read_bytes()).hexdigest()}}, indent=2) + "\n"
    )
    print("All team-games:", len(rows), "Mets games:", sum(row["team"] == "NYN" for row in rows))
    for year in range(2022, 2027):
        team_games = sum(row["season"] == year for row in rows)
        mets_games = sum(row["season"] == year and row["team"] == "NYN" for row in rows)
        print(year, "team-games:", team_games, "Mets games:", mets_games)


if __name__ == "__main__":
    main()
