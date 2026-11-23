"""Make Mets pregame hitter tables from the scraped game logs."""

from concurrent.futures import ThreadPoolExecutor

from data_io import ROOT, RAW, cached_json, save_csv

YEARS = range(2022, 2026)
PREGAME_COUNTS = ["plate_appearances", "at_bats", "hits", "doubles", "triples",
                  "home_runs", "walks", "hit_by_pitch", "sacrifice_flies"]


def mets_boxscore_ids(mets_games):
    game_ids = {}
    for year in YEARS:
        url = f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&teamId=121&season={year}&gameType=R"
        schedule = cached_json(url, RAW / f"{year}_mets_schedule.json")
        schedule_games = {}
        for day in schedule["dates"]:
            for game in day["games"]:
                if game["status"]["detailedState"] in ("Final", "Completed Early"):
                    schedule_games[game["gamePk"]] = game
        lookup = {}
        for game in schedule_games.values():
            home = int(game["teams"]["home"]["team"]["id"] == 121)
            side = "home" if home else "away"
            other = "away" if home else "home"
            key = (game["officialDate"], home,
                   str(game["teams"][side]["score"]), str(game["teams"][other]["score"]))
            assert key not in lookup, f"Ambiguous Mets game: {key}"
            lookup[key] = game["gamePk"]
        for game in mets_games:
            if game["season"] == year:
                key = (game["date"], game["home"], str(game["runs_scored"]), str(game["runs_allowed"]))
                assert key in lookup, f"No MLB box score for {game['game_id']}"
                game_ids[game["game_id"]] = lookup[key]
    for game in mets_games:
        if game["season"] == 2026:
            game_ids[game["game_id"]] = int(game["game_id"][6:])
    assert len(game_ids) == len(mets_games)
    return game_ids


def batting_rates(totals):
    at_bats = totals["at_bats"]
    hits = totals["hits"]
    walks = totals["walks"]
    hit_by_pitch = totals["hit_by_pitch"]
    obp_chances = at_bats + walks + hit_by_pitch + totals["sacrifice_flies"]
    total_bases = hits + totals["doubles"] + 2 * totals["triples"] + 3 * totals["home_runs"]
    return {
        "pregame_batting_average": hits / at_bats if at_bats else None,
        "pregame_on_base_percentage": (hits + walks + hit_by_pitch) / obp_chances if obp_chances else None,
        "pregame_slugging_percentage": total_bases / at_bats if at_bats else None,
    }


def add_counts(totals, batting_row):
    for column in PREGAME_COUNTS:
        totals[column] += int(batting_row[column] or 0)


def candidate_row(game, player, starting_slots, current, previous, league):
    player_id = f'mlbam:{player["person"]["id"]}'
    row = {
        "season": game["season"], "date": game["date"], "game_id": game["game_id"],
        "batting_order": starting_slots.get(player_id), "player_id": player_id,
        "player_name": player["person"]["fullName"],
        "started": int(player_id in starting_slots),
    }
    current_rates = batting_rates(current)
    previous_rates = batting_rates(previous)
    league_rates = batting_rates(league)
    for metric in current_rates:
        if current_rates[metric] is not None:
            row[metric] = current_rates[metric]
            row[metric + "_source"] = "current_season"
        elif previous_rates[metric] is not None:
            row[metric] = previous_rates[metric]
            row[metric + "_source"] = "previous_season"
        else:
            assert league_rates[metric] is not None
            row[metric] = league_rates[metric]
            row[metric + "_source"] = "previous_league"
    for column in PREGAME_COUNTS:
        row[f"prior_{column}"] = current[column]
    return row


def write_mets_pregame(games, batting_rows, batting_2021):
    batting_rows.sort(key=lambda row: row["date"])
    season_totals = {}
    league_totals = {}
    for past in batting_2021 + batting_rows:
        player_key = (past["season"], past["player_id"])
        if player_key not in season_totals:
            season_totals[player_key] = dict.fromkeys(PREGAME_COUNTS, 0)
        if past["season"] not in league_totals:
            league_totals[past["season"]] = dict.fromkeys(PREGAME_COUNTS, 0)
        add_counts(season_totals[player_key], past)
        add_counts(league_totals[past["season"]], past)

    mets_games = [game for game in games if game["team"] == "NYN"]
    game_ids = mets_boxscore_ids(mets_games)
    (RAW / "mets_boxscores").mkdir(exist_ok=True)

    def load_box(game):
        mlb_id = game_ids[game["game_id"]]
        path = RAW / "mets_boxscores" / f"{mlb_id}.json"
        if game["season"] == 2026:
            path = RAW / "2026_boxscores" / f"{mlb_id}.json"
        url = f"https://statsapi.mlb.com/api/v1/game/{mlb_id}/boxscore"
        return game["game_id"], cached_json(url, path)

    with ThreadPoolExecutor(max_workers=12) as pool:
        boxes = dict(pool.map(load_box, mets_games))
    history = {}
    output = []
    batting_index = 0

    for game in mets_games:
        # add games from earlier dates only sameday doubleheaders cannot leak into each other
        while batting_index < len(batting_rows) and batting_rows[batting_index]["date"] < game["date"]:
            past = batting_rows[batting_index]
            key = (past["season"], past["player_id"])
            if key not in history:
                history[key] = dict.fromkeys(PREGAME_COUNTS, 0)
            add_counts(history[key], past)
            batting_index += 1

        starting_slots = {}
        for slot in range(1, 10):
            starting_slots[game[f"start_l{slot}"]] = slot
        box = boxes[game["game_id"]]
        side = "home" if game["home"] else "away"
        assert box["teams"][side]["team"]["id"] == 121
        candidate_ids = set()
        for player in box["teams"][side]["players"].values():
            player_id = f'mlbam:{player["person"]["id"]}'
            if player["position"]["type"] == "Pitcher" and player_id not in starting_slots:
                continue
            candidate_ids.add(player_id)
            current = history.get((game["season"], player_id), dict.fromkeys(PREGAME_COUNTS, 0))
            previous = season_totals.get((game["season"] - 1, player_id), dict.fromkeys(PREGAME_COUNTS, 0))
            output.append(candidate_row(game, player, starting_slots, current, previous,
                                        league_totals[game["season"] - 1]))

        assert starting_slots.keys() <= candidate_ids, f'Missing starter from {game["game_id"]} box score'

    starters = [row for row in output if row["started"] == 1]
    assert len(starters) == 9 * len(mets_games)
    fields = ["season", "date", "game_id", "batting_order", "player_id", "player_name"]
    fields += [f"prior_{column}" for column in PREGAME_COUNTS]
    fields += ["pregame_batting_average", "pregame_on_base_percentage", "pregame_slugging_percentage"]
    fields += ["pregame_batting_average_source", "pregame_on_base_percentage_source",
               "pregame_slugging_percentage_source"]
    save_csv(ROOT / "mets_pregame_hitters_2022_2026.csv", starters, fields)


