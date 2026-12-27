from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load every E0 file sitting in the same folder as this script
folder = Path(__file__).parent
files = sorted(folder.glob("E0_*.csv"))
matches = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
matches = matches.dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed")
matches = matches.sort_values("Date").reset_index(drop=True)

# 2. One row per team per match
def team_view(side, other):
    points = matches["FTR"].map({side[0]: 3, "D": 1, other[0]: 0})
    return pd.DataFrame({
        "match": matches.index,
        "side": side,
        "team": matches[f"{side}Team"],
        "points": points,
        "scored": matches[f"FT{side[0]}G"],
        "conceded": matches[f"FT{other[0]}G"],
        "shots_target": matches[f"{side[0]}ST"],
    })

teams = pd.concat([team_view("Home", "Away"), team_view("Away", "Home")])
teams = teams.sort_values("match")

# 3. Recent form: average of the previous 5 games (shift(1) hides the current game)
stats = ["points", "scored", "conceded", "shots_target"]
for col in stats:
    teams[f"form_{col}"] = teams.groupby("team")[col].transform(
        lambda s: s.shift(1).rolling(5).mean()
    )

# 4. Put home and away form back on one row per match
form_cols = [f"form_{c}" for c in stats]
home = teams[teams["side"] == "Home"].set_index("match")[form_cols].add_prefix("home_")
away = teams[teams["side"] == "Away"].set_index("match")[form_cols].add_prefix("away_")
data = matches[["Date", "FTR"]].join(home).join(away).dropna()

# 5. Train on older seasons, test on newer ones
split = pd.Timestamp("2025-08-01")
train = data[data["Date"] < split]
test = data[data["Date"] >= split]
features = list(home.columns) + list(away.columns)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[features], train["FTR"])
predictions = model.predict(test[features])

print(f"Trained on {len(train)} matches, tested on {len(test)}")
print(f"Model accuracy: {accuracy_score(test['FTR'], predictions):.1%}")
print(f"Always picking home win: {(test['FTR'] == 'H').mean():.1%}")