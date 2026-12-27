
# Premier League Match Predictor

Predicts home win, draw or away win using each team's form
from its previous 5 matches (logistic regression).

## Results
- Model accuracy: 43.7%
- Baseline (always home win): 42.6%
- Trained on 1440 matches, tested on 526

## How to run
1. Download Premier League CSVs from football-data.co.uk
   (seasons 2021/22 to 2026/27) and name them E0_2122.csv etc.
2. Put them in the same folder as predictor.py
3. pip install pandas scikit-learn
4. python predictor.py

## Next steps
- Add more features to improve on the baseline
- Try random forest and XGBoost
