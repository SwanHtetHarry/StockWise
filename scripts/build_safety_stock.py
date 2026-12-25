"""Work out how much safety stock each product needs, from honest past forecast errors.

For each quarter, the model is trained only on earlier data and then forecasts seven days ahead
from every possible start date, exactly as the app does. Errors are weekly: actual - predicted.

    python scripts/build_safety_stock.py            evaluate on unseen quarters
    python scripts/build_safety_stock.py --save     also write models/safety_stock.json
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
FEATURES = joblib.load(ROOT / "models" / "feature_columns.pkl")
LEVELS = (0.90, 0.95, 0.99)

df = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["date"])
wide = df.pivot(index="date", columns=["store", "item"], values="sales").astype(float)
SALES, DATES, N = wide.to_numpy(), wide.index, wide.shape[1]
STORE, ITEM = (wide.columns.get_level_values(i).to_numpy() for i in (0, 1))


def features(history, d):
    """One row per product for day d. history holds the days before d, oldest first."""
    values = dict(store=STORE, item=ITEM, year=d.year, month=d.month, day=d.day, day_of_week=d.dayofweek,
                  day_of_year=d.dayofyear, week_of_year=int(d.isocalendar().week), is_weekend=int(d.dayofweek >= 5),
                  lag_1=history[-1], lag_7=history[-7], lag_14=history[-14], lag_28=history[-28],
                  rolling_mean_7=history[-7:].mean(0), rolling_mean_30=history[-30:].mean(0))
    return np.column_stack([np.broadcast_to(values[f], N) for f in FEATURES]).astype(float)


X = np.concatenate([features(SALES[:i], DATES[i]) for i in range(30, len(DATES))])
Y, DAY = SALES[30:].ravel(), np.repeat(np.arange(30, len(DATES)), N)


def quarter(start):
    """Weekly predicted and actual totals for every start date whose week ends inside the quarter."""
    a = DATES.get_loc(start)
    b = DATES.get_loc(start + pd.offsets.QuarterEnd(0))
    m = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=200, max_leaf_nodes=31, random_state=42)
    m.fit(X[DAY < a], Y[DAY < a])
    first = range(a, b - 5)
    hist = [SALES[o - 30:o] for o in first]
    total = np.zeros((len(first), N))
    for j in range(7):
        p = np.maximum(0, m.predict(np.concatenate([features(h, DATES[o + j]) for h, o in zip(hist, first)])))
        p = p.reshape(len(first), N)
        total += p
        hist = [np.vstack([h, r]) for h, r in zip(hist, p)]
    return total, np.stack([SALES[o:o + 7].sum(0) for o in first])


def suggest(method, past, level, predicted):
    """Safety units for each forecast. past is a list of (predicted, actual) from earlier quarters."""
    p, a = (np.concatenate(x) for x in zip(*past))
    err = a - p
    if method == "fixed 6 units":
        s = np.full(N, 6.0)
    elif method == "own past errors":
        s = np.quantile(err, level, axis=0)
    elif method == "own errors, scaled":           # errors grow roughly with the square root of demand
        s = np.quantile(err / np.sqrt(p + 1), level, axis=0) * np.sqrt(predicted + 1)
    elif method == "one scale for all":
        s = np.quantile(err / np.sqrt(p + 1), level) * np.sqrt(predicted + 1)
    return np.ceil(np.maximum(0, np.broadcast_to(s, predicted.shape)))


METHODS = ("fixed 6 units", "own past errors", "own errors, scaled", "one scale for all")

CHOSEN = "one scale for all"     # best on 2017 Q1: target met with the fewest under-covered products


def evaluate(q, results, method, level):
    p, a = results[q]
    past = [results[x] for x in results if q - pd.DateOffset(years=1) <= x < q]
    assert len(past) == 4
    s = suggest(method, past, level, p)
    short = a > np.round(p + s)
    each = 100 * (1 - short.mean(0))
    return {"quarter": f"{q:%Y}Q{q.quarter}", "method": method, "target": f"{level:.0%}", "weeks covered %": 100 * (1 - short.mean()),
            "worst product %": each.min(), "products under target-5 %": 100 * (each < 100 * level - 5).mean(),
            "safety units": s.mean(), "short by, when short": (a - np.round(p + s))[short].mean()}


if __name__ == "__main__":
    quarters = pd.date_range("2016-01-01", "2017-10-01", freq="QS")
    results = {q: quarter(q) for q in quarters}
    show = lambda rows: print(pd.DataFrame(rows).round(1).to_string(index=False), "\n")
    print("CHOOSE on 2017 Q1"); show([evaluate(quarters[4], results, m, 0.95) for m in METHODS])
    print("CONFIRM on later quarters"); show([evaluate(q, results, m, 0.95) for q in quarters[5:] for m in METHODS])
    print("OTHER TARGETS, later quarters"); show([evaluate(q, results, CHOSEN, l) for l in (0.90, 0.99) for q in quarters[5:]])
    if "--save" in sys.argv:
        p, a = (np.concatenate(x) for x in zip(*[results[q] for q in quarters[-4:]]))
        z = (a - p) / np.sqrt(p + 1)
        factors = {f"{l * 100:.0f}": round(float(np.quantile(z, l)), 4) for l in LEVELS}
        (ROOT / "models" / "safety_stock.json").write_text(json.dumps(factors) + "\n")
        print("Saved", factors)
