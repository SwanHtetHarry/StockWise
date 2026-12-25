import json
import math
from pathlib import Path

FACTORS = json.loads(
    (Path(__file__).resolve().parent.parent / "models" / "safety_stock.json").read_text()
)


def suggest_safety_stock(weekly_demand, target):
    """Extra units needed so that stock lasts the week in `target` percent of weeks.

    Forecast errors grow roughly with the square root of demand. The factors come
    from past forecast errors: see scripts/build_safety_stock.py.
    """
    return math.ceil(FACTORS[str(target)] * math.sqrt(max(0, weekly_demand) + 1))
