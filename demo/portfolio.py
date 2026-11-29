"""Offline first-month example: assumed target allocation, never a real account."""
from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def account(*, root=ROOT, initial_capital=None, monthly_contribution=None):
    strategy = yaml.safe_load((root / "data/strategy.yaml").read_text(encoding="utf-8"))
    defaults = strategy["portfolio_example"]
    example = json.loads((root / defaults["config"]).read_text(encoding="utf-8"))
    context = json.loads((root / "examples/portfolio_targets.json").read_text(encoding="utf-8"))
    capital = Decimal(str(defaults["initial_capital_usd"] if initial_capital is None else initial_capital))
    monthly = Decimal(str(defaults["monthly_contribution_usd"] if monthly_contribution is None else monthly_contribution))
    if not capital.is_finite() or capital <= 0 or not monthly.is_finite() or monthly < 0:
        raise ValueError("Capital must be positive and contribution nonnegative; both must be finite")
    if capital != capital.quantize(Decimal(".01")) or monthly != monthly.quantize(Decimal(".01")):
        raise ValueError("Dollar inputs must have at most two decimal places")
    weights = context["confirmed_instrument_weights_pct"]
    if len(weights) != 17 or sum(Decimal(str(w)) for w in weights.values()) != 100:
        raise ValueError("The educational strategy requires 17 weights summing to 100")
    positions = []
    allocated = Decimal(0)
    for ticker, weight in weights.items():
        value = (capital * Decimal(str(weight)) / 100).quantize(Decimal(".01"))
        price = Decimal(str(example["reference_prices_usd"][ticker]))
        if not price.is_finite() or price <= 0:
            raise ValueError("Invalid synthetic reference price")
        allocated += value
        positions.append({"ticker": ticker, "target_weight_pct": weight,
            "assumed_invested_usd": float(value), "synthetic_reference_price_usd": float(price),
            "illustrative_quantity": float(value / price), "source": "SYNTHETIC_INITIAL_ALLOCATION",
            "broker_verified": False})
    # Preserve cent-level accounting when a custom capital amount is supplied.
    difference = capital - allocated
    if difference:
        row = max(positions, key=lambda p: p["assumed_invested_usd"])
        value = Decimal(str(row["assumed_invested_usd"])) + difference
        row["assumed_invested_usd"] = float(value)
        row["illustrative_quantity"] = float(value / Decimal(str(row["synthetic_reference_price_usd"])))
    return {"dataset": example["dataset"], "month_index": 1,
        "initial_capital_usd": float(capital), "assumed_invested_usd": float(capital),
        "starting_cash_usd": 0, "monthly_contribution_usd": float(monthly),
        "contribution_is_planning_not_broker_cash": True, "positions": positions,
        "target_blocks_pct": context["block_weights_pct"], "real_orders": 0,
        "provider_calls": 0, "llm_calls": 0, "confirmed_real_positions": 0,
        "notice": "Synthetic assumed allocation, not actual purchases, live prices or investment advice."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = account()
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Portfolio Strategy OS | Educational first month")
    print("SYNTHETIC EXAMPLE - NO REAL PURCHASES OR MARKET QUOTES")
    print(f"Assumed invested: ${result['initial_capital_usd']:,.2f} | Monthly plan: ${result['monthly_contribution_usd']:,.2f}")
    print("Ticker  Target    Assumed USD    Illustrative Units")
    for row in result["positions"]:
        print(f"{row['ticker']:<7} {row['target_weight_pct']:>5.1f}% {row['assumed_invested_usd']:>13.2f} {row['illustrative_quantity']:>21.6f}")
    print("No network calls, credentials, files, real holdings or transactions are created.")


if __name__ == "__main__":
    main()
