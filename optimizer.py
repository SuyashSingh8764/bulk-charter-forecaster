"""Vessel suitability and voyage cost estimates."""

import math

import pandas as pd

from data_loader import CARGO_TYPES, INDIA_PORTS, ORIGIN_PORTS, VESSEL_TYPES


def evaluate_vessels(
    origin: str,
    destination: str,
    cargo_mt: float,
    spot_rate_usd_mt: float,
    cargo: str = "Thermal / Coking Coal",
    delay_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Compare vessel compatibility, schedule, and estimated voyage costs."""
    if not math.isfinite(cargo_mt) or cargo_mt <= 0:
        raise ValueError("cargo_mt must be a positive, finite number")
    if not math.isfinite(spot_rate_usd_mt) or spot_rate_usd_mt < 0:
        raise ValueError("spot_rate_usd_mt must be a non-negative, finite number")
    if not math.isfinite(delay_multiplier) or delay_multiplier <= 0:
        raise ValueError("delay_multiplier must be a positive, finite number")

    origin_data = ORIGIN_PORTS[origin]
    destination_data = INDIA_PORTS[destination]
    cargo_data = CARGO_TYPES[cargo]
    panamax_rate_mult = VESSEL_TYPES["Panamax"]["rate_mult"]
    voyages_by_vessel = []

    for vessel_name, vessel in VESSEL_TYPES.items():
        voyages = math.ceil(cargo_mt / vessel["max_dwt"])
        sailing_days_per_voyage = origin_data["distance_nm"] / vessel["speed_kn"] / 24.0
        sailing_days = sailing_days_per_voyage * voyages
        handling_rate_tpd = (
            destination_data["handling_rate_tpd"] * cargo_data["handling_mult"]
        )
        discharge_days = cargo_mt / handling_rate_tpd
        wait_days = round(
            destination_data["congestion_base"] * 4.5 * delay_multiplier,
            1,
        )
        total_turnaround_days = sailing_days + discharge_days + wait_days
        estimated_rate = (
            spot_rate_usd_mt * vessel["rate_mult"] / panamax_rate_mult
        )
        freight_cost = round(estimated_rate * cargo_mt, 0)
        demurrage_cost = round(wait_days * vessel["daily_charter_usd"], 0)

        constraint_issues = []
        if vessel["loa"] > destination_data["max_loa"]:
            constraint_issues.append("LOA exceeds destination limit")
        if vessel["beam"] > destination_data["max_beam"]:
            constraint_issues.append("Beam exceeds destination limit")
        if vessel["draft"] > destination_data["max_draft"]:
            constraint_issues.append("Draft exceeds destination limit")
        if vessel["draft"] > origin_data["max_draft"]:
            constraint_issues.append("Draft exceeds origin limit")
        compatible = not constraint_issues

        voyages_by_vessel.append(
            {
                "Vessel": vessel_name,
                "Compatible": "YES" if compatible else "NO",
                "Cargo Fit": (
                    "YES"
                    if vessel_name in cargo_data["preferred_vessels"]
                    else "SUB-OPTIMAL"
                ),
                "Constraint Issues": (
                    "None" if compatible else "; ".join(constraint_issues)
                ),
                "Voyages": voyages,
                "Sailing Days": sailing_days,
                "Discharge Days": discharge_days,
                "Wait Days": wait_days,
                "Total Turnaround Days": total_turnaround_days,
                "Est. Rate ($/MT)": estimated_rate,
                "Freight Cost ($)": freight_cost,
                "Est. Demurrage ($)": demurrage_cost,
                "Total Cost ($)": freight_cost + demurrage_cost,
            }
        )

    result = pd.DataFrame(voyages_by_vessel)
    result["_compatible_order"] = result["Compatible"].ne("YES").astype(int)
    result["_cargo_fit_order"] = result["Cargo Fit"].ne("YES").astype(int)
    return (
        result.sort_values(
            ["_compatible_order", "_cargo_fit_order", "Total Cost ($)"],
            ascending=[True, True, True],
            kind="stable",
        )
        .drop(columns=["_compatible_order", "_cargo_fit_order"])
        .reset_index(drop=True)
    )


def get_preferred_vessel(vessels_df: pd.DataFrame) -> str | None:
    """Return the lowest-cost compatible vessel from the ranked evaluation."""
    required_columns = {"Vessel", "Compatible", "Total Cost ($)"}
    missing_columns = required_columns.difference(vessels_df.columns)
    if missing_columns:
        raise ValueError(
            f"Vessel evaluation is missing columns: {', '.join(sorted(missing_columns))}"
        )
    compatible = vessels_df.loc[vessels_df["Compatible"].eq("YES")].copy()
    if compatible.empty:
        return None
    sort_columns = []
    if "Cargo Fit" in compatible.columns:
        compatible["_cargo_fit_order"] = compatible["Cargo Fit"].ne("YES").astype(int)
        sort_columns.append("_cargo_fit_order")
    sort_columns.append("Total Cost ($)")
    return str(
        compatible.sort_values(sort_columns, kind="stable").iloc[0]["Vessel"]
    )


def idle_scenario_advice(
    demand_idx: float,
    congestion_idx: float,
    destination: str,
    weather_risk: str = "LOW",
) -> dict:
    """Return idle, congestion, and weather mitigation advice."""
    destination_data = INDIA_PORTS[destination]
    risks = []
    actions = []

    if demand_idx < 88:
        risks.append("HIGH IDLE RISK")
        actions.append(
            "Reduce idle exposure by matching the next employment to the laycan; "
            "consider deadheading toward a stronger cargo market and slow-steam "
            "while awaiting firm orders."
        )
    if congestion_idx > 0.55:
        risks.append("CONGESTION / WAITING RISK")
        actions.append(
            f"Allow for waiting at {destination}; slow-steam on approach and "
            "coordinate the laycan and berth window with the terminal."
        )
    weather_risk = weather_risk.upper()
    if weather_risk in {"HIGH", "MODERATE"}:
        risks.append(f"WEATHER / DELAY RISK ({weather_risk})")
        actions.append(
            "Recheck the marine forecast before fixing the ETA, build weather "
            "slack into the laycan, and follow the vessel master's safe-speed "
            "and routing decisions."
        )

    if not risks:
        return {
            "status": "OPTIMAL UTILIZATION",
            "action": (
                f"Keep the vessel productively employed toward {destination}; "
                "avoid unnecessary deadheading, use economical slow-steaming "
                "where voyage timing permits, and align the laycan with the port's "
                f"{destination_data['handling_rate_tpd']:,.0f} MT/day handling rate."
            ),
        }

    return {"status": " / ".join(risks), "action": " ".join(actions)}
