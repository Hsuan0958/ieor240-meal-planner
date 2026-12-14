"""Task 2: cost-minimizing meal-planning MILP, implemented with Gurobi.

Public entry point: solve_plan(csv_path, PlannerConfig(...)).
The returned JSON-compatible dictionary is suitable for a web application.
No web framework or data-generation script is needed to use this module.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
NUMERIC = ("cost", "calories", "protein", "carbs", "fat", "prep_time",
           "cook_time", "total_time", "servings")


@dataclass(frozen=True)
class PlannerConfig:
    days: int = 7
    meals_per_day: int = 3
    weekly_budget: float = 45.0
    calorie_target: float = 1800.0
    calorie_tolerance: float = 0.10
    protein_min: float = 80.0
    daily_time_max: float = 120.0
    max_recipe_repeats: int = 2
    min_unique_recipes: int = 11
    excluded_meal_ids: tuple[int, ...] = ()
    time_limit: float = 60.0
    mip_gap: float = 0.0
    seed: int = 240

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "PlannerConfig":
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        values = dict(values)
        if "excluded_meal_ids" in values:
            if not isinstance(values["excluded_meal_ids"], (list, tuple)):
                raise ValueError("excluded_meal_ids must be a list or tuple of integer IDs")
            values["excluded_meal_ids"] = tuple(values["excluded_meal_ids"])
        return cls(**values)

    def validate(self, ids: set[int]) -> None:
        for name in ("days", "meals_per_day", "max_recipe_repeats"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("min_unique_recipes", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("weekly_budget", "calorie_target", "calorie_tolerance",
                     "protein_min", "daily_time_max", "time_limit", "mip_gap"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.calorie_target <= 0 or self.time_limit <= 0:
            raise ValueError("calorie_target and time_limit must be positive")
        if self.calorie_tolerance >= 1 or self.mip_gap > 1:
            raise ValueError("calorie_tolerance must be < 1 and mip_gap must be <= 1")
        if any(type(i) is not int for i in self.excluded_meal_ids):
            raise ValueError("excluded_meal_ids must contain integer IDs")
        unknown = set(self.excluded_meal_ids) - ids
        if unknown:
            raise ValueError(f"Unknown excluded meal IDs: {sorted(unknown)}")


def load_meals(csv_path: str | Path) -> list[dict[str, Any]]:
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"meal_id", "meal_name", "category", "ingredients", "source_url", *NUMERIC}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing CSV columns: {sorted(required - set(reader.fieldnames or []))}")
        meals = []
        for line, raw in enumerate(reader, 2):
            row = dict(raw)
            if any(row.get(k) is None or not row[k].strip() for k in required):
                raise ValueError(f"Missing value at CSV line {line}")
            row["meal_id"] = int(row["meal_id"])
            for name in NUMERIC:
                row[name] = float(row[name])
                if not math.isfinite(row[name]) or row[name] < 0:
                    raise ValueError(f"Invalid {name} at CSV line {line}")
            if row["servings"] <= 0 or not row["servings"].is_integer():
                raise ValueError(f"Invalid recipe yield at CSV line {line}")
            if not math.isclose(row["total_time"], row["prep_time"] + row["cook_time"], abs_tol=1e-8):
                raise ValueError(f"Inconsistent time at CSV line {line}")
            meals.append(row)
    if not meals:
        raise ValueError("The dataset is empty")
    for key in ("meal_id", "meal_name", "source_url"):
        if len({m[key] for m in meals}) != len(meals):
            raise ValueError(f"Duplicate {key}")
    return meals


def check_plan(plan: list[dict], meals: list[dict], cfg: PlannerConfig) -> dict:
    """Recompute every user constraint from original CSV values, independently of Gurobi."""
    lookup = {m["meal_id"]: m for m in meals}
    errors = []
    counts: Counter = Counter()
    daily = []
    if any(r["day"] not in range(1, cfg.days + 1) for r in plan):
        errors.append("Unexpected day in plan")
    for day in range(1, cfg.days + 1):
        selected = [r["meal_id"] for r in plan if r["day"] == day]
        if len(selected) != cfg.meals_per_day or len(set(selected)) != len(selected):
            errors.append(f"Day {day}: wrong meal count or same-day repetition")
        if any(i not in lookup for i in selected):
            errors.append(f"Day {day}: unknown meal ID")
            continue
        counts.update(selected)
        totals = {key: sum(lookup[i][key] for i in selected)
                  for key in ("cost", "calories", "protein", "carbs", "fat", "total_time")}
        daily.append({"day": day, **totals})
        lo = cfg.calorie_target * (1 - cfg.calorie_tolerance)
        hi = cfg.calorie_target * (1 + cfg.calorie_tolerance)
        if not lo - 1e-6 <= totals["calories"] <= hi + 1e-6:
            errors.append(f"Day {day}: calorie bound violated")
        if totals["protein"] < cfg.protein_min - 1e-6:
            errors.append(f"Day {day}: protein minimum violated")
        if totals["total_time"] > cfg.daily_time_max + 1e-6:
            errors.append(f"Day {day}: time cap violated")
    total_cost = sum(d["cost"] for d in daily)
    if total_cost > cfg.weekly_budget + 1e-6:
        errors.append("Budget violated")
    if any(n > cfg.max_recipe_repeats for n in counts.values()):
        errors.append("Weekly recipe repetition cap violated")
    if len(counts) < cfg.min_unique_recipes:
        errors.append("Minimum recipe diversity violated")
    if set(counts) & set(cfg.excluded_meal_ids):
        errors.append("Excluded recipe selected")
    return {"passed": not errors, "errors": errors, "daily_totals": daily,
            "total_cost": total_cost, "unique_recipes": len(counts),
            "recipe_counts": dict(sorted(counts.items())),
            "total_time": sum(d["total_time"] for d in daily),
            "mean_absolute_calorie_deviation": sum(abs(d["calories"] - cfg.calorie_target) for d in daily) / cfg.days}


def solve_plan(csv_path: str | Path = ROOT / "data/meals_v4.csv",
               config: PlannerConfig | None = None,
               output_dir: str | Path | None = None,
               diagnose_infeasible: bool = False) -> dict:
    """Solve hard-constraint MILP. Invalid input raises ValueError; infeasibility is a status.

    output_dir=None is side-effect free. Use unique directories for concurrent web jobs.
    No incumbent means plan=[]; a time-limited incumbent is never labeled optimal.
    """
    import gurobipy as gp
    from gurobipy import GRB

    cfg = config or PlannerConfig()
    meals = load_meals(csv_path)
    cfg.validate({m["meal_id"] for m in meals})
    allowed = [m for m in meals if m["meal_id"] not in set(cfg.excluded_meal_ids)]
    lookup = {m["meal_id"]: m for m in allowed}
    ids, days = list(lookup), range(cfg.days)
    out = Path(output_dir) if output_dir is not None else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        for name in ("solution.sol", "infeasible.ilp"):
            (out / name).unlink(missing_ok=True)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("meal_planner_task2", env=env) as model:
            if out:
                model.Params.LogToConsole = 0
                model.Params.OutputFlag = 1
                model.Params.LogFile = str(out / "solver.log")
            model.Params.TimeLimit = cfg.time_limit
            model.Params.MIPGap = cfg.mip_gap
            model.Params.Threads = 1
            model.Params.Seed = cfg.seed
            x = model.addVars(ids, days, vtype=GRB.BINARY, name="x")
            y = model.addVars(ids, vtype=GRB.BINARY, name="used")
            daily_cost = {}
            for d in days:
                model.addConstr(gp.quicksum(x[i, d] for i in ids) == cfg.meals_per_day, name=f"meal_count_day_{d+1}")
                calories = gp.quicksum(lookup[i]["calories"] * x[i, d] for i in ids)
                model.addConstr(calories >= cfg.calorie_target * (1 - cfg.calorie_tolerance), name=f"calorie_min_day_{d+1}")
                model.addConstr(calories <= cfg.calorie_target * (1 + cfg.calorie_tolerance), name=f"calorie_max_day_{d+1}")
                model.addConstr(gp.quicksum(lookup[i]["protein"] * x[i, d] for i in ids) >= cfg.protein_min, name=f"protein_min_day_{d+1}")
                model.addConstr(gp.quicksum(lookup[i]["total_time"] * x[i, d] for i in ids) <= cfg.daily_time_max, name=f"time_cap_day_{d+1}")
                daily_cost[d] = gp.quicksum(lookup[i]["cost"] * x[i, d] for i in ids)
            for i in ids:
                count = gp.quicksum(x[i, d] for d in days)
                model.addConstr(count <= cfg.max_recipe_repeats, name=f"repeat_cap_recipe_{i}")
                model.addConstr(count >= y[i], name=f"used_lower_recipe_{i}")
                model.addConstr(count <= cfg.days * y[i], name=f"used_upper_recipe_{i}")
            model.addConstr(gp.quicksum(y[i] for i in ids) >= cfg.min_unique_recipes, name="min_unique_recipes")
            cost = gp.quicksum(daily_cost.values())
            model.addConstr(cost <= cfg.weekly_budget, name="weekly_budget")
            # Days have identical inputs. Sorting day costs removes equivalent permutations.
            # Remove this if future integration adds day-specific preferences/constraints.
            for d in range(cfg.days - 1):
                model.addConstr(daily_cost[d] <= daily_cost[d + 1], name=f"symmetry_day_{d+1}")
            model.setObjective(cost, GRB.MINIMIZE)
            model.update()
            if out:
                model.write(str(out / "model.lp"))
            model.optimize()
            if model.Status == GRB.INF_OR_UNBD:
                model.Params.DualReductions = 0
                model.optimize()
            status_map = {GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE",
                          GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INTERRUPTED: "INTERRUPTED",
                          GRB.SUBOPTIMAL: "SUBOPTIMAL", GRB.INF_OR_UNBD: "INF_OR_UNBD",
                          GRB.UNBOUNDED: "UNBOUNDED", GRB.NUMERIC: "NUMERIC"}
            feasible = model.SolCount > 0
            result = {"method": "MILP", "solver": "Gurobi", "solver_version": ".".join(map(str, gp.gurobi.version())),
                      "status": status_map.get(model.Status, f"STATUS_{model.Status}"),
                      "status_code": model.Status, "has_solution": feasible,
                      "proven_optimal": model.Status == GRB.OPTIMAL,
                      "runtime_seconds": model.Runtime, "node_count": model.NodeCount,
                      "num_variables": model.NumVars, "num_constraints": model.NumConstrs,
                      "objective_cost": model.ObjVal if feasible else None,
                      "objective_bound": None, "mip_gap": None,
                      "config": asdict(cfg), "plan": [], "verification": None}
            if model.Status not in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
                bound = model.ObjBound
                result["objective_bound"] = bound if math.isfinite(bound) else None
            if feasible:
                gap = model.MIPGap
                result["mip_gap"] = gap if math.isfinite(gap) else None
                # Gurobi's OPTIMAL can mean optimal within a user-requested positive gap.
                # Reserve this stronger flag for matching objective and bound.
                result["proven_optimal"] = (model.Status == GRB.OPTIMAL and
                                            abs(model.ObjVal - model.ObjBound) <= 1e-6)
                for d in days:
                    chosen = [i for i in ids if x[i, d].X > 0.5]
                    for slot, i in enumerate(chosen, 1):
                        result["plan"].append({"day": d + 1, "meal_slot": slot, **lookup[i]})
                result["verification"] = check_plan(result["plan"], meals, cfg)
                if not result["verification"]["passed"]:
                    raise RuntimeError(f"Solution failed independent validation: {result['verification']['errors']}")
                if not math.isclose(result["verification"]["total_cost"], model.ObjVal, abs_tol=1e-6):
                    raise RuntimeError("Recomputed cost differs from solver objective")
                if out:
                    model.write(str(out / "solution.sol"))
            if model.Status == GRB.INFEASIBLE and diagnose_infeasible:
                model.computeIIS()
                result["iis"] = {"minimal": bool(model.IISMinimal),
                                 "constraints": [c.ConstrName for c in model.getConstrs() if c.IISConstr],
                                 "lower_bounds": [v.VarName for v in model.getVars() if v.IISLB],
                                 "upper_bounds": [v.VarName for v in model.getVars() if v.IISUB]}
                if out:
                    model.write(str(out / "infeasible.ilp"))
    if out:
        (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        write_csv(out / "meal_plan.csv", result["plan"])
        write_csv(out / "daily_totals.csv", result["verification"]["daily_totals"] if feasible else [])
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    # Empty results overwrite stale plans from previous runs with the same output path.
    with path.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/meals_v4.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "config/baseline.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/baseline")
    parser.add_argument("--diagnose", action="store_true", help="Compute an IIS if proven infeasible")
    args = parser.parse_args()
    cfg = PlannerConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    result = solve_plan(args.data, cfg, args.output, args.diagnose)
    print(json.dumps({k: result[k] for k in ("status", "objective_cost", "objective_bound", "mip_gap", "runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
