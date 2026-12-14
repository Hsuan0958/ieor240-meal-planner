"""Weighted Goal Programming meal planner for INDENG 240 Task 3.

This implementation preserves all hard constraints from the Task 2 MILP and
softens only the proximity to the calorie, protein, carbohydrate, and fat goals.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from meal_planner import ROOT, PlannerConfig, check_plan, load_meals, write_csv


@dataclass(frozen=True)
class GoalWeights:
    calories: float = 1.0
    protein: float = 1.0
    carbs: float = 1.0
    fat: float = 1.0

    def validate(self) -> None:
        for name in fields(self):
            value = getattr(self, name.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name.name} weight must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name.name} weight must be finite and nonnegative")
        if sum(getattr(self, name.name) for name in fields(self)) <= 0:
            raise ValueError("At least one goal weight must be positive")


@dataclass(frozen=True)
class GoalProgrammingConfig:
    days: int = 7
    meals_per_day: int = 3
    weekly_budget: float = 45.0
    calorie_target: float = 1800.0
    calorie_tolerance: float = 0.10
    protein_min: float = 80.0
    protein_target: float = 100.0
    carb_target: float = 132.48
    fat_target: float = 68.97
    daily_time_max: float = 120.0
    max_recipe_repeats: int = 2
    min_unique_recipes: int = 11
    excluded_meal_ids: tuple[int, ...] = ()
    weights: GoalWeights = GoalWeights()
    time_limit: float = 60.0
    mip_gap: float = 0.0
    seed: int = 240

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "GoalProgrammingConfig":
        values = dict(values)
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        if "excluded_meal_ids" in values:
            if not isinstance(values["excluded_meal_ids"], (list, tuple)):
                raise ValueError("excluded_meal_ids must be a list or tuple")
            values["excluded_meal_ids"] = tuple(values["excluded_meal_ids"])
        if "weights" in values:
            if not isinstance(values["weights"], dict):
                raise ValueError("weights must be a dictionary")
            weight_fields = {field.name for field in fields(GoalWeights)}
            unknown_weights = set(values["weights"]) - weight_fields
            if unknown_weights:
                raise ValueError(f"Unknown goal weight fields: {sorted(unknown_weights)}")
            values["weights"] = GoalWeights(**values["weights"])
        return cls(**values)

    def validate(self, ids: set[int]) -> None:
        positive_int_fields = ("days", "meals_per_day", "max_recipe_repeats")
        for name in positive_int_fields:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("min_unique_recipes", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "weekly_budget", "calorie_target", "calorie_tolerance",
            "protein_min", "protein_target", "carb_target", "fat_target", "daily_time_max",
            "time_limit", "mip_gap",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.calorie_target <= 0 or self.protein_min <= 0:
            raise ValueError("calorie_target and protein_min must be positive")
        if self.protein_target <= 0:
            raise ValueError("protein_target must be positive")
        if self.carb_target <= 0 or self.fat_target <= 0:
            raise ValueError("carb_target and fat_target must be positive")
        if self.time_limit <= 0:
            raise ValueError("time_limit must be positive")
        if self.calorie_tolerance >= 1 or self.mip_gap > 1:
            raise ValueError("calorie_tolerance must be < 1 and mip_gap must be <= 1")
        if any(type(meal_id) is not int for meal_id in self.excluded_meal_ids):
            raise ValueError("excluded_meal_ids must contain integer IDs")
        unknown_ids = set(self.excluded_meal_ids) - ids
        if unknown_ids:
            raise ValueError(f"Unknown excluded meal IDs: {sorted(unknown_ids)}")
        self.weights.validate()


def derive_nutrient_targets(meals: list[dict], meals_per_day: int) -> dict[str, float]:
    """Derive illustrative three-meal carbohydrate and fat goals from data means."""
    return {
        "carbs": sum(meal["carbs"] for meal in meals) / len(meals) * meals_per_day,
        "fat": sum(meal["fat"] for meal in meals) / len(meals) * meals_per_day,
    }


def solve_goal_program(
    csv_path: str | Path = ROOT / "data/meals_v4.csv",
    config: GoalProgrammingConfig | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Solve a weighted Goal Programming model with Task 2 hard constraints."""
    import gurobipy as gp
    from gurobipy import GRB

    cfg = config or GoalProgrammingConfig()
    meals = load_meals(csv_path)
    cfg.validate({meal["meal_id"] for meal in meals})
    allowed = [meal for meal in meals if meal["meal_id"] not in set(cfg.excluded_meal_ids)]
    lookup = {meal["meal_id"]: meal for meal in allowed}
    ids = list(lookup)
    days = range(cfg.days)
    out = Path(output_dir) if output_dir is not None else None

    if out:
        out.mkdir(parents=True, exist_ok=True)
        for name in ("solution.sol", "infeasible.ilp"):
            (out / name).unlink(missing_ok=True)

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("meal_planner_task3_goal_programming", env=env) as model:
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
            calorie_minus = model.addVars(days, lb=0.0, name="calorie_minus")
            calorie_plus = model.addVars(days, lb=0.0, name="calorie_plus")
            protein_minus = model.addVars(days, lb=0.0, name="protein_minus")
            protein_plus = model.addVars(days, lb=0.0, name="protein_plus")
            carbs_minus = model.addVars(days, lb=0.0, name="carbs_minus")
            carbs_plus = model.addVars(days, lb=0.0, name="carbs_plus")
            fat_minus = model.addVars(days, lb=0.0, name="fat_minus")
            fat_plus = model.addVars(days, lb=0.0, name="fat_plus")
            daily_cost = {}

            for day in days:
                model.addConstr(
                    gp.quicksum(x[meal_id, day] for meal_id in ids) == cfg.meals_per_day,
                    name=f"meal_count_day_{day + 1}",
                )
                calories = gp.quicksum(
                    lookup[meal_id]["calories"] * x[meal_id, day] for meal_id in ids
                )
                protein = gp.quicksum(
                    lookup[meal_id]["protein"] * x[meal_id, day] for meal_id in ids
                )
                carbs = gp.quicksum(
                    lookup[meal_id]["carbs"] * x[meal_id, day] for meal_id in ids
                )
                fat = gp.quicksum(
                    lookup[meal_id]["fat"] * x[meal_id, day] for meal_id in ids
                )

                model.addConstr(
                    calories >= cfg.calorie_target * (1 - cfg.calorie_tolerance),
                    name=f"calorie_min_day_{day + 1}",
                )
                model.addConstr(
                    calories <= cfg.calorie_target * (1 + cfg.calorie_tolerance),
                    name=f"calorie_max_day_{day + 1}",
                )
                model.addConstr(
                    protein >= cfg.protein_min,
                    name=f"protein_min_day_{day + 1}",
                )
                model.addConstr(
                    gp.quicksum(
                        lookup[meal_id]["total_time"] * x[meal_id, day]
                        for meal_id in ids
                    ) <= cfg.daily_time_max,
                    name=f"time_cap_day_{day + 1}",
                )

                model.addConstr(
                    calories + calorie_minus[day] - calorie_plus[day]
                    == cfg.calorie_target,
                    name=f"calorie_goal_day_{day + 1}",
                )
                model.addConstr(
                    protein + protein_minus[day] - protein_plus[day]
                    == cfg.protein_target,
                    name=f"protein_goal_day_{day + 1}",
                )
                model.addConstr(
                    carbs + carbs_minus[day] - carbs_plus[day] == cfg.carb_target,
                    name=f"carb_goal_day_{day + 1}",
                )
                model.addConstr(
                    fat + fat_minus[day] - fat_plus[day] == cfg.fat_target,
                    name=f"fat_goal_day_{day + 1}",
                )
                daily_cost[day] = gp.quicksum(
                    lookup[meal_id]["cost"] * x[meal_id, day] for meal_id in ids
                )

            for meal_id in ids:
                count = gp.quicksum(x[meal_id, day] for day in days)
                model.addConstr(
                    count <= cfg.max_recipe_repeats,
                    name=f"repeat_cap_recipe_{meal_id}",
                )
                model.addConstr(count >= y[meal_id], name=f"used_lower_recipe_{meal_id}")
                model.addConstr(
                    count <= cfg.days * y[meal_id],
                    name=f"used_upper_recipe_{meal_id}",
                )

            model.addConstr(
                gp.quicksum(y[meal_id] for meal_id in ids) >= cfg.min_unique_recipes,
                name="min_unique_recipes",
            )
            model.addConstr(
                gp.quicksum(daily_cost.values()) <= cfg.weekly_budget,
                name="weekly_budget",
            )
            for day in range(cfg.days - 1):
                model.addConstr(
                    daily_cost[day] <= daily_cost[day + 1],
                    name=f"symmetry_day_{day + 1}",
                )

            calorie_deviation = gp.quicksum(
                calorie_minus[day] + calorie_plus[day] for day in days
            ) / (cfg.days * cfg.calorie_target)
            protein_deviation = gp.quicksum(
                protein_minus[day] for day in days
            ) / (cfg.days * cfg.protein_target)
            carb_deviation = gp.quicksum(
                carbs_minus[day] + carbs_plus[day] for day in days
            ) / (cfg.days * cfg.carb_target)
            fat_deviation = gp.quicksum(
                fat_minus[day] + fat_plus[day] for day in days
            ) / (cfg.days * cfg.fat_target)

            model.setObjective(
                cfg.weights.calories * calorie_deviation
                + cfg.weights.protein * protein_deviation
                + cfg.weights.carbs * carb_deviation
                + cfg.weights.fat * fat_deviation,
                GRB.MINIMIZE,
            )
            model.update()
            if out:
                model.write(str(out / "model.lp"))

            model.optimize()
            feasible = model.SolCount > 0
            status_map = {
                GRB.OPTIMAL: "OPTIMAL",
                GRB.INFEASIBLE: "INFEASIBLE",
                GRB.TIME_LIMIT: "TIME_LIMIT",
                GRB.INTERRUPTED: "INTERRUPTED",
                GRB.SUBOPTIMAL: "SUBOPTIMAL",
                GRB.UNBOUNDED: "UNBOUNDED",
                GRB.NUMERIC: "NUMERIC",
            }
            result = {
                "method": "Weighted Goal Programming",
                "solver": "Gurobi",
                "solver_version": ".".join(map(str, gp.gurobi.version())),
                "status": status_map.get(model.Status, f"STATUS_{model.Status}"),
                "status_code": model.Status,
                "has_solution": feasible,
                "proven_optimal": model.Status == GRB.OPTIMAL,
                "runtime_seconds": model.Runtime,
                "node_count": model.NodeCount,
                "objective_value": model.ObjVal if feasible else None,
                "objective_bound": model.ObjBound if feasible and math.isfinite(model.ObjBound) else None,
                "mip_gap": model.MIPGap if feasible and math.isfinite(model.MIPGap) else None,
                "config": asdict(cfg),
                "targets": {
                    "calories": cfg.calorie_target,
                            "protein": cfg.protein_target,
                    "carbs": cfg.carb_target,
                    "fat": cfg.fat_target,
                },
                "plan": [],
                "verification": None,
                "goal_deviations": None,
            }
            if feasible:
                result["proven_optimal"] = (
                    model.Status == GRB.OPTIMAL
                    and abs(model.ObjVal - model.ObjBound) <= 1e-6
                )
                for day in days:
                    chosen = [meal_id for meal_id in ids if x[meal_id, day].X > 0.5]
                    for slot, meal_id in enumerate(chosen, 1):
                        result["plan"].append({
                            "day": day + 1,
                            "meal_slot": slot,
                            "meal_id": meal_id,
                            "meal_name": lookup[meal_id]["meal_name"],
                        })
                if out:
                    model.write(str(out / "solution.sol"))

                milestones = {
                    "calories": sum(
                        calorie_minus[day].X + calorie_plus[day].X for day in days
                    ),
                    "protein": sum(protein_minus[day].X for day in days),
                    "carbs": sum(
                        carbs_minus[day].X + carbs_plus[day].X for day in days
                    ),
                    "fat": sum(fat_minus[day].X + fat_plus[day].X for day in days),
                }
                result["goal_deviations"] = {
                    "absolute": milestones,
                    "normalized": {
                        "calories": milestones["calories"] / (cfg.days * cfg.calorie_target),
                        "protein": milestones["protein"] / (cfg.days * cfg.protein_target),
                        "carbs": milestones["carbs"] / (cfg.days * cfg.carb_target),
                        "fat": milestones["fat"] / (cfg.days * cfg.fat_target),
                    },
                }

                task2_config = PlannerConfig(
                    days=cfg.days,
                    meals_per_day=cfg.meals_per_day,
                    weekly_budget=cfg.weekly_budget,
                    calorie_target=cfg.calorie_target,
                    calorie_tolerance=cfg.calorie_tolerance,
                    protein_min=cfg.protein_min,
                    daily_time_max=cfg.daily_time_max,
                    max_recipe_repeats=cfg.max_recipe_repeats,
                    min_unique_recipes=cfg.min_unique_recipes,
                    excluded_meal_ids=cfg.excluded_meal_ids,
                    time_limit=cfg.time_limit,
                    mip_gap=cfg.mip_gap,
                    seed=cfg.seed,
                )
                result["verification"] = check_plan(result["plan"], allowed, task2_config)

            if out:
                (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                if result["plan"]:
                    write_csv(out / "meal_plan.csv", [
                        {
                            "day": row["day"],
                            "meal_slot": row["meal_slot"],
                            "meal_id": row["meal_id"],
                            "meal_name": row["meal_name"],
                        }
                        for row in result["plan"]
                    ])
                    plan_lookup = {row["meal_id"]: row for row in meals}
                    daily_rows = []
                    for day in range(1, cfg.days + 1):
                        selected = [row["meal_id"] for row in result["plan"] if row["day"] == day]
                        totals = {
                            name: sum(plan_lookup[meal_id][name] for meal_id in selected)
                            for name in ("cost", "calories", "protein", "carbs", "fat", "total_time")
                        }
                        daily_rows.append({"day": day, **totals})
                    write_csv(out / "daily_totals.csv", daily_rows)
                else:
                    (out / "meal_plan.csv").unlink(missing_ok=True)
                    (out / "daily_totals.csv").unlink(missing_ok=True)

            return result
