"""Task 4: Greedy baseline for the weekly meal planner.

Day-by-day greedy ("myopic") heuristic:
  For day 1, 2, ..., 7 in order, choose the CHEAPEST combination of 3 different
  recipes that satisfies that day's constraints (calorie range, protein minimum,
  time cap) and does not exceed the weekly repetition cap. Commit to it and move on.

It never revisits earlier days, so it cannot trade off across days the way the MILP
does. Weekly constraints (budget, minimum unique recipes) are only checked at the end
with the same independent checker used by Task 2 (check_plan).
"""
import itertools
import time

from meal_planner import ROOT, PlannerConfig, check_plan, load_meals


def solve_greedy(csv_path=ROOT / "data/meals_v4.csv", config: PlannerConfig | None = None) -> dict:
    cfg = config or PlannerConfig()
    start = time.perf_counter()
    meals = load_meals(csv_path)
    allowed = [m for m in meals if m["meal_id"] not in set(cfg.excluded_meal_ids)]
    lo = cfg.calorie_target * (1 - cfg.calorie_tolerance)
    hi = cfg.calorie_target * (1 + cfg.calorie_tolerance)

    used = {m["meal_id"]: 0 for m in allowed}   # how many times each recipe is used this week
    plan = []
    failed_day = None

    for day in range(1, cfg.days + 1):
        best_cost, best_combo = None, None
        # Try every combination of meals_per_day different recipes (40 choose 3 = 9,880)
        for combo in itertools.combinations(allowed, cfg.meals_per_day):
            if any(used[m["meal_id"]] >= cfg.max_recipe_repeats for m in combo):
                continue
            calories = sum(m["calories"] for m in combo)
            protein = sum(m["protein"] for m in combo)
            minutes = sum(m["total_time"] for m in combo)
            if not (lo <= calories <= hi and protein >= cfg.protein_min and minutes <= cfg.daily_time_max):
                continue
            cost = sum(m["cost"] for m in combo)
            if best_cost is None or cost < best_cost:          # greedy rule: cheapest feasible day
                best_cost, best_combo = cost, combo
        if best_combo is None:                                  # no feasible day left -> greedy fails
            failed_day = day
            break
        for slot, m in enumerate(best_combo, 1):
            used[m["meal_id"]] += 1
            plan.append({"day": day, "meal_slot": slot, **m})

    runtime = time.perf_counter() - start
    if failed_day is not None:
        return {"method": "Greedy", "status": f"FAILED_DAY_{failed_day}", "has_solution": False,
                "feasible": False, "runtime_seconds": runtime, "plan": [], "verification": None}

    verification = check_plan(plan, meals, cfg)     # same checker as Task 2 (budget, diversity, ...)
    return {"method": "Greedy",
            "status": "FEASIBLE" if verification["passed"] else "VIOLATES_WEEKLY_CONSTRAINTS",
            "has_solution": True, "feasible": verification["passed"],
            "runtime_seconds": runtime, "objective_cost": verification["total_cost"],
            "plan": plan, "verification": verification}


if __name__ == "__main__":
    result = solve_greedy()
    v = result["verification"]
    print("Status:", result["status"])
    if v:
        print(f"Weekly cost: ${v['total_cost']:.2f}")
        print("Unique recipes:", v["unique_recipes"])
        print("Total cooking time:", v["total_time"], "min")
        print("Errors:", v["errors"] or "none")
    print(f"Runtime: {result['runtime_seconds']:.2f} s")
