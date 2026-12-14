"""Task 5: Streamlit interface for the Personalized Weekly Meal Planner.

Run:  streamlit run app.py
Uses the Task 2 MILP (meal_planner.py), Task 3 Goal Programming
(goal_programming.py) and Task 4 Greedy (greedy.py) without modifying them.
"""
from __future__ import annotations

import html
import re
from collections import defaultdict

import altair as alt
import pandas as pd
import streamlit as st

from meal_planner import ROOT, PlannerConfig, load_meals, solve_plan
from goal_programming import GoalProgrammingConfig, solve_goal_program
from greedy import solve_greedy

DATA = ROOT / "data/meals_v4.csv"
TASK4 = ROOT / "results/task4"
NUTRIENTS = ["cost", "calories", "protein", "carbs", "fat", "total_time"]

# Plain-language labels for IIS constraint names from meal_planner.py
IIS_LABELS = [
    (r"weekly_budget", "Weekly budget is too low"),
    (r"calorie_min", "Daily calorie lower bound cannot be reached"),
    (r"calorie_max", "Daily calorie upper bound is too tight"),
    (r"protein_min", "Daily protein minimum is too high"),
    (r"time_cap", "Daily cooking time limit is too short"),
    (r"repeat_cap", "Max repeats per recipe is too low"),
    (r"min_unique", "Minimum number of distinct recipes is too high"),
    (r"meal_count", "Meals per day requirement"),
]

st.set_page_config(page_title="Weekly Meal Planner", page_icon="🥗", layout="wide")

# ---------------------------------------------------------------- theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
:root { --tomato:#D9534F; --herb:#4C8C5A; --cream:#FFF8EF; --butter:#FCEBC7;
        --ink:#3B2F2A; --muted:#8A7A70; --card:#FFFFFF; --line:#F0E2D0; }
html, body, [class*="css"], .stMarkdown, .stText { font-family:'Inter',sans-serif; color:var(--ink); }
h1, h2, h3, .serif { font-family:'Fraunces',serif !important; color:var(--ink); letter-spacing:-0.01em; }
.stApp { background:var(--cream); }
[data-testid="stSidebar"] { background:#FBF1E3; border-right:1px solid var(--line); }
[data-testid="stSidebar"] h2 { font-size:1.35rem; }
.hero { background:linear-gradient(120deg,#FCE3CF 0%,#FFF3DC 55%,#E5F1DF 100%);
        border:1px solid var(--line); border-radius:22px; padding:28px 34px; margin-bottom:18px;
        position:relative; overflow:hidden; }
.hero h1 { font-size:2.5rem; margin:0 0 6px 0; line-height:1.1; }
.hero p { color:var(--muted); margin:0; font-size:1.02rem; max-width:640px; }
.hero .plates { position:absolute; right:30px; top:18px; font-size:3.4rem; opacity:.9;
        letter-spacing:6px; }
.chips { margin-top:14px; display:flex; gap:8px; flex-wrap:wrap; }
.chip { background:#fff; border:1px solid var(--line); border-radius:999px; padding:4px 12px;
        font-size:.85rem; color:var(--ink); }
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:none; } .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.stTabs [data-baseweb="tab"] { background:#fff; border:1px solid var(--line); border-radius:12px !important; padding:6px 16px !important; font-weight:500; }
        padding:8px 18px; font-weight:500; }
.stTabs [aria-selected="true"] { background:var(--tomato) !important; color:#fff !important; }
.stButton > button[kind="primary"] { background:var(--tomato); border:none; border-radius:12px;
        padding:.6rem 1.4rem; font-weight:600; box-shadow:0 4px 12px rgba(217,83,79,.25); }
.stButton > button[kind="primary"]:hover { background:#C2413D; }
.stButton > button[kind="secondary"], .stDownloadButton > button { border-radius:12px; border:1px solid var(--line); background:#fff; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:10px 0 22px; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:14px 16px; }
.kpi .lab { font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
.kpi .val { font-family:'Fraunces',serif; font-size:1.7rem; font-weight:700; margin-top:2px; }
.kpi .sub { font-size:.8rem; color:var(--muted); }
.kpi.good .val { color:var(--herb); } .kpi.bad .val { color:var(--tomato); }
.week { display:grid; grid-template-columns:repeat(auto-fill,minmax(205px,1fr)); gap:14px; }
.day { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:14px 14px 12px;
       box-shadow:0 2px 8px rgba(59,47,42,.04); }
.day .head { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:8px; }
.day .name { font-family:'Fraunces',serif; font-weight:700; font-size:1.15rem; }
.day .cost { background:var(--butter); border-radius:999px; padding:2px 10px; font-size:.8rem; font-weight:600; }
.dish { display:flex; gap:10px; align-items:flex-start; padding:8px 0; border-top:1px dashed var(--line); }
.dish .ic { font-size:1.45rem; line-height:1; width:30px; text-align:center; }
.dish .t { font-weight:600; font-size:.9rem; line-height:1.25; }
.dish .t a { color:var(--ink); text-decoration:none; } .dish .t a:hover { color:var(--tomato); }
.dish .m { font-size:.75rem; color:var(--muted); margin-top:2px; }
.bar { height:7px; background:#F3E6D6; border-radius:999px; margin:10px 0 4px; position:relative; overflow:hidden; }
.bar .fill { height:100%; border-radius:999px; background:var(--herb); }
.bar .fill.off { background:var(--tomato); }
.day .foot { display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted); }
.note { font-size:.82rem; color:var(--muted); margin-top:8px; }
.section { font-family:'Fraunces',serif; font-size:1.45rem; font-weight:700; margin:26px 0 10px; }
.empty { text-align:center; padding:60px 20px; background:#fff; border:1px dashed #E5CFB4;
         border-radius:22px; color:var(--muted); }
.empty .big { font-size:3.2rem; }
[class*="st-key-day_"] { background:var(--card); border:1px solid var(--line); border-radius:18px;
       padding:14px 14px 12px; box-shadow:0 2px 8px rgba(59,47,42,.04); gap:0 !important; }
[class*="st-key-day_"] .head { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:4px; }
[class*="st-key-day_"] .name { font-family:'Fraunces',serif; font-weight:700; font-size:1.15rem; }
[class*="st-key-day_"] .cost { background:var(--butter); border-radius:999px; padding:2px 10px; font-size:.8rem; font-weight:600; }
[class*="st-key-day_"] .foot { display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted); }
[class*="st-key-day_"] [data-testid="stElementContainer"], [class*="st-key-day_"] .stMarkdown { margin:0 !important; }
[class*="st-key-day_"] [data-testid="stMarkdownContainer"] { margin-bottom:0 !important; }
[class*="st-key-day_"] [data-testid="stMarkdownContainer"] p { margin:0; }
[class*="st-key-day_"] [class*="st-key-swap_"] { margin:2px 0 6px 40px !important; }
[class*="st-key-swap_"] button { min-height:0 !important; padding:1px 10px !important; font-size:.72rem !important;
       border-radius:999px !important; background:#fff !important; border:1px solid var(--line) !important; color:var(--muted) !important; }
[class*="st-key-swap_"] button:hover { border-color:var(--tomato) !important; color:var(--tomato) !important; }
[class*="st-key-swap_"] p { font-size:.72rem !important; }
[class*="st-key-persona_"] { background:#fff; border:1px solid var(--line); border-radius:18px; padding:16px;
       transition:transform .15s ease, box-shadow .15s ease; height:100%; }
[class*="st-key-persona_"]:hover { transform:translateY(-3px); box-shadow:0 8px 20px rgba(59,47,42,.08); }
.p-ic { font-size:2.3rem; line-height:1; } .p-name { font-family:'Fraunces',serif; font-weight:700; font-size:1.15rem; margin-top:6px; }
.p-desc { font-size:.85rem; color:var(--muted); margin:2px 0 8px; min-height:2.4em; }
.p-tags { display:flex; flex-wrap:wrap; gap:4px; } .p-tags span { background:var(--cream); border:1px solid var(--line);
       border-radius:999px; padding:1px 8px; font-size:.72rem; }
.swapnote { background:#EEF6EC; border:1px solid #CFE3CB; color:#2F5D3A; border-radius:14px; padding:10px 14px; margin:6px 0 10px; }
@media (max-width: 1200px) { .hero .plates { display:none; } .hero h1 { font-size:2rem; } }
@media (max-width: 1100px) { .p-desc { min-height:0; } }
@keyframes rise { from { opacity:0; transform:translateY(18px) scale(.98); } to { opacity:1; transform:none; } }
</style>
""", unsafe_allow_html=True)

ICONS = [  # first keyword match wins (name, then category)
    ("smoothie", "🥤"), ("pizza", "🍕"), ("french toast", "🍞"), ("burrito", "🌯"),
    ("quesadilla", "🌮"), ("ramen", "🍜"), ("noodle", "🍜"), ("pasta", "🍝"),
    ("salmon", "🐟"), ("shrimp", "🍤"), ("seafood", "🐟"), ("egg", "🍳"), ("frittata", "🍳"),
    ("quiche", "🥧"), ("chickpea", "🫘"), ("bean", "🫘"), ("tofu", "🥢"), ("tempeh", "🥢"),
    ("cabbage", "🥬"), ("beef", "🥩"), ("pork", "🥓"), ("meatball", "🍖"),
    ("chicken", "🍗"), ("turkey", "🦃"), ("rice", "🍚"), ("bowl", "🥗"), ("vegetable", "🥦"),
]


def icon_for(meal: dict) -> str:
    # Recipe name decides first (whole words only, so "veggie" doesn't match "egg").
    for text in (meal["meal_name"].lower(), meal["category"].lower()):
        for kw, ic in ICONS:
            if re.search(rf"\b{kw}s?\b", text):
                return ic
    return "🍽️"


@st.cache_data
def get_meals() -> list[dict]:
    return load_meals(DATA)


meals = get_meals()
meal_df = pd.DataFrame(meals)
lookup = {m["meal_id"]: m for m in meals}


def ingredients_of(meal: dict) -> list[str]:
    return [s.strip() for s in meal["ingredients"].split(";") if s.strip()]


# ---------------------------------------------------------------- personas & state
METHODS = ["MILP (minimize cost)",
           "Goal Programming (closest to nutrition goals)",
           "Greedy (day-by-day baseline)"]
DEFAULTS = dict(budget=45.0, cal=1800, tol=10, prot=80, tmax=120, method=METHODS[0])
PERSONAS = {
    "student": dict(icon="💸", name="Budget Student", desc="Cheapest week that still hits the basics.",
                    vals=dict(budget=35.0, cal=1800, tol=10, prot=80, tmax=90, method=METHODS[0])),
    "gym": dict(icon="💪", name="Gym Bulk", desc="More calories and protein for training days.",
                vals=dict(budget=50.0, cal=2100, tol=10, prot=105, tmax=120, method=METHODS[0])),
    "busy": dict(icon="⏱", name="Busy Professional", desc="Short cooking sessions, standard budget.",
                 vals=dict(budget=45.0, cal=1800, tol=10, prot=80, tmax=80, method=METHODS[0])),
    "balanced": dict(icon="🥗", name="Balanced Eater", desc="Closest to all nutrition goals within budget.",
                     vals=dict(budget=45.0, cal=1800, tol=10, prot=80, tmax=120, method=METHODS[1])),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("swapped_out", [])
st.session_state.setdefault("persona", None)


def pick_persona(key: str) -> None:
    st.session_state.update(PERSONAS[key]["vals"])
    st.session_state.update(persona=key, swapped_out=[], auto_run=True)


def swap_dish(meal_id: int) -> None:
    if meal_id not in st.session_state["swapped_out"]:
        st.session_state["swapped_out"] = st.session_state["swapped_out"] + [meal_id]
    st.session_state.update(auto_run=True, swap_note=meal_id)


def restore_all() -> None:
    st.session_state.update(swapped_out=[], auto_run=True, swap_note=None)


# ---------------------------------------------------------------- sidebar
st.sidebar.header("🍳 Your kitchen")
st.sidebar.caption("Pick a persona on the right, or fine-tune here.")
budget = st.sidebar.number_input("Weekly budget (USD)", 10.0, 200.0, step=1.0, key="budget")
cal_target = st.sidebar.number_input("Daily calorie target (kcal)", 1000, 4000, step=50, key="cal")
cal_tol = st.sidebar.slider("Calorie tolerance (±%)", 0, 30, key="tol") / 100
protein_min = st.sidebar.number_input("Daily protein minimum (g)", 0, 250, step=5, key="prot")
time_max = st.sidebar.number_input("Max cooking time per day (min)", 15, 300, step=5, key="tmax")

with st.sidebar.expander("Variety"):
    max_rep = st.number_input("Max times one recipe per week", 1, 7, 2)
    min_unique = st.number_input("Min distinct recipes per week", 0, 21, 11)

with st.sidebar.expander("Food preferences"):
    disliked = st.multiselect(
        "Recipes I don't want",
        options=[m["meal_id"] for m in meals],
        format_func=lambda i: lookup[i]["meal_name"],
    )
    all_ings = sorted({ing for m in meals for ing in ingredients_of(m)}, key=str.lower)
    avoid_ings = st.multiselect("Avoid recipes containing", all_ings)
    st.caption("Ingredient filter matches names in the recipe card only. "
               "It is not an allergy guarantee.")

method_options = METHODS
method = st.sidebar.radio("Method", method_options, key="method")

with st.sidebar.expander("Nutrition goals (Goal Programming & evaluation)",
                         expanded=method.startswith("Goal")):
    protein_goal = st.number_input("Protein goal (g/day, soft)", 1, 250, max(100, int(protein_min)), 5)
    carb_goal = st.number_input("Carb goal (g/day)", 10.0, 500.0, 132.48)
    fat_goal = st.number_input("Fat goal (g/day)", 10.0, 300.0, 68.97)
    st.caption("Goal Programming weights (higher = more important)")
    weights = {k: st.slider(k.capitalize(), 0.0, 5.0, 1.0, 0.5)
               for k in ("calories", "protein", "carbs", "fat")}
GOALS = {"calories": cal_target, "protein": protein_goal, "carbs": carb_goal, "fat": fat_goal}

with st.sidebar.expander("Solver"):
    time_limit = st.slider("Time limit (seconds)", 5, 120, 20)
    gap = st.slider("Acceptable optimality gap (%)", 0.0, 5.0, 1.0, 0.5) / 100

excluded = set(disliked) | set(st.session_state["swapped_out"])
if avoid_ings:
    avoid = {a.lower() for a in avoid_ings}
    excluded |= {m["meal_id"] for m in meals
                 if avoid & {i.lower() for i in ingredients_of(m)}}
excluded = sorted(excluded)

common = dict(weekly_budget=float(budget), calorie_target=float(cal_target),
              calorie_tolerance=float(cal_tol), protein_min=float(protein_min),
              daily_time_max=float(time_max), max_recipe_repeats=int(max_rep),
              min_unique_recipes=int(min_unique), excluded_meal_ids=excluded,
              time_limit=float(time_limit), mip_gap=float(gap))


# ---------------------------------------------------------------- solving
def run(method_name: str) -> dict:
    if method_name.startswith("MILP"):
        return solve_plan(DATA, PlannerConfig.from_dict(common), diagnose_infeasible=True)
    if method_name.startswith("Goal"):
        cfg = GoalProgrammingConfig.from_dict({
            **common, "protein_target": float(protein_goal),
            "carb_target": float(carb_goal), "fat_target": float(fat_goal),
            "weights": weights})
        return solve_goal_program(DATA, cfg)
    return solve_greedy(DATA, PlannerConfig.from_dict(common))


def nutrition_dev(daily: pd.DataFrame) -> dict:
    """Task 4 metric: mean daily % deviation from goals (protein counts shortfall only)."""
    dev = {k: ((daily[k] - GOALS[k]).abs() / GOALS[k]).mean() for k in ("calories", "carbs", "fat")}
    dev["protein"] = ((GOALS["protein"] - daily["protein"]).clip(lower=0) / GOALS["protein"]).mean()
    return {"avg nutrition deviation (%)": round(100 * sum(dev.values()) / 4, 1),
            "protein shortfall (%)": round(100 * dev["protein"], 1)}


def plan_frame(result: dict) -> pd.DataFrame:
    # Goal Programming rows only carry id/name, so rejoin full recipe data.
    rows = [{**lookup[r["meal_id"]], "day": r["day"], "meal_slot": r["meal_slot"]}
            for r in result["plan"]]
    return pd.DataFrame(rows)


def explain_infeasible(result: dict) -> list[str]:
    names = (result.get("iis") or {}).get("constraints", [])
    reasons = []
    for pattern, label in IIS_LABELS:
        if any(re.search(pattern, n) for n in names) and label not in reasons:
            reasons.append(label)
    return reasons


st.markdown(f"""
<div class="hero">
  <div class="plates">🥗🍝🍳</div>
  <h1>Your Week, Planned.</h1>
  <p>Tell us your budget, nutrition goals and how much time you have to cook.
     We'll optimize seven days of affordable, balanced meals and write your shopping list.</p>
  <div class="chips">
    <span class="chip">📖 {len(meals)} Budget Bytes recipes</span>
    <span class="chip">✅ {len(meals) - len(excluded)} match your preferences</span>
    <span class="chip">💵 ${budget:.0f} / week</span>
    <span class="chip">🔥 {cal_target} kcal · 💪 {protein_min} g protein / day</span>
    <span class="chip">⏱ ≤ {time_max} min cooking / day</span>
  </div>
</div>""", unsafe_allow_html=True)

tab_plan, tab_compare, tab_results, tab_data = st.tabs(
    ["Meal plan", "Compare methods", "Experiment results", "Recipe data"])

with tab_plan:
    # ---- persona strip
    st.markdown('<div class="section" style="margin-top:4px">Who\'s cooking this week?</div>',
                unsafe_allow_html=True)
    active = st.session_state.get("persona")
    if active:
        st.markdown(f"<style>.st-key-persona_{active} {{ border:2px solid var(--tomato) !important;"
                    " background:#FFF1EC !important; }}</style>", unsafe_allow_html=True)
    pcols = st.columns(len(PERSONAS))
    for col, (key, p) in zip(pcols, PERSONAS.items()):
        v = p["vals"]
        with col.container(key=f"persona_{key}"):
            st.markdown(
                f'<div class="p-ic">{p["icon"]}</div><div class="p-name">{p["name"]}</div>'
                f'<div class="p-desc">{p["desc"]}</div><div class="p-tags">'
                f'<span>${v["budget"]:.0f}/wk</span><span>{v["cal"]} kcal</span>'
                f'<span>{v["prot"]}g protein</span><span>{v["tmax"]} min</span>'
                f'<span>{v["method"].split(" (")[0]}</span></div>', unsafe_allow_html=True)
            st.button("✓ Selected" if active == key else "Cook for me", key=f"pick_{key}",
                      on_click=pick_persona, args=(key,), width="stretch",
                      type="primary" if active == key else "secondary")

    go = st.button("✨ Generate my 7-day plan", type="primary")
    if go or st.session_state.pop("auto_run", False):
        prev = st.session_state.get("result")
        st.session_state["prev_cost"] = (prev["verification"]["total_cost"]
                                         if prev and prev.get("verification") else None)
        with st.status("👨‍🍳 Cooking up your week…", expanded=True) as status:
            st.write(f"📖 Reading {len(meals) - len(excluded)} recipes that fit your preferences…")
            st.write("⚖️ Balancing budget, calories, protein and cooking time across 7 days…")
            try:
                st.session_state["result"] = run(method)
                st.session_state["result_method"] = method
                st.session_state["animate"] = True
                st.write("🍽 Plating your week…")
                status.update(label="Your week is ready!", state="complete", expanded=False)
            except Exception as exc:  # license / input errors
                status.update(label="Something went wrong", state="error")
                st.error(f"Could not solve: {exc}")
                st.session_state.pop("result", None)

    result = st.session_state.get("result")
    if result is None:
        st.markdown("""<div class="empty"><div class="big">🧺</div>
            <div class="serif" style="font-size:1.3rem;color:#3B2F2A;margin:6px 0">Your table is empty</div>
            Pick a persona above, or set your own requirements in the sidebar and click
            <b>Generate my 7-day plan</b>.</div>""", unsafe_allow_html=True)
    elif not result["has_solution"]:
        if result["status"].startswith("FAILED_DAY"):
            day = result["status"].rsplit("_", 1)[-1]
            st.error(f"Greedy got stuck on day {day}: the recipes still allowed after "
                     "earlier days cannot meet that day's requirements.")
            st.write("Greedy picks the cheapest day first and never goes back. "
                     "Try **MILP**, which plans the whole week at once and may still "
                     "find a plan (or prove that none exists).")
        elif result["status"] == "INFEASIBLE":
            st.error("No meal plan satisfies all of your requirements.")
            reasons = explain_infeasible(result)
            if reasons:
                st.write("These requirements conflict. Try relaxing one of them:")
                for r in reasons:
                    st.write(f"- {r}")
        else:
            st.warning(f"No plan found within the time limit ({result['status']}). "
                       "Try a longer time limit or looser requirements.")
        if st.session_state["swapped_out"]:
            st.write("Removing dishes may have made the plan impossible.")
            st.button("↩ Put removed dishes back", on_click=restore_all)
    else:
        df = plan_frame(result)
        daily = df.groupby("day")[NUTRIENTS].sum()
        gap_val = result.get("mip_gap")
        label = st.session_state["result_method"]
        if result["method"] == "Greedy":
            if result["feasible"]:
                st.info(f"{label}: feasible plan in {result['runtime_seconds']:.2f} s "
                        "(heuristic, no optimality guarantee).")
            else:
                st.error(f"{label}: this plan breaks weekly requirements: "
                         + "; ".join(result["verification"]["errors"]))
        elif result.get("proven_optimal"):
            st.success(f"{label}: proven optimal plan.")
        elif result["status"] == "OPTIMAL" and gap_val is not None:
            st.success(f"{label}: optimal within the {gap_val:.1%} gap tolerance "
                       "(cost is at most that far above the true minimum).")
        else:
            gap_txt = f", gap {gap_val:.1%}" if gap_val is not None else ""
            st.warning(f"{label}: best plan found within the time limit "
                       f"({result['status']}{gap_txt}). Not proven optimal.")

        week_cost = daily["cost"].sum()
        note_id = st.session_state.pop("swap_note", None)
        prev_cost = st.session_state.get("prev_cost")
        if note_id is not None and prev_cost is not None:
            delta = week_cost - prev_cost
            sign = "+" if delta >= 0 else "−"
            st.markdown(
                f'<div class="swapnote">🔄 Swapped out <b>{html.escape(lookup[note_id]["meal_name"])}</b>. '
                f'The optimizer re-planned the whole week: <b>${week_cost:.2f}</b> '
                f'({sign}${abs(delta):.2f} vs. before).</div>', unsafe_allow_html=True)

        kpis = [
            ("Weekly cost", f"${week_cost:.2f}", f"budget ${budget:.0f}",
             "good" if week_cost <= budget + 1e-6 else "bad"),
            ("Calories / day", f"{daily['calories'].mean():.0f}", f"target {cal_target} kcal", ""),
            ("Protein / day", f"{daily['protein'].mean():.0f} g", f"minimum {protein_min} g", ""),
            ("Distinct recipes", f"{df['meal_id'].nunique()}", f"min {min_unique}", ""),
            ("Cooking time", f"{daily['total_time'].sum() / 60:.1f} h", "per week", ""),
        ]
        st.markdown('<div class="kpis">' + "".join(
            f'<div class="kpi {cls}"><div class="lab">{lab}</div><div class="val">{val}</div>'
            f'<div class="sub">{sub}</div></div>' for lab, val, sub, cls in kpis) + "</div>",
            unsafe_allow_html=True)

        st.markdown('<div class="section">Your week</div>', unsafe_allow_html=True)
        st.markdown('<div class="note" style="margin-top:-4px">Not feeling a dish? Hit '
                    '<b>🔄 Swap</b> and the optimizer re-plans the whole week without it.</div>',
                    unsafe_allow_html=True)
        if st.session_state["swapped_out"]:
            names = ", ".join(lookup[i]["meal_name"] for i in st.session_state["swapped_out"])
            r1, r2 = st.columns([5, 1])
            r1.markdown(f'<div class="note">Removed this session: {html.escape(names)}</div>',
                        unsafe_allow_html=True)
            r2.button("↩ Restore all", on_click=restore_all, width="stretch")
        if st.session_state.pop("animate", False):
            st.markdown("<style>" + "".join(
                f".st-key-day_{d} {{ animation: rise .55s ease {0.09 * d:.2f}s both; }}"
                for d in range(1, 8)) + "</style>", unsafe_allow_html=True)

        lo, hi = cal_target * (1 - cal_tol), cal_target * (1 + cal_tol)
        days = list(df.sort_values(["day", "meal_slot"]).groupby("day"))
        for row_start in range(0, len(days), 4):
            cols = st.columns(4)
            for col, (d, g) in zip(cols, days[row_start:row_start + 4]):
                t = daily.loc[d]
                pct = min(100, t["calories"] / hi * 100)
                off = "" if lo - 1e-6 <= t["calories"] <= hi + 1e-6 else " off"
                with col.container(key=f"day_{d}"):
                    st.markdown(f'<div class="head"><span class="name">Day {d}</span>'
                                f'<span class="cost">${t["cost"]:.2f}</span></div>',
                                unsafe_allow_html=True)
                    for r in g.itertuples():
                        st.markdown(
                            f'<div class="dish"><div class="ic">{icon_for(lookup[r.meal_id])}</div><div>'
                            f'<div class="t"><a href="{html.escape(r.source_url)}" target="_blank">'
                            f'{html.escape(r.meal_name)}</a></div>'
                            f'<div class="m">${r.cost:.2f} · {r.calories:.0f} kcal · '
                            f'{r.protein:.0f}g protein · {r.total_time:.0f}′</div></div></div>',
                            unsafe_allow_html=True)
                        st.button("🔄 Swap", key=f"swap_{d}_{r.meal_slot}", on_click=swap_dish,
                                  args=(int(r.meal_id),), help=f"Re-plan the week without {r.meal_name}")
                    st.markdown(
                        f'<div class="bar"><div class="fill{off}" style="width:{pct:.0f}%"></div></div>'
                        f'<div class="foot"><span>🔥 {t["calories"]:.0f} kcal</span>'
                        f'<span>💪 {t["protein"]:.0f} g</span><span>⏱ {t["total_time"]:.0f}m</span></div>',
                        unsafe_allow_html=True)
        st.markdown('<div class="note">Green bar = calories inside your target range. '
                    "The model does not assign breakfast / lunch / dinner, so eat the dishes "
                    "in any order. Click a dish name to open the recipe.</div>", unsafe_allow_html=True)

        st.markdown('<div class="section">Daily totals vs. targets</div>', unsafe_allow_html=True)
        cd = daily.reset_index()
        cd["Day"] = "Day " + cd["day"].astype(str)
        cd["in_range"] = cd["calories"].between(lo - 1e-6, hi + 1e-6)
        cd["protein_ok"] = cd["protein"] >= protein_min - 1e-6
        order = list(cd["Day"])
        axis = dict(labelColor="#8A7A70", titleColor="#8A7A70", gridColor="#F0E2D0",
                    domainColor="#E5CFB4", tickColor="#E5CFB4")

        def day_chart(field, title, band, ok_field, fmt):
            base = alt.Chart(cd).encode(x=alt.X("Day:N", sort=order, title=None,
                                                axis=alt.Axis(labelAngle=0, **axis)))
            ymax = max(cd[field].max(), band[1] if band[1] else band[0]) * 1.15
            bars = base.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=34).encode(
                y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=[0, ymax]), axis=alt.Axis(**axis)),
                color=alt.condition(f"datum.{ok_field}", alt.value("#4C8C5A"), alt.value("#D9534F")),
                tooltip=["Day", alt.Tooltip(f"{field}:Q", format=fmt)])
            labels = base.mark_text(dy=-8, color="#3B2F2A", fontSize=11).encode(
                y=f"{field}:Q", text=alt.Text(f"{field}:Q", format=fmt))
            if band[1]:
                guide = alt.Chart(pd.DataFrame({"lo": [band[0]], "hi": [band[1]]})).mark_rect(
                    color="#FCEBC7", opacity=0.8).encode(y="lo:Q", y2="hi:Q")
            else:
                guide = alt.Chart(pd.DataFrame({"v": [band[0]]})).mark_rule(
                    color="#8A7A70", strokeDash=[5, 4], size=1.5).encode(y="v:Q")
            return (guide + bars + labels).properties(height=260).configure_view(
                strokeWidth=0).configure(background="transparent")

        g1, g2 = st.columns(2)
        g1.markdown("**🔥 Calories per day** · yellow band = your target range")
        g1.altair_chart(day_chart("calories", "kcal", (lo, hi), "in_range", ".0f"), width="stretch")
        g2.markdown(f"**💪 Protein per day** · dashed line = {protein_min} g minimum")
        g2.altair_chart(day_chart("protein", "grams", (protein_min, None), "protein_ok", ".0f"),
                        width="stretch")
        with st.expander("See the daily numbers"):
            show = daily.rename(columns={"total_time": "time (min)"})
            st.dataframe(show.style.format({"cost": "${:.2f}", "calories": "{:.0f}", "protein": "{:.1f}",
                                            "carbs": "{:.1f}", "fat": "{:.1f}", "time (min)": "{:.0f}"}),
                         width="stretch")

        st.markdown('<div class="section">🛒 Shopping list</div>', unsafe_allow_html=True)
        uses = defaultdict(list)
        for _, row in df.iterrows():
            for ing in ingredients_of(lookup[row["meal_id"]]):
                uses[ing.lower()].append(row["meal_name"])
        shop = pd.DataFrame(
            [{"ingredient": k, "used in": ", ".join(sorted(set(v))), "dishes": len(v)}
             for k, v in sorted(uses.items())])
        st.markdown(f'<div class="note" style="margin-top:0">{len(shop)} ingredients · '
                    "tick items off as you shop · hover to see which dishes use them</div>",
                    unsafe_allow_html=True)
        cols = st.columns(4)
        for i, r in enumerate(shop.itertuples()):
            cols[i % 4].checkbox(f"{r.ingredient}" + (f"  ×{r.dishes}" if r.dishes > 1 else ""),
                                 key=f"shop_{r.ingredient}", help=f"Used in: {r._2}")
        st.markdown('<div class="note">Ingredient names only; quantities are not in the dataset.</div>',
                    unsafe_allow_html=True)

        d1, d2 = st.columns(2)
        d1.download_button("Download meal plan (CSV)",
                           df[["day", "meal_slot", "meal_name", *NUTRIENTS, "source_url"]]
                           .to_csv(index=False), "meal_plan.csv")
        d2.download_button("Download shopping list (CSV)", shop.to_csv(index=False),
                           "shopping_list.csv")

with tab_compare:
    st.write("Run every available method on the **same** inputs from the sidebar.")
    if st.button("Run comparison"):
        rows = []
        for m in method_options:
            with st.spinner(f"Running {m}…"):
                try:
                    r = run(m)
                except Exception as exc:
                    rows.append({"method": m, "status": f"error: {exc}"})
                    continue
                ok = r["has_solution"] and bool(r.get("verification") and r["verification"]["passed"])
                row = {"method": m, "status": r["status"], "meets all constraints": ok,
                       "runtime (s)": round(r.get("runtime_seconds", 0), 2)}
                if r["has_solution"]:
                    df = plan_frame(r)
                    daily = df.groupby("day")[NUTRIENTS].sum()
                    row |= {
                        "weekly cost ($)": round(daily["cost"].sum(), 2),
                        **nutrition_dev(daily),
                        "avg protein (g)": round(daily["protein"].mean(), 1),
                        "distinct recipes": df["meal_id"].nunique(),
                        "cooking time (min/wk)": daily["total_time"].sum(),
                    }
                rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Nutrition deviation uses the goals in the sidebar (Task 4 definition: "
                   "mean daily % gap for calories, carbs, fat; protein counts shortfall only). "
                   "Solver runs here are time-limited, so they can differ slightly from the "
                   "offline results in the next tab.")

with tab_results:
    st.write("Offline experiments from Task 4 (Gurobi run to optimality or 300 s).")
    final = TASK4 / "final_method_comparison.csv"
    if final.exists():
        st.subheader("Baseline user: three methods")
        st.dataframe(pd.read_csv(final), width="stretch", hide_index=True)
    figs = sorted(TASK4.glob("fig*.png"))
    for left, right in zip(figs[::2], figs[1::2] + [None]):
        cols = st.columns(2)
        cols[0].image(str(left), width="stretch")
        if right:
            cols[1].image(str(right), width="stretch")
    if not final.exists() and not figs:
        st.info("Run task4_experiments.py and task4_figures.py to populate this tab.")

with tab_data:
    st.dataframe(meal_df[["meal_id", "meal_name", *NUTRIENTS, "servings", "source_url"]],
                 width="stretch", hide_index=True)
