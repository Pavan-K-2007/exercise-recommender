"""Weekly Workout Plan Generator.

Builds a structured, balanced 7-day workout schedule from safety-verified,
LinUCB-ranked candidate exercises tailored to the user's profile, training
frequency, and session duration. Enforces hard safety invariants across every
scheduled exercise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from .data_loader import Exercise, UserProfile
from .safety_filter import assert_no_violations

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

# Active day indices (0=Mon .. 6=Sun) by training frequency (2..6 days/week)
ACTIVE_DAY_INDICES: dict[int, tuple[int, ...]] = {
    2: (1, 4),                # Tue, Fri
    3: (0, 2, 4),             # Mon, Wed, Fri
    4: (0, 1, 3, 4),          # Mon, Tue, Thu, Fri
    5: (0, 1, 2, 4, 5),       # Mon, Tue, Wed, Fri, Sat
    6: (0, 1, 2, 3, 4, 5),    # Mon - Sat
}

UPPER_MUSCLES = {"chest", "back", "shoulders", "biceps", "triceps"}
LOWER_MUSCLES = {"quadriceps", "hamstrings", "glutes", "calves"}
CORE_FULL_MUSCLES = {"core", "full_body"}

# Structured split themes per goal: (theme_label, preferred_types, preferred_muscles)
GOAL_SPLITS: dict[str, list[tuple[str, set[str], set[str]]]] = {
    "strength": [
        ("Upper-Body Strength", {"strength"}, UPPER_MUSCLES),
        ("Lower-Body & Core Strength", {"strength"}, LOWER_MUSCLES | {"core"}),
        ("Full-Body Compound Strength", {"strength", "cardio"}, UPPER_MUSCLES | LOWER_MUSCLES | CORE_FULL_MUSCLES),
        ("Strength & Mobility Balance", {"strength", "mobility", "balance"}, CORE_FULL_MUSCLES | UPPER_MUSCLES),
    ],
    "muscle_gain": [
        ("Upper Push & Pull Hypertrophy", {"strength"}, UPPER_MUSCLES),
        ("Lower-Body & Core Volume", {"strength"}, LOWER_MUSCLES | {"core"}),
        ("Full-Body Accessory & Strength", {"strength"}, UPPER_MUSCLES | LOWER_MUSCLES | CORE_FULL_MUSCLES),
        ("Metabolic Strength & Mobility", {"strength", "mobility", "cardio"}, UPPER_MUSCLES | CORE_FULL_MUSCLES),
    ],
    "endurance": [
        ("Cardio & Core Conditioning", {"cardio", "strength"}, CORE_FULL_MUSCLES | LOWER_MUSCLES),
        ("Muscular Stamina & Lower Body", {"strength", "cardio"}, LOWER_MUSCLES | CORE_FULL_MUSCLES),
        ("Full-Body Aerobic Tempo", {"cardio", "mobility"}, CORE_FULL_MUSCLES | UPPER_MUSCLES),
        ("Active Stamina & Balance", {"cardio", "balance", "mobility"}, LOWER_MUSCLES | CORE_FULL_MUSCLES),
    ],
    "flexibility_mobility": [
        ("Spine & Upper-Body Mobility", {"mobility", "flexibility"}, UPPER_MUSCLES | {"core"}),
        ("Lower-Body Flexibility & Balance", {"flexibility", "balance", "mobility"}, LOWER_MUSCLES | {"core"}),
        ("Core Stability & Full-Body Flow", {"mobility", "strength", "balance"}, CORE_FULL_MUSCLES | LOWER_MUSCLES),
        ("Joint Mobility & Postural Control", {"mobility", "flexibility", "balance"}, UPPER_MUSCLES | LOWER_MUSCLES),
    ],
    "general_fitness": [
        ("Full-Body Strength Foundation", {"strength"}, UPPER_MUSCLES | LOWER_MUSCLES | {"core"}),
        ("Cardio Conditioning & Core", {"cardio", "strength"}, CORE_FULL_MUSCLES | LOWER_MUSCLES),
        ("Upper-Body & Mobility Flow", {"strength", "mobility"}, UPPER_MUSCLES | {"core"}),
        ("Lower-Body, Balance & Flexibility", {"strength", "balance", "flexibility"}, LOWER_MUSCLES | {"core"}),
    ],
}


@dataclass(frozen=True)
class PlannedExercise:
    exercise: Exercise
    match_score: float
    prescription: str
    rest_interval: str
    rationale: str


@dataclass
class DayPlan:
    day_name: str
    is_rest_day: bool
    focus_title: str
    estimated_minutes: int
    items: list[PlannedExercise] = field(default_factory=list)
    recovery_note: str = ""


def _prescribe_volume(profile: UserProfile, ex: Exercise) -> tuple[str, str]:
    """Return general educational (sets x reps/time, rest) tailored to level & type."""
    lvl = profile.fitness_level
    etype = ex.exercise_type

    if etype == "cardio":
        durations = {"beginner": "3 rounds × 30 sec", "intermediate": "4 rounds × 40 sec", "advanced": "4 rounds × 50 sec"}
        rests = {"beginner": "40 sec rest", "intermediate": "30 sec rest", "advanced": "20 sec rest"}
        return durations[lvl], rests[lvl]

    if etype in ("mobility", "flexibility"):
        durations = {"beginner": "2 sets × 30 sec", "intermediate": "3 sets × 40 sec", "advanced": "3 sets × 45 sec"}
        return durations[lvl], "15 sec transition"

    if etype == "balance":
        durations = {"beginner": "2 sets × 25 sec/side", "intermediate": "3 sets × 35 sec/side", "advanced": "3 sets × 45 sec/side"}
        return durations[lvl], "20 sec rest"

    # Strength exercises tailored by goal & level
    if ex.exercise_id in ("EX003", "EX025"):  # Isometric / core control
        sets_map = {"beginner": "3 sets × 25 sec", "intermediate": "3 sets × 40 sec", "advanced": "4 sets × 50 sec"}
        return sets_map[lvl], "45 sec rest"

    if profile.goal == "strength":
        sets_map = {"beginner": "3 sets × 8–10 reps", "intermediate": "4 sets × 6–8 reps", "advanced": "4 sets × 5–8 reps"}
        return sets_map[lvl], "75–90 sec rest"
    if profile.goal == "endurance":
        sets_map = {"beginner": "2 sets × 12–15 reps", "intermediate": "3 sets × 15–18 reps", "advanced": "4 sets × 15–20 reps"}
        return sets_map[lvl], "30–45 sec rest"

    # muscle_gain / general_fitness / flexibility_mobility
    sets_map = {"beginner": "3 sets × 10–12 reps", "intermediate": "3 sets × 10–14 reps", "advanced": "4 sets × 10–12 reps"}
    return sets_map[lvl], "60 sec rest"


def generate_weekly_plan(
    profile: UserProfile,
    ranked_candidates: list[tuple[Exercise, float]],
    days_per_week: int = 4,
    session_minutes: int = 30,
) -> list[DayPlan]:
    """Generate a 7-day safety-checked weekly plan from ranked eligible exercises."""
    days_clamped = max(2, min(6, int(days_per_week)))
    mins_clamped = max(15, min(75, int(session_minutes)))
    exercises_per_day = max(2, min(6, round(mins_clamped / 8)))

    # Verify input pool satisfies safety invariants
    assert_no_violations(profile, [ex for ex, _ in ranked_candidates])

    active_indices = ACTIVE_DAY_INDICES[days_clamped]
    splits = GOAL_SPLITS.get(profile.goal, GOAL_SPLITS["general_fitness"])

    weekly_plan: list[DayPlan] = []
    usage_counts: dict[str, int] = {ex.exercise_id: 0 for ex, _ in ranked_candidates}
    prev_day_ids: set[str] = set()
    active_counter = 0

    for day_idx, day_name in enumerate(DAY_NAMES):
        if day_idx not in active_indices or not ranked_candidates:
            note = (
                "Light walking (15–20 min), hydration, and gentle breathing. "
                "Allow muscles and connective tissues time to recover."
                if ranked_candidates
                else "No eligible exercises matched your current equipment/restriction filters."
            )
            weekly_plan.append(
                DayPlan(
                    day_name=day_name,
                    is_rest_day=True,
                    focus_title="Active Recovery & Rest",
                    estimated_minutes=15 if ranked_candidates else 0,
                    items=[],
                    recovery_note=note,
                )
            )
            prev_day_ids = set()
            continue

        theme_title, pref_types, pref_muscles = splits[active_counter % len(splits)]
        active_counter += 1

        # Score each candidate for THIS specific day: base bandit/content score
        # + theme fit bonus - fatigue/repetition penalties across the week
        day_Pool = []
        for ex, base_score in ranked_candidates:
            type_bonus = 0.25 if ex.exercise_type in pref_types else 0.0
            muscle_overlap = bool(set(ex.muscle_groups) & pref_muscles)
            muscle_bonus = 0.20 if muscle_overlap else 0.0
            consec_penalty = 0.35 if ex.exercise_id in prev_day_ids else 0.0
            freq_penalty = 0.18 * usage_counts[ex.exercise_id]
            day_score = base_score + type_bonus + muscle_bonus - consec_penalty - freq_penalty
            day_Pool.append((day_score, base_score, ex))

        day_Pool.sort(key=lambda t: (-t[0], t[2].exercise_id))

        chosen_items: list[PlannedExercise] = []
        covered_muscles: set[str] = set()
        target_n = min(exercises_per_day, len(day_Pool))

        # Greedy selection with intra-day muscle group variety
        remaining = list(day_Pool)
        while len(chosen_items) < target_n and remaining:
            # Prefer an exercise introducing a fresh muscle group if possible
            best_idx = 0
            best_adj = -1e9
            for idx, (d_score, b_score, ex) in enumerate(remaining):
                new_muscle_bonus = 0.12 if not (set(ex.muscle_groups) <= covered_muscles) else 0.0
                if d_score + new_muscle_bonus > best_adj:
                    best_adj = d_score + new_muscle_bonus
                    best_idx = idx

            _, base_score, ex = remaining.pop(best_idx)
            covered_muscles.update(ex.muscle_groups)
            usage_counts[ex.exercise_id] += 1

            presc, rest_str = _prescribe_volume(profile, ex)
            rationale_parts = []
            if ex.exercise_type in pref_types or (set(ex.muscle_groups) & pref_muscles):
                rationale_parts.append(f"Fits **{theme_title}**")
            if profile.goal in ex.goal_tags:
                rationale_parts.append(f"supports **{profile.goal.replace('_', ' ')}**")
            rationale_parts.append(f"uses **{', '.join(ex.equipment).replace('_', ' ')}**")

            chosen_items.append(
                PlannedExercise(
                    exercise=ex,
                    match_score=base_score,
                    prescription=presc,
                    rest_interval=rest_str,
                    rationale="; ".join(rationale_parts) + ".",
                )
            )

        prev_day_ids = {item.exercise.exercise_id for item in chosen_items}
        est_mins = max(15, len(chosen_items) * 7 + 5)  # includes 5-min warm-up/cool-down

        weekly_plan.append(
            DayPlan(
                day_name=day_name,
                is_rest_day=False,
                focus_title=theme_title,
                estimated_minutes=est_mins,
                items=chosen_items,
            )
        )

    # Final invariant gate on every scheduled item across the entire week
    all_scheduled = [item.exercise for day in weekly_plan for item in day.items]
    assert_no_violations(profile, all_scheduled)
    return weekly_plan


def weekly_plan_to_dataframe(plan: list[DayPlan]) -> pd.DataFrame:
    """Flatten a 7-day plan into a tabular DataFrame for CSV export."""
    rows = []
    for day in plan:
        if day.is_rest_day or not day.items:
            rows.append({
                "day": day.day_name,
                "session_type": "Rest / Active Recovery",
                "focus": day.focus_title,
                "estimated_minutes": day.estimated_minutes,
                "order": 0,
                "exercise_id": "-",
                "exercise_name": "Active Recovery / Rest",
                "muscle_groups": "-",
                "equipment": "-",
                "prescription": day.recovery_note,
                "rest_interval": "-",
                "match_score": None,
            })
        else:
            for idx, item in enumerate(day.items, start=1):
                ex = item.exercise
                rows.append({
                    "day": day.day_name,
                    "session_type": "Training",
                    "focus": day.focus_title,
                    "estimated_minutes": day.estimated_minutes,
                    "order": idx,
                    "exercise_id": ex.exercise_id,
                    "exercise_name": ex.name,
                    "muscle_groups": "|".join(ex.muscle_groups),
                    "equipment": "|".join(ex.equipment),
                    "prescription": item.prescription,
                    "rest_interval": item.rest_interval,
                    "match_score": round(item.match_score, 4),
                })
    return pd.DataFrame(rows)
