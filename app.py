"""Personalised Exercise Recommendation & Weekly Workout Planner (Streamlit).

An academic ML prototype combining:
- Hard rule-based safety & feasibility filters
- K-Means user persona clustering & 2D PCA projection
- Content-based scoring with explainable evidence
- Adaptive contextual LinUCB bandit learning from feedback
- Automated 7-day weekly workout split & volume planner
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src.clustering import PersonaClusterer
from src.content_ranker import content_score
from src.data_loader import UserProfile, load_catalogue, make_profile, validate_profile
from src.evaluation import Evaluator
from src.explanations import generate_explanation
from src.features import FEATURE_DIM, feature_vector
from src.linucb import LinUCB
from src.persistence import (
    clear_local_state,
    load_feedback_log,
    load_or_init_bandit,
    log_feedback_event,
)
from src.safety_filter import filter_exercises, violations
from src.weekly_planner import generate_weekly_plan, weekly_plan_to_dataframe

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="FitGuide ML • Exercise & Weekly Workout Planner",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------- MODERN DASHBOARD STYLING -----------------
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #DBEAFE;
        margin: 0;
        line-height: 1.45;
    }
    .disclaimer-box {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 5px solid #F59E0B;
        padding: 0.8rem 1.1rem;
        border-radius: 10px;
        color: #92400E;
        font-size: 0.88rem;
        margin-bottom: 1.25rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.32rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
    }
    .rec-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .day-card-active {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 6px solid #2563EB;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }
    .day-card-rest {
        background: #F8FAFC;
        border: 1px dashed #CBD5E1;
        border-left: 6px solid #10B981;
        border-radius: 14px;
        padding: 1.0rem 1.35rem;
        margin-bottom: 1rem;
    }
    .plan-item-row {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-top: 0.55rem;
    }
    .rec-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 700;
        border-radius: 9999px;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .badge-diff-beginner { background-color: #DCFCE7; color: #166534; }
    .badge-diff-intermediate { background-color: #FEF9C3; color: #854D0E; }
    .badge-diff-advanced { background-color: #FEE2E2; color: #991B1B; }
    .badge-type { background-color: #E0E7FF; color: #3730A3; }
    .badge-equipment { background-color: #F1F5F9; color: #334155; }
    .badge-rx { background-color: #DBEAFE; color: #1E40AF; }
    .expl-box {
        background: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 0.65rem 0.95rem;
        border-radius: 6px;
        font-size: 0.87rem;
        color: #1E3A8A;
        margin-top: 0.4rem;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fit_clusterer(seed: int) -> tuple[PersonaClusterer, pd.DataFrame]:
    sim_path = C.USERS_PATH
    if not sim_path.exists():
        from src.synthetic_users import write
        write(seed=seed)
    df_users = pd.read_csv(sim_path)
    cl = PersonaClusterer(seed=seed).fit(df_users)
    return cl, df_users


def _plot_pca(clusterer: PersonaClusterer, user_coords: tuple[float, float] | None = None, figsize=(6, 3.5)):
    fig_p, ax_p = plt.subplots(figsize=figsize)
    if clusterer.fitted_data_2d is not None:
        ax_p.scatter(
            clusterer.fitted_data_2d[:, 0],
            clusterer.fitted_data_2d[:, 1],
            c=clusterer.fitted_labels,
            cmap="tab10",
            alpha=0.55,
            s=28,
            label="Simulated Users",
        )
        if user_coords is not None:
            ax_p.scatter(
                [user_coords[0]],
                [user_coords[1]],
                c="#EF4444",
                marker="*",
                s=260,
                edgecolors="#111827",
                linewidths=1.0,
                zorder=5,
                label="You (Current Profile)",
            )
            ax_p.legend(loc="best", fontsize=8)
    ax_p.set_xlabel("PCA Component 1")
    ax_p.set_ylabel("PCA Component 2")
    ax_p.set_title("2D PCA Projection of User Personas")
    ax_p.grid(True, linestyle="--", alpha=0.35)
    return fig_p


# ----------------- SESSION STATE INIT -----------------
if "demo_seed" not in st.session_state:
    st.session_state.demo_seed = C.SEED

if "persist_locally" not in st.session_state:
    st.session_state.persist_locally = True

if "catalogue" not in st.session_state:
    st.session_state.catalogue = load_catalogue()

if "clusterer" not in st.session_state:
    cl, df_users = _fit_clusterer(st.session_state.demo_seed)
    st.session_state.clusterer = cl
    st.session_state.df_users = df_users

if "bandit" not in st.session_state:
    st.session_state.bandit = (
        load_or_init_bandit(FEATURE_DIM, alpha=C.LINUCB_ALPHA)
        if st.session_state.persist_locally
        else LinUCB(FEATURE_DIM, alpha=C.LINUCB_ALPHA)
    )

if "feedback_history" not in st.session_state:
    st.session_state.feedback_history = (
        load_feedback_log() if st.session_state.persist_locally else []
    )

if "user_profile" not in st.session_state:
    st.session_state.user_profile = None

if "days_per_week" not in st.session_state:
    st.session_state.days_per_week = 4

if "session_minutes" not in st.session_state:
    st.session_state.session_minutes = 30

if "eval_cache" not in st.session_state:
    st.session_state.eval_cache = None


def _record_feedback(profile: UserProfile, ex_obj, action_name: str, reward_val: float, cluster_id: int | None):
    bandit: LinUCB = st.session_state.bandit
    vec = feature_vector(profile, ex_obj, cluster_id=cluster_id)
    bandit.update(vec, reward_val)
    ev = {
        "exercise_id": ex_obj.exercise_id,
        "exercise_name": ex_obj.name,
        "action": action_name,
        "reward": reward_val,
    }
    st.session_state.feedback_history.append(ev)
    if st.session_state.persist_locally:
        bandit.save(C.BANDIT_STATE_PATH)
        log_feedback_event(
            ex_obj.exercise_id,
            ex_obj.name,
            action_name,
            reward_val,
            cluster_id=cluster_id,
        )


# ----------------- SIDEBAR NAVIGATION & CONTROLS -----------------
st.sidebar.image("https://img.icons8.com/fluency/96/dumbbell.png", width=60)
st.sidebar.title("FitGuide ML")
st.sidebar.caption("Safe, Adaptive & Explainable Hybrid Exercise Recommender")

nav_choice = st.sidebar.radio(
    "Workspace",
    ["🏋️ Planner & Recommendations", "📊 Evaluation & Ablations", "ℹ️ Architecture & Ethics"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Experiment & Bandit State")

selected_seed = st.sidebar.selectbox(
    "Deterministic Seed",
    [42, 101, 202, 303, 404],
    index=[42, 101, 202, 303, 404].index(st.session_state.demo_seed),
)
if selected_seed != st.session_state.demo_seed:
    st.session_state.demo_seed = selected_seed
    cl, df_users = _fit_clusterer(selected_seed)
    st.session_state.clusterer = cl
    st.session_state.df_users = df_users
    st.session_state.eval_cache = None
    st.rerun()

persist_toggle = st.sidebar.checkbox(
    "Persist Bandit & Logs Locally",
    value=st.session_state.persist_locally,
    help="Saves LinUCB matrices and feedback history to data/ across refreshes.",
)
st.session_state.persist_locally = persist_toggle

st.sidebar.metric("LinUCB Feedback Updates", st.session_state.bandit.n_updates)
if st.session_state.feedback_history:
    last_ev = st.session_state.feedback_history[-1]
    st.sidebar.caption(f"Latest: **{last_ev['action'].title()}** on *{last_ev['exercise_name']}*")

if st.sidebar.button("🔄 Reset Bandit & Clear Data", use_container_width=True):
    st.session_state.bandit.reset()
    st.session_state.feedback_history = []
    clear_local_state()
    st.sidebar.success("Bandit & logs reset!")
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("Dept. of ECE • RVCE\nP Sujith Kumar • Pallavi M C • Pavan K")


# ----------------- VIEW 1: PLANNER & RECOMMENDATIONS -----------------
if nav_choice == "🏋️ Planner & Recommendations":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🏋️ Personalised Exercise & Weekly Workout Planner</div>
            <div class="hero-sub">
                Hybrid ML pipeline combining K-Means persona clustering, hard rule-based safety gates,
                explainable content scoring, and contextual LinUCB adaptation to build your tailored 7-day training plan.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>⚠️ Academic Prototype & Non-Medical Notice:</strong> This application is an academic demonstration,
            <strong>not</strong> medical advice, diagnosis, or clinical rehabilitation. Hard rules enforce only your stated equipment
            and body-area restrictions. Stop immediately if you feel pain and consult a qualified professional.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. PROFILE & SCHEDULE BUILDER
    with st.expander(
        "👤 Configure Your Profile, Constraints & Weekly Schedule",
        expanded=(st.session_state.user_profile is None),
    ):
        col1, col2, col3, col4 = st.columns([1.1, 1.2, 1.5, 1.3])
        with col1:
            st.markdown("##### Biometrics")
            age = st.number_input("Age (years)", min_value=14, max_value=90, value=24, step=1)
            use_calc = st.checkbox("Compute BMI from Height/Weight", value=False)
            if use_calc:
                weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=68.0, step=0.5)
                height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=230.0, value=172.0, step=0.5)
                bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
                st.caption(f"Calculated BMI: **{bmi}**")
            else:
                bmi = st.number_input("BMI", min_value=12.0, max_value=60.0, value=23.0, step=0.1)

        with col2:
            st.markdown("##### Conditioning & Goal")
            goal_options = list(C.GOALS)
            goal_labels = [g.replace("_", " ").title() for g in goal_options]
            selected_goal_label = st.selectbox("Primary Fitness Goal", goal_labels, index=0)
            goal = goal_options[goal_labels.index(selected_goal_label)]

            fitness_level_options = list(C.FITNESS_LEVELS)
            fitness_labels = [f.title() for f in fitness_level_options]
            selected_level_label = st.selectbox("Current Fitness Level", fitness_labels, index=0)
            fitness_level = fitness_level_options[fitness_labels.index(selected_level_label)]

        with col3:
            st.markdown("##### Equipment & Safety Constraints")
            equipment_options = list(C.EQUIPMENT)
            equip_labels = [e.replace("_", " ").title() for e in equipment_options]
            selected_equip_labels = st.multiselect(
                "Available Equipment",
                equip_labels,
                default=["Bodyweight", "Dumbbells", "Yoga Mat"],
            )
            equipment = [equipment_options[equip_labels.index(l)] for l in selected_equip_labels]
            if "bodyweight" not in equipment:
                equipment.append("bodyweight")

            restr_options = ["none", "prefer_not_to_say"] + list(C.RESTRICTION_TAGS)
            restr_labels = [r.replace("_", " ").title() for r in restr_options]
            selected_restr_labels = st.multiselect(
                "Joint / Body Areas to Avoid",
                restr_labels,
                default=["None"],
            )
            restrictions = [restr_options[restr_labels.index(l)] for l in selected_restr_labels]
            if "None" in selected_restr_labels and len(selected_restr_labels) > 1:
                restrictions = [r for r in restrictions if r != "none"]

        with col4:
            st.markdown("##### Weekly Plan Preferences")
            days_pw = st.slider(
                "Training Days / Week",
                min_value=2,
                max_value=6,
                value=st.session_state.days_per_week,
                help="Remaining days are scheduled as Active Recovery & Rest.",
            )
            sess_mins = st.slider(
                "Target Session Duration (mins)",
                min_value=15,
                max_value=60,
                value=st.session_state.session_minutes,
                step=5,
                help="Controls the number of exercises scheduled per training day.",
            )

        profile_dict = {
            "age": int(age),
            "bmi": float(bmi),
            "goal": goal,
            "fitness_level": fitness_level,
            "equipment": equipment,
            "restrictions": restrictions,
        }

        btn_col, _ = st.columns([1.4, 4])
        with btn_col:
            save_profile = st.button(
                "🚀 Build Plan & Recommendations",
                type="primary",
                use_container_width=True,
            )

        if save_profile:
            errs = validate_profile(profile_dict)
            if errs:
                st.error("Validation failed:\n" + "\n".join(f"- {e}" for e in errs))
            else:
                st.session_state.user_profile = make_profile(profile_dict)
                st.session_state.days_per_week = days_pw
                st.session_state.session_minutes = sess_mins
                st.toast("Profile & weekly workout plan updated!", icon="✅")

    # 2. MAIN WORKSPACE WHEN PROFILE IS ACTIVE
    current_prof: UserProfile | None = st.session_state.user_profile
    if current_prof:
        clusterer: PersonaClusterer = st.session_state.clusterer
        prof_dict_raw = {
            "age": current_prof.age,
            "bmi": current_prof.bmi,
            "goal": current_prof.goal,
            "fitness_level": current_prof.fitness_level,
            "equipment": list(current_prof.equipment),
            "restrictions": list(current_prof.restrictions) if current_prof.restrictions else ["none"],
        }
        cluster_id = clusterer.predict_cluster(prof_dict_raw)
        persona = clusterer.personas.get(cluster_id)
        user_pca = clusterer.transform_pca(prof_dict_raw)

        all_exercises = st.session_state.catalogue
        eligible, exclusions = filter_exercises(current_prof, all_exercises)

        ranked_with_scores = []
        content_ranks = {}
        if eligible:
            content_ranks = {
                ex.exercise_id: content_score(current_prof, ex, persona=persona)
                for ex in eligible
            }
            vectors = [feature_vector(current_prof, ex, cluster_id=cluster_id) for ex in eligible]
            priors = [content_ranks[ex.exercise_id][0] for ex in eligible]
            ranked_with_scores = st.session_state.bandit.rank(eligible, vectors, priors=priors)

        weekly_plan = generate_weekly_plan(
            current_prof,
            ranked_with_scores,
            days_per_week=st.session_state.days_per_week,
            session_minutes=st.session_state.session_minutes,
        )
        total_weekly_mins = sum(d.estimated_minutes for d in weekly_plan if not d.is_rest_day)
        active_days_count = sum(1 for d in weekly_plan if not d.is_rest_day)

        # KPI SUMMARY STRIP
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            p_title = persona.name.replace(" Cohort", "") if persona else f"Cluster #{cluster_id}"
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">🎯 Persona Cohort</div>
                    <div class="kpi-value">{p_title}</div>
                    <div class="kpi-sub">Cluster #{cluster_id} (K={clusterer.best_k}, Sil={clusterer.best_silhouette:.2f})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            restr_txt = ", ".join(current_prof.restrictions) if current_prof.restrictions else "No joint restrictions"
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">🛡️ Safety & Feasibility Gate</div>
                    <div class="kpi-value">{len(eligible)} / {len(all_exercises)} Eligible</div>
                    <div class="kpi-sub">{len(exclusions)} exclusions • {restr_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">📅 Weekly Training Split</div>
                    <div class="kpi-value">{active_days_count} Days / ~{total_weekly_mins}m</div>
                    <div class="kpi-sub">{7 - active_days_count} active recovery days • {current_prof.goal.replace('_', ' ').title()}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">🧠 LinUCB Adaptation</div>
                    <div class="kpi-value">{st.session_state.bandit.n_updates} Interactions</div>
                    <div class="kpi-sub">α={C.LINUCB_ALPHA} • Adapts plan & rankings live</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # MAIN CONTENT TABS
        tab_plan, tab_recs, tab_persona, tab_audit = st.tabs([
            "📅 7-Day Weekly Workout Plan",
            "⭐ Ranked Exercise Feed (Bandit)",
            "👤 Persona & PCA Projection",
            f"🛡️ Safety Filter Audit ({len(exclusions)})",
        ])

        # ---- TAB 1: 7-DAY WEEKLY WORKOUT PLAN ----
        with tab_plan:
            if not eligible:
                st.warning("No eligible exercises passed your current equipment and restriction filters. Please adjust your profile above.")
            else:
                plan_hdr1, plan_hdr2 = st.columns([3.2, 1.2])
                with plan_hdr1:
                    st.subheader("Your Personalised 7-Day Training Schedule")
                    st.caption(
                        "Automatically balanced across muscle groups, recovery days, and your stated constraints. "
                        "Logging feedback in the Ranked Feed or marking a planned exercise Completed immediately adapts future schedules."
                    )
                with plan_hdr2:
                    plan_df = weekly_plan_to_dataframe(weekly_plan)
                    st.download_button(
                        "⬇️ Download Weekly Plan (CSV)",
                        data=plan_df.to_csv(index=False).encode("utf-8"),
                        file_name="weekly_workout_plan.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                # Quick Day Filter (All 7 Days vs Training Days Only)
                view_filter = st.radio(
                    "Schedule View",
                    ["All 7 Days (Mon–Sun)", "Training Days Only"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

                for day in weekly_plan:
                    if view_filter == "Training Days Only" and day.is_rest_day:
                        continue

                    if day.is_rest_day:
                        st.markdown(
                            f"""
                            <div class="day-card-rest">
                                <div style="display:flex; justify-content:space-between; align-items:center;">
                                    <div>
                                        <strong style="font-size:1.08rem; color:#065F46;">🌿 {day.day_name} — {day.focus_title}</strong>
                                        <div style="font-size:0.88rem; color:#475569; margin-top:0.25rem;">{day.recovery_note}</div>
                                    </div>
                                    <span class="rec-badge badge-diff-beginner">RECOVERY • ~{day.estimated_minutes} MIN</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="day-card-active">
                                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                                    <div>
                                        <span style="font-size:1.15rem; font-weight:800; color:#0F172A;">🔥 {day.day_name}</span>
                                        <span style="font-size:1.02rem; font-weight:600; color:#2563EB; margin-left:0.5rem;">• {day.focus_title}</span>
                                    </div>
                                    <div>
                                        <span class="rec-badge badge-rx">⏱️ ~{day.estimated_minutes} MIN</span>
                                        <span class="rec-badge badge-type">{len(day.items)} EXERCISES</span>
                                    </div>
                                </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        for order_idx, item in enumerate(day.items, start=1):
                            ex = item.exercise
                            c_row1, c_row2 = st.columns([4.5, 1.1])
                            with c_row1:
                                st.markdown(
                                    f"""
                                    <div class="plan-item-row">
                                        <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap;">
                                            <strong style="font-size:0.98rem; color:#0F172A;">{order_idx}. {ex.name}</strong>
                                            <div>
                                                <span class="rec-badge badge-rx">📋 {item.prescription}</span>
                                                <span class="rec-badge badge-equipment">⏳ {item.rest_interval}</span>
                                            </div>
                                        </div>
                                        <div style="margin-top:0.35rem;">
                                            <span class="rec-badge badge-diff-{ex.difficulty}">{ex.difficulty.upper()}</span>
                                            <span class="rec-badge badge-type">{ex.exercise_type.upper()}</span>
                                            <span class="rec-badge badge-equipment">🎯 {', '.join(ex.muscle_groups)}</span>
                                            <span class="rec-badge badge-equipment">🛠️ {', '.join(ex.equipment)}</span>
                                        </div>
                                        <div style="font-size:0.84rem; color:#334155; margin-top:0.3rem;">{ex.instructions}</div>
                                        <div style="font-size:0.8rem; color:#1E40AF; margin-top:0.25rem;">💡 {item.rationale}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            with c_row2:
                                st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
                                if st.button(
                                    "✅ Log Done",
                                    key=f"plan_done_{day.day_name}_{ex.exercise_id}_{order_idx}",
                                    use_container_width=True,
                                    help="Marks completed (+1.0 LinUCB reward)",
                                ):
                                    _record_feedback(current_prof, ex, "completion", C.REWARDS["completion"], cluster_id)
                                    st.toast(f"Logged '{ex.name}' on {day.day_name} (+1.0)!", icon="🎉")
                                    st.rerun()
                                if st.button(
                                    "⏭️ Swap/Skip",
                                    key=f"plan_skip_{day.day_name}_{ex.exercise_id}_{order_idx}",
                                    use_container_width=True,
                                    help="Applies -0.25 skip signal so LinUCB rotates alternatives up",
                                ):
                                    _record_feedback(current_prof, ex, "skip", C.REWARDS["skip"], cluster_id)
                                    st.toast(f"Down-weighted '{ex.name}' (-0.25) — refreshing plan!", icon="🔄")
                                    st.rerun()
                        st.markdown("</div>", unsafe_allow_html=True)

        # ---- TAB 2: TOP RANKED EXERCISES (BANDIT FEED) ----
        with tab_recs:
            rec_head_c1, rec_head_c2 = st.columns([3.2, 1.2])
            with rec_head_c1:
                st.subheader("Top Individual Exercise Recommendations")
                st.caption("Ranked by Content Prior + Contextual LinUCB Upper Confidence Bound over safety-cleared candidates.")

            if not eligible:
                st.warning("No exercises match your strict equipment and restriction filters.")
            else:
                bad = violations(current_prof, [ex for ex, _ in ranked_with_scores])
                if bad:
                    st.error("CRITICAL: Safety invariant violation detected!")
                else:
                    top_k = ranked_with_scores[:8]
                    export_rows = []

                    for idx, (ex, final_score) in enumerate(top_k):
                        c_score, comps = content_ranks[ex.exercise_id]
                        expls = generate_explanation(
                            current_prof,
                            ex,
                            comps,
                            bandit_score=final_score,
                            feedback_history=st.session_state.feedback_history,
                            persona=persona,
                        )
                        export_rows.append({
                            "rank": idx + 1,
                            "exercise_id": ex.exercise_id,
                            "name": ex.name,
                            "difficulty": ex.difficulty,
                            "exercise_type": ex.exercise_type,
                            "muscle_groups": "|".join(ex.muscle_groups),
                            "equipment": "|".join(ex.equipment),
                            "content_score": round(c_score, 4),
                            "final_score": round(final_score, 4),
                            "explanation": " | ".join(expls),
                        })

                        st.markdown(
                            f"""
                            <div class="rec-card">
                                <div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;">
                                    <h3 style="margin: 0; color: #0F172A; font-size: 1.18rem;">#{idx+1} {ex.name}</h3>
                                    <span style="font-size: 0.88rem; font-weight: 700; color: #2563EB;">
                                        LinUCB Score: {final_score:.2f} &nbsp;|&nbsp; Content Prior: {c_score:.2f}
                                    </span>
                                </div>
                                <div style="margin-top: 0.45rem; margin-bottom: 0.65rem;">
                                    <span class="rec-badge badge-diff-{ex.difficulty}">{ex.difficulty.upper()}</span>
                                    <span class="rec-badge badge-type">{ex.exercise_type.upper()}</span>
                                    <span class="rec-badge badge-equipment">🎯 {', '.join(ex.muscle_groups)}</span>
                                    <span class="rec-badge badge-equipment">🛠️ {', '.join(ex.equipment)}</span>
                                </div>
                                <p style="font-size: 0.9rem; color: #334155; margin-bottom: 0.3rem;">{ex.instructions}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        expl_md = " • ".join(expls)
                        st.markdown(f'<div class="expl-box">💡 <strong>Why this was chosen:</strong> {expl_md}</div>', unsafe_allow_html=True)

                        btn_c1, btn_c2, btn_c3, _ = st.columns([1.2, 1.2, 1.2, 4])
                        with btn_c1:
                            if st.button("✅ Completed", key=f"comp_{ex.exercise_id}_{idx}", use_container_width=True):
                                _record_feedback(current_prof, ex, "completion", C.REWARDS["completion"], cluster_id)
                                st.toast(f"Completed '{ex.name}' (+1.0)", icon="🎉")
                                st.rerun()
                        with btn_c2:
                            if st.button("👍 Like", key=f"like_{ex.exercise_id}_{idx}", use_container_width=True):
                                _record_feedback(current_prof, ex, "like", C.REWARDS["like"], cluster_id)
                                st.toast(f"Liked '{ex.name}' (+0.5)", icon="👍")
                                st.rerun()
                        with btn_c3:
                            if st.button("⏭️ Skip", key=f"skip_{ex.exercise_id}_{idx}", use_container_width=True):
                                _record_feedback(current_prof, ex, "skip", C.REWARDS["skip"], cluster_id)
                                st.toast(f"Skipped '{ex.name}' (-0.25)", icon="⏭️")
                                st.rerun()

                        st.markdown("<hr style='margin: 0.8rem 0; border-color: #F1F5F9;'>", unsafe_allow_html=True)

                    with rec_head_c2:
                        csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "⬇️ Export Ranked Feed (CSV)",
                            data=csv_bytes,
                            file_name="recommendations.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

        # ---- TAB 3: PERSONA & PCA VIEW ----
        with tab_persona:
            p_col1, p_col2 = st.columns([1.3, 1.7])
            with p_col1:
                st.subheader("🎯 Assigned Persona Summary")
                if persona:
                    st.markdown(f"#### **{persona.name}**")
                    st.write(persona.description)
                    st.markdown(
                        f"- **Dominant Goal:** `{persona.dominant_goal.replace('_', ' ').title()}`\n"
                        f"- **Dominant Level:** `{persona.dominant_level.title()}`\n"
                        f"- **Cohort Avg Age / BMI:** `{persona.avg_age}` yrs / `{persona.avg_bmi}`\n"
                        f"- **Common Equipment:** {', '.join(f'`{e}`' for e in persona.common_equipment)}"
                    )
                st.info("Persona membership provides a modest cold-start prior (weight 0.10) and context vector feature without overriding your explicit safety constraints.")
            with p_col2:
                fig_user_pca = _plot_pca(clusterer, user_coords=user_pca, figsize=(6.2, 3.8))
                st.pyplot(fig_user_pca)
                plt.close(fig_user_pca)

        # ---- TAB 4: SAFETY FILTER AUDIT ----
        with tab_audit:
            st.subheader("🛡️ Hard Safety & Equipment Exclusion Log")
            st.caption("Every exercise below was removed strictly prior to content scoring and LinUCB ranking.")
            if exclusions:
                audit_rows = []
                for excl in exclusions:
                    target_ex = next((e for e in all_exercises if e.exercise_id == excl.exercise_id), None)
                    name = target_ex.name if target_ex else excl.exercise_id
                    audit_rows.append({
                        "Exercise ID": excl.exercise_id,
                        "Exercise Name": name,
                        "Reason Code": excl.reason_code,
                        "Constraint Detail": excl.detail or "N/A",
                    })
                st.dataframe(pd.DataFrame(audit_rows), use_container_width=True)
            else:
                st.success("All catalogue exercises are eligible for your current equipment and restriction profile.")
    else:
        st.info("👆 Expand **Configure Your Profile, Constraints & Weekly Schedule** above and click **Build Plan & Recommendations** to generate your personalised 7-day workout schedule.")


# ----------------- VIEW 2: EVALUATION & ABLATIONS -----------------
elif nav_choice == "📊 Evaluation & Ablations":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">📊 Multi-Seed Evaluation & Ablation Dashboard</div>
            <div class="hero-sub">
                Reproducible benchmark comparing Random, Popularity, No-Adaptation, No-Clustering, and Full Hybrid
                across Precision@5, NDCG@5, Constraint-Violation Rate, and Cumulative Reward.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["📈 Baseline & Ablation Comparison", "👥 Clustering & Silhouette Analysis", "📜 Synthetic Population Explorer"])

    with tab1:
        st.subheader("Multi-Seed Benchmark (Mean ± Std)")
        st.caption(
            f"Evaluates across {len(C.EVAL_SEEDS)} seeds ({list(C.EVAL_SEEDS)}), fitting K-Means on dev profiles (N=200) "
            f"and testing over 10 interaction rounds on held-out profiles (N=30) per seed."
        )

        eval_btn = st.button("🚀 Run Multi-Seed Evaluation Benchmark (5 Seeds × 30 Test Profiles)", type="primary")

        if eval_btn or st.session_state.eval_cache is not None:
            if eval_btn or st.session_state.eval_cache is None:
                with st.spinner("Running multi-seed dev/test splits, clustering, and bandit simulations..."):
                    evaluator = Evaluator(catalogue=st.session_state.catalogue, seed=st.session_state.demo_seed)
                    df_summary, curve_stats = evaluator.run_multi_seed_benchmark(
                        seeds=C.EVAL_SEEDS, n_dev=200, n_test=30, k=5, n_rounds=10
                    )
                    st.session_state.eval_cache = (df_summary, curve_stats)
            else:
                df_summary, curve_stats = st.session_state.eval_cache

            display_rows = []
            for _, r in df_summary.iterrows():
                display_rows.append({
                    "Method": r["method"].replace("_", " ").title(),
                    "Precision@5": f"{r['precision@k_mean']:.3f} ± {r['precision@k_std']:.3f}",
                    "NDCG@5": f"{r['ndcg@k_mean']:.3f} ± {r['ndcg@k_std']:.3f}",
                    "Violation Rate": f"{r['constraint_violation_rate_mean']:.3f} ± {r['constraint_violation_rate_std']:.3f}",
                    "Final Cum. Reward": f"{r['final_cumulative_reward_mean']:.2f} ± {r['final_cumulative_reward_std']:.2f}",
                })
            st.markdown("#### Summary Metrics (Mean ± Std across Seeds)")
            st.dataframe(pd.DataFrame(display_rows), use_container_width=True)

            eval_csv = df_summary.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export Evaluation Results CSV",
                data=eval_csv,
                file_name="evaluation_results.csv",
                mime="text/csv",
            )

            st.markdown("#### Cumulative Adaptation Reward Across Interaction Rounds (Mean ± 1 Std)")
            fig, ax = plt.subplots(figsize=(8.2, 4.0))
            for method, stats in curve_stats.items():
                mean_c = np.array(stats["mean"])
                std_c = np.array(stats["std"])
                rounds = np.arange(1, len(mean_c) + 1)
                marker = "o" if method == "hybrid" else None
                lw = 2.5 if method == "hybrid" else 1.5
                line, = ax.plot(rounds, mean_c, label=method.replace("_", " ").title(), marker=marker, linewidth=lw)
                ax.fill_between(rounds, mean_c - std_c, mean_c + std_c, color=line.get_color(), alpha=0.12)
            ax.set_xlabel("Interaction Round")
            ax.set_ylabel("Average Cumulative Reward")
            ax.set_title("Adaptation Trajectory & Seed Variability (LinUCB vs Baselines & Ablations)")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

            st.info(
                "💡 **Ablation & Methodology Disclosure:** All methods maintain a **0.000 Constraint Violation Rate** due to the mandatory safety gate. "
                "Offline synthetic relevance (`0.6` goal + `0.4` difficulty) overlaps with content features; real-user trials are planned in Phase 6."
            )

    with tab2:
        st.subheader("K-Means Persona Clustering Analysis")
        clusterer: PersonaClusterer = st.session_state.clusterer

        user_coords = None
        if st.session_state.user_profile is not None:
            cp = st.session_state.user_profile
            user_coords = clusterer.transform_pca({
                "age": cp.age,
                "bmi": cp.bmi,
                "goal": cp.goal,
                "fitness_level": cp.fitness_level,
                "equipment": list(cp.equipment),
                "restrictions": list(cp.restrictions) if cp.restrictions else ["none"],
            })

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown(f"**Selected Optimal K:** `{clusterer.best_k}` (Silhouette Score: `{clusterer.best_silhouette:.4f}`)")
            k_vals = list(clusterer.silhouette_scores.keys())
            s_vals = list(clusterer.silhouette_scores.values())
            fig_s, ax_s = plt.subplots(figsize=(6, 3.5))
            ax_s.plot(k_vals, s_vals, marker="s", color="#3B82F6", linewidth=2)
            ax_s.axvline(clusterer.best_k, color="#EF4444", linestyle="--", label=f"Best K={clusterer.best_k}")
            ax_s.set_xlabel("Number of Clusters (K)")
            ax_s.set_ylabel("Silhouette Score")
            ax_s.set_title("Silhouette Search Curve")
            ax_s.grid(True, linestyle="--", alpha=0.5)
            ax_s.legend()
            st.pyplot(fig_s)
            plt.close(fig_s)

        with col_c2:
            st.markdown("**2D PCA Cluster Projection**")
            fig_p = _plot_pca(clusterer, user_coords=user_coords, figsize=(6, 3.5))
            st.pyplot(fig_p)
            plt.close(fig_p)

        st.markdown("#### Identified Persona Cohorts")
        p_cards = []
        for cid, p in clusterer.personas.items():
            p_cards.append({
                "Cluster": cid,
                "Cohort Name": p.name,
                "Dominant Goal": p.dominant_goal.replace("_", " ").title(),
                "Fitness Level": p.dominant_level.title(),
                "Avg Age": p.avg_age,
                "Avg BMI": p.avg_bmi,
                "Common Equipment": ", ".join(p.common_equipment),
            })
        st.dataframe(pd.DataFrame(p_cards), use_container_width=True)

    with tab3:
        st.subheader("Synthetic Population Dataset Explorer")
        st.caption("Viewing data/simulated_users.csv generated under fixed seed (PRD 8.1).")
        st.dataframe(st.session_state.df_users.head(50), use_container_width=True)


# ----------------- VIEW 3: ARCHITECTURE & ETHICS -----------------
elif nav_choice == "ℹ️ Architecture & Ethics":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">ℹ️ System Architecture & Responsible AI</div>
            <div class="hero-sub">
                End-to-end hybrid pipeline specification, safety invariants, and ethical boundaries.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### 🏗️ Logical Recommendation & Weekly Planning Pipeline
        ```
        User Profile + Stated Restrictions + Schedule Preferences
                     │
                     ▼
        [1. Hard Rule-Based Safety Filter]  ──► Excludes equipment conflicts & contraindications
                     │
                     ▼
        [2. K-Means Persona Clustering]     ──► Interpretable cohort alignment via Silhouette & PCA
                     │
                     ▼
        [3. Content-Based Scorer]           ──► Transparent goal (0.55), level (0.35), persona (0.10) prior
                     │
                     ▼
        [4. Contextual Bandit (LinUCB)]     ──► Dynamically adapts ranking from Complete / Like / Skip
                     │
                     ▼
        [5. Weekly Split & Explainability]  ──► Balanced 7-day workout schedule + grounded explanations
        ```

        ---
        ### ⚖️ Ethics, Privacy & Responsible Use
        1. **Non-Medical Boundary:** The system does not diagnose pathology, assess injury severity, or prescribe physical therapy.
        2. **Conservative Allow-List Policy:** Missing or unverified contraindication tags are treated as ineligible.
        3. **Zero-Knowledge Privacy:** No personal identifiers (names, emails, exact birthdays) are captured or stored.
        4. **Transparent Audit:** Users can inspect exact reason codes for every excluded exercise.
        """
    )
