# PROJECT REPORT
## Personalised Exercise Recommendation Using Machine Learning: A Safe, Adaptive and Explainable Hybrid Approach

- **Team Members:**
  - **P Sujith Kumar** — USN: `1RV25EC126` (`psujithkumar.ec25@rvce.edu.in`)
  - **Pallavi M C** — USN: `1RV25EC127` (`pallavimc.ec25@rvce.edu.in`)
  - **Pavan K** — USN: `1RV25EC128` (`pavank.ec25@rvce.edu.in`)
- **Department:** Electronics and Communication Engineering, RV College of Engineering (RVCE), Bengaluru
- **Repository:** https://github.com/Pavan-K-2007/exercise-recommender

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Problem Definition](#2-problem-definition)
   - 2.1 Problem Statement
   - 2.2 Background Information (Literature Review)
3. [Objectives](#3-objectives)
   - 3.1 Primary Objectives
   - 3.2 Secondary Objectives
4. [Methodology](#4-methodology)
   - 4.1 Approach (Theoretical Framework & Pipeline Flowchart)
   - 4.2 Procedures (Execution Steps, Timelines & Milestones)
5. [Project Execution](#5-project-execution)
   - 5.1 Planning and Design
   - 5.2 Implementation
6. [Tools and Techniques Used](#6-tools-and-techniques-used)
   - 6.1 Tools
   - 6.2 Techniques
7. [Partial Results](#7-partial-results)
   - 7.1 Initial Findings
   - 7.2 Iterative Improvements
8. [Results and Discussion](#8-results-and-discussion)
   - 8.1 Final Results
   - 8.2 Discussion
9. [Prototype (Software)](#9-prototype-hardwaresoftware)
   - 9.1 Prototype Description
   - 9.2 Development Process
   - 9.3 Testing and Validation
10. [Conclusion](#10-conclusion)
    - 10.1 Summary
    - 10.2 Personal Reflection
11. [Visuals](#11-visuals)
12. [Outcome of the Work](#12-outcome-of-the-work)

---

## 1. Introduction
Physical inactivity and poorly structured self-guided workouts are widespread challenges among students, working professionals, and recreational exercisers. While digital workout apps and online video libraries provide thousands of exercises, most deliver generic routines that overlook critical individual differences—specifically current conditioning level, primary training goal, available home or gym equipment, and prior joint or body-area restrictions. Performing exercises that require unavailable equipment causes friction and dropout, whereas performing movements that load restricted joints increases discomfort and injury risk.

At the same time, standard machine-learning recommender systems built around collaborative filtering or deep neural networks require large historical interaction logs (suffering from the *cold-start problem*) and act as opaque "black boxes" that cannot guarantee hard safety exclusions or explain why an exercise was suggested. This project develops **FitGuide ML**, a lightweight, reproducible, and safety-aware hybrid machine-learning web application that delivers personalised single-session recommendations and balanced **7-day weekly workout schedules**, adapts online from user feedback (`Completed`, `Like`, `Skip`), and accompanies every suggestion with a plain-language explanation.

---

## 2. Problem Definition

### 2.1 Problem Statement
Design and validate a cold-start-capable, safety-constrained, and explainable exercise recommendation and weekly planning system that:
1. Generates relevant exercise rankings and structured 7-day training schedules immediately for a brand-new user from a concise 6-field profile (`age`, `BMI`, `goal`, `fitness_level`, `equipment`, `restrictions`) without requiring prior interaction history;
2. Enforces **hard non-negotiable safety and equipment gates** prior to scoring so that infeasible or contraindicated movements achieve a strict `0.000` constraint-violation rate;
3. Dynamically adapts subsequent rankings to individual user preferences from lightweight interaction feedback (`completion`, `like`, `skip`); and
4. Explains every recommendation and every filtered-out item transparently while maintaining explicit non-medical ethical boundaries.

**Real-World Relevance:** Self-directed home and campus fitness users rarely have access to personal trainers or full commercial gyms. An auditable recommender that respects equipment limits and stated joint restrictions while adapting to user feedback lowers barriers to consistent weekly physical activity.

### 2.2 Background Information (Literature Review)
- **Generic Fitness Templates & Exercise Prescription Guidelines:** Standard guidelines such as ACSM (*Guidelines for Exercise Testing and Prescription*) emphasise individualising exercise mode, intensity, and volume to baseline conditioning and musculoskeletal constraints. Static templates fail to personalise dynamically.
- **Collaborative Filtering & Deep Recommenders (Ricci et al., 2015; He et al., 2017):** Matrix factorisation and Neural Collaborative Filtering excel when millions of user–item ratings exist, but degrade severely for cold-start users and blend features into latent vectors where high preference scores can mask physical contraindications.
- **Hybrid & Knowledge-Based Systems (Burke, 2002; Schäfer et al., 2017):** Combining explicit rule-based constraint filtering with content-based feature scoring resolves cold-start feasibility, though purely static content scorers cannot learn unobserved personal tastes (e.g., preferring mobility/cardio over strength movements).
- **Unsupervised Persona Clustering (Rousseeuw, 1987):** K-means clustering paired with Silhouette validation groups users into interpretable demographic/conditioning cohorts, while Principal Component Analysis (PCA) enables 2D visual inspection of high-dimensional user spaces.
- **Contextual Multi-Armed Bandits (Li et al., 2010; Amani et al., 2019) & Explainable AI (Zhang & Chen, 2020):** LinUCB models expected user reward linearly over user–item context vectors with closed-form ridge regression and upper-confidence-bound exploration. Restricting LinUCB strictly to pre-filtered safe arms guarantees zero constraint violations during exploration, while feature-grounded explanation templates ensure verifiable transparency.

---

## 3. Objectives

### 3.1 Primary Objectives
1. **Curate a Validated Exercise Catalogue & Synthetic Cold-Start Population:** Build a schema-checked catalogue of 32 exercises covering 5 modalities, 8 equipment types, and reviewed body-area contraindication tags alongside a seeded 500-user synthetic population.
2. **Enforce a Zero-Violation Safety & Feasibility Gate:** Implement a mandatory pre-scoring allow-list filter and post-ranking invariant check that removes unavailable-equipment and contraindicated exercises with machine-readable audit codes.
3. **Develop the Hybrid Ranking & LinUCB Adaptation Engine:** Combine K-means persona clustering (selected via Silhouette score and projected via PCA), weighted content-based cold-start scoring, and online LinUCB contextual bandit updates from `completion` ($+1.0$), `like` ($+0.5$), and `skip` ($-0.25$) feedback.
4. **Deliver Grounded Explanations & Automated 7-Day Weekly Workout Plans:** Generate verifiable plain-language explanations and assemble balanced 7-day workout splits with level-calibrated sets/reps and active recovery days.

### 3.2 Secondary Objectives
1. **Rigorous Multi-Seed Benchmarking & Ablation Studies:** Evaluate `Precision@5`, `NDCG@5`, `Constraint-Violation Rate`, and `Cumulative Reward` across 5 random seeds against `Random` and `Popularity` baselines, isolating clustering (`No Clustering`) and online learning (`No Adaptation`).
2. **Interactive Streamlit Web Application & Local Persistence:** Deliver a responsive multi-tab web UI supporting BMI calculation, live PCA user projection, CSV exports, JSONL event logging, and one-click state reset.
3. **Ethical & Non-Medical Safeguards:** Embed clear non-medical disclaimers, conservative handling of missing metadata or `prefer_not_to_say` inputs, and zero personally identifiable information (PII) collection.

---

## 4. Methodology

### 4.1 Approach (Theoretical Framework & Pipeline Flowchart)
Our theoretical framework decouples **hard feasibility constraints** from **soft preference optimisation**:
1. **Unsupervised Cohort Discovery:** Standardized numeric (`age`, `bmi`), one-hot categorical (`goal`, `fitness_level`), and multi-hot `equipment` features ($X \in \mathbb{R}^{N \times 18}$) are clustered via K-means over $K \in \{2,\dots,8\}$ maximising Silhouette score, with 2D PCA used purely for cohort visualisation.
2. **Hard Rule-Based Allow-List Gate:** Filters $\mathcal{E} \to \mathcal{E}_{\text{elig}}(u)$ before any scoring; unreviewed items, missing equipment, or overlapping contraindication tags are strictly removed.
3. **Content Prior + Contextual LinUCB:** Eligible items receive a cold-start prior $S_{\text{content}} = 0.55\,\phi_{\text{goal}} + 0.35\,\phi_{\text{diff}} + 0.10\,\phi_{\text{pers}}$, combined with LinUCB score $\hat{\theta}_t^\top x_{u,e} + \alpha\sqrt{x_{u,e}^\top A_{t-1}^{-1} x_{u,e}}$ ($\alpha = 0.5, d = 28$).
4. **Constraint-Aware Weekly Split Scheduler:** Allocates top candidates across $D \in [2,6]$ training days and $7-D$ active recovery days using goal-specific split themes, muscle-overlap diversification, andconsecutive-day fatigue penalties.

```
[User Profile: Age, BMI, Goal, Level, Equipment, Restrictions, Days/Wk]
                                   │
          ┌────────────────────────┴────────────────────────┐
          ▼                                                 ▼
[StandardScaler + OneHot Pipeline]             [1. Hard Safety & Equipment Gate]
          │                                     (Allow-list, Contraindications)
          ▼                                                 │
[2. K-Means Persona Assignment]                             ├──► [ Audit Log: Reason Codes ]
 (Optimal K via Silhouette + 2D PCA)                        │
          │                                                 ▼
          └────────────────────────┬──────────────► [Eligible Exercise Pool]
                                   ▼
                     [3. Content-Based Cold-Start Prior]
                      (0.55 Goal + 0.35 Level + 0.10 Persona)
                                   │
                                   ▼
                     [4. Contextual LinUCB Re-Ranking]
                      (Prior + θᵀx + α√(xᵀA⁻¹x), d=28)
                                   │
          ┌────────────────────────┴────────────────────────┐
          ▼                                                 ▼
[5a. Top-K Ranked Exercise Feed]               [5b. 7-Day Weekly Workout Split]
 (+ Plain-Language Explanations)                (Sets×Reps, Recovery, Muscle Balance)
          │                                                 │
          └────────────────────────┬────────────────────────┘
                                   ▼
                [User Feedback: Complete (+1) / Like (+0.5) / Skip (-0.25)]
                                   │
                                   ▼
                [Closed-Form Ridge Update: A ← A + xxᵀ, b ← b + rx]
```

### 4.2 Procedures (Execution Steps, Timelines & Milestones)

| Phase | Milestone & Deliverables | Status |
| :--- | :--- | :---: |
| **Phase 0 — Specification** | Finalise PRD controlled vocabularies, safety allow-list schema, reward hypothesis ($+1.0/+0.5/-0.25$), and evaluation protocol. | Completed |
| **Phase 1 — Data Foundation** | Curate schema-validated `exercises.csv` (32 exercises) and seeded `simulated_users.csv` ($N=500$, `seed=42`). | Completed |
| **Phase 2 — Core Pipeline** | Implement profile validators, preprocessing, K-means/Silhouette/PCA, hard safety gate, content scorer, and explanations. | Completed |
| **Phase 3 — Adaptive Learning** | Implement shared-parameter 28D LinUCB bandit, JSON/JSONL persistence, and reset controls. | Completed |
| **Phase 4 — Weekly Planner & Evaluation** | Build 7-day split scheduler (`weekly_planner.py`), non-circular multi-seed runner (`5` seeds), baselines, and ablations. | Completed |
| **Phase 5 — UI Upgrade & Documentation** | Upgrade Streamlit dashboard UI, run 30 automated `pytest` tests, publish GitHub repo, and write IEEE paper + project report. | Completed |

---

## 5. Project Execution

### 5.1 Planning and Design
During initial brainstorming and PRD drafting, the team identified a critical pitfall in health-adjacent ML projects: allowing statistical models to make implicit safety trade-offs or unverified medical claims. We therefore adopted a **modular layered architecture** separating `data/`, `src/` (pure Python ML & rule modules with zero UI coupling), `tests/`, and `app.py` (Streamlit presentation layer). Early drafts established strict controlled vocabularies in `src/config.py` so typos or unknown restriction tags fail loudly during data loading rather than silently passing through.

### 5.2 Implementation
Implementation proceeded bottom-up:
1. `src/data_loader.py` and `src/safety_filter.py` established immutable `UserProfile` and `Exercise` dataclasses, schema validators, and the two-stage safety gate.
2. `src/preprocessing.py` and `src/clustering.py` implemented `UserPreprocessor` and `PersonaClusterer`, automating Silhouette search over $K \in \{2,\dots,8\}$ and 2D PCA projection.
3. `src/content_ranker.py`, `src/features.py`, `src/linucb.py`, and `src/persistence.py` implemented cold-start scoring, 28-dimensional user–cluster–exercise context vectors, closed-form LinUCB updates, and local JSONL event persistence.
4. `src/weekly_planner.py` and `src/explanations.py` added 7-day split scheduling, sets/reps prescription, and traceable explanation assembly.
5. `app.py` integrated all components into a high-contrast modern Streamlit dashboard with live KPI cards, 7-day interactive workout plan cards, PCA user plotting, CSV exports, and multi-seed evaluation charts.

---

## 6. Tools and Techniques Used

### 6.1 Tools
| Tool / Library | Version | Purpose in Project |
| :--- | :--- | :--- |
| **Python** | `3.13.7` | Core programming language for ML pipeline, rules, tests, and web app. |
| **Streamlit** | `1.67.0` | Interactive web application framework for profile entry, weekly plan UI, and dashboarding. |
| **scikit-learn** | `1.9.1` | `StandardScaler`, `OneHotEncoder`, `KMeans`, `silhouette_score`, and `PCA`. |
| **NumPy & pandas** | `2.5.4` / `3.1.1` | Linear algebra (`np.linalg.solve` for LinUCB ridge updates), seeded RNG, and tabular CSV/DataFrame manipulation. |
| **Matplotlib** | `3.11.2` | 2D PCA cluster scatter plots, Silhouette curves, and multi-seed reward trajectories with SD bands. |
| **pytest** | `9.2.0` | Automated unit and integration testing suite (30 test cases verifying AC-01 through AC-15). |
| **Git & GitHub CLI** | `2.56.1` | Version control and public open-source hosting (`Pavan-K-2007/exercise-recommender`). |

### 6.2 Techniques
1. **Allow-List Rule-Based Safety Gating:** Chosen over soft penalties because physical contraindications and missing equipment are hard feasibility boundaries; guarantees `0.000` violations regardless of exploration noise.
2. **Silhouette-Guided K-Means + 2D PCA:** Chosen for computational efficiency and interpretability on tabular demographic/equipment profiles, producing human-readable cohort summaries without black-box embeddings.
3. **Asymmetric Content-Based Cold-Start Scoring:** Rewards exact difficulty matches (`1.0`) and manageable easier movements (`0.5`) while scoring movements above the user's conditioning level at `0.0`, providing sensible day-one rankings.
4. **Shared-Parameter Contextual LinUCB Bandit:** Chosen over deep RL or Thompson sampling on discrete arms because shared linear context generalises feedback from one exercise (e.g., completing a mobility drill) immediately to other exercises sharing that modality and goal tag in $O(d^2)$ time.
5. **Diversity-Penalised Weekly Split Scheduling:** Combines bandit utility scores with day-theme alignment bonuses and consecutive-day repetition penalties to turn ranked item lists into practical 7-day routines.

---

## 7. Partial Results

### 7.1 Initial Findings
1. **Safety Allow-List Verification:** In Phase 1, all draft catalogue rows were tagged `draft_unreviewed`; the safety filter correctly blocked 100% of items (`NOT_REVIEWED`), confirming fail-closed behaviour before reviewed contraindication tags were added.
2. **CSV Parsing Edge Case:** Unquoted commas inside exercise instruction strings initially shifted the `review_status` column during CSV loading, caught immediately by our `pytest` catalogue test (`test_catalogue_loads_and_has_valid_reviewed_items`) and resolved via RFC-4180 CSV quoting.
3. **Synthetic Benchmark Circularity Observation:** In our initial single-seed evaluation, synthetic ground-truth relevance used the exact same `0.6` goal + `0.4` difficulty formula as the content ranker. As a result, static `No Adaptation` trivially achieved `10.0` reward on round 1, leaving nothing for LinUCB to learn and masking the role of online feedback.

### 7.2 Iterative Improvements
1. **Persona Feature Integration & Real `no_clustering` Ablation:** Wired persona cohort alignment (`weight = 0.10`) into `content_ranker.py` and appended fixed-width one-hot cluster slots into the 28D LinUCB context vector (`features.py`), enabling a genuine `No Clustering` vs. `Full Hybrid` ablation.
2. **Non-Circular Multi-Seed Evaluation Protocol:** Introduced an unobserved per-user modality preference (`+0.30` weight) in `evaluation.py` and expanded from single-seed testing to 5 independent dev/test seeds (`42, 101, 202, 303, 404`), revealing LinUCB's true `+8.1%` cumulative reward advantage over static scoring.
3. **Catalogue Expansion, Weekly Workout Planner & UI Overhaul:** Expanded the reviewed catalogue from 24 to 32 exercises, built `src/weekly_planner.py` to generate balanced 7-day schedules with sets/reps and inline feedback buttons, and upgraded `app.py` with KPI summary cards, active-user PCA star markers, local JSONL persistence, and CSV exports.

---

## 8. Results and Discussion

### 8.1 Final Results

#### A. Unsupervised Persona Clustering (`N = 500`, `seed = 42`)
- **Candidate Silhouette Scores:** $K=2: \mathbf{0.1246}$, $K=3: 0.1142$, $K=4: 0.1137$, $K=5: 0.1107$, $K=6: 0.1185$, $K=7: 0.1226$, $K=8: 0.1122$.
- **Selected Optimal $K^*$:** `2` (PCA 2D explained variance: `40.16%` across PC1 `20.19%` and PC2 `19.97%`).
- **Discovered Cohorts:**
  - *Cluster 0 — Intermediate General Fitness Cohort:* Avg Age `22.6` yrs, Avg BMI `25.3`, common equipment `bodyweight, yoga_mat, pull_up_bar`.
  - *Cluster 1 — Beginner Muscle Gain Cohort:* Avg Age `37.3` yrs, Avg BMI `23.1`, common equipment `bodyweight, dumbbells, pull_up_bar`.

#### B. Multi-Seed Evaluation & Ablation Benchmark (`5 Seeds × 30 Held-Out Users × 10 Rounds`)

| Policy / Variant | Precision@5 (Mean ± SD) | NDCG@5 (Mean ± SD) | Constraint-Violation Rate | Final Cumulative Reward (10 Rounds) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Baseline** | `0.447 ± 0.039` | `0.564 ± 0.021` | `0.000 ± 0.000` | `1.22 ± 0.30` |
| **Popularity Baseline** | `0.565 ± 0.074` | `0.658 ± 0.041` | `0.000 ± 0.000` | `2.02 ± 0.65` |
| **No Adaptation (Ablation 1)** | **`0.911 ± 0.030`** | **`0.962 ± 0.008`** | `0.000 ± 0.000` | `5.80 ± 0.39` |
| **No Clustering (Ablation 2)** | `0.882 ± 0.023` | `0.948 ± 0.006` | `0.000 ± 0.000` | **`6.30 ± 0.42`** |
| **Proposed Full Hybrid** | `0.879 ± 0.023` | `0.943 ± 0.005` | **`0.000 ± 0.000`** | `6.27 ± 0.42` |

### 8.2 Discussion
1. **All Primary Safety & Quality Objectives Met:** Across 7,500 total user–round evaluations (1,500 per method), the hard safety gate achieved a **`0.000` violation rate**, confirming that neither random shuffling nor bandit exploration can leak contraindicated or unequipped exercises.
2. **Cold-Start Ranking Superiority:** Both content-informed variants dramatically outperform `Random` (`+96.6%` Precision@5) and `Popularity` (`+43.3%` NDCG@5), solving day-one cold start effectively.
3. **Exploration–Exploitation Trade-off in Online Adaptation:** `No Adaptation` maintains slightly higher list-wide Precision@5 (`0.911` vs. `0.879`) because it never explores uncertain modalities, yet its cumulative reward plateaus linearly at `5.80`. By investing minor UCB exploration in rounds 1–3, `Full Hybrid` (`6.27`) and `No Clustering` (`6.30`) identify each user's unobserved modality preference and achieve **+8.1% higher cumulative user reward**.
4. **Honest Assessment of Clustering Value:** Because synthetic latent preferences were generated independently of K-means cluster boundaries, `Full Hybrid` and `No Clustering` achieve statistically indistinguishable rewards (`6.27 ± 0.42` vs. `6.30 ± 0.42`). Thus, in synthetic offline testing, clustering primarily delivers **cohort interpretability** rather than accuracy lift—a transparent finding that motivates real-user cohort data collection.

---

## 9. Prototype (Hardware/Software)

### 9.1 Prototype Description
**FitGuide ML** is a pure-software, local-first Python & Streamlit web application (`app.py` + 12 modular `src/` packages) requiring no GPU or external paid APIs:
- **Profile & Schedule Builder:** Captures age, BMI (direct or height/weight calculator), goal, fitness level, multi-select equipment, body-area restrictions, training days/week (`2–6`), and session duration (`15–60` min).
- **Live KPI Strip & 4-Tab Recommendation Workspace:**
  1. *7-Day Weekly Workout Plan:* Structured Mon–Sun schedule cards with active split themes, recovery days, sets × reps / rest prescriptions, inline `Log Done` / `Swap/Skip` bandit buttons, and `weekly_workout_plan.csv` export.
  2. *Ranked Exercise Feed:* Top-8 cards displaying LinUCB score, content prior, badges, execution instructions, grounded explanations, `Completed / Like / Skip` buttons, and CSV export.
  3. *Persona & PCA Projection:* Cohort card + 2D PCA plot highlighting `★ You (Current Profile)`.
  4. *Safety Filter Audit:* Full transparency table of excluded exercises and exact reason codes.
- **Multi-Seed Evaluation Dashboard:** Runs 5-seed benchmarks on demand, renders Mean ± SD tables and cumulative reward plots, and exports `evaluation_results.csv`.

### 9.2 Development Process
- **Challenge 1 — Preventing Bandit Exploration from Bypassing Safety:** Solved by executing `filter_exercises()` *before* constructing candidate vectors for `LinUCB.rank()`, reinforced by `assert_no_violations()` post-checks.
- **Challenge 2 — Avoiding Repetitive Weekly Plans:** Solved in `weekly_planner.py` by combining LinUCB base scores with goal-specific daily split themes, intra-day fresh-muscle bonuses (`+0.12`), consecutive-day repetition penalties (`-0.35`), and weekly frequency decay (`-0.18`).
- **Challenge 3 — Persistence vs. Reproducible Demos:** Solved via `persistence.py` and sidebar controls toggling local JSON/JSONL persistence alongside deterministic seed selection and one-click state reset.

### 9.3 Testing and Validation
Validated via **30 automated `pytest` unit and integration tests** (`tests/test_core.py`, executing in `~3.5s` with **100% pass rate**), covering:
- Boundary & negative profile validation (`AC-01`, `AC-02`);
- Catalogue schema, duplicate ID rejection, and review-status enforcement (`AC-05`);
- Equipment exclusions, contraindication conflicts, and conservative `prefer_not_to_say` filtering (`AC-03`, `AC-04`);
- Content score bounds, cold-start ordering, and LinUCB learning convergence + JSON persistence (`AC-06`, `AC-08`, `AC-09`, `AC-10`);
- K-means Silhouette selection, PCA projection, explanation grounding, 7-day weekly plan safety invariants, and 5-seed benchmark execution (`AC-07`, `AC-11`, `AC-12`, `AC-13`).

---

## 10. Conclusion

### 10.1 Summary
This project designed, implemented, and evaluated a hybrid machine-learning system for safe, adaptive, and explainable personalised exercise recommendation and weekly workout planning. By combining K-means persona clustering, mandatory rule-based safety gates, transparent content scoring, and contextual LinUCB feedback learning inside a modular Streamlit prototype, the system completely eliminated hard constraint violations (`0.000`), outperformed random and popularity baselines by wide margins in cold start (`NDCG@5 = 0.943`), and improved cumulative user reward by `+8.1%` through online adaptation.

### 10.2 Personal Reflection
- **P Sujith Kumar (`1RV25EC126`):** *"Working on the data schema, synthetic user population, and unsupervised K-means/PCA clustering pipeline taught me how critical preprocessing consistency and internal cluster validation (Silhouette analysis) are when real-world health datasets are unavailable. Seeing our ablation study honestly reveal that clustering contributes more to user interpretability than raw synthetic reward deepened my appreciation for rigorous, unbiased experimental evaluation."*
- **Pallavi M C (`1RV25EC127`):** *"Designing the rule-based safety gate, contraindication taxonomy, and evidence-grounded explanation engine showed me that machine learning in human-facing wellness applications cannot treat safety as a soft loss term. Implementing fail-closed allow-lists and traceable reason codes gave me practical insight into responsible AI engineering and transparent human–AI interaction."*
- **Pavan K (`1RV25EC128`):** *"Implementing the shared-parameter LinUCB contextual bandit, the 7-day weekly workout split planner, and the full-stack Streamlit application taught me how online reinforcement learning balances exploration and exploitation in real time. Maintaining a 30-test automated pytest suite and managing open-source releases on GitHub significantly strengthened my end-to-end software engineering discipline."*

---

## 11. Visuals
1. **Figure 1 — Silhouette Search Curve & 2D PCA Persona Projection:** `docs/figures/fig1_silhouette_pca.png` (shows peak Silhouette score at $K=2$ and 2D PCA cohort separation).
2. **Figure 2 — Multi-Seed Cumulative Adaptation Reward Trajectory:** `docs/figures/fig2_cumulative_reward.png` (shows 10-round reward curves with $\pm 1$ SD shaded bands across all 5 policies).
3. **Figure 3 — Precision@5 & NDCG@5 Bar Comparison:** `docs/figures/fig3_metrics_bar.png` (compares ranking accuracy across baselines and ablations).
4. **Live Application Views (capturable directly from `http://localhost:8501`):**
   - Hero dashboard & 4-card KPI strip;
   - Interactive 7-Day Weekly Workout Plan cards with sets × reps badges;
   - Persona PCA scatter plot highlighting `★ You (Current Profile)`;
   - Safety & Feasibility Filter Audit table showing machine-readable reason codes.

---

## 12. Outcome of the Work
1. **Research Publication Manuscript (IEEE Conference Format):** Authored a complete IEEE conference paper (*"Personalised Exercise Recommendation Using Machine Learning: A Safe, Adaptive and Explainable Hybrid Approach"*) provided in IEEEtran LaTeX (`docs/IEEE_Paper.tex`), two-column Word (`IEEE_Paper_Personalised_Exercise_Recommendation.docx`), and Markdown (`docs/IEEE_Paper.md`).
2. **Open-Source Software Prototype:** Published the complete, reproducible Python & Streamlit web application and 30-test verification suite publicly on GitHub at https://github.com/Pavan-K-2007/exercise-recommender.
3. **Supporting Project Documents Produced:**
   - Authoritative Product Requirements Document (`Personalised_Exercise_Recommendation_PRD.docx`);
   - Complete IEEE Conference Manuscript (`.docx` & `.tex`);
   - Structured 12-Section RVCE Project Report (`Project_Report_Outline_AEC_EL.docx` & `.md`);
   - Reproducible Dataset & Experiment Logs (`data/exercises.csv`, `data/simulated_users.csv`, `data/experiment_runs.jsonl`).
