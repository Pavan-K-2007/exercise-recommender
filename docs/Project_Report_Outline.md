# PROJECT REPORT
## Personalised Exercise Recommendation Using Machine Learning: A Safe, Adaptive and Explainable Hybrid Approach

**Submitted by:**
- **P Sujith Kumar** — USN: `1RV25EC126` (`psujithkumar.ec25@rvce.edu.in`)
- **Pallavi M C** — USN: `1RV25EC127` (`pallavimc.ec25@rvce.edu.in`)
- **Pavan K** — USN: `1RV25EC128` (`pavank.ec25@rvce.edu.in`)

**Department of Electronics and Communication Engineering**  
**RV College of Engineering (RVCE), Bengaluru**  
**Code Repository:** https://github.com/Pavan-K-2007/exercise-recommender

---

## 1. Introduction
Most free workout apps and downloadable fitness PDFs hand everybody the exact same routine. Whether someone is nineteen or forty-five, working out in a hostel room with just a yoga mat or standing inside a commercial gym, static plans routinely prescribe the same fixed blocks of squats, push-ups, lunges, and burpees. In everyday use, that rigid approach falls apart quickly. If a routine asks for a barbell or pull-up bar the user does not own, they either improvise poorly or close the app. Worse, if someone has a nagging knee or lower-back issue and the plan still schedules high-impact jumps or heavy spinal hinges, trying to follow the plan blindly risks aggravating the joint.

Machine learning should be able to tailor exercise choices to the person in front of the screen, yet standard recommender algorithms borrowed from streaming sites and online shopping run into trouble here. Collaborative filtering and deep neural recommenders expect thousands of past ratings before they can figure out what a user likes. A brand-new fitness user starts with zero history on day one. On top of that, neural scoring models squash every input feature into one combined number, which means a high popularity score can accidentally push an unsafe or unequipped movement back toward the top of the list, with no clear explanation for why it showed up.

In this project, we built **FitGuide ML**, a lightweight Python and Streamlit web application designed to recommend individual exercises and assemble a balanced seven-day weekly workout plan without needing prior user logs or cloud servers. Our pipeline separates hard safety rules from preference learning. It uses a simulated population of 500 user profiles and K-means clustering to place new users into readable cohorts, runs a strict pre-scoring filter to strip out movements that clash with available gear or stated joint restrictions, scores the remaining options against the user's goal and conditioning level, and updates rankings online using a contextual multi-armed bandit (LinUCB) whenever the user marks an exercise as completed, liked, or skipped. Every single card on screen explains in plain English why that movement was picked, and an audit table shows why excluded exercises were left out.

---

## 2. Problem Definition

### Problem Statement
The core engineering problem addressed in this work is how to generate useful, adaptable exercise lists and full seven-day training schedules for a cold-start user from a short intake form—covering age, body mass index (BMI), fitness goal, conditioning tier, available equipment, and joint areas to avoid—while guaranteeing two strict properties at the same time. First, no exercise that requires missing equipment or loads a restricted body area may ever be recommended, even while the learning algorithm explores uncertain options. Second, the system must adjust its rankings within a handful of sessions based on simple feedback (`Completed`, `Like`, `Skip`) and explain every choice using facts traceable directly to the user's inputs and catalogue tags, without drifting into unverified medical advice.

In a real-world college or home-fitness setting, most beginners train without a coach looking over their shoulder. Giving them a transparent tool that respects what equipment they actually have in the room, steers clear of joints they have flagged as off-limits, and spreads exercises sensibly across the week removes much of the guesswork that causes people to quit early.

### Background Information (Literature Review)
Standard exercise prescription handbooks, such as the American College of Sports Medicine (ACSM) guidelines (2021) and the World Health Organization physical activity recommendations (Bull et al., 2020), stress that movement selection and training volume have to match baseline conditioning and musculoskeletal limits. Turning those principles into software has been attempted from several angles over the last two decades.

Early health and fitness software relied on pure rule trees (Schäfer et al., 2017). Rule trees are great at enforcing hard boundaries—if a user lacks a bench, bench exercises disappear—but they never learn. Two intermediate users of the same age and BMI with dumbbells at home will be shown the exact same list forever, even if one enjoys fast cardio intervals and the other strongly prefers slower mobility and strength work.

In mainstream recommender research, matrix factorisation (Ricci et al., 2015) and Neural Collaborative Filtering (He et al., 2017) solved personalisation at scale by learning latent user and item vectors from large interaction matrices. Smyth et al. (2022) applied similar data-driven ideas successfully to recreational marathon runners where GPS watches had already recorded hundreds of training runs per runner. For general home workouts, however, new users arrive cold, and black-box latent dot products cannot guarantee zero safety violations on their own.

Burke's survey on hybrid recommenders (2002) pointed toward a practical middle ground: cascade a hard knowledge-based filter in front of a statistical scorer so domain constraints are settled before ranking begins. To give cold-start profiles useful group context, unsupervised K-means clustering validated with Rousseeuw's silhouette coefficient (1987) has been widely used to group demographic tables into readable user personas, with Principal Component Analysis (PCA) reducing the feature matrix to two axes for visual sanity checks.

Finally, to let rankings adapt online without retraining a large model from scratch, Li et al. (2010) and Chu et al. (2011) formulated the Linear Upper Confidence Bound (LinUCB) contextual bandit. LinUCB estimates expected user reward as a linear function of shared user–item features, adding an uncertainty bonus derived from ridge regression so under-explored features get tested systematically. Work on safe linear bandits (Amani et al., 2019) highlights the danger of unconstrained exploration in physical domains; in a discrete tagged catalogue, restricting the bandit's action pool at every round to pre-cleared items avoids unsafe exploration completely. Paired with intrinsic template explanations (Zhang & Chen, 2020), where reasons come straight from matched data fields rather than post-hoc guesses, these building blocks form the foundation of our hybrid design.

---

## 3. Objectives

### Primary Objectives
1. Assemble a schema-checked catalogue of 32 exercises tagged with muscle groups, required gear, difficulty, movement type, supported goals, and reviewed joint contraindications, paired with a seeded synthetic population of 500 user profiles to support cold-start testing.
2. Build a fail-closed, rule-based safety and equipment filter before scoring—backed by a post-ranking assertion check—so constraint violations remain strictly zero across both individual rankings and weekly schedules.
3. Combine silhouette-selected K-means persona clustering, asymmetric content-based cold-start scoring, and a 28-dimensional contextual LinUCB bandit that updates online from completion (`+1.0`), like (`+0.5`), and skip (`-0.25`) feedback.
4. Extend ranked candidate lists into an automated seven-day weekly workout planner that balances muscle groups, schedules active recovery days, assigns level-appropriate sets and reps, and attaches plain-language explanations to every suggested exercise.

### Secondary Objectives
1. Run reproducible five-seed offline experiments comparing the full hybrid pipeline against Random and Popularity baselines as well as `No Clustering` and `No Adaptation` ablations across Precision@5, NDCG@5, constraint-violation rate, and ten-round cumulative reward.
2. Package the pipeline into a clean, local-first Streamlit web dashboard featuring an optional height/weight BMI calculator, live 2D PCA user plotting, exclusion audit tables, CSV downloads, and optional JSON/JSONL disk persistence with one-click reset.
3. Maintain clear ethical guardrails throughout the UI and documentation, including persistent non-medical disclaimers, conservative filtering when restriction tags are missing or unspecified (`prefer_not_to_say`), and zero collection of personal identifiers.

---

## 4. Methodology

### 4.1 Approach
Our overall strategy was to make sure each algorithm in the pipeline only handles the part of the job it is actually suited for, rather than asking one model to do safety checking, cold-start matching, and feedback learning all at once.

When a user submits their profile, two branches run first in parallel. On the unsupervised branch, numeric fields (`age`, `bmi`) are standardised with z-scores and joined with one-hot vectors for `goal` and `fitness_level` plus multi-hot flags for `equipment`, forming an 18-column feature row. Notice that we deliberately kept injury restrictions *out* of the clustering matrix—joint restrictions belong in the safety filter, not in demographic persona labels. K-means (`K` tested from 2 to 8 using mean silhouette score on the 500-user reference table) assigns the user to their closest persona cohort, while a fitted 2D PCA model maps their point onto a scatter plot purely so they can see where they sit among simulated peers.

On the parallel safety branch, `safety_filter.py` screens all 32 catalogue exercises against four strict checks: the row must be marked `reviewed` with non-empty safety tags; every piece of gear required by the exercise must be in the user's equipment list (with `bodyweight` always included); none of the exercise's contraindication tags may overlap the user's restricted joints; and if the user chose `prefer_not_to_say`, any exercise carrying *any* joint tag is withheld out of caution. Rejected exercises go straight to an exclusion log with a machine-readable code (`EQUIPMENT_UNAVAILABLE`, `CONTRAINDICATION_CONFLICT`, `UNCERTAIN_RESTRICTION`, `NOT_REVIEWED`, or `SAFETY_METADATA_MISSING`) and never reach the ranker.

Every exercise that survives the filter gets a normalised cold-start content score between 0 and 1, weighted at `0.55` for matching the user's primary goal, `0.35` for difficulty calibration (full credit for an exact level match, half credit for one level easier, zero if harder than the user's tier), and `0.10` for aligning with the assigned persona's dominant goal and tier. That content score acts as the baseline mean for our 28-dimensional shared-parameter LinUCB bandit. LinUCB adds $\hat{\theta}^\top x + \alpha \sqrt{x^\top A^{-1} x}$ ($\alpha = 0.50$, ridge $\lambda = 1.0$) to re-rank the safe pool. At round zero, $\hat{\theta}$ is all zeros, so the user gets sensible content-matched exercises right away. As they click `Completed`, `Like`, or `Skip`, rank-one updates adjust $A$ and $b$ in microseconds, shifting weight toward movement types (`strength`, `cardio`, `mobility`, `flexibility`, `balance`) that the user actually finishes.

Finally, `weekly_planner.py` takes those bandit-ranked safe exercises and lays out a Monday-through-Sunday plan based on how many days per week (`2` to `6`) and how many minutes per session (`15` to `60`) the user asked for. Active days cycle through goal-specific split themes—like Upper Strength, Lower & Core, Full-Body Compound, and Strength & Mobility—while subtracting penalties if an exercise already appeared the day before (`-0.35`) or multiple times earlier in the week (`-0.18`), and adding a small bonus (`+0.12`) for exercises that hit fresh muscle groups within that day's workout.

```
[User Intake: Age, BMI, Goal, Fitness Tier, Equipment, Joint Restrictions, Days/Wk]
                                        │
               ┌────────────────────────┴────────────────────────┐
               ▼                                                 ▼
 [18D Scaling & One-Hot Pipeline]                  [Stage 1: Fail-Closed Safety Gate]
               │                                    (Review check, Gear, Joint tags)
               ▼                                                 │
 [Stage 2: K-Means Persona Cohort]                               ├──► [ Exclusion Audit Log ]
  (Silhouette K*=2 + 2D PCA Plot)                                │
               │                                                 ▼
               └────────────────────────┬──────────────► [Eligible Exercise Pool]
                                        ▼
                       [Stage 3: Content Cold-Start Prior]
                        (0.55 Goal + 0.35 Tier + 0.10 Cohort)
                                        │
                                        ▼
                       [Stage 4: 28D Contextual LinUCB]
                        (Prior + θᵀx + α√(xᵀA⁻¹x), α=0.5)
                                        │
               ┌────────────────────────┴────────────────────────┐
               ▼                                                 ▼
 [Stage 5a: Ranked Exercise Cards]                 [Stage 5b: 7-Day Weekly Plan]
  (+ Traceable Plain Explanations)                  (Split Themes, Sets×Reps, Rest)
               │                                                 │
               └────────────────────────┬────────────────────────┘
                                        ▼
                 [Feedback: Complete (+1.0) / Like (+0.5) / Skip (-0.25)]
                                        │
                                        ▼
                   [Online Ridge Update: A ← A + xxᵀ, b ← b + rx]
```

### 4.2 Procedures
We split execution into six sequential phase gates so we would not end up polishing a web interface on top of untested data or leaky evaluation scripts:

| Phase | Timeline & Scope | Key Milestone Verified |
| :--- | :--- | :--- |
| **Phase 0: Spec Freeze** | Week 1 — Finalised controlled vocabularies, safety tag taxonomy, reward weights (`+1.0, +0.5, -0.25`), and evaluation rules from the PRD. | Configuration locked in `src/config.py`. |
| **Phase 1: Data & Schemas** | Week 2 — Built `data_loader.py`, seeded `synthetic_users.py` (`N=500`, `seed=42`), and drafted `exercises.csv`. | Fail-closed loader and schema validators passing unit tests. |
| **Phase 2: Safety, Personas & Prior** | Week 3 — Built `safety_filter.py`, `preprocessing.py`, `clustering.py` (Silhouette + PCA), `content_ranker.py`, and `explanations.py`. | Cold-start rankings and exclusion audit codes verified. |
| **Phase 3: Online Bandit & Storage** | Week 4 — Implemented 28D `features.py`, `linucb.py`, and local JSON/JSONL persistence (`persistence.py`). | Bandit convergence and state reset tests green. |
| **Phase 4: Weekly Planner & Benchmarks** | Week 5 — Added `weekly_planner.py`, expanded catalogue to 32 reviewed exercises, and ran 5-seed non-circular benchmarks + $\alpha$ sweeps. | `0.000` violation rate across 7,500 lists; charts exported. |
| **Phase 5: UI Upgrade & Packaging** | Week 6 — Upgraded `app.py` dashboard UI, reached 30/30 passing `pytest` tests, published public GitHub repo, and compiled documentation. | Live app verified at `localhost:8501` and pushed to GitHub. |

---

## 5. Project Execution

### 5.1 Planning and Design
In our early planning sessions, we looked closely at what could go wrong if we built everything inside a single monolithic Streamlit script. Mixing UI widget state with matrix math makes automated testing nearly impossible and makes it very easy for a UI callback to bypass a filter accidentally. We decided early on to keep `app.py` strictly as a thin view layer and put all domain logic inside standalone modules under `src/`.

Another design debate came up around how to treat missing safety tags in `exercises.csv`. In many student prototypes, an empty cell in a `contraindications` column is treated as "safe for everyone." We flipped that convention upside down: an empty cell is treated as *unverified metadata* (`SAFETY_METADATA_MISSING`) and blocked automatically, whereas an exercise that genuinely has no joint restriction tags in our taxonomy must carry the explicit word `none` alongside `review_status = reviewed`. That single design rule prevented a real bug later during CSV editing.

### 5.2 Implementation
We built the backend from the data layer upward. First, `src/data_loader.py` defined frozen Python dataclasses (`UserProfile` and `Exercise`) and field-by-field validators that return readable error messages whenever an age, BMI, equipment label, or restriction token falls outside the allowed lists in `src/config.py`. Next, `src/synthetic_users.py` generated our 500 baseline users (`data/simulated_users.csv`) alongside a JSON provenance file recording the exact conditional probability tables and random seed (`42`).

With clean data loading in place, we coded `src/safety_filter.py` and wired `assert_no_violations()` as a double check that can be called at the end of any ranking or scheduling function. We then implemented `UserPreprocessor` and `PersonaClusterer` using `scikit-learn` (`StandardScaler`, `OneHotEncoder`, `KMeans` with `n_init=10`, `silhouette_score`, and `PCA`), followed by `content_ranker.py`, `features.py`, `linucb.py`, and `persistence.py`. Notice that inside `linucb.py`, we compute ridge weights via `np.linalg.solve(self.A, self.b)` rather than `np.linalg.inv(self.A) @ self.b` to keep numerical precision clean as updates accumulate.

For the user-facing upgrade, we wrote `src/weekly_planner.py` to turn ranked exercises into a full seven-day training and recovery schedule, expanded `data/exercises.csv` from 24 to 32 reviewed movements so restricted profiles still get plenty of variety across a four- or five-day split, and redesigned `app.py` with a dark-blue gradient header, four live KPI summary cards, inline `Log Done` and `Swap/Skip` buttons inside each day of the weekly plan, an active-user red star overlay (`★ You`) on the 2D PCA cluster plot, and one-click CSV download buttons.

---

## 6. Tools and Techniques Used

### 6.1 Tools
| Tool / Package | Version Tested | Role in the Project |
| :--- | :--- | :--- |
| **Python** | `3.13.7` | Main language used for all backend algorithms, data scripts, tests, and UI logic. |
| **Streamlit** | `1.67.0` | Local web UI framework serving the multi-tab workout planner and evaluation dashboard. |
| **scikit-learn** | `1.9.1` | Feature scaling, one-hot encoding, K-means clustering, silhouette scoring, and 2D PCA. |
| **NumPy & pandas** | `2.5.4` / `3.1.1` | Fast linear algebra for 28×28 LinUCB ridge systems, seeded random sampling, and CSV handling. |
| **Matplotlib** | `3.11.2` | Rendering PCA scatter charts, silhouette curves, and multi-seed reward plots with SD shading. |
| **pytest** | `9.2.0` | Running our 30 automated unit and integration tests in ~3.5 seconds on every code change. |
| **Git & GitHub** | `2.56.1` | Source version control and public hosting at `Pavan-K-2007/exercise-recommender`. |

### 6.2 Techniques
We chose five specific techniques that complement each other without adding unnecessary complexity. For safety screening, we used **fail-closed Boolean allow-list rules** rather than penalty weights, because missing equipment or an aggravated joint is a hard yes-or-no boundary, not something a high preference score should ever override. For cold-start user grouping, we used **K-means selected via silhouette score** paired with **2D PCA**; on an 18-column tabular dataset, K-means runs in milliseconds and lets us summarise each group by its actual average age, BMI, and most common goal instead of opaque neural embeddings.

For day-one ranking, we used an **asymmetric weighted content prior** (`0.55` goal, `0.35` difficulty, `0.10` persona) that treats easier exercises gently (`0.50` credit one tier below) while giving zero difficulty credit to movements above the user's current fitness tier. To adapt online from user clicks, we used a **shared-parameter LinUCB contextual bandit** ($d = 28$); sharing one weight vector across user and exercise features means that skipping one wrist-heavy plank variation or completing a mobility stretch immediately updates predictions across related movements without needing dozens of trials per exercise. Lastly, for the weekly calendar, we used **diversity-penalised greedy split scheduling**, combining bandit scores with daily split themes and repetition penalties so a four-day plan rotates upper body, lower body, core, and balance work smoothly.

---

## 7. Partial Results

### 7.1 Initial Findings
Testing each phase as we built it turned up three genuinely useful findings early on. First, when we initially scaffolded `data/exercises.csv` with 24 draft rows marked `draft_unreviewed`, running the pipeline returned zero recommendations and logged 24 `NOT_REVIEWED` exclusions—proving our fail-closed gate worked as intended before we populated reviewed tags.

Second, right after we wrote natural-language execution instructions into `exercises.csv`, one of our automated tests (`test_catalogue_loads_and_has_valid_reviewed_items`) suddenly failed! Inspecting the parsed rows showed that unquoted commas inside sentences like *"Lower your hips back and down, then drive through heels"* had shifted columns to the right, pushing instruction fragments into `review_status`. Because our safety gate rejects anything whose status is not literally `"reviewed"`, those 16 corrupted rows were safely blocked rather than served with scrambled contraindication tags, and rewriting the file with proper RFC-4180 CSV quoting fixed the issue cleanly.

Third, when we ran our very first offline benchmark, `No Adaptation` scored a flat `10.0` cumulative reward across 10 rounds while `Hybrid` scored `9.79`. Digging into `evaluation.py` revealed why: our initial synthetic relevance function used `0.6 * goal + 0.4 * difficulty`, which was almost identical to `content_ranker.py`! Because the static content scorer already knew 100% of the synthetic ground truth on round one, there was nothing left for LinUCB to discover, so its early exploration bonus only cost a tiny amount of regret.

### 7.2 Iterative Improvements
Based on those early observations, we rolled out four major upgrades across the codebase:
1. We wired the assigned K-means persona (`0.10` weight) into `content_ranker.py` and added an 8-slot cluster one-hot block to `features.py`, then separated the `no_clustering` ablation cleanly from `hybrid` in `evaluation.py` (earlier both had pointed to the same code branch).
2. To remove the circular evaluation trap noted in Section 7.1, we updated `synthetic_relevance` in `evaluation.py` so observable goal (`+0.45`) and difficulty (`+0.25`) account for `0.70` of the maximum score, while `+0.30` comes from an *unobserved* user-specific modality preference (`strength`, `cardio`, `mobility`, `flexibility`, or `balance`) that neither the content scorer nor LinUCB is given up front. We also upgraded the runner from a single seed to five independent dev/test seeds (`42, 101, 202, 303, 404`).
3. We added `src/persistence.py` so bandit matrices (`bandit_state.json`), timestamped feedback clicks (`feedback_log.jsonl`), and benchmark metadata (`experiment_runs.jsonl`) persist cleanly to disk, paired with a sidebar toggle and reset button.
4. Finally, we expanded the reviewed catalogue from 24 to 32 exercises, built `src/weekly_planner.py` to generate full Monday–Sunday workout plans, and overhauled `app.py` with KPI cards, PCA user-star plotting, CSV downloads, and inline schedule feedback buttons.

---

## 8. Results and Discussion

### 8.1 Final Results
First, we checked subgroup coverage across all 500 simulated users (`mean age = 29.25 ± 9.35` years, `mean BMI = 24.26 ± 3.87`, `27.4%` reporting 1–2 joint restrictions) against all 32 catalogue exercises ($16{,}000$ user–item checks). The safety gate logged `5,400` `EQUIPMENT_UNAVAILABLE` exclusions and `1,109` `CONTRAINDICATION_CONFLICT` exclusions. Every single user retained between **7 and 32 eligible exercises** (mean `19.73`, median `19.0`), giving an **empty-result rate of `0.0%` (`0 / 500` users)**.

On the clustering side (`seed = 42`, $N = 500$), silhouette scores across $K = 2 \dots 8$ measured `0.1246` ($K=2$), `0.1142` ($K=3$), `0.1137` ($K=4$), `0.1107` ($K=5$), `0.1185` ($K=6$), `0.1226` ($K=7$), and `0.1122` ($K=8$). K-means selected **$K^* = 2$** (`0.1246`), with the top two PCA axes capturing `40.16%` of total feature variance (`PC1 = 20.19%`, `PC2 = 19.97%`), separating Cluster 0 (*Intermediate General Fitness Cohort*, mean age `22.6`, mean BMI `25.3`) from Cluster 1 (*Beginner Muscle Gain Cohort*, mean age `37.3`, mean BMI `23.1`).

Across our five-seed benchmark (`5 seeds × 30 held-out test users × 10 rounds = 1,500 steps per policy`, K-means fitted separately on `N_dev = 200` per seed), the policies recorded the following Mean ± SD metrics:

| Policy / Variant | Precision@5 | NDCG@5 | Constraint-Violation Rate | Round-1 Reward | 10-Round Cum. Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Baseline** | `0.447 ± 0.039` | `0.564 ± 0.021` | `0.000 ± 0.000` | `0.137` | `1.22 ± 0.30` |
| **Popularity Baseline** | `0.565 ± 0.074` | `0.658 ± 0.041` | `0.000 ± 0.000` | `0.202` | `2.02 ± 0.65` |
| **No Adaptation (Content + Persona)** | **`0.911 ± 0.030`** | **`0.962 ± 0.008`** | `0.000 ± 0.000` | `0.580` | `5.80 ± 0.39` |
| **No Clustering (Content + LinUCB)** | `0.882 ± 0.023` | `0.948 ± 0.006` | `0.000 ± 0.000` | **`0.587`** | **`6.30 ± 0.42`** |
| **Proposed Full Hybrid ($\alpha = 0.50$)** | `0.879 ± 0.023` | `0.943 ± 0.005` | **`0.000 ± 0.000`** | `0.580` | `6.27 ± 0.42` |

We also ran a hyperparameter sweep on the LinUCB exploration constant $\alpha$ for the Full Hybrid model across the same five seeds:

| Exploration $\alpha$ | Precision@5 | NDCG@5 | 10-Round Cum. Reward | Observation |
| :---: | :---: | :---: | :---: | :--- |
| `0.10` | **`0.917 ± 0.028`** | **`0.974 ± 0.010`** | `6.36 ± 0.54` | Gentle exploration; preserves high top-5 precision |
| `0.25` | `0.910 ± 0.034` | `0.974 ± 0.006` | **`6.49 ± 0.36`** | Best 10-round balance (`+11.9%` reward over static) |
| `0.50` *(default)* | `0.879 ± 0.023` | `0.943 ± 0.005` | `6.27 ± 0.42` | Default setting (`+8.1%` reward over static) |
| `1.00` | `0.783 ± 0.023` | `0.858 ± 0.008` | `5.10 ± 0.36` | Explores too wide for a short 10-round window |
| `1.50` | `0.717 ± 0.026` | `0.800 ± 0.005` | `4.36 ± 0.29` | Uncertainty bonus swamps `[0, 1]` content prior |

### 8.2 Discussion
Looking across both tables, every primary objective we set out to test held up cleanly, and the ablations revealed two subtler trade-offs worth discussing openly.

First, the `0.000 ± 0.000` violation rate across 37,500 recommended exercise slots confirms that putting a hard rule filter ahead of the ranker completely solves constraint adherence. Even when we cranked $\alpha$ up to `1.50` so LinUCB explored aggressively, not a single unequipped or joint-conflicting movement ever leaked through. Second, cold-start content scoring nearly doubled Precision@5 over Random (`0.879` vs. `0.447`) and beat Popularity by `+43.3%` on NDCG@5 right from round one.

Third, comparing `No Adaptation` (`5.80 ± 0.39` reward, `0.911` Prec@5) against `Full Hybrid` at default $\alpha = 0.50` (`6.27 ± 0.42` reward, `0.879` Prec@5) shows the classic bandit trade-off between exploring and exploiting. A static ranker never tests unfamiliar exercise types, so all five slots in its list stay filled with safe `0.70`-relevance goal matches—giving great top-5 precision, but getting stuck collecting `+0.50` *likes* forever whenever its #1 choice misses the user's hidden modality preference. LinUCB spends a little top-5 precision in rounds 1–3 testing alternative modalities, spots the user's preferred movement type once it earns a `+1.00` *completion*, and finishes `+8.1%` ahead in cumulative reward (and `+11.9%` ahead at $\alpha = 0.25$, where the precision dip disappears completely at `0.910`).

Fourth, `No Clustering` (`6.30 ± 0.42`) and `Full Hybrid` (`6.27 ± 0.42`) tied well inside one standard deviation. Rather than tweaking our synthetic user generator to force clustering to win, reporting that tie honestly tells us something real: because hidden modality preferences in our simulation varied person-by-person rather than by coarse $K=2$ clusters, K-means adds value here as an **interpretable cohort summary and visual aid** on the dashboard rather than a raw accuracy booster. Testing whether real human cohorts share stronger modality habits will require real-user workout logs.

---

## 9. Prototype (Hardware/Software)

### 9.1 Prototype Description
FitGuide ML is a local-first software prototype built in Python and Streamlit (`app.py` backed by 12 modular files in `src/`). It runs smoothly on any standard laptop CPU in a few hundred milliseconds per interaction with no GPU or paid external APIs.

When a user opens the app, a clear yellow safety notice explains that the tool is an academic prototype and not medical advice. Expanding the intake panel lets the user enter age, BMI (either directly or via height and weight), primary fitness goal, current conditioning level, available equipment checkboxes, any joint areas to avoid, desired training days per week (`2–6`), and target workout length (`15–60` minutes). Clicking **Build Plan & Recommendations** refreshes four top KPI cards—showing the user's assigned K-means persona, how many exercises passed the safety gate, total weekly training minutes, and live LinUCB update count—above four interactive workspace tabs:
1. **7-Day Weekly Workout Plan:** Displays Monday-through-Sunday cards distinguishing active split days (with focus titles like *Upper-Body Strength* or *Lower-Body & Core*, estimated duration, sets × reps or timed holds, rest intervals, execution cues, and inline `Log Done` / `Swap/Skip` buttons that adapt the schedule live) from green *Active Recovery & Rest* days, plus a `weekly_workout_plan.csv` download button.
2. **Ranked Exercise Feed (Bandit):** Lists the top eight individual exercises with both their LinUCB score and cold-start Content Prior, plain-language explanation boxes, `Completed / Like / Skip` feedback buttons, and CSV export.
3. **Persona & PCA Projection:** Explains the user's assigned K-means cluster characteristics alongside a 2D PCA scatter plot marking the active user (`★ You`) on top of the 500 simulated profiles.
4. **Safety Filter Audit:** Lists every excluded exercise alongside its exact reason code and conflicting gear or joint detail.

A separate **Evaluation & Ablations** view in the sidebar lets an evaluator run the full 5-seed benchmark live in the browser, inspect Mean ± SD tables and shaded reward curves, explore the silhouette curve, and download `evaluation_results.csv`.

### 9.2 Development Process
Three practical hurdles shaped development. The first was keeping bandit exploration strictly inside safe boundaries; we solved this by never exposing the raw 32-item catalogue to `LinUCB.rank()`, passing only the pre-filtered `eligible` list and placing `assert_no_violations()` at the exit of both ranking and weekly scheduling. The second hurdle was making the seven-day weekly planner feel like a real training split rather than copying the exact same top four exercises onto Monday, Tuesday, Thursday, and Friday. Adding goal-specific daily split themes alongside a `-0.35` consecutive-day penalty and `-0.18` weekly frequency penalty solved this cleanly: for instance, when we traced a 29-year-old intermediate user with a `knee` restriction (`dumbbells + yoga_mat`), the filter stripped out all eight squat, lunge, and jump drills, and Tuesday's *Lower-Body & Core* slot automatically pivoted to knee-sparing posterior-chain and calf movements (*Dead bug*, *Standing calf raise*, *Dumbbell Romanian deadlift*, and *Pike push-up*). The third hurdle was balancing persistent learning with repeatable faculty demos, which we handled by adding a sidebar seed selector (`42, 101, 202, 303, 404`), a local-persistence checkbox, and a single-click reset button.

### 9.3 Testing and Validation
We wrote **30 automated unit and integration tests** in `tests/test_core.py` using `pytest` (all 30 passing in `~3.5` seconds). The test suite checks valid profile creation and nine malformed input edge cases (`AC-01`, `AC-02`); catalogue loading, duplicate ID rejection, and unknown gear rejection; equipment filtering, implicit bodyweight availability, joint contraindication conflicts, missing-tag rejection, and conservative `prefer_not_to_say` filtering (`AC-03`–`AC-05`); content score ordering, cold-start prior preservation, LinUCB preference convergence over simulated feedback, and JSON save/load/reset round-trips (`AC-06`–`AC-10`); silhouette cluster selection, 2D PCA coordinate transformation, plain-language explanation grounding, 5-seed evaluation output schemas (`AC-11`–`AC-13`); and an end-to-end weekly planner test verifying that passing a knee-restricted profile produces a 4-training-day / 3-rest-day week with zero knee-tagged movements and raises an `AssertionError` if an unsafe exercise is ever injected manually.

---

## 10. Conclusion

### 10.1 Summary
We built and tested FitGuide ML, an open-source hybrid machine-learning web application that generates safe, explainable exercise recommendations and balanced seven-day weekly workout schedules for cold-start users. By placing a fail-closed rule filter ahead of K-means persona discovery, asymmetric content scoring, and 28-dimensional contextual LinUCB feedback learning, the prototype held hard constraint violations at `0.000` across every multi-seed trial (`0%` empty lists across 500 profiles), beat random and popularity baselines by wide margins on day one (`0.943` NDCG@5 at $\alpha = 0.50$; `0.974` at $\alpha = 0.25$), and improved ten-round cumulative user reward by `+8.1%` to `+11.9%` over static non-adaptive scoring as it learned individual modality preferences.

### 10.2 Personal Reflection
**P Sujith Kumar (`1RV25EC126`):** I focused heavily on the synthetic population generator, the feature preprocessing pipeline, and the K-means / PCA clustering analysis. Before this project, I mostly thought of clustering on clean textbook datasets where silhouette scores sit around 0.6 or 0.7. Seeing our 18-column mixed numeric and binary profile matrix top out at a silhouette score of `0.1246` at $K=2$—and then watching `No Clustering` tie `Full Hybrid` in our synthetic reward ablation—was honestly a great reality check. It taught me not to force a narrative onto ML metrics, and showed me how unsupervised clustering can still earn its place by giving users an understandable cohort visual without pretending it magically boosts accuracy on uncorrelated synthetic labels.

**Pallavi M C (`1RV25EC127`):** My main takeaway came from building the safety filter, reviewing the contraindication tags across the 32 exercises, and writing the plain-language explanation templates. Early on, when unquoted commas in our CSV instructions shifted text into the `review_status` column, seeing our fail-closed filter immediately block those rows instead of quietly letting bad safety data slip through really drove home why defensive engineering matters in wellness software. It also made me much more careful about how we word explanations—making sure the app says *"no stress flagged for knee in our rule table"* rather than making reckless medical promises like *"safe for your injury."*

**Pavan K (`1RV25EC128`):** Wiring up the 28-dimensional LinUCB contextual bandit, the seven-day weekly split planner, and the Streamlit interface taught me how tricky the balance between exploration and short-term user experience really is. When we swept $\alpha$ from `0.10` to `1.50`, watching large exploration bonuses ruin a 10-round user session made the math behind confidence bounds click in a way lecture slides never did. Keeping a 30-test `pytest` suite green while upgrading the UI and managing our public GitHub repository also gave me hands-on confidence in structuring a real multi-module Python project cleanly.

---

## 11. Visuals
The experimental charts generated directly from our multi-seed runs and embedded below illustrate each stage of the pipeline:
1. **Figure 0 — End-to-End System Architecture (`docs/figures/fig0_architecture.png`):** Shows how user inputs split across K-means cohort discovery and the fail-closed safety gate before merging into the content prior, 28D LinUCB ranker, and 7-day weekly scheduler.
2. **Figure 1 — Silhouette Search Curve & 2D PCA Persona Projection (`docs/figures/fig1_silhouette_pca.png`):** Shows mean silhouette scores across $K = 2 \dots 8$ peaking at $K^* = 2$ (`0.1246`) alongside the 2D PCA cohort scatter plot (`40.16%` variance explained).
3. **Figure 2 — Multi-Seed Cumulative Adaptation Reward (`docs/figures/fig2_cumulative_reward.png`):** Plots 10-round cumulative reward trajectories (`Mean ± 1 SD` across 5 seeds), showing adaptive LinUCB bending above static `No Adaptation` as hidden modality preferences are learned.
4. **Figure 3 — Precision@5 & NDCG@5 Comparison (`docs/figures/fig3_metrics_bar.png`):** Compares top-5 ranking quality across Random, Popularity, No Adaptation, No Clustering, and Full Hybrid.

---

## 12. Outcome of the Work
This project produced three concrete deliverables ready for academic evaluation and future human-subject extension:
1. **Public Open-Source Software Prototype:** Complete modular Python and Streamlit web application (`app.py`, 12 `src/` modules, 32-exercise reviewed catalogue, 500-user seeded synthetic population, and 30 passing `pytest` tests) hosted publicly at https://github.com/Pavan-K-2007/exercise-recommender.
2. **IEEE Conference Paper Manuscript:** Full two-column IEEE paper (*"Personalised Exercise Recommendation Using Machine Learning: A Safe, Adaptive and Explainable Hybrid Approach"*) compiled in Word (`IEEE_Paper_Personalised_Exercise_Recommendation.docx`), LaTeX (`docs/IEEE_Paper.tex`), and Markdown (`docs/IEEE_Paper.md`).
3. **Foundation for Phase 6 Supervised Usability Validation:** Documented codebase, logged experiment provenance (`data/experiment_runs.jsonl`), and clear safety disclaimers ready for an institutional-ethics-approved pilot study with campus exercisers and certified fitness trainers.
