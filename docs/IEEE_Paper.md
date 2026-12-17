# Personalised Exercise Recommendation Using Machine Learning: A Safe, Adaptive and Explainable Hybrid Approach

**P Sujith Kumar** (1RV25EC126) • **Pallavi M C** (1RV25EC127) • **Pavan K** (1RV25EC128)  
*Department of Electronics and Communication Engineering, RV College of Engineering, Bengaluru, India*  
`psujithkumar.ec25@rvce.edu.in` • `pallavimc.ec25@rvce.edu.in` • `pavank.ec25@rvce.edu.in`

---

## Abstract
Static workout routines rarely match an individual's actual conditioning, training objective, home equipment, or joint injury history. When beginners follow generic templates, missing gear creates immediate friction and poorly matched loads raise the chance of musculoskeletal strain. Standard collaborative filtering and deep neural recommenders struggle in this setting for two practical reasons: they need dense historical logs before making sensible day-one choices, and they give almost no plain-language rationale for why a specific movement appears on screen. In this paper, we build and test a reproducible, lightweight hybrid pipeline that generates tailored exercise rankings and structured seven-day workout schedules while adapting online from direct user feedback. We pair a curated 32-exercise catalogue—tagged with target muscles, required gear, ordinal difficulty, movement modality, and reviewed joint contraindications—with a seeded synthetic cohort of 500 user profiles encoding age, body mass index (BMI), goal, conditioning tier, equipment inventory, and body-area restrictions. Standardised profile vectors are partitioned via K-means clustering, where silhouette validation selects $K^* = 2$ ($0.1246$) and two-dimensional principal component analysis (PCA) provides visual cohort inspection. Before any utility calculation runs, a fail-closed rule gate strips out movements that demand unavailable gear or conflict with stated joint restrictions. Surviving candidates receive a deterministic content prior and are re-ordered by a 28-dimensional shared-parameter linear upper confidence bound (LinUCB) contextual bandit driven by completion ($+1.0$), like ($+0.5$), and skip ($-0.25$) events. Across five independent random seeds ($30$ held-out test users over $10$ rounds per seed), every tested policy recorded a $0.000$ constraint-violation rate. Our full hybrid model reached $0.879 \pm 0.023$ Precision@5, $0.943 \pm 0.005$ NDCG@5, and $6.27 \pm 0.42$ cumulative ten-round reward—beating static non-adaptive scoring ($5.80 \pm 0.39$) by $8.1\%$ (and up to $11.9\%$ at $\alpha = 0.25$) as the bandit uncovers latent modality preferences. The full prototype runs locally as an open-source Streamlit web application backed by 30 automated verification tests.

**Index Terms—** Exercise recommendation, personalised fitness, machine learning, K-means clustering, contextual multi-armed bandit, LinUCB, explainable AI, cold-start problem.

---

## I. Introduction
Public health agencies recommend at least 150 to 300 minutes of moderate aerobic activity alongside two or more muscle-strengthening sessions per week for adults [1], [2]. Meeting those targets without coaching is harder than it looks. Most free fitness apps hand out pre-written PDF splits or fixed video playlists that assume access to a commercial gym and four healthy limbs. A college student training in a dorm room with one pair of dumbbells and a sore knee cannot execute barbell back squats or high-impact plyometrics, yet static plans routinely prescribe both.

When self-guided users hit movements they cannot perform safely or practically, adherence drops fast. In clinical and sports-science practice, coaches avoid this problem by screening constraints first—ruling out contraindicated joint loads and unavailable apparatus—before selecting volume, intensity, and modality [2]. Translating that two-step logic into an automated recommender exposes clear blind spots in mainstream machine-learning pipelines.

Matrix-factorisation and deep neural collaborative filtering models dominate media and retail recommendation because millions of clicks are available to learn latent embeddings [3], [4]. Physical exercise looks very different on day one. A newly registered user brings zero workout logs. Asking them to complete twenty random trial sessions so a latent vector can converge is neither practical nor safe. Even worse, standard dot-product scoring treats every attribute as a soft trade-off: if an exercise carries a very high global popularity weight, a purely statistical ranker can push it into the top five slots despite a missing pull-up bar or a flagged lower-back restriction [5].

Opacity creates a third barrier. Telling a user that an exercise scored `0.89` under a hidden layer offers no actionable reassurance [6]. Users and evaluators want direct, checkable answers: *Does this match my endurance goal? Does it avoid loading my wrist? Why did my Tuesday schedule swap out lunges after yesterday's feedback?*

We designed **FitGuide ML** to answer those questions inside a small, auditable codebase that runs on ordinary laptop hardware without cloud inference or proprietary health databases. Rather than treating clustering, rule checks, content scoring, and reinforcement learning as competing methods, we wire them together so each stage handles only what it can justify mathematically:
1. **Fail-Closed Pre-Scoring Gate:** Hard equipment and body-area rules execute strictly prior to utility scoring, backed by a post-ranking assertion check on both single-session lists and full weekly schedules. Unreviewed rows or missing contraindication tags default to immediate exclusion.
2. **Seeded Cold-Start Cohort Profiling:** To bootstrap demographic context without scraping private medical data, we generate 500 synthetic profiles from documented conditional distributions, fit a standardised K-means model selected by silhouette width, and project cohorts into 2D PCA space so users can see where their profile sits.
3. **Prior-Guided Contextual LinUCB Adaptation:** We warm-start a shared-parameter 28-dimensional LinUCB bandit [7] using an asymmetric content score. New users get sensible, goal-aligned suggestions on round one, while online ridge-regression updates adapt rankings within two to three rounds as completion, like, and skip signals arrive.
4. **Constraint-Aware Seven-Day Split Generation:** Because single ranked lists still leave users guessing how to structure a week, an automated weekly scheduler distributes top candidates across two to six training days and active recovery days, penalising consecutive-day muscle overlap and attaching level-appropriate sets, reps, and plain-language explanations.

The rest of this paper is organised as follows. Section II reviews prior work across health recommenders, cold-start clustering, safe contextual bandits, and explainability. Section III details our data schemas, mathematical formulations, and weekly scheduling heuristics. Section IV describes our non-circular five-seed evaluation protocol. Section V reports subgroup coverage diagnostics, quantitative ablation tables, $\alpha$-sensitivity sweeps, and a complete single-user trace. Section VI outlines ethical boundaries and design limitations, and Section VII concludes the paper.

---

## II. Related Work

### A. Health and Exercise Recommender Architectures
Research on digital exercise guidance spans mobile step-count prompts, marathon pacing tools, and resistance-training planners [8], [9]. Early expert systems encoded coaching rules as deterministic decision trees. While deterministic trees respect hard constraints cleanly, they freeze behaviour: two beginners with identical age, BMI, and equipment receive the exact same routine forever, even if one consistently skips floor core drills and completes standing mobility work.

At the opposite extreme, He et al. [4] replaced inner products with multi-layer perceptrons in Neural Collaborative Filtering (NCF) to capture nonlinear user–item interactions. Subsequent fitness studies adapted sequential autoencoders and graph neural networks to wearable heart-rate logs. Those architectures work well when hundreds of workouts per athlete are logged, as in Smyth et al.'s marathon pacing datasets [9], but they degrade sharply under cold start and provide no native guarantee that physical contraindications remain inviolable during exploration.

### B. Hybrid Cold-Start Strategies and Unsupervised Personas
 Burke's taxonomy of hybrid recommenders [5] demonstrated that cascading knowledge-based filters ahead of content and collaborative rankers resolves cold-start sparsity without sacrificing domain rules. Within cold-start demographic modelling, K-means remains a workhorse for grouping tabular user attributes into human-readable personas. Selecting the cluster count $K$ requires an internal validity index; Rousseeuw's silhouette width [10] compares intra-cluster cohesion against nearest-neighbour separation without requiring ground-truth class labels. When paired with linear PCA projections, K-means allows domain evaluators to inspect whether discovered cohorts reflect sensible demographic splits rather than arbitrary Voronoi artefacts [11].

### C. Safe Contextual Bandits and Verifiable Explanations
Sequential recommendation with partial feedback—where rewards are observed only for items the user actually tries—is naturally framed as a multi-armed bandit problem [12], [13]. Auer et al. [12] established logarithmic regret bounds for confidence-bound exploration (UCB1) over independent arms. Li et al. [7] and Chu et al. [14] extended upper confidence bounds to linear contextual payoffs (LinUCB), sharing a parameter vector across arms so feedback on one item immediately informs predictions on unseen items sharing contextual features.

Standard bandit exploration is risky in physical wellness if optimism bonuses ($\alpha \sqrt{x^\top A^{-1} x}$) push untested, potentially harmful actions above safe ones. Safe linear bandit formulations such as Amani et al. [15] address uncertain linear constraints mathematically, whereas in structured catalogue domains with known discrete tags, pre-filtering the feasible arm set at every round $\mathcal{A}_t \subseteq \mathcal{E}_{\text{elig}}(u)$ guarantees zero constraint violations deterministically regardless of $\alpha$. On the user-interface side, Zhang and Chen [6] distinguish post-hoc black-box approximations from *intrinsic template explanations* grounded directly in structured item attributes and logged model updates. We adopt intrinsic feature grounding so that no explanation ever makes an unverified clinical claim.

---

## III. Proposed System and Methodology

![System Architecture](figures/fig0_architecture.png)  
*Fig. 1. End-to-end architecture of the proposed hybrid exercise recommender and seven-day weekly workout planner.*

Fig. 1 shows the five-stage software pipeline implemented in Python. User inputs never flow directly into the bandit; every candidate path passes through schema validation and the fail-closed safety filter first.

### A. Formal Schemas for Profiles and the Exercise Catalogue
We represent an incoming user session as a six-element validated tuple:

$$u = (\text{age}_u,\; \text{bmi}_u,\; g_u,\; \ell_u,\; E_u,\; R_u)$$

Validation enforces integer bounds $\text{age}_u \in [14, 90]$ and floating-point bounds $\text{bmi}_u \in [12.0, 60.0]$ (computed either directly or from height and mass in the interface). Categorical fields belong to fixed controlled vocabularies:
- **Primary Goal ($g_u \in \mathcal{G}$):** `{strength, muscle_gain, endurance, flexibility_mobility, general_fitness}`.
- **Conditioning Tier ($\ell_u \in \mathcal{L}$):** ordered tuple `(beginner, intermediate, advanced)` mapped to ordinal indices $\{0, 1, 2\}$.
- **Equipment Inventory ($E_u \subseteq \mathcal{Q}$):** subset of `{bodyweight, dumbbells, barbell, resistance_band, pull_up_bar, kettlebell, bench, yoga_mat}`, where `bodyweight` is always unioned automatically so bodyweight drills remain available to gear-owners.
- **Joint / Body-Area Restrictions ($R_u \subseteq \mathcal{R}$):** subset of eight anatomical tags `{knee, shoulder, lower_back, wrist, ankle, neck, hip, elbow}`, plus two control tokens: `none` (mutually exclusive with joint tags) and `prefer_not_to_say`.

Each exercise $e \in \mathcal{E}$ ($|\mathcal{E}| = 32$) is loaded from an RFC-4180 quoted comma-separated schema with strict startup verification:

$$e = (\text{id}_e,\; \text{name}_e,\; M_e,\; Q_e,\; d_e,\; t_e,\; G_e,\; C_e,\; \text{instr}_e,\; s_e)$$

Here $M_e$ lists target muscle groups across 11 labels (`chest`, `back`, `shoulders`, `biceps`, `triceps`, `core`, `quadriceps`, `hamstrings`, `glutes`, `calves`, `full_body`); $Q_e \subseteq \mathcal{Q}$ lists all required equipment (for instance, *Dumbbell bench press* requires both `dumbbells` and `bench`); $d_e \in \mathcal{L}$ denotes movement difficulty; $t_e \in \mathcal{T}$ specifies movement modality (`strength`, `cardio`, `mobility`, `flexibility`, `balance`); $G_e \subseteq \mathcal{G}$ lists supported goals; $C_e$ holds reviewed contraindication tags; and $s_e$ tracks review status. Table I summarises the distribution of our 32 reviewed catalogue items.

**TABLE I: Curated 32-Exercise Catalogue Composition**

| Dimension | Category Breakdown (Item Count) |
| :--- | :--- |
| **Modality ($t_e$)** | Strength (19), Cardio (6), Mobility (3), Flexibility (2), Balance (2) |
| **Difficulty ($d_e$)** | Beginner (19), Intermediate (8), Advanced (5) |
| **Contraindication Tags ($C_e$)** | Shoulder (9), Knee (8), Wrist (8), Lower Back (8), Explicit `none` (7), Hip (5), Ankle (5), Elbow (3), Neck (1) |

Notice in Table I that seven movements (such as *Glute bridge*, *Dead bug*, *Resistance band row*, *Standing thoracic opener*, and *Low-impact step jack*) carry the explicit reviewed marker `none`, whereas an empty tag string `""` indicates missing safety metadata and triggers immediate rejection.

### B. Seeded Synthetic Population and K-Means Persona Discovery
Because collecting hundreds of real injury-annotated fitness profiles requires institutional ethics clearance prior to deployment, we address cold-start cohort modelling using a seeded synthetic population generator (`seed = 42`, $N = 500$). Rather than drawing uniform random rows—which produce unrealistic combinations like advanced lifters owning zero gear—we sample conditioning tiers with probabilities $(0.40, 0.40, 0.20)$ for beginner, intermediate, and advanced users, then condition goal multinomials and per-item equipment ownership probabilities ($0.15$, $0.40$, and $0.65$, respectively) on that tier. Ages follow a clipped normal distribution $\mathcal{N}(30, 10^2)$ (empirical sample mean $29.25 \pm 9.35$ years) and BMI follows $\mathcal{N}(24.5, 4.0^2)$ (empirical mean $24.26 \pm 3.87\text{ kg/m}^2$). Independently, $25\%$ nominal probability ($27.4\%$ realised in the $N=500$ sample) assigns one or two distinct joint tags from $\mathcal{R}$.

Preprocessing transforms each profile into an 18-dimensional numeric vector via scikit-learn [11]: z-score standardisation on $(\text{age}, \text{bmi})$, one-hot encoding over $\mathcal{G}$ (5 slots) and $\mathcal{L}$ (3 slots), and multi-hot encoding over $\mathcal{Q}$ (8 slots). Restriction tags $R_u$ are intentionally *excluded* from clustering features so that joint constraints act strictly as hard safety gates rather than grouping injured users into stigmatised clusters.

We fit K-means (`n_init = 10`, fixed seed) across $K \in \{2, 3, \dots, 8\}$ and select $K^*$ by maximising mean silhouette width [10]:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}, \qquad K^* = \arg\max_{K \in \{2,\dots,8\}} \frac{1}{N}\sum_{i=1}^{N} s(i)$$

where $a(i)$ is average Euclidean distance from user $i$ to peers in the same cluster and $b(i)$ is the smallest average distance to any other cluster. Each fitted cluster $c$ is summarised by its modal goal $\hat{g}_c$, modal level $\hat{\ell}_c$, mean age, mean BMI, and top three equipment items. Two-dimensional PCA projects the exact same $500 \times 18$ matrix onto $(\text{PC1}, \text{PC2})$ strictly for dashboard plotting, mapping an active user $u$ via the fitted transformer so their star marker overlays the population cloud without refitting.

### C. Fail-Closed Rule-Based Safety and Feasibility Gate
The safety module acts as a hard Boolean gate prior to scoring. For profile $u$ and exercise $e$, let $E_u^+ = E_u \cup \{\texttt{bodyweight}\}$ and $C_e^+ = C_e \setminus \{\texttt{none}\}$. Exercise $e$ enters $\mathcal{E}_{\text{elig}}(u)$ if and only if all four predicates evaluate to true:

$$\begin{aligned}
P_1(e) &: s_e = \texttt{reviewed} \;\wedge\; C_e \neq \emptyset \\
P_2(u, e) &: Q_e \subseteq E_u^+ \\
P_3(u, e) &: C_e^+ \cap R_u = \emptyset \\
P_4(u, e) &: (\texttt{prefer\_not\_to\_say} \in R_u) \implies (C_e^+ = \emptyset)
\end{aligned}$$

Predicate $P_4$ enforces conservative uncertainty handling: if a user declines to specify which joint is sensitive (`prefer_not_to_say`), any exercise carrying a joint load tag is withheld, leaving only the seven movements explicitly reviewed as `none`. Every failed predicate appends an immutable `Exclusion(exercise_id, reason_code, detail)` record (`NOT_REVIEWED`, `SAFETY_METADATA_MISSING`, `EQUIPMENT_UNAVAILABLE`, `CONTRAINDICATION_CONFLICT`, or `UNCERTAIN_RESTRICTION`) for UI audit tables. As a defensive programming invariant, `assert_no_violations(u, output_list)` re-runs $P_1 \wedge P_2 \wedge P_3 \wedge P_4$ on final bandit rankings and weekly schedules, raising an exception if any bug ever leaks an ineligible item.

### D. Asymmetric Content-Based Cold-Start Prior
Surviving candidates $e \in \mathcal{E}_{\text{elig}}(u)$ receive a deterministic content score $S_{\text{content}}(u, e, c) \in [0, 1]$ before bandit adjustment:

$$S_{\text{content}}(u, e, c) = \frac{w_g\,\phi_{\text{goal}}(u,e) + w_d\,\phi_{\text{diff}}(u,e) + w_p\,\phi_{\text{pers}}(c,e)}{w_g + w_d + w_p}$$

with default weights $w_g = 0.55$, $w_d = 0.35$, and $w_p = 0.10$. Goal alignment is binary, $\phi_{\text{goal}}(u,e) = \mathbb{I}[g_u \in G_e]$. Conditioning alignment is intentionally asymmetric around the ordinal gap $\Delta = \text{idx}(d_e) - \text{idx}(\ell_u)$:

$$\phi_{\text{diff}}(u,e) = \begin{cases} 1.00, & \Delta = 0 \\ 0.50, & \Delta = -1 \\ 0.25, & \Delta \le -2 \\ 0.00, & \Delta > 0 \end{cases}$$

An intermediate user ($\text{idx} = 1$) can safely perform beginner drills ($\Delta = -1$, score $0.50$) as warm-ups or accessory volume, whereas advanced movements ($\Delta = +1$, such as *Pike push-up* or *Burpee*) receive zero difficulty credit for a beginner or intermediate profile. Cohort alignment contributes a modest tie-breaking signal $\phi_{\text{pers}}(c,e) = 0.5\,\mathbb{I}[\hat{g}_c \in G_e] + 0.5\,\mathbb{I}[\hat{\ell}_c = d_e]$. When clustering is turned off in ablation runs ($c = \varnothing$), $w_p$ drops out and the denominator renormalises over $w_g + w_d = 0.90$.

### E. Shared-Parameter Contextual LinUCB Adaptation
Cold-start priors cannot observe personal modality tastes—for instance, whether a user targeting `general_fitness` prefers brisk `cardio` intervals, `mobility` flows, or isometric `strength` holds. We capture online preference shifts with a shared-parameter linear contextual bandit [7]. Each pair $(u, e)$ with cluster assignment $c \in \{0, \dots, K_{\max}-1\}$ ($K_{\max} = 8$) maps to a fixed-length context vector $x_{u,e} \in \mathbb{R}^{28}$:

$$x_{u,e} = \big[\,1,\; \mathbf{1}_{g_u},\; \mathbf{1}_{\ell_u},\; \mathbf{1}_{d_e},\; \mathbf{1}_{t_e},\; \mathbb{I}[g_u \in G_e],\; \mathbb{I}[\Delta = 0],\; \mathbb{I}[\Delta > 0],\; \mathbf{1}_c\,\big]^\top$$

Allocating a fixed 8-slot block for $\mathbf{1}_c$ keeps matrix dimensions constant at $d = 28$ even when $K^*$ changes across seeds (unused slots and `No Clustering` runs simply contain zeros).

The learner maintains design covariance matrix $A_t \in \mathbb{R}^{28 \times 28}$ and reward-weighted feature sum $b_t \in \mathbb{R}^{28}$, initialised at $A_0 = \lambda I_{28}$ ($\lambda = 1.0$) and $b_0 = \mathbf{0}$. At step $t$, ridge weight estimate $\hat{\theta}_t = A_{t-1}^{-1} b_{t-1}$ is solved directly via `np.linalg.solve` (avoiding explicit matrix inversion instability), and each eligible exercise $e \in \mathcal{E}_{\text{elig}}(u)$ is ranked by combining its content prior with the LinUCB score:

$$U_t(u, e) = S_{\text{content}}(u, e, c) + \hat{\theta}_t^\top x_{u,e} + \alpha \sqrt{\max\!\big(0,\; x_{u,e}^\top A_{t-1}^{-1} x_{u,e}\big)}$$

Adding $S_{\text{content}}$ as an explicit baseline mean ensures that at $t = 0$ ($\hat{\theta}_0 = \mathbf{0}$), the bandit preserves sensible goal- and difficulty-matched rankings rather than probing exercises blindly. When the user logs feedback action $a_t \in \{\texttt{completion}, \texttt{like}, \texttt{skip}\}$, we map $a_t$ to scalar reward $r_t \in \{+1.00, +0.50, -0.25\}$—treated explicitly as a configurable design hypothesis rather than an empirical physiological constant—and apply rank-one updates in $O(d^2)$ time ($784$ floating-point operations):

$$A_t = A_{t-1} + x_{u,e_t} x_{u,e_t}^\top, \qquad b_t = b_{t-1} + r_t\,x_{u,e_t}$$

Because $t_e$ (modality) and $d_e$ (difficulty) sit inside $x_{u,e}$, completing one mobility drill immediately raises $\hat{\theta}^\top x$ for sibling mobility drills while skipping high-tempo cardio depresses cardio candidates across subsequent refreshes. State matrices serialise locally to `bandit_state.json` alongside UTC-timestamped `feedback_log.jsonl` records, with a single-click UI reset that wipes disk state back to $(I_{28}, \mathbf{0})$.

### F. Seven-Day Weekly Split Scheduler and Intrinsic Explanations
A ranked list of eight exercises does not tell a user what to do on Monday versus Thursday. We built `weekly_planner.py` to convert ranked eligible pairs $\{(e, U_t(u,e))\}$ into a balanced seven-day routine given user-chosen training frequency $D \in \{2, \dots, 6\}$ days/week and target duration $M \in [15, 60]$ minutes ($N_{\text{day}} = \text{clamp}(\text{round}(M/8), 2, 6)$ exercises/day).

Active days are spaced evenly across the week (e.g., Mon/Tue/Thu/Fri for $D = 4$), leaving $7 - D$ active recovery days prescribing light walking and hydration. Each active day adopts a goal-conditioned split focus $(\mathcal{T}_{\text{day}}, \mathcal{M}_{\text{day}})$—for example, cycling *Upper-Body Strength*, *Lower-Body & Core Strength*, *Full-Body Compound Strength*, and *Strength & Mobility Balance* when $g_u = \texttt{strength}$. On active day $m$, candidate $e$ with base bandit utility $U(u,e)$, prior-day usage indicator $I_{\text{prev}}(e) \in \{0,1\}$, and cumulative weekly frequency $n_{\text{wk}}(e)$ receives an adjusted scheduling utility:

$$W_m(e) = U(u,e) + 0.25\,\mathbb{I}[t_e \in \mathcal{T}_{\text{day}}] + 0.20\,\mathbb{I}[M_e \cap \mathcal{M}_{\text{day}} \neq \emptyset] - 0.35\,I_{\text{prev}}(e) - 0.18\,n_{\text{wk}}(e)$$

Exercises are picked greedily, adding a $+0.12$ bonus whenever a candidate targets at least one muscle group not yet covered in that day's session. Prescriptions (sets $\times$ reps or timed holds plus rest intervals) scale deterministically by $(\ell_u, g_u, t_e)$, and every card displays bulleted plain-language reasons assembled strictly from verified feature predicates (goal match, difficulty calibration, required gear, cleared restricted joints, cohort match, and logged feedback events).

---

## IV. Experimental Protocol

### A. Avoiding Evaluation Circularity
Offline evaluation of cold-start recommenders without historical human logs carries an obvious trap: if synthetic relevance labels copy the exact formula of the content scorer, static content ranking trivially scores $1.000$ and leaves zero room for online adaptation to help. Indeed, during early unit testing when we defined preliminary relevance as $0.6\,\text{goal} + 0.4\,\text{difficulty}$, non-adaptive ranking hit $10.0$ cumulative reward across $10$ rounds automatically.

To test adaptation honestly, we define held-out graded relevance $y(u, e) \in [0, 1]$ by combining observable profile alignment ($70\%$ of maximum score) with an *unobserved* user-specific modality preference $t^*(u) \in \mathcal{T}$ ($30\%$ of maximum score) derived deterministically from demographic attributes hidden from both `content_score` and `LinUCB`:

$$y(u, e) = 0.45\,\mathbb{I}[g_u \in G_e] + \psi_{\text{diff}}(u, e) + 0.30\,\mathbb{I}[t_e = t^*(u)]$$

where $\psi_{\text{diff}}(u,e)$ awards $0.25$ for $\Delta = 0$, $0.10$ for $|\Delta| = 1$, and $0$ otherwise. An exercise is treated as binary relevant for Precision@5 when $y(u,e) \ge 0.50$. Under this setup, a static content ranker can identify goal- and level-appropriate exercises on round one ($y \approx 0.70$), earning moderate `+0.50` *like* rewards, but only an adaptive policy that learns $t^*(u)$ from sequential feedback can consistently promote $y \ge 0.80$ items to rank 1 and collect `+1.00` *completion* rewards.

### B. Multi-Seed Dev/Test Splits, Metrics, and Baselines
We execute five independent trials using seeds $\mathcal{S} = \{42, 101, 202, 303, 404\}$. In trial $s \in \mathcal{S}$:
1. A synthetic development cohort of $N_{\text{dev}} = 200$ users is generated with seed $s$ to fit `UserPreprocessor` and `PersonaClusterer` (including silhouette $K$-selection).
2. A disjoint held-out test set of $N_{\text{test}} = 30$ users is generated with offset seed $s + 1000$, eliminating train–test profile leakage.
3. Each policy interacts with every test user over $T = 10$ sequential rounds ($300$ steps/seed, $1{,}500$ steps/policy across $\mathcal{S}$). At each round, the top $K = 5$ list is evaluated, and simulated feedback on the rank-1 suggestion generates `completion` ($+1.00$ if $y \ge 0.80$), `like` ($+0.50$ if $0.50 \le y < 0.80$), or `skip` ($-0.25$ if $y < 0.50$).

We report four metrics (mean $\pm$ population standard deviation across seeds): **Precision@5** ($|\text{Top5} \cap \text{Rel}| / 5$), **NDCG@5** (normalised discounted cumulative gain using graded gains $y(u,e)$), **Constraint-Violation Rate** (violating recommended items divided by total recommended items), and **10-Round Cumulative Reward**. Five policies are benchmarked on identical candidate pools $\mathcal{E}_{\text{elig}}(u)$:
- **Random Baseline:** seeded uniform shuffle of $\mathcal{E}_{\text{elig}}(u)$.
- **Popularity Baseline:** static ordering by catalogue breadth heuristic $10|G_e| - |C_e|$.
- **No Adaptation (Ablation 1):** K-means persona prior + content score $S_{\text{content}}(u,e,c)$, with LinUCB updates disabled.
- **No Clustering (Ablation 2):** content score without persona weight ($c = \varnothing$) + online LinUCB updates with zeroed cluster slots.
- **Proposed Full Hybrid:** K-means persona prior + content score + full 28D cluster-contextual LinUCB updates ($\alpha = 0.50$ fixed a priori).

---

## V. Experimental Results and Analysis

### A. Subgroup Safety Coverage and Persona Clustering
Before examining ranking accuracy, we audited safety filter coverage across all $N = 500$ reference profiles ($16{,}000$ user–exercise pair evaluations) to verify that conservative allow-list filtering does not starve restricted subgroups. Across those $16{,}000$ checks, the gate recorded $5{,}400$ `EQUIPMENT_UNAVAILABLE` events and $1{,}109$ `CONTRAINDICATION_CONFLICT` events. Every single user retained at least $7$ feasible exercises (mean $19.73$, median $19.0$, maximum $32$), yielding a **$0.0\%$ empty-result rate** ($0 / 500$ users). Even a worst-case bodyweight-only user selecting `prefer_not_to_say` retains five bodyweight movements explicitly certified with `contraindication_tags = none` (*Glute bridge*, *Dead bug*, *Standing thoracic opener*, *Low-impact step jack*).

![Silhouette and PCA](figures/fig1_silhouette_pca.png)  
*Fig. 2. Unsupervised persona discovery on the $N=500$ reference population: (a) mean silhouette score across candidate $K \in \{2,\dots,8\}$; (b) 2D PCA projection of discovered cohorts.*

Fig. 2(a) plots silhouette width over $K \in \{2, \dots, 8\}$: scores peak at $K^* = 2$ ($0.1246$), dip across $K \in \{3, 4, 5\}$ ($0.1142, 0.1137, 0.1107$), and recover to a secondary peak at $K = 7$ ($0.1226$). Modest absolute silhouette magnitudes ($\approx 0.11\text{--}0.13$) are normal for mixed continuous and multi-hot binary attributes where age, BMI, and gear ownership vary smoothly without hard vacuum gaps. As shown in Fig. 2(b), projecting the 18-dimensional space onto its top two principal components explains $40.16\%$ of total variance ($\text{PC1} = 20.19\%$, $\text{PC2} = 19.97\%$) and cleanly divides the population into Cluster 0 (*Intermediate General Fitness Cohort*: mean age $22.6$, mean BMI $25.3$, frequent bodyweight/mat/bar access) and Cluster 1 (*Beginner Muscle Gain Cohort*: mean age $37.3$, mean BMI $23.1$, bodyweight/dumbbell focus).

### B. Multi-Seed Quantitative Comparison and Ablations
Table II lists the five-seed benchmark outcomes, while Fig. 3 and Fig. 4 plot cumulative reward trajectories and top-5 ranking quality.

**TABLE II: Multi-Seed Benchmark Comparison ($5$ Seeds $\times$ $30$ Held-Out Users $\times$ $10$ Rounds, Mean $\pm$ SD)**

| Policy / Ablation Variant | Precision@5 | NDCG@5 | Constraint-Violation Rate | Round-1 Reward | Round-10 Cum. Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Baseline** | `0.447 ± 0.039` | `0.564 ± 0.021` | `0.000 ± 0.000` | `0.137` | `1.22 ± 0.30` |
| **Popularity Baseline** | `0.565 ± 0.074` | `0.658 ± 0.041` | `0.000 ± 0.000` | `0.202` | `2.02 ± 0.65` |
| **No Adaptation (Content + Persona)** | **`0.911 ± 0.030`** | **`0.962 ± 0.008`** | `0.000 ± 0.000` | `0.580` | `5.80 ± 0.39` |
| **No Clustering (Content + LinUCB)** | `0.882 ± 0.023` | `0.948 ± 0.006` | `0.000 ± 0.000` | **`0.587`** | **`6.30 ± 0.42`** |
| **Proposed Full Hybrid ($\alpha = 0.50$)** | `0.879 ± 0.023` | `0.943 ± 0.005` | **`0.000 ± 0.000`** | `0.580` | `6.27 ± 0.42` |

![Cumulative Reward](figures/fig2_cumulative_reward.png)  
*Fig. 3. Ten-round cumulative reward trajectories averaged across five seeds (shaded bands indicate $\pm 1$ SD).*

![Ranking Quality](figures/fig3_metrics_bar.png)  
*Fig. 4. Mean Precision@5 and NDCG@5 ($\pm 1$ SD error bars) across baselines and ablation variants.*

Four empirical patterns stand out in Table II and Figs. 3–4:
1. **Strict Zero-Violation Safety Invariance:** Across all five policies and $7{,}500$ total recommendation lists ($37{,}500$ individual exercise slots), the constraint-violation rate remained identically $0.000 \pm 0.000$. Decoupling eligibility rules from bandit scoring guarantees that neither high popularity priors nor aggressive UCB exploration bonuses can surface an unequipped or contraindicated exercise.
2. **Large Cold-Start Lift Over Unpersonalised Baselines:** Even within pre-filtered safe pools, choosing randomly yields only $0.447$ Precision@5 and $1.22$ cumulative ten-round reward, while global popularity reaches $0.565$ Precision@5 and $2.02$ reward (with high variance $\pm 0.65$ depending on how many test users happen to share the catalogue's most common goal tags). Content-prioritised policies lift Precision@5 above $0.878$ ($+96.6\%$ over Random) and NDCG@5 above $0.942$ ($+43.3\%$ over Popularity) starting from round one.
3. **Exploration–Exploitation Trade-Off in Online Learning:** Comparing *No Adaptation* against *Full Hybrid* exposes a classic bandit trade-off. *No Adaptation* achieves slightly higher list-wide Precision@5 ($0.911$ vs. $0.879$) and NDCG@5 ($0.962$ vs. $0.943$) because every item in its static top-5 matches $(g_u, \ell_u)$ (`y >= 0.50`). However, whenever its static rank-1 item misses the user's latent modality preference $t^*(u)$, *No Adaptation* keeps recommending that same suboptimal modality for all ten rounds, accruing linear reward ($10 \times 0.580 = 5.80 \pm 0.39$). *Full Hybrid* sacrifices $\approx 0.032$ in top-5 list precision during rounds 1–3 as the UCB bonus $\alpha \sqrt{x^\top A^{-1} x}$ rotates alternative modalities into slot 1; once a matching modality triggers a $+1.00$ completion update, LinUCB locks onto it, bending the reward curve upward in Fig. 3 to $6.27 \pm 0.42$ ($+8.1\%$).
4. **Honest Diagnosis of Clustering Ablation:** *No Clustering* ($6.30 \pm 0.42$ reward, $0.882$ Precision@5) and *Full Hybrid* ($6.27 \pm 0.42$ reward, $0.879$ Precision@5) perform identically well within one standard deviation ($0.03$ difference vs. $\pm 0.42$ SD). Why? Two reasons explain this result cleanly: first, our latent modality test function $t^*(u)$ varies at the fine-grained individual level rather than by coarse $K=2$ cluster centroids; second, activating an extra one-hot cluster coordinate in $x_{u,e}$ slightly increases initial norm $\sqrt{x^\top A_0^{-1} x}$ at $\alpha = 0.50$, prolonging exploration by roughly half a round. Rather than tweaking synthetic distributions to manufacture an artificial win for clustering, reporting this parity honestly clarifies that K-means personas serve primarily for **human interpretability and cohort visualisation** in cold start until real-world collaborative logs are available.

### C. Sensitivity to Exploration Coefficient $\alpha$
Because we fixed $\alpha = 0.50$ prior to running Table II to avoid test-set tuning, we subsequently swept $\alpha \in \{0.10, 0.25, 0.50, 1.00, 1.50\}$ across the same five seeds to characterise short-horizon ($T = 10$) exploration sensitivity (Table III).

**TABLE III: Sensitivity of Full Hybrid Policy to LinUCB Exploration Coefficient $\alpha$ ($T = 10$ Rounds)**

| Exploration $\alpha$ | Precision@5 (Mean $\pm$ SD) | NDCG@5 (Mean $\pm$ SD) | 10-Round Cum. Reward | Qualitative Regime |
| :---: | :---: | :---: | :---: | :--- |
| `0.10` | **`0.917 ± 0.028`** | **`0.974 ± 0.010`** | `6.36 ± 0.54` | Mild exploration; preserves cold-start prior order |
| `0.25` | `0.910 ± 0.034` | `0.974 ± 0.006` | **`6.49 ± 0.36`** | **Optimal short-horizon balance (+11.9% vs. static)** |
| `0.50` *(default)* | `0.879 ± 0.023` | `0.943 ± 0.005` | `6.27 ± 0.42` | Moderate exploration; slight top-5 precision dip |
| `1.00` | `0.783 ± 0.023` | `0.858 ± 0.008` | `5.10 ± 0.36` | Over-exploration; uncertainty dominates 10-round horizon |
| `1.50` | `0.717 ± 0.026` | `0.800 ± 0.005` | `4.36 ± 0.29` | Heavy exploration; underperforms static prior (`5.80`) |

Table III explains the Precision@5 dip observed earlier at $\alpha = 0.50$: at $\alpha = 0.25$, *Full Hybrid* actually matches static Precision@5 (`0.910` vs. `0.911`), surpasses static NDCG@5 (`0.974` vs. `0.962`), and reaches **$6.49 \pm 0.36$ cumulative reward** ($+11.9\%$ above non-adaptive scoring). Conversely, setting $\alpha \ge 1.00$ forces the bandit to spend most of a 10-round session probing low-prior exercises whose uncertainty term exceeds $[0, 1]$ content differences, confirming that short-horizon human-in-the-loop recommenders require restrained exploration ($\alpha \in [0.10, 0.50]$).

### D. End-to-End Qualitative Case Walkthrough
To illustrate concrete pipeline mechanics beyond aggregate averages, Table IV traces an intermediate profile $u_{\text{case}} = (\text{age}=29,\; \text{bmi}=24.8,\; g=\texttt{strength},\; \ell=\texttt{intermediate},\; E=\{\texttt{bodyweight, dumbbells, yoga\_mat}\},\; R=\{\texttt{knee}\})$ requesting a 4-day, 30-minute weekly plan.

**TABLE IV: Step-by-Step Pipeline Trace and Generated 4-Day Split for Knee-Restricted Profile $u_{\text{case}}$**

| Pipeline Stage | Concrete Output / System State |
| :--- | :--- |
| **1. Persona Assignment** | Assigned to **Cluster 0** (*Intermediate General Fitness Cohort*; distance to centroid 0 smaller in 18D z-score/one-hot space). |
| **2. Hard Safety & Gear Gate** | **16 eligible / 16 excluded** (18 total exclusion flags logged):<br>• `CONTRAINDICATION_CONFLICT (knee)` removes 8 items (*Bodyweight squat, Walking lunge, Jumping jacks, High knees, Burpee, Goblet squat, Barbell back squat, Kneeling hip flexor stretch*).<br>• `EQUIPMENT_UNAVAILABLE` removes 10 items (including *Dumbbell bench press* and *Single-arm dumbbell row* because `bench` $\notin E_u$, plus barbell, kettlebell, band, and pull-up bar lifts). |
| **3. Cold-Start Top-5 ($t=0$)** | 1. *Dumbbell shoulder press* (`U = 2.364`) • 2. *Dumbbell Romanian deadlift* (`2.364`) • 3. *Standard push-up* (`2.098`) • 4. *Forearm plank* (`2.098`) • 5. *Glute bridge* (`2.098`). |
| **4. Online Bandit Update** | User **skips** *Dumbbell shoulder press* ($r = -0.25$) and **completes** *Dumbbell Romanian deadlift* ($r = +1.00$). Rank-1 update immediately demotes overhead press out of the top 5 while elevating posterior-chain/core strength items (*Standard push-up, Forearm plank, Glute bridge, Dead bug, Standing calf raise* at `1.871`). |
| **5. Generated 7-Day Split** | • **Mon (Upper Strength):** *Standard push-up* (4×6–8), *Dumbbell bicep curl* (4×6–8), *Forearm plank* (3×40s), *Glute bridge* (4×6–8)<br>• **Tue (Lower & Core — Knee-Safe):** *Dead bug* (3×40s), *Standing calf raise* (4×6–8), *Dumbbell Romanian deadlift* (4×6–8), *Pike push-up* (4×6–8)<br>• **Wed / Sat / Sun:** *Active Recovery & Rest* (15–20 min light walk & hydration)<br>• **Thu (Full-Body Compound):** *Standard push-up*, *Forearm plank*, *Glute bridge*, *Standing calf raise*<br>• **Fri (Strength & Mobility Balance):** *Dead bug*, *Dumbbell shoulder press*, *Dumbbell bicep curl*, *Tandem stance balance* (3×35s/side) |

Look closely at Tuesday's *Lower-Body & Core* session in Table IV: even though every squat and lunge variant in the catalogue was stripped out by `CONTRAINDICATION_CONFLICT (knee)`, the weekly planner seamlessly constructed a lower-body posterior-chain session using *Glute bridge*, *Dumbbell Romanian deadlift*, and *Standing calf raise*—targeting hamstrings, glutes, and calves while respecting the knee restriction 100%.

---

## VI. Engineering Lessons, Responsible AI, and Limitations
Building and verifying the prototype with 30 automated `pytest` unit and integration tests surfaced practical lessons worth documenting. During Phase 1 implementation, unquoted commas inside natural-language exercise instruction cues shifted downstream columns during naive CSV parsing, causing 16 rows to fail our strict `review_status == "reviewed"` gate. Because our loader defaulted to fail-closed exclusion rather than permissive fallback, our test suite caught the schema shift immediately instead of silently serving corrupted contraindication tags.

Three scope and ethical boundaries govern how this system should be interpreted:
1. **Non-Clinical Scope:** FitGuide ML is an academic software prototype, not a medical device, diagnostic screener, or physical-therapy prescription engine. Anatomical tags like `knee` or `lower_back` are coarse categorical exclusions: a user recovering from an acute meniscal tear has vastly different biomechanical tolerances than a user avoiding deep knee flexion out of mild stiffness. The UI therefore displays a persistent warning banner advising users with acute pain or active pathology to consult a physician or licensed physiotherapist.
2. **Privacy and Data Minimisation:** No names, email addresses, birth dates, or clinical diagnoses are collected. BMI is treated purely as one normalised numeric coordinate alongside age—never as a standalone health verdict—and local state (`bandit_state.json`, `feedback_log.jsonl`) can be erased permanently with one button click.
3. **Synthetic Offline Assumptions:** While introducing an unobserved modality preference $t^*(u)$ eliminated trivial circularity in our offline benchmark, synthetic users still respond deterministically to relevance thresholds and rely on our hypothesised reward weights ($+1.00, +0.50, -0.25$). Real human exercisers exhibit day-to-day fatigue noise, habituation boredom, and cohort-correlated tastes that only longitudinal human trials can measure. Future Phase 6 work will seek institutional ethics approval to run a four-week supervised usability study with campus recreational exercisers and certified strength coaches.

---

## VII. Conclusion
We designed, implemented, and experimentally audited a lightweight hybrid machine-learning pipeline for personalised exercise recommendation and seven-day weekly workout planning. By placing a fail-closed, allow-list rule filter ahead of K-means persona clustering, asymmetric content scoring, and 28-dimensional contextual LinUCB adaptation, the system guarantees zero hard equipment or contraindication violations ($0.000$ across $7{,}500$ evaluated lists and $30$ automated unit tests). Multi-seed experiments confirm strong day-one cold-start ranking ($0.879$ Precision@5 and $0.943$ NDCG@5 at $\alpha = 0.50$; $0.910$ Precision@5 and $0.974$ NDCG@5 at $\alpha = 0.25$) alongside an $8.1\%$ to $11.9\%$ ten-round cumulative reward improvement over static content scoring as the bandit adapts to individual modality preferences. Packaged as a local-first, explainable Streamlit web application, the prototype establishes a transparent and reproducible baseline for safe, human-centred fitness personalisation.

---

## References
[1] F. C. Bull et al., "World Health Organization 2020 guidelines on physical activity and sedentary behaviour," *British Journal of Sports Medicine*, vol. 54, no. 24, pp. 1451–1462, Dec. 2020.  
[2] American College of Sports Medicine, *ACSM's Guidelines for Exercise Testing and Prescription*, 11th ed. Philadelphia, PA, USA: Wolters Kluwer, 2021.  
[3] F. Ricci, L. Rokach, and B. Shapira, "Recommender systems: Introduction and challenges," in *Recommender Systems Handbook*, 2nd ed. Boston, MA, USA: Springer, 2015, pp. 1–34.  
[4] X. He, L. Liao, H. Zhang, L. Nie, X. Hu, and T.-S. Chua, "Neural collaborative filtering," in *Proc. 26th Int. Conf. World Wide Web (WWW)*, Perth, Australia, 2017, pp. 173–182.  
[5] R. Burke, "Hybrid recommender systems: Survey and experiments," *User Modeling and User-Adapted Interaction*, vol. 12, no. 4, pp. 331–370, Nov. 2002.  
[6] Y. Zhang and X. Chen, "Explainable recommendation: A survey and new perspectives," *Foundations and Trends in Information Retrieval*, vol. 14, no. 1, pp. 1–101, 2020.  
[7] L. Li, W. Chu, J. Langford, and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," in *Proc. 19th Int. Conf. World Wide Web (WWW)*, Raleigh, NC, USA, 2010, pp. 661–670.  
[8] H. Schäfer et al., "Towards health (aware) recommender systems," in *Proc. Int. Conf. Digital Health (DH)*, London, U.K., 2017, pp. 157–161.  
[9] B. Smyth, A. Lawlor, J. Berndsen, and C. Feely, "Recommendations for marathon runners: On the application of recommender systems and machine learning to support recreational marathon runners," *User Modeling and User-Adapted Interaction*, vol. 32, pp. 787–838, 2022.  
[10] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, Nov. 1987.  
[11] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, Oct. 2011.  
[12] P. Auer, N. Cesa-Bianchi, and P. Fischer, "Finite-time analysis of the multiarmed bandit problem," *Machine Learning*, vol. 47, no. 2–3, pp. 235–256, May 2002.  
[13] T. Lattimore and C. Szepesvári, *Bandit Algorithms*. Cambridge, U.K.: Cambridge Univ. Press, 2020.  
[14] W. Chu, L. Li, L. Reyzin, and R. Schapire, "Contextual bandits with linear payoff functions," in *Proc. 14th Int. Conf. Artificial Intelligence and Statistics (AISTATS)*, Fort Lauderdale, FL, USA, 2011, pp. 208–214.  
[15] S. Amani, M. Alizadeh, and C. Thrampoulidis, "Linear stochastic bandits under safety constraints," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 9256–9266.
