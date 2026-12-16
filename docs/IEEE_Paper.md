# Personalised Exercise Recommendation Using Machine Learning: A Safe, Adaptive and Explainable Hybrid Approach

**P Sujith Kumar** (1RV25EC126) • **Pallavi M C** (1RV25EC127) • **Pavan K** (1RV25EC128)  
*Department of Electronics and Communication, RV College of Engineering (RVCE), Bengaluru, India*  
`psujithkumar.ec25@rvce.edu.in` • `pallavimc.ec25@rvce.edu.in` • `pavank.ec25@rvce.edu.in`

---

## Abstract
Generic workout plans overlook individual differences in fitness level, goals, available equipment and injury history, which can reduce adherence and increase the risk of injury. Existing personalised recommenders based on collaborative filtering or deep learning typically need large interaction histories and offer little explanation for their suggestions, which limits their usefulness for new users and in health settings. This paper presents a lightweight, reproducible hybrid pipeline that recommends exercises tailored to the individual, constructs balanced weekly workout schedules, and adapts rankings online from explicit user feedback. A structured 32-exercise catalogue, described by muscle group, equipment, difficulty, exercise type and reviewed contraindication metadata, is paired with a simulated population of 500 users characterised by age, body mass index (BMI), goal, fitness level, equipment access and injury constraints to address the cold-start problem. K-means clustering, with cluster count selected via silhouette analysis ($K=2$, score $0.1246$) and projected through principal component analysis (PCA), groups users into interpretable personas. A mandatory rule-based safety filter removes infeasible or contraindicated exercises prior to ranking, guaranteeing zero hard-constraint violations. Eligible exercises are scored using a transparent content prior and dynamically re-ranked via a contextual multi-armed bandit (LinUCB) updated from completion ($+1.0$), like ($+0.5$) and skip ($-0.25$) signals, while an automated scheduler distributes top candidates across a 7-day split with grounded plain-language explanations. Multi-seed evaluation ($5$ seeds, $30$ held-out test profiles, $10$ rounds) demonstrates a $0.000$ constraint-violation rate across all methods, Precision@5 of $0.879 \pm 0.023$, NDCG@5 of $0.943 \pm 0.005$, and an $8.1\%$ cumulative reward improvement ($6.27 \pm 0.42$ vs. $5.80 \pm 0.39$) over non-adaptive ranking when discovering unobserved user modality preferences.

**Index Terms—** Exercise recommendation, personalised fitness, machine learning, K-means clustering, contextual bandit, LinUCB, explainable AI, cold-start problem.

---

## I. Introduction
Regular physical exercise is widely recognised as a cornerstone of preventive health, metabolic regulation, and musculoskeletal resilience. Despite abundant access to digital workout libraries and mobile fitness applications, long-term adherence among self-guided exercisers remains low. A primary contributor to dropout and preventable musculoskeletal strain is the mismatch between generic, one-size-fits-all workout templates and an individual's conditioning level, specific training objective, equipment availability, and joint-level movement restrictions [1].

Standard recommender paradigms exhibit three structural weaknesses when transferred directly to physical exercise guidance:
1. **Severe Cold-Start Dependency:** Collaborative filtering and deep sequential models require dense user–item interaction logs before producing reliable suggestions [2]. New users have zero historical logs yet require sensible guidance immediately.
2. **Softening of Hard Safety Constraints:** Latent-factor and neural models typically fuse features into a single scalar utility, allowing high predicted preference to override missing equipment or physical contraindications unless explicit hard gating is enforced [3].
3. **Opacity and Lack of Adaptation:** Black-box rankings rarely explain *why* an exercise was chosen or how feedback reshapes subsequent sessions [4].

To address these limitations without opaque deep models or proprietary clinical logs, we present an open-source hybrid recommendation and 7-day weekly workout planning application built in Python and Streamlit:
- **Safety-First Hybrid Gate:** A strict allow-list rule filter prior to scoring plus a post-ranking assertion invariant ensures zero safety or equipment violations.
- **Cold-Start Persona Discovery:** A seeded synthetic user population ($N=500$) processed via standardized scaling, one-hot encoding, silhouette-selected K-means clustering, and 2D PCA situates new users within interpretable cohorts.
- **Contextual LinUCB Adaptation & Weekly Split Planner:** A deterministic content prior is coupled with a shared-parameter LinUCB bandit [5] and extended into a balanced 7-day weekly workout schedule generator.
- **Reproducible Multi-Seed Evaluation:** Five-seed evaluation reports Precision@5, NDCG@5, constraint-violation rate, and cumulative reward against Random and Popularity baselines alongside controlled clustering and adaptation ablations.

---

## II. Related Work
### A. Fitness and Health Recommender Systems
Health and fitness recommenders span activity prompts, running pace planners, and workout generators [6], [7]. Purely rule-based systems enforce domain constraints reliably but remain static when users with identical demographics prefer different movement modalities. Conversely, matrix-factorisation and neural collaborative filtering [8] capture complex interaction patterns at scale but struggle in cold-start settings and lack transparent safety guarantees.

### B. Hybrid Cold-Start Mitigation and User Clustering
Hybrid architectures combine content-based scoring with demographic or cluster priors to stabilise initial predictions [3]. K-means clustering validated via silhouette analysis [9] provides interpretable persona summaries, while PCA projects high-dimensional profile representations onto two orthogonal axes for visual inspection.

### C. Contextual Bandits and Explainability
Li et al. [5] formulated LinUCB to balance exploitation and uncertainty exploration via closed-form ridge regression. In safety-sensitive settings, constrained bandits restrict candidate arms strictly to pre-certified feasible sets [10]. Template-grounded explanations [4] further link each recommendation directly to verifiable input features and logged model updates.

---

## III. Proposed Methodology

### A. Structured Data Representation
Each validated user profile is represented as $u = (\text{age}, \text{bmi}, g_u, \ell_u, E_u, R_u)$, where $\text{age} \in [14, 90]$, $\text{bmi} \in [12.0, 60.0]$, goal $g_u \in \mathcal{G}$ (*strength, muscle_gain, endurance, flexibility_mobility, general_fitness*), fitness level $\ell_u \in \mathcal{L} = (\text{beginner}, \text{intermediate}, \text{advanced})$, available equipment $E_u \subseteq \mathcal{Q}$ (*bodyweight* always implicitly included), and restricted body areas $R_u \subseteq \mathcal{R}$ (*knee, shoulder, lower_back, wrist, ankle, neck, hip, elbow*, plus *none* or *prefer_not_to_say*). Each exercise $e \in \mathcal{E}$ ($|\mathcal{E}| = 32$) encodes target muscle groups $M_e$, required equipment $Q_e$, difficulty $d_e$, modality $t_e \in \mathcal{T}$ (*strength, cardio, mobility, flexibility, balance*), goal tags $G_e$, reviewed contraindication tags $C_e$, execution instructions, and review status $s_e$.

### B. Simulated Population and K-Means Persona Clustering
A seeded generator (`seed=42`) synthesises $N=500$ users with documented level-conditioned goal and equipment probabilities and a $25\%$ restriction prevalence. Continuous features (*age, bmi*) are z-score standardised and concatenated with one-hot encoded $(g_u, \ell_u)$ and multi-hot equipment vectors into $X \in \mathbb{R}^{500 \times 18}$. K-means searches $K \in \{2, \dots, 8\}$ to maximise mean silhouette score:

$$K^* = \arg\max_{K \in \{2,\dots,8\}} \frac{1}{N} \sum_{i=1}^{N} \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}$$

PCA projects $X$ into 2D strictly for visualisation.

### C. Mandatory Rule-Based Safety and Feasibility Gate
An exercise $e$ enters the eligible set $\mathcal{E}_{\text{elig}}(u)$ if and only if:
1. $s_e = \texttt{reviewed}$ and $C_e \neq \emptyset$;
2. $Q_e \subseteq E_u \cup \{\texttt{bodyweight}\}$;
3. $(C_e \setminus \{\texttt{none}\}) \cap R_u = \emptyset$; and
4. if $\texttt{prefer\_not\_to\_say} \in R_u$, then $C_e = \{\texttt{none}\}$.

Excluded exercises are logged with explicit reason codes (`NOT_REVIEWED`, `SAFETY_METADATA_MISSING`, `EQUIPMENT_UNAVAILABLE`, `CONTRAINDICATION_CONFLICT`, `UNCERTAIN_RESTRICTION`), and an assertion check re-verifies final ranked and scheduled items.

### D. Content-Based Cold-Start Prior
Eligible exercises receive a transparent normalised prior $S_{\text{content}}(u,e,c) \in [0, 1]$:

$$S_{\text{content}}(u, e, c) = 0.55\,\phi_{\text{goal}}(u,e) + 0.35\,\phi_{\text{diff}}(u,e) + 0.10\,\phi_{\text{pers}}(c,e)$$

where $\phi_{\text{goal}}(u,e) = \mathbb{I}[g_u \in G_e]$, $\phi_{\text{diff}}(u,e) \in \{1.0, 0.5, 0.25, 0.0\}$ penalises difficulty mismatches asymmetrically (harder than $\ell_u$ scores $0$), and $\phi_{\text{pers}}(c,e)$ measures alignment with cluster $c$'s modal goal and level.

### E. Contextual LinUCB Re-Ranking
Each eligible pair $(u, e)$ forms a context vector $x_{u,e} \in \mathbb{R}^{28}$ (bias, one-hot $g_u, \ell_u, d_e, t_e$, explicit match flags, and fixed-width cluster one-hot). With ridge matrix $A_0 = I_{28}$ and $b_0 = \mathbf{0}$, $\hat{\theta}_t = A_{t-1}^{-1} b_{t-1}$, candidate priority is:

$$U_t(u, e) = S_{\text{content}}(u, e, c) + \hat{\theta}_t^\top x_{u,e} + \alpha \sqrt{x_{u,e}^\top A_{t-1}^{-1} x_{u,e}}$$

with $\alpha = 0.5$. User feedback (`completion` $= +1.0$, `like` $= +0.5$, `skip` $= -0.25$) updates $A_t \leftarrow A_{t-1} + x x^\top$ and $b_t \leftarrow b_{t-1} + r_t x$.

### F. 7-Day Weekly Workout Split Planner & Explanations
The weekly planner distributes $\mathcal{E}_{\text{elig}}(u)$ across $D \in [2, 6]$ active training days and $7-D$ active recovery days using goal-specific split templates, penalising consecutive-day repetition and intra-day muscle overlap while attaching level-calibrated volume prescriptions and verifiable feature explanations.

---

## IV. Experimental Setup
Experiments run across five independent seeds $\mathcal{S} = \{42, 101, 202, 303, 404\}$. Per seed $s$, K-means fits on $N_{\text{dev}} = 200$ synthetic profiles and evaluates on $N_{\text{test}} = 30$ disjoint held-out profiles (seed $s + 1000$) across $T = 10$ rounds at cutoff $K = 5$. To minimise circularity with $S_{\text{content}}$, held-out relevance $y(u,e) \in [0, 1]$ combines observable goal ($+0.45$) and difficulty ($+0.25$) alignment with an *unobserved* user-specific modality preference ($+0.30$). Top-1 feedback yields $+1.0$ ($y \ge 0.80$), $+0.5$ ($0.50 \le y < 0.80$), or $-0.25$ ($y < 0.50$).

---

## V. Results and Discussion

### A. Clustering Analysis
Silhouette analysis selected $K^* = 2$ (score $0.1246$, with $K=7$ close at $0.1226$). 2D PCA retains $40.16\%$ of total variance ($\text{PC1} = 20.19\%$, $\text{PC2} = 19.97\%$), distinguishing an *Intermediate General Fitness Cohort* (mean age $22.6$, BMI $25.3$) and a *Beginner Muscle Gain Cohort* (mean age $37.3$, BMI $23.1$).

![Silhouette and PCA](figures/fig1_silhouette_pca.png)

### B. Multi-Seed Benchmark & Ablations

| Method | Precision@5 | NDCG@5 | Constraint-Violation Rate | Final Cumulative Reward (10 Rounds) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Baseline** | `0.447 ± 0.039` | `0.564 ± 0.021` | `0.000 ± 0.000` | `1.22 ± 0.30` |
| **Popularity Baseline** | `0.565 ± 0.074` | `0.658 ± 0.041` | `0.000 ± 0.000` | `2.02 ± 0.65` |
| **No Adaptation (Content + Persona)** | **`0.911 ± 0.030`** | **`0.962 ± 0.008`** | `0.000 ± 0.000` | `5.80 ± 0.39` |
| **No Clustering (Content + LinUCB)** | `0.882 ± 0.023` | `0.948 ± 0.006` | `0.000 ± 0.000` | **`6.30 ± 0.42`** |
| **Proposed Full Hybrid** | `0.879 ± 0.023` | `0.943 ± 0.005` | **`0.000 ± 0.000`** | `6.27 ± 0.42` |

![Cumulative Reward](figures/fig2_cumulative_reward.png)
![Ranking Metrics](figures/fig3_metrics_bar.png)

**Key Takeaways:**
1. **Invariant Safety (`0.000` Violations):** Across all 1,500 user–round steps per policy and 30 automated `pytest` assertions, hard safety gating prevented 100% of equipment and injury-tag violations.
2. **Cold-Start Quality:** Content and persona scoring more than doubled Precision@5 over Random (`0.879` vs. `0.447`) and improved NDCG@5 by `+43.3%` over Popularity (`0.943` vs. `0.658`).
3. **Adaptation Gain (+8.1% Cumulative Reward):** Static `No Adaptation` achieves slightly higher top-5 Precision@5 (`0.911`) because it never explores uncertain arms, but stalls at `5.80 ± 0.39` reward when top-1 items miss the user's unobserved modality preference. LinUCB (`Full Hybrid` `6.27 ± 0.42`; `No Clustering` `6.30 ± 0.42`) learns preferred modalities from skip/completion signals within 2–3 rounds.
4. **Clustering Ablation Honesty:** Because unobserved modality preferences in the synthetic benchmark vary at the individual level rather than cluster level, `Full Hybrid` and `No Clustering` perform identically within one standard deviation—showing clustering's primary contribution in the current prototype is human-interpretable cohort profiling rather than raw accuracy gain.

---

## VI. Limitations, Ethics, and Future Work
This prototype is strictly an educational and research tool, not clinical decision support or medical advice. Heuristic contraindication tags cannot substitute for clinical diagnosis or biomechanical form assessment, and evaluation metrics reflect synthetic user assumptions. Future Phase 6 work will conduct IRB-approved human usability studies with certified trainers to validate longitudinal adherence and real-world cohort correlations.

---

## VII. Conclusion
Combining K-means persona clustering, mandatory rule-based safety gates, transparent content priors, contextual LinUCB feedback learning, and automated 7-day weekly split scheduling yields an auditable, zero-violation personalised exercise recommender deployable on lightweight consumer hardware.

---

## References
1. American College of Sports Medicine, *ACSM's Guidelines for Exercise Testing and Prescription*, 11th ed. Wolters Kluwer, 2021.
2. F. Ricci, L. Rokach, and B. Shapira, "Recommender systems: Introduction and challenges," in *Recommender Systems Handbook*, 2nd ed. Springer, 2015, pp. 1–34.
3. R. Burke, "Hybrid recommender systems: Survey and experiments," *User Model. User-Adapt. Interact.*, vol. 12, no. 4, pp. 331–370, 2002.
4. Y. Zhang and X. Chen, "Explainable recommendation: A survey and new perspectives," *Found. Trends Inf. Retr.*, vol. 14, no. 1, pp. 1–101, 2020.
5. L. Li, W. Chu, J. Langford, and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," in *Proc. WWW*, 2010, pp. 661–670.
6. H. Schäfer et al., "Towards health (aware) recommender systems," in *Proc. Int. Conf. Digital Health (DH)*, 2017, pp. 157–161.
7. B. Smyth et al., "Recommendations for marathon runners," *User Model. User-Adapt. Interact.*, vol. 32, pp. 787–838, 2022.
8. X. He et al., "Neural collaborative filtering," in *Proc. WWW*, 2017, pp. 173–182.
9. P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, 1987.
10. S. Amani, M. Alizadeh, and C. Thrampoulidis, "Linear stochastic bandits under safety constraints," in *Proc. NeurIPS*, vol. 32, 2019, pp. 9256–9266.
