# CEDR System Architecture & Mathematical Formulation

## 1. Problem Formulation
Let $\mathcal{D} = \{(x_i, e_i, y_i)\}_{i=1}^{N}$ denote a software defect dataset where $x_i \in \mathbb{R}^d$ is a vector of static code metrics (McCabe, Halstead, or Chidamber–Kemerer), $e_i = \max(\text{LOC}_i, 1) \in \mathbb{R}_{>0}$ is the module inspection effort in lines of code, and $y_i \in \{0, 1\}$ is the binary post-release defect indicator.

Under a fixed QA inspection budget $B \in (0, 1)$ (standard $B = 0.20$, i.e., inspecting 20% of total lines of code $E = \sum_{i=1}^N e_i$), an ordering $\pi$ of modules induces a cumulative inspection curve $(C_E(\pi, k), C_Y(\pi, k))$:
$$C_E(\pi, k) = \frac{1}{E}\sum_{j=1}^{k} e_{\pi(j)}, \qquad C_Y(\pi, k) = \frac{1}{\sum_{i=1}^N y_i}\sum_{j=1}^{k} y_{\pi(j)}.$$

The effort-aware QA objectives are **Recall@20%LOC** ($C_Y$ interpolated at $C_E = 0.20$) and normalized **$\text{Popt}_{20}$** (Mende & Koschke 2010; Kamei et al. 2013):
$$\text{Popt}_{20}(\pi) = 1 - \frac{A(\pi_{\text{opt}}, B) - A(\pi, B)}{A(\pi_{\text{opt}}, B) - A(\pi_{\text{worst}}, B)},$$
where $A(\pi, B) = \int_0^B C_Y(\pi, u)\,du$.

## 2. Why Effort-Blind Classifiers Fail
Standard SDP classifiers estimate $p(x) = P(y=1 \mid x)$ and rank modules by $p(x)$. Empirically, $\text{Corr}(p(x), \text{LOC}) > 0$ because larger files contain more code paths. Ranking by $p(x)$ places massive modules first, exhausting $B=0.20$ after inspecting only a few files. Conversely, pure unsupervised density $1/e_i$ (`Unsup_InvLOC`, Yang et al. 2016) ignores defect probability entirely, inspecting trivial boilerplate modules with low defect likelihood.

## 3. Proposed Method: CEDR (Calibrated Effort-Aware Defect Density Ranker)
CEDR resolves both pitfalls strictly inside the training split $\mathcal{D}_{\text{tr}}$ (zero test leakage):

1. **Leakage-Free Preprocessing $\phi$:** Median imputation followed by monotone signed-log1p compression $\tilde{x} = \text{sign}(x)\ln(1+|x|)$ and z-score standardization, fit exclusively on $\mathcal{D}_{\text{tr}}$.
2. **Heterogeneous Regularized Base Ensemble:** Three complementary base learners $f_m$ ($m \in \{\text{HistGBDT}, \text{ExactGBDT}, \text{L2-LR}\}$) generate $K$-fold stratified out-of-fold (OOF) probability estimates $z_{i,m}^{\text{oof}} \in (0, 1)$ on $\mathcal{D}_{\text{tr}}$.
3. **Log-Odds Stacking & Cross-Fitted Post-Hoc Calibration:** Base OOF predictions are combined via non-negative log-odds stacking $\hat{p}_{\text{raw}}(x) = \sigma(w_0 + \sum_m w_m \text{logit}(f_m(x)))$ (falling back to uniform averaging if any $w_m < 0$). A post-hoc calibrator $g \in \{\text{Platt}, \text{Isotonic}, \text{Identity}\}$ is selected strictly by inner cross-fitted Brier score on $\mathcal{D}_{\text{tr}}$, yielding calibrated probabilities $\hat{p}_{\text{cal}}(x) = g(\hat{p}_{\text{raw}}(x))$.
4. **Nested Effort-Elasticity Density Ranking:** Rather than hard-coding $\alpha=1$ ($\hat{p}/e$), CEDR introduces a tunable **effort-elasticity exponent** $\alpha \in \mathcal{A} = \{0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50\}$:
   $$s_\alpha(x, e) = \frac{\hat{p}_{\text{cal}}(x)}{e^\alpha}.$$
   The optimal $\alpha^*$ is selected strictly on inner OOF predictions to maximize $\text{Popt}_{20}$ on $\mathcal{D}_{\text{tr}}$:
   $$\alpha^* = \arg\max_{\alpha \in \mathcal{A}} \left[ \text{Popt}_{20}\big(y_{\text{tr}}, s_\alpha(\mathcal{D}_{\text{tr}}^{\text{oof}}), e_{\text{tr}}\big) - 10^{-4}|\alpha - 1| \right].$$
   - When $\alpha^* = 0$, CEDR reduces to calibrated probability ranking.
   - When $\alpha^* = 1$, CEDR computes expected defects per line of code (exact defect density).
   - When $\alpha^* \in (0, 1)$ or $\alpha^* > 1$, CEDR adapts smoothly to each project's defect-size power law!
5. **Nested MCC Threshold Selection:** For binary defect flagging, $\tau^* = \arg\max_{\tau \in [0.1, 0.9]} \text{MCC}(y_{\text{tr}}, \mathbb{I}[\hat{p}_{\text{cal}}^{\text{oof}} \ge \tau])$.

## 4. Computational Complexity
Let $N_{\text{tr}}$ be training size, $d$ feature dimension, $T$ boosting trees, $K=5$ inner folds:
- **Training:** $\mathcal{O}(K \cdot T \cdot N_{\text{tr}} d \log N_{\text{tr}})$ for OOF GBDTs + $\mathcal{O}(|\mathcal{A}| N_{\text{tr}} \log N_{\text{tr}})$ for $\alpha^*$ grid search.
- **Inference:** $\mathcal{O}(T \cdot N_{\text{te}})$ (sub-millisecond per 1,000 modules on CPU).
