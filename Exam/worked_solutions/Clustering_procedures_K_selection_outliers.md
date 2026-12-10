# Q3 Toolkit — Choosing K, Pseudocode, Outlier Detection

Every past paper ends Q3 with 3–8 marks of "describe a procedure". This sheet covers every variant that has appeared, plus the likely next ones, as exam-ready answers. Marks are usually **1 per essential step**, so make every step a separate, numbered line.

Notation (same as the crib sheet):
- N points xₙ; K clusters
- zₙₖ = 1 if point n is in cluster k (hard assignment)
- qₙₖ = soft assignment probability
- μₖ = centre / mean; Σₖ = covariance; πₖ = mixing weight

---

## PART A — Why "just look at the training fit" can't choose K

This idea earns marks on its own (mock 3(b), 2 marks), and it is the reason every procedure below uses held-out data.

| Method | Training criterion | What happens as K ↑ |
|---|---|---|
| K-means | total within-cluster distance D = Σₙ Σₖ zₙₖ ‖xₙ − μₖ‖² | always ↓; **D = 0 when K = N** (every point is its own centre) |
| Kernel K-means | the same distance, measured in kernel feature space | always ↓, for the same reason |
| GMM | log-likelihood log p(X \| θ) | always ↑; extra components fit the training points ever more tightly (and a component can collapse onto a single point, giving likelihood → ∞) |

> **Exam sentence:** "The training criterion always improves as K increases (D → 0 at K = N / likelihood keeps rising), so it measures fit to the training data rather than genuine structure and would always favour more clusters — the same problem as choosing polynomial order by training loss. We need held-out data."

---

## PART B — Choosing K: one procedure, three versions

### B1. K-means: cross-validation (19/20, 8 marks; mock)

```
For each candidate K = 1, 2, …, K_max:
  1. Split the data into F folds.                                      [1]
  2. For each fold f:
       a. Run K-means on the other F−1 folds → learn centroids μ_1..μ_K  [2]
       b. For each held-out point, find its NEAREST learned centroid and
          record the distance ‖x_n − μ_k‖²                                [2]
  3. Average the held-out distance over all folds → score(K)
Plot score(K) against K; choose K where it stops decreasing appreciably
(the "elbow").                                                         [1]
```

**Why CV works (2 marks in 19/20):** the centroids are tested on data that was **not** used to place them. Extra clusters that only fit training quirks don't reduce held-out distance much, so the curve flattens at the true K. "CV allows the trained number of clusters and means to be tested on a different dataset, where a K-means model that merely memorised the training data will not be a good fit."

> Caveat worth one line: held-out distance can still drift down slowly as K grows (more centres means every point is closer to *something*), so you look for the **elbow**, not the minimum.

### B2. Kernel K-means: the "four-step process" (24/25, 4 marks)

```
1. Split the data into F folds.                                         [1]
2. Compute the kernel matrix K(x_n, x_m) for the dataset (choose the kernel,
   e.g. RBF exp(−γ‖x_n − x_m‖²); γ can be tuned in the same loop).      [1]
3. Cross-validation loop: for each candidate K and each fold, run kernel
   K-means on the other F−1 folds, then assign held-out points to their
   nearest cluster in feature space (using the kernel distance, C3).     [1]
4. Evaluate: score held-out assignments (e.g. kernel-space within-cluster
   distance or silhouette score), average over folds, plot against K and
   choose the best / elbow K.                                            [1]
```

### B3. GMM / mixture models (23/24, 3 marks; 20/21)

```
1. Use F-fold cross-validation.                                         [1]
2. For each K = 1, 2, …: fit the GMM by EM on the training folds, then
   compute the LOG-LIKELIHOOD of the held-out fold under the fitted model:
     Σ_{held-out n} log Σ_k π_k N(x_n | μ_k, Σ_k)
   Average over folds → curve of held-out log-likelihood vs K.          [1]
3. Choose K at the MAXIMUM of that curve (it rises, then falls once extra
   components start fitting noise).                                     [1]
```

The alternative named in 20/21 is **marginal likelihood / BIC-style penalised likelihood**. It penalises the number of parameters, so it doesn't automatically favour large K.

### B4. Other K-selection tools (for "name another method")

- **Elbow method:** plot the training within-cluster distance against K and choose the "knee" where the gains flatten. It's quick, but subjective.
- **Silhouette score:** for each point, s = (b − a) / max(a, b).
  - a = mean distance to the points in its own cluster.
  - b = mean distance to the points in the nearest other cluster.
  - s ranges from −1 to 1, and higher is better. Choose the K that maximises the average s.
- **Domain knowledge:** e.g. the number of known patient subtypes.

---

## PART C — Pseudocode bank

### C1. K-means (19/20 5 marks; mock 5 marks)

```
Given: data x_1..x_N, number of clusters K
1. Initialise centroids μ_1..μ_K (e.g. K randomly chosen data points)
2. For each point n = 1..N:                                              [1]
     For each cluster k = 1..K:
       compute d_nk = (x_n − μ_k)ᵀ(x_n − μ_k)                              [1]
     assign x_n to the cluster with the smallest d_nk  (z_nk = 1)          [1]
3. For each k: update μ_k = Σ_n z_nk x_n / Σ_n z_nk  (mean of its points)  [1]
4. If any assignment changed (and max iterations not reached), go to 2;
   otherwise stop.                                                       [1]
```

The formulas are on the crib sheet, so copy them in.

### C2. Escaping K-means local optima (mock 3(e), 3 marks)

```
For fixed K:
1. Run K-means R times, each from a DIFFERENT random initialisation       [1]
2. For each run r compute the total within-cluster distance
     D_r = Σ_n Σ_k z_nk ‖x_n − μ_k‖²                                       [1]
3. Keep the solution with the smallest D_r                                [1]
```

**Why it's needed:** K-means only ever *decreases* D, so it stops at whichever minimum is nearest its starting point. Different starts reach different minima.

### C3. Kernel K-means (20/21: "sufficient detail" for 4 marks)

Key idea: we never compute the mapped points φ(x) or the feature-space means explicitly. We only ever need **inner products**, and the kernel supplies them: k(xₙ, xₘ) = φ(xₙ)ᵀφ(xₘ).

```
Given: data, K, kernel k(·,·) (e.g. RBF exp(−γ‖x−y‖²) or polynomial (xᵀy)^p)
1. Compute the kernel matrix K_nm = k(x_n, x_m) for all pairs
2. Initialise assignments z_nk (e.g. randomly, or from ordinary K-means)
3. For each point n and each cluster k, compute the feature-space distance
   using ONLY kernel values (the kernel trick on the distance):            [1]
     d_nk = k(x_n,x_n) − (2/N_k) Σ_m z_mk k(x_n,x_m)
                       + (1/N_k²) Σ_m Σ_l z_mk z_lk k(x_m,x_l)
   where N_k = Σ_m z_mk
4. Re-assign each point to the cluster with the smallest d_nk             [1]
   (We only update the ASSIGNMENTS — the means live in feature space
    and are never computed explicitly; they are implied by z.)
5. Repeat 3–4 until assignments stop changing.
```

**Where d_nk comes from:** expand ‖φ(xₙ) − μₖ‖² with μₖ = (1/Nₖ) Σₘ zₘₖ φ(xₘ). Every term becomes an inner product, which is a kernel value.

- **Linear kernel** k(x, y) = xᵀy: this is ordinary K-means, so it can't separate rings (19/20 MCQ: "the linear kernel achieves the ring clustering" is FALSE).
- **RBF kernel:** an implicit infinite-dimensional space; γ is chosen by cross-validation.

### C4. GMM fitted by EM (mock 4 marks: "what is estimated in each step")

```
Given: data, K
1. Initialise θ = {π_k, μ_k, Σ_k} (e.g. μ_k from K-means, Σ_k = I, π_k = 1/K)
2. E-step: for every n, k compute responsibilities                        [2]
     q_nk = π_k N(x_n | μ_k, Σ_k) / Σ_j π_j N(x_n | μ_j, Σ_j)
   (soft assignment: probability point n came from component k; Σ_k q_nk = 1)
3. M-step: with N_k = Σ_n q_nk, update                                    [2]
     π_k = N_k / N
     μ_k = (1/N_k) Σ_n q_nk x_n
     Σ_k = (1/N_k) Σ_n q_nk (x_n − μ_k)(x_n − μ_k)ᵀ
4. Compute log-likelihood Σ_n log Σ_k π_k N(x_n | μ_k, Σ_k);
   repeat 2–3 until it stops increasing.
```

> **Mock answer in one line:** E-step estimates the assignment probabilities qₙₖ; M-step estimates the means μₖ, covariances Σₖ and mixing coefficients πₖ.

**K-means vs GMM, the 3 key differences (mock 4 marks):**
1. **Hard vs soft assignment:** K-means puts each point in exactly one cluster; a GMM gives probabilities qₙₖ.
2. **Covariance:** a GMM estimates a covariance Σₖ for each cluster, so it handles stretched, tilted and different-size clusters. K-means implicitly assumes equal round clusters.
3. **Mixing weights:** a GMM estimates πₖ, so clusters can be different sizes. A GMM is also a probabilistic (generative) model, so it gives likelihoods you can use for model selection and outlier detection.

**When to prefer a GMM over K-means (mock 2 marks):**
- when clusters are anisotropic or have different spreads
- when you need probabilities or likelihoods (e.g. outliers)
- when the data type has no natural distance but does have a likelihood (e.g. binary data with a Bernoulli mixture)

### C5. PCA (procedure and choosing the number of components)

```
1. Centre the data: subtract the mean of each feature (optionally standardise)
2. Compute the covariance matrix C = (1/N) XᵀX
3. Eigen-decompose C; sort eigenvectors by eigenvalue (largest first)
4. W = first M eigenvectors (columns); project Z = XW
```

- **Choosing M (22/23):** use cross-validation. Hold out entries or points, reconstruct them from M components, and compute the reconstruction mean-squared error as M increases; pick M where the error stops improving. A simpler alternative is to keep enough components for ~90–95% of the variance (eigenvalue sum), or look for the elbow of the scree plot.
- **Uses of PCA:** dimensionality reduction, visualising high-dimensional data in 2D or 3D, feature extraction before a classifier, de-noising, anomaly detection.

---

## PART D — Detecting outliers (23/24: 5 marks; likely to recur)

### D1. With a GMM (the main answer)

```
1. Choose K (Part B3)
2. Fit the GMM by EM (C4): initialise, E-step q_nk, M-step μ_k Σ_k π_k,
   repeat to convergence                                                 [2]
3. For every point compute its likelihood under the fitted model          [1]
     p(x_n) = Σ_k π_k N(x_n | μ_k, Σ_k)
   – this falls the further a point is from every cluster's distribution
4. Choose a threshold (e.g. lowest 1% of p(x_n), or a p-value under the
   nearest component); outliers O = { x_n : p(x_n) < threshold }           [2]
```

**Threshold p(xₙ), not qₙₖ.** The qₙₖ are relative: they sum to 1 over k. A point miles away from everything still gets qₙₖ ≈ 1 for its nearest cluster, so it doesn't look unusual. The likelihood p(xₙ) is what becomes tiny for an outlier. (The 23/24 model solution writes "qₙₖ < thres". Write "low probability under the fitted model", which satisfies both readings.)

**Alternative per-cluster version:** for its most likely cluster k, compute the Mahalanobis distance (xₙ − μₖ)ᵀ Σₖ⁻¹ (xₙ − μₖ) and flag the point if it's too large. This accounts for the shape of that cluster.

### D2. With K-means

```
1. Run K-means (with restarts)
2. For each point compute the distance to its assigned centroid, d_n
3. Flag points with d_n above a threshold (e.g. > mean + 3·std of the d's,
   or the top 1%) — and/or points that end up in tiny clusters on their own
```

**Weakness:** a single global distance threshold ignores cluster shape and spread. A point in a wide cluster gets unfairly flagged, while a point just outside a tight cluster gets missed. A GMM's per-cluster covariance fixes this.

### D3. With PCA (an "identify anomalies" use, 21/22)

Project onto the top M components, reconstruct, and flag points with a large **reconstruction error** ‖xₙ − x̂ₙ‖². They don't follow the main correlation structure of the data.

### D4. Outliers in supervised models (for cross-topic questions)

- **Regression:** with squared loss, outliers have a large influence, because the loss grows as e² and large errors dominate. Absolute loss is more robust. High polynomial orders bend to fit outliers, which is overfitting, and regularisation (ridge) limits this. *(mock Q1(a), 19/20 Q1(d)–(e))*
- **SVM with noisy labels:** use a **soft margin** (slack variables, parameter C) so outliers can sit on the wrong side, and a less powerful kernel to avoid overfitting them. *(21/22 Q2(c))*

---

## PART E — Question bank (practise by covering the answers)

| Likely question | Marks seen | Answer source |
|---|---|---|
| Write pseudocode for K-means | 5 | C1 |
| Is total within-cluster distance a good criterion for K? | 2 | Part A |
| How and why can CV select K for K-means? | 8 | B1 |
| Four-step process for K in kernel K-means | 4 | B2 |
| How do you choose K for a mixture model? | 3 | B3 |
| K-means finds a local optimum: how do you overcome it? | 3 | C2 |
| How do you kernelise K-means? (sufficient detail) | 4 | C3 |
| Which statement about kernels is NOT correct? (linear kernel on rings) | 2 | C3 note |
| What is estimated in the E-step and the M-step? | 4 | C4 |
| Three differences between K-means and GMM | 4 | C4 |
| Two situations to prefer a mixture model | 2 | C4 |
| Detect outliers with mixture models: pseudocode | 5 | D1 |
| Why is PCA used, and how do you pick the number of components? | 2 | C5 |
| Outliers in regression / SVM | 3–8 | D4 |

**Exam technique for procedure questions:**
1. One step per line, numbered.
2. Include the stopping condition or loop.
3. Name the quantity you compute (d_nk, q_nk, p(xₙ), held-out log-likelihood).
4. Add a one-line **"why"**: why held-out data, why restarts, why p(xₙ) and not qₙₖ. That's where the last mark usually is.
