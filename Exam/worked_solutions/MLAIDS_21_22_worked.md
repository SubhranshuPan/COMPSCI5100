# MLAI4DS 2021/22 — Worked Solutions (explained simply)

Source: `Exam/papers/MLAIDS_21_22_with_sol.pdf`
Format: 90 min · 60 marks · 3 × 20.

This paper is the most **calculation-heavy**: a logistic regression likelihood comparison and three AUC questions with wrongly labelled data. Every number below has been re-checked by hand.

---

## Question 1 — Regression (20 marks)

**Data (Fig 1):** temperature anomaly (y) against cumulative CO₂ emissions (x, from 0 to 1.7 × 10¹²).
- **Left, x from 0 to 0.25 × 10¹²:** a dense cluster of points, rising steeply from about −0.55 to 0.
- **Right:** sparser points, rising gently to about 0.73 at x = 1.7 × 10¹².

### (a) Rescaling strategy for CO₂ when using a high-order polynomial [4]

**Simple idea:** x is about 10¹². In a polynomial of order 5, x⁵ is about 10⁶⁰. The computer can't invert a matrix that mixes numbers like 1 and 10⁶⁰ accurately.

**Exam answer**
> **Strategy (2 marks):** any of these, with the formula:
> - standardise: x′ = (x − mean(x)) / std(x)
> - min-max: x′ = (x − min) / (max − min) ∈ [0, 1]
> - logarithm: x′ = log(x)
> - simply divide by 10¹²
>
> **Why (2 marks):**
> - It makes the absolute values of x small, so high powers of x stay well behaved instead of exploding [1].
> - It keeps the design matrix well conditioned, so the matrix inversion in the least-squares solution w = (ΦᵀΦ)⁻¹Φᵀt stays numerically stable [1].

### (b) Order-1 polynomial (no rescaling): which subset is poorly fitted, and why? [6]

**Simple idea:** imagine two possible straight lines.
- **Line A** goes steeply through the dense left cluster only.
- **Line B** goes gently from the far left to the far right.

Least squares has to pick one line for all the data. Line B gives the smaller total error, because Line A would miss every right-hand point by a mile. So we get Line B, and the steep left cluster sits badly around it.

**Exam answer**
> **Poorly fitted:** the densely packed points on the far left, x ∈ (0, 0.25 × 10¹²) [1].
> **Reasoning:**
> - An order-1 polynomial is a straight line [1].
> - The data could be described by two different straight lines [1]:
>   - one steep line through the dense cluster at x ∈ (0, 0.25 × 10¹²) [1]
>   - one gentle line running from the far left to the far right of the x-axis [1]
> - The gentle whole-range line gives the smaller average squared loss, so least squares chooses it. The steep rise inside the dense left cluster is then poorly fitted: those points scatter widely above and below the line [1].

### (c) RBF vs polynomials: one advantage and one disadvantage [4]

**Exam answer**
> **Advantage:** the data is not evenly spread. It is dense at small x and sparse at large x [1]. RBFs are **local**: each one only affects the curve near its centre. So they can model the steep local behaviour on the left without distorting the gentle trend on the right. Polynomials have **global** terms that affect every x value, so they fit this worse [1].
> **Disadvantage:** RBFs have more hyperparameters (the centres μₖ and the width s) [1]. Poorly chosen hyperparameters can lead to overfitting [1].

### (d) μₖ = xₙ, s² = 10²⁴ (i.e. s = 10¹²): which of Fig 2 A, B and C is linear regression, ridge or lasso? [6]

- **A:** a smooth, gently curving line. It underfits the dense left cluster.
- **B:** a wiggly curve that bends a lot and shoots up to hit the two right-most points exactly.
- **C:** a perfectly flat horizontal line.

**Exam answer**
> **Fig 2A = Ridge** [1]. The model ignores many of the dense points on the left and smooths over any points that would need a bigger bend. The weights controlling those basis functions have been shrunk to very small values [1].
> **Fig 2B = Linear regression (least squares)** [1]. It fits the dense left cluster and the rest of the data very closely, even passing through the two right-most points. A large number of basis functions are actively contributing [1].
> **Fig 2C = Lasso** [1]. A straight line parallel to the x-axis means all the basis-function weights are exactly zero and only a constant is left. Of the three methods, only lasso with very strong regularisation can do this [1].

**Memory hook:**
- **Least squares** = wiggly, hits everything.
- **Ridge** = smooth and squashed.
- **Lasso** = parts switched off, all the way down to a flat line.

---

## Question 2 — Classification (20 marks)

### (a) Logistic regression likelihood: which of w = [0.6, 0.1] and w = [0.6, 0.8] fits better? [6]

**Data (2 binary features, no bias term):**
- Class 0: [1,1], [1,0]
- Class 1: [1,1], [0,1]

**Simple idea:**
- The likelihood asks: *"how much probability does this w give to the labels we actually saw?"*
- For each point, take the probability of its **true** label:
  - if t = 1, use σ(z)
  - if t = 0, use 1 − σ(z)
- Multiply these across all points. **Bigger is better.**
- This is what p(t|w, x) = σ(z)ᵗ (1 − σ(z))¹⁻ᵗ does: the powers just select the right factor.

**Step 1: compute z = wᵀx for each point, then σ(z) = 1/(1 + e⁻ᶻ).**

| Point | x | true t | z for w₁ = [0.6, 0.1] | σ | P(true label) | z for w₂ = [0.6, 0.8] | σ | P(true label) |
|---|---|---|---|---|---|---|---|---|
| 1 | [1,1] | 0 | 0.7 | 0.668 | 1 − 0.668 = **0.332** | 1.4 | 0.802 | 1 − 0.802 = **0.198** |
| 2 | [1,1] | 1 | 0.7 | 0.668 | **0.668** | 1.4 | 0.802 | **0.802** |
| 3 | [1,0] | 0 | 0.6 | 0.646 | 1 − 0.646 = **0.354** | 0.6 | 0.646 | **0.354** |
| 4 | [0,1] | 1 | 0.1 | 0.525 | **0.525** | 0.8 | 0.690 | **0.690** |

**Step 2: multiply** (or add the logs).

> w₁: 0.332 × 0.668 × 0.354 × 0.525 ≈ **0.0412** (log-likelihood ≈ −3.19)
> w₂: 0.198 × 0.802 × 0.354 × 0.690 ≈ **0.0388** (log-likelihood ≈ −3.25)
> **w₁ = [0.6, 0.1] fits the data better** (higher likelihood) [2]. The per-point values earn [4].

**Why, intuitively:**
- The point [1,1] appears **once in each class**. The best you can do for that pair is σ = 0.5, i.e. z = 0.
- w₂ makes z = 1.4 for [1,1]. That helps the class-1 copy (0.802) but costs the class-0 copy more (0.198), because 0.802 × 0.198 = 0.159 < 0.668 × 0.332 = 0.222.
- w₂ does help point 4 ([0,1], class 1): 0.690 vs 0.525. But not enough to make up the loss.

**Exam tip:** show the table. 4 of the 6 marks are for the per-point values.

### (b) SVM trained on noisy labels: AUC questions

| Correct label | 0 | 0 | 0 | 1 | 1 | 1 |
|---|---|---|---|---|---|---|
| Noisy label (used in training) | 0 | **1** | 0 | 1 | **0** | 1 |
| SVM score | −9.6 | 8.8 | 0.7 | ? | 2.2 | 0.3 |

Two points are mislabelled: the 8.8 point (truly 0, labelled 1) and the 2.2 point (truly 1, labelled 0).

**AUC in one line:** AUC = (number of positive–negative pairs where the positive scores higher) ÷ (total pairs). Ties count ½.

#### (i) AUC with the correct labels when ? = 0.6 [2]

Positives (correct labels): 0.6, 2.2, 0.3. Negatives: −9.6, 8.8, 0.7.

| Positive | beats −9.6? | beats 8.8? | beats 0.7? | Wins |
|---|---|---|---|---|
| 0.6 | ✓ | ✗ | ✗ | 1 |
| 2.2 | ✓ | ✗ | ✓ | 2 |
| 0.3 | ✓ | ✗ | ✗ | 1 |

> AUC = (1 + 2 + 1)/(3 × 3) = **4/9** [2]

#### (ii) Maximum achievable AUC with the corrupted labels, and the range of ? that achieves it [2]

Under the **noisy** labels:
- Positives: 8.8, ?, 0.3
- Negatives: −9.6, 0.7, 2.2

The fixed points score:
- 8.8 beats all 3 negatives → **3**
- 0.3 beats only −9.6 → **1**
- "?" can win at most **3**, and only if it beats every negative, i.e. **? > 2.2**

> Max AUC = (3 + 3 + 1)/9 = **7/9**, achieved for **? > 2.2** [2]. Then every (noisy) positive except 0.3 outranks every (noisy) negative.

#### (iii) You may fix one corrupted label (with ? = 0.6). Which do you fix? [2]

Compute both options:

**Option 1: fix the 2.2 point** (make it positive). The labels become 0, 1, 0, 1, 1, 1.
- Positives: 8.8, 0.6, 2.2, 0.3. Negatives: −9.6, 0.7.
- Wins: 8.8 → 2, 0.6 → 1, 2.2 → 2, 0.3 → 1.
- AUC = 6/8 = **0.75**.

**Option 2: fix the 8.8 point** (make it negative). The labels become 0, 0, 0, 1, 0, 1.
- Positives: 0.6, 0.3. Negatives: −9.6, 8.8, 0.7, 2.2.
- Wins: 0.6 → 1, 0.3 → 1.
- AUC = 2/8 = **0.25**.

> **Fix the label of the point with score 2.2** (AUC 0.75). Correcting the 8.8 point instead gives a much lower AUC (0.25) [2].

**Simple reason:** the 2.2 point really is positive and has a fairly high score, so labelling it correctly *rewards* the classifier. The 8.8 point really is negative but has the *highest* score of all. Labelling it correctly creates a negative that beats every positive, which drags the AUC down. The noisy label was hiding that mistake.

### (c) Noisy labels create outliers: how would you configure the SVM's margin and kernel? [4]

> **Margin: use a soft margin** [2]. Slack variables, with penalty C, let a few points sit inside the margin or on the wrong side, so the outliers don't force the boundary to twist. A hard margin would bend the boundary to satisfy every outlier, or have no solution at all. Smaller C means more tolerance.
> **Kernel: choose a less powerful (simpler) kernel**, e.g. linear, or an RBF with a small γ [2]. A very flexible kernel can wrap the boundary around each mislabelled point, i.e. overfit the noise. A simpler kernel gives a smoother boundary.

### (d) kNN gives no score, so outline two ways to get scores for an AUC [4]

AUC needs a **continuous score** to rank the points, not just a class.

> 1. **Vote proportion:** score = (number of the k neighbours that are positive)/k. For k = 5, scores are 0, 0.2, …, 1 [2].
> 2. **Majority margin:** score = (positive votes − negative votes). Or a **distance-weighted vote**, where closer neighbours count more (e.g. weight 1/distance), giving a finer-grained score [2].
>
> (Another option: the average distance to the k nearest negatives minus the average distance to the k nearest positives.)

---

## Question 3 — Unsupervised learning (20 marks)

### Part 1: Figure 3, three long, thin, **tilted** ellipses lying parallel

Two of the ellipses are close together (upper left) and one is lower right.

#### (a) K-means with Euclidean distance? [2]

> **No** [1]. K-means uses Euclidean distance to round centroids. Points at the ends of one long ellipse are far from that ellipse's own centroid, but close to a neighbouring ellipse's points, so K-means cuts *across* the ellipses and mixes them up instead of following them [1].

#### (b) Kernel K-means? [3]

> **It can help** [1]. A kernel projects the data into a different space where the ellipses can be separated easily [1]. That space can have more or fewer dimensions than the original data [1].

#### (c) Mixture models? [3]

> **Yes, better than K-means.** A GMM models each cluster as a Gaussian with its own **covariance matrix**, so each component can be a long, thin, **tilted** ellipse (anisotropic) that matches the shape of the clusters [3].

**Small correction to the model solution:** it says "diagonal elements of the covariance matrix are not equal". That only gives ellipses aligned with the axes. These ellipses are **tilted**, so you need a **full** covariance matrix, with non-zero off-diagonal terms (correlation between x₁ and x₂). Say "full covariance" in the exam.

### Part 2: Figure 4, three blobs with **different spreads**

The middle blob is big and diffuse. The other two are small and dense.

#### (d) K-means? [2]

> **No.** K-means places the boundary halfway between centroids, which assumes every cluster has the same spread. The middle cluster's variance is much larger, so its outer points are closer to the neighbouring centroids and get stolen by the small clusters. Distance alone isn't enough.

#### (e) Kernel K-means? [3]

> **No.** Kernel K-means is still a **distance-based** hard assignment with **no variance parameter per cluster**. The kernel changes the geometry in the same way for every cluster, so it can't capture one wide cluster and two narrow ones (anisotropic variance).

#### (f) Mixture models? [3]

> **Yes.** Variance is a **parameter of each cluster** in a GMM (its own Σₖ, plus a weight πₖ). The wide cluster gets a broad Gaussian and the tight ones get narrow Gaussians, and the boundaries shift to the right places.

**Compare Fig 3 and Fig 4:** both have Gaussian blobs, but kernel K-means helps in Fig 3 (shape problem) and not in Fig 4 (spread problem). A mixture model wins both.

### (g) Why is feature selection needed? List two methods and their main characteristics [4]

> **Why (2 marks):**
> - **Curse of dimensionality:** the number of samples needed grows **exponentially** with the number of features. With many features and few samples, data is sparse and models overfit.
> - Reducing dimensionality also helps visualise data and identify anomalies.
>
> **Method 1: select a subset of the original features** [1]. Keep those that best separate the classes (maximise the difference between the two classes, e.g. by a t-test or Fisher score). It is supervised, and the kept features are interpretable.
> **Method 2: combine the features into new dimensions** [1]. For example, PCA finds the directions of maximum variance. It is unsupervised, and each new feature mixes all the original ones.

---

## Lessons from this paper
- **Likelihood comparison:** per point, take σ(z) if t = 1 and 1 − σ(z) if t = 0, then multiply. **Show the table.** If the same x appears in both classes, the best you can do for it is z = 0.
- **AUC questions:** always use pair-counting tables. For "which label to fix?", compute both options. Don't guess.
- **Noisy labels:** use a soft margin and a simpler kernel.
- **kNN scores:** vote proportion or a distance-weighted vote.
- **Q3 shapes:** for **tilted** ellipses, a mixture model with **full** covariance wins, and a kernel also works. For **different spreads**, only a mixture model works.
