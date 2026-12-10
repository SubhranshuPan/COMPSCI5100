# MLAI4DS 2024/25 — Worked Solutions (with explanations)

Source: `Exam/papers/MLAIDSS2425_Model_Solutions (1).pdf`
Format: 90 min · 60 marks · 3 × 20. Rough pace: **~1.5 min per mark**, so a 6-mark part gets ~9 min.

> ⚠ **The official model solution has errors in Q2** (C₃, the second boundary range, the SVM equation and the α's). The corrected answers are below and are checked algebraically. The separate "Classification question 2024 – SOLUTIONS" sheet has the correct versions.

---

## Question 1 — Regression (20 marks)

**Data:** US birth rate per 1000, 1909–2008. The curve starts at ~29, falls to ~17–18 around 1935–40, rises to ~24–26 in the baby boom (~1945–60), falls to ~14 by ~1975, then stays flat at ~14–16 until 2008.

### (a) Polynomial of order 10: what is the numerical issue, and how do you fix it? [4]

**Exam answer**
> Each row of the design matrix Φ is [1, x, x², …, x¹⁰] with x ≈ 2000, so the x¹⁰ column is ~10³³ while the bias column is 1 [1]. ΦᵀΦ is then extremely ill-conditioned, so the matrix inversion in the least-squares solution w = (ΦᵀΦ)⁻¹Φᵀt is numerically unstable or inaccurate (it can even overflow) [1].
> Fix: standardise the year, x′ = (x − mean(x)) / std(x) [1]. The rescaled years lie roughly in [−2, 2], so even x′¹⁰ stays small and the inversion is stable [1].
> (Min-max scaling to [0, 1] or [−1, 1], or subtracting a reference year and dividing by a scale, also earn the marks if you give the formula.)

**Why it works:** the computer has to "undo" ΦᵀΦ. When its entries range from 1 to 10⁶⁶ (after squaring), rounding error in the huge entries swamps the small ones, so the solution is garbage. Rescaling makes every column of a comparable size.

**Mark pattern:** 1 for naming the issue, 1 for linking it to the inversion, 1 for the method and formula, 1 for why the method fixes it.

---

### (b) Order-2 polynomial: which two regions are poorly fitted, and why? [6]

**Exam answer**
> **Poorly fitted:** the baby-boom points ~1945–60 (y ≈ 24, which lie *above* the curve) and the dip ~1935–40 (y ≈ 17, which lies *below* the curve) [2]. (The 1970–80 drop is also acceptable.)
> **Reasoning:**
> - An order-2 polynomial is a quadratic: a single convex (∪) curve with only one bend [1].
> - To follow the overall high-to-low trend that flattens at the end, its global minimum lies at or after 2008 [1].
> - The left end follows the steep 1909–1920 decline [1].
> - In the middle it decreases smoothly, so it cuts straight through the dip-then-rise between 1920 and 1960. The dip lies below it and the boom lies above it [1].
> - (Optional +1: it also struggles with the sharp 1970–80 drop.)

**How to approach any version of this question (the method):**
1. **Shape:** order 1 is a straight line, order 2 is one bend, and order 3 allows one S-turn.
2. **Placement:** least squares follows the overall trend. Ask where the minimum or maximum has to sit to fit both ends.
3. **Misses:** find the features the shape can't make, such as extra bumps, dips or kinks. Say whether each missed point lies above or below the curve.

---

### (c) Sigmoid basis h = sigmoid((xₙ − μₖ)² / s): which μₖ and s give Figure 1.2 (a curve that passes through every point with sharp turns)? [4]

**Exam answer**
> **μₖ = xₙ:** place one basis function at every data point, so K = N [1]. **s small** relative to the spacing of x, for example s ≈ 1 on the raw year scale [1].
> Centring a basis function on every point gives the model maximum flexibility: it has one adjustable weight per data point, so it can pass through every point [1]. A small s makes each basis function narrow and sharp, so the curve can turn sharply between neighbouring points [1].

**Understanding it:** treat each basis function as a local "hill" (or here a valley, because sigmoid(0) = 0.5 at the centre and it rises to 1 away from it). The difference doesn't matter: it is **local** and centred at μₖ, with width controlled by s.
- **μₖ** is *where* each hill sits. If μₖ = xₙ, every point gets its own hill.
- **s** is *how wide* each hill is.
  - Small s gives narrow, independent hills. The curve is spiky and interpolates the points, so it risks overfitting.
  - Large s gives broad, overlapping hills. The curve is smooth and may underfit.
- In practice you would choose s and the number of centres by cross-validation.

---

### (d) Figures 1.3 A and B: which is ridge and which is lasso? Explain how each produces its result. [6]

- **A:** follows the data roughly but has three dead-flat plateaus (~1925–40, ~1960–75, ~1975–2005).
- **B:** a smooth, shrunken curve that hovers around 18–22 and misses all the extremes.

**Exam answer**
> **Figure A = Lasso (L1)** [1]. The fitted curve has flat regions, which happens when every basis function centred in those regions has a weight of exactly zero [1]. Only L1 regularisation drives weights to exactly 0. Here the L1 strength λ is set too strong [1].
> **Figure B = Ridge (L2)** [1]. The curve follows the general trend only weakly and is pulled towards the average level, ignoring the highs (1910s, baby boom) and the lows (post-1970). This happens when all basis weights are shrunk to small, but non-zero, values [1]. The L2 strength λ is set too strong [1].

**Why the two penalties look different:**
- **Ridge (λΣw²):** the gradient of the penalty is 2λw, so the pull towards zero weakens as w gets small. Weights **shrink but never reach exactly 0**. Every hill is still present but damped, which gives a smooth, flattened curve.
- **Lasso (λΣ|w|):** the gradient of the penalty is the constant λ·sign(w), so the pull stays the same no matter how small w is. Weights are pushed **all the way to 0**. Whole hills disappear, which gives flat stretches. At extreme λ only the bias survives, which gives a horizontal line (as in 23/24 and 21/22).
- **Least squares (no penalty):** every hill is active, so the curve wiggles through nearly every point.

| Signature | Method |
|---|---|
| Wiggles through almost every point | Least squares |
| Smooth, damped, ignores extremes | Ridge (strong λ) |
| Flat plateaus or a horizontal line | Lasso (strong λ) |

---

## Question 2 — Classification (20 marks)

**Data:**
- red (+1): (2,0), (0,−2), (−2,0)
- blue (−1): (0,2)

```
        X2
    2 |      B(−1)
    1 |
    0 R ----+---- R     X1
   -1 |
   -2 |      R
     -2  -1  0  1  2
```

### (a)(i) 1-NN: classify (0,1), (1.5,1), (−0.5,1) and (0,0) [4]

Compare **squared** distances (Δx² + Δy²). The ranking is the same as for real distances and needs no square roots.

| Test point | to (2,0) R | to (0,2) B | to (−2,0) R | to (0,−2) R | Nearest | Label |
|---|---|---|---|---|---|---|
| C₁ (0,1) | 5 | **1** | 5 | 9 | (0,2) | **−1** |
| C₂ (1.5,1) | **1.25** | 3.25 | 13.25 | 11.25 | (2,0) | **+1** |
| C₃ (−0.5,1) | 7.25 | **1.25** | 3.25 | 9.25 | (0,2) | **−1** |
| C₄ (0,0) | 4 | 4 | 4 | 4 | four-way tie | **undetermined** |

> C₁ = −1, C₂ = +1, **C₃ = −1** (the 24/25 model solution wrongly gives +1), C₄ is unknown because it is equidistant (distance 2) from all four training points.

### (a)(ii) What is C₄ with k = 3? [2]

> **C₄ = +1.** All four points tie at distance 2, but any choice of 3 of them includes at least 2 red points (there are 3 red and only 1 blue), so the majority vote is always +1.

### (a)(iii) Equations of the decision boundary [4]

**Method:** a 1-NN boundary is made of **perpendicular bisectors** between neighbouring points with **different labels**, and each bisector is used only where those two points are the nearest ones.

Blue wins only in the upward-opening wedge X₂ > |X₁|.

*Blue (0,2) vs red (2,0):*
- Start from x² + (y−2)² = (x−2)² + y².
- Cancelling the squared terms leaves −4y = −4x, so y = x.

*Blue (0,2) vs red (−2,0):*
- By the same steps, y = −x.

> **X₁ − X₂ = 0 for X₁ > 0, X₂ > 0** [2]
> **X₁ + X₂ = 0 for X₁ < 0, X₂ > 0** [2]
> (The 24/25 model solution gives the second range as "X₁ > 0, X₂ < 0", which is wrong. The 2024 sheet has it right.)

(0,−2) contributes no boundary. Its bisector with blue would be X₂ = 0, but everywhere along that line except the origin, (2,0) or (−2,0) is closer.

### (b)(i) Linear SVM: support vectors and y(X₁, X₂) [6]

**Step 1 (picture):** blue is at height X₂ = 2. The nearest reds, (±2, 0), are at height X₂ = 0. The widest straight gap is the horizontal strip 0 < X₂ < 2, so the **boundary is X₂ = 1**.

> **Support vectors: (2,0), (−2,0), (0,2)** [3]. (0,−2) lies behind the margin, so it is not a support vector.

**Step 2 (equation):** the boundary is horizontal, so **w₁ = 0**. Require y = +1 at the red support vectors and y = −1 at the blue one:
- At (2,0): 0·w₂ + b = +1, so b = 1.
- At (0,2): 2w₂ + 1 = −1, so w₂ = −1.

> **y(X₁, X₂) = −X₂ + 1** [3]

**Check:**
- y(2,0) = y(−2,0) = +1 ✓
- y(0,2) = −1 ✓
- y(0,−2) = +3 (beyond the margin, so not a support vector) ✓
- Margin width 2/‖w‖ = 2/1 = 2, which matches the gap ✓

(The model solution's −2X₂ + 1 gives −3 at (0,2), which violates the margin. It is wrong.)

### (b)(ii) Lagrange multipliers α₁…α₄ for (2,0), (0,2), (−2,0), (0,−2) [4]

Use the two stationarity conditions. They are **not on the crib sheet**, so learn them:
1. **w = Σ αᵢ tᵢ xᵢ**
2. **Σ αᵢ tᵢ = 0**

Also, αᵢ = 0 for every point that is not a support vector, so **α₄ = 0**.

w = α₁(+1)(2,0) + α₂(−1)(0,2) + α₃(+1)(−2,0) = (2α₁ − 2α₃, −2α₂) = (0, −1)

- X₁ component: α₁ = α₃
- X₂ component: −2α₂ = −1, so α₂ = 0.5
- Balance condition: α₁ − α₂ + α₃ = 0, so 2α₁ = 0.5 and α₁ = 0.25

> **α₁ = 0.25, α₂ = 0.5, α₃ = 0.25, α₄ = 0**
> (The model solution's 0.5, 1, 0.5 come from its wrong w.)

**Sanity pattern:** the α's on each side sum to the same total (0.25 + 0.25 = 0.5). The balance condition always forces this.

---

## Question 3 — Unsupervised learning (20 marks)

**Data (Fig 3.1):** two concentric rings. The goal is inner ring = cluster A and outer ring = cluster B.

### (a) K-means with Euclidean distance: does it work, and how does it split the data? [3]

> K-means minimises within-cluster variance by assigning each point to its nearest centroid (Euclidean distance), so the boundaries between clusters are straight lines and the clusters are implicitly compact, spherical blobs of similar size [1].
> Concentric rings are non-convex and have different radii, and both rings share the same centre of mass (the origin), so no centroid placement plus straight boundary can separate inner from outer. Many inner-ring points are closer to an outer-ring centroid than to their own [1].
> **It fails.** It splits the data into arbitrary pie slices or halves, each containing parts of both rings [1].

### (b) Kernel K-means: does it help? [2]

> **Yes.** Kernel K-means runs K-means in an implicit higher-dimensional feature space defined by a kernel, where the clusters can become separable [1]. An RBF (Gaussian) kernel can handle these non-linear, ring-shaped boundaries [1].

**Intuition:** a single feature r = √(x₁² + x₂²) (distance from the centre) already separates the rings perfectly: inner points have small r and outer points have large r. A kernel gives K-means access to transformations of this kind.

### (c) Mixture models (GMM): would they do better than K-means? [3]

> A GMM assumes the data come from a mixture of Gaussians with unknown μₖ, Σₖ, πₖ, fitted by EM [1].
> Each Gaussian is a single elliptical blob with its density concentrated around its mean. A ring is not like that: its "mean" is its empty centre, so a Gaussian cannot put its mass on a ring [1].
> The fitted means end up between or inside the rings and the result is again a split into halves, so a **GMM does not solve this** [1].

**Rule of thumb for the whole (a)–(c) block:**

| Shape | K-means | Kernel K-means | GMM |
|---|---|---|---|
| Rings / moons (curved, non-convex) | ✗ | ✓ | ✗ |
| Long tilted ellipses | ✗ | ✓ (per model answers) | ✓ |
| Blobs with different spreads | ✗ | ✗ (no variance parameter) | ✓ |
| Round, equal blobs | ✓ | ✓ | ✓ |

### (d) PCA on Fig 3.2 (two round blobs, one bottom-left near (0,0) and one top-right near (4,6)): describe PC1 [2]

> PC1 points in the direction of maximum variance [1]. Each blob on its own is round; the large spread is the separation between the blobs. So PC1 is a line through the overall mean (about midway between the blobs), running along the direction joining the two cluster centres, from bottom-left to top-right [1].

### (e) Describe PC2 [2]

> Principal components are orthogonal [1], so PC2 passes through the same mean, perpendicular to PC1 (running top-left to bottom-right). It captures the much smaller within-blob spread [1].

### (f) Four-step process to choose the number of clusters in kernel K-means [4]

> 1. **Split** the data into k folds [1].
> 2. **Compute the kernel matrix** for the dataset (with a chosen kernel and parameters) [1].
> 3. **Cross-validation loop:** for each candidate number of clusters K and each fold, run kernel K-means on the other k−1 folds, then assign the held-out fold's points to their nearest learned cluster (in feature space) [1].
> 4. **Evaluate and choose:** score the held-out assignments with a quality metric such as within-cluster distance in feature space or the silhouette score. Average over the folds, plot the score against K, and pick the K with the best (or elbow) score [1].

**Why not just use the training distance?** Total within-cluster distance always decreases as K grows, reaching 0 when K = N, so it always favours more clusters. Held-out data isn't fooled by extra clusters that only fit the training points.

### (g) Curse of dimensionality with thousands of genes and hundreds of subjects: two approaches [4]

> With far more features than samples (p ≫ n), the data are extremely sparse in feature space. The number of samples needed grows exponentially with dimension, so models overfit. We need to reduce dimensionality [2]:
> 1. **Feature selection:** keep a subset of the original genes, ranked by how well they discriminate the classes (e.g. a univariate test, or L1/lasso, which zeros out irrelevant genes). Bonus: the result is interpretable, because you can see *which* genes matter [1].
> 2. **Projection / dimensionality reduction:** PCA builds a small number of new features (linear combinations of all genes) that capture the most variance. It is unsupervised and handles correlated genes well, but the components are harder to interpret [1].

---

## Lessons from this paper
- **Always verify the model answers.** Plug each support vector into y(x) (it must give ±1) and re-check the nearest-neighbour distances.
- **Q1 and Q3 marks are for reasons:** name the method's assumption, then say why *this* data breaks or fits it.
- **Q2 is pure mechanics:** squared distances, bisectors with ranges, the SVM picture, then the equation, then the α's.
