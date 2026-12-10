# MLAI4DS 2023/24 — Worked Solutions (with explanations)

Source: `Exam/papers/MLAIDS_23_24_with_sol.pdf`
Format: 90 min · 60 marks · 3 × 20. Rough pace: ~1.5 min per mark.

> Notes on the paper itself: Q1's stem says "world population growth rate", which is a copy-paste leftover from 22/23. The data is actually **log₁₀ training-set size of ML models vs year**. In Q2 the tuple list says "<(0,2),−1>" twice; the figure shows the second point is **(0,−2)**.

---

## Question 1 — Regression (20 marks)

**Data (Fig 1.1):** the y-axis is log₁₀ dataset size.
- **1950–60:** a few points at y ≈ 2–5.5, plus one at about 11 (~1959).
- **1962–1980:** a **gap with no data**, then a single point at (1980, ~1.7).
- **1986–2023:** dense points rising almost linearly from ~5 to ~28. Notable scatter:
  - a cluster at ~17–19 around 1992–95 (above the trend)
  - a low point at (~2004, ~6)

### (a) Which rescaling was used for Fig 1.2, and why? [4]

The rescaled years in Fig 1.2 run from about **−2.5 to 1.5**.

**Exam answer**
> **Whitening / standardisation** was used [1]: x′ = (year − mean(year)) / std(year) [1].
> Evidence:
> - The rescaled years are centred near 0, with roughly equal numbers of points on each side of 0, so the mean ≈ 0 [1].
> - They span about −2.5 to 1.5, a few units either side of 0, which is consistent with unit variance (std = 1) [1].
> - (It is not min-max scaling, which would map everything into [0, 1] with no negative values.)
> **Why apply it:** raw years (~2000) raised to high powers give enormous numbers, so ΦᵀΦ becomes ill-conditioned and the least-squares inversion is unstable. Standardised values keep the powers small.

### (b) Order-2 polynomial: which two points are most likely poorly fitted, and why? [6]

**Exam answer**
> **Poorly fitted:** the point at (1980, y ≈ 1.7) and the point at (~2005, y ≈ 6). Also acceptable: the 3 points at ~1990–95 with y ≈ 17–19 [2].
> **Reasoning:**
> - An order-2 polynomial is a quadratic: one convex (∪) curve with a single bend [1].
> - To fit the low early values and the steep later rise, its global minimum lies in the years before 1970 [1].
> - Its right arm follows the strong upward trend from 1980 to 2020 [1].
> - The curve is dominated by the dense, almost straight-line region from 1985 to 2020, so it runs through the middle of that cloud. Points that sit far off the line are left as clear outliers [1]:
>   - the 1980 point, far below the rising arm
>   - the ~2004 dip, far below
>   - the 1990s cluster, above

**How to approach it:** shape (one bend) → placement (minimum where?) → misses (points far from the smooth arm). Same method as 24/25.

### (c) RBF basis vs polynomials for this data: one advantage and one disadvantage [4]

**Exam answer**
> **Advantage:** the data is very unevenly spread across x, with a clear gap from 1960 to 1980 and dense data after 1985 [1]. RBFs are **local** basis functions: each one only affects predictions near its centre μₖ. They can be placed where the data gives strong support and can model each region separately, whereas a polynomial's **global** terms are pulled around by every point [1].
> **Disadvantage:** the hyperparameters μₖ and s must be chosen [1]. A poor choice of μₖ leaves the 1960–80 gap uncovered, and the predictions there can be very bad [1].

**Why the gap is dangerous:** an RBF is ≈ 0 far from its centre. If no centre lies near 1970 and s is small, every basis function is ≈ 0 there. The prediction collapses towards 0 (or towards the bias), giving a nonsense dip in the middle of a rising trend. A polynomial at least interpolates smoothly across the gap.

### (d) RBF with μₖ = xₙ and s = 10: which of Fig 1.3 A and B is ridge, and which is lasso? [6]

- **A:** a gently rising, slightly curved line from ~12.5 to ~15.5.
- **B:** a perfectly horizontal line at ~15.

**Exam answer**
> **Figure A = Ridge (L2)** [1]. The fitted curve is close to a flat straight line but still slightly curved and sloped. This happens when most basis-function weights have been shrunk to close to zero, but **not exactly** zero [1]. The L2 regularisation strength λ is set too strong [1].
> **Figure B = Lasso (L1)** [1]. The fit is a perfectly flat line. Every RBF weight has been set **exactly** to zero and only the constant (bias) term survives. The model solution phrases this as "only one basis function has a non-zero coefficient" [1]. Only L1 produces exact zeros. The L1 strength λ is set too strong [1].

**Extra insight (not needed for the marks):** the x-axis of these figures is the *rescaled* year, about −2.5 to 1.5. On that scale s = 10 is enormous, so every RBF is a nearly flat, very wide hump and all the basis functions look almost the same. They are highly correlated, which is why even ridge can only produce a near-straight line here.

---

## Question 2 — Classification (20 marks)

**Data:**
- red (+1): (2,0), (3,0)
- blue (−1): (0,2), (0,−2), (−1,0)

```
        X2
    2 |  B
    1 |
    0 B--+-----R--R     X1
   -1 |
   -2 |  B
     -1  0  1  2  3
```

### (a)(i) 1-NN: equations of the decision boundary [6]

**Method:** draw perpendicular bisectors between neighbouring points with **different labels**, and use each one only where those two points are the nearest ones. Red's front point is (2,0). It faces three blue points.

*(−1,0) vs (2,0):*
- The midpoint is x = 0.5, so the bisector is **X₁ = 0.5**.
- It is the boundary only close to the axis, between the triple points found below.

*(0,2) vs (2,0):*
- Start from x² + (y−2)² = (x−2)² + y².
- This simplifies to **y = x**.

*(0,−2) vs (2,0):*
- By symmetry, **y = −x**.

*Where the segments meet:*
- X₁ = 0.5 meets y = x at (0.5, 0.5). Check: this point is equidistant from (−1,0), (0,2) and (2,0), with squared distance 2.5 to each.
- Likewise X₁ = 0.5 meets y = −x at (0.5, −0.5).

> **X₁ − X₂ = 0 for X₁ > 0.5, X₂ > 0.5** [2]
> **X₁ + X₂ = 0 for X₁ > 0.5, X₂ < −0.5** [2]
> **X₁ − 0.5 = 0 for −0.5 < X₂ < 0.5** [2]

**Completeness note (the model solution misses this, and it's worth adding one line in the exam):** beyond (2.5, ±2.5), the red point nearest to blue's region becomes (3,0) rather than (2,0).
- The bisector of (0,2) and (3,0) is 6X₁ − 4X₂ − 5 = 0.
- So the upper boundary bends onto **6X₁ − 4X₂ = 5 for X₁ > 2.5**.
- Symmetrically, the lower boundary bends onto **6X₁ + 4X₂ = 5 for X₁ > 2.5**.
- Check at (4, 4.75): squared distance to (0,2) = 16 + 7.56 = 23.56, and to (3,0) = 1 + 22.56 = 23.56 ✓.
- Writing the three segments above earns the 6 marks; this extension shows full understanding.

### (a)(ii) Classify (0,0), (0.7,0) and (0.3,0) [3]

Squared distances:

| Test point | to (−1,0) B | to (2,0) R | to (0,±2) B | Label |
|---|---|---|---|---|
| C₁ (0,0) | **1** | 4 | 4 | **−1** |
| C₂ (0.7,0) | 2.89 | **1.69** | 4.49 | **+1** |
| C₃ (0.3,0) | **1.69** | 2.89 | 4.09 | **−1** |

> C₁ = −1, C₂ = +1, C₃ = −1. This is consistent with the X₁ = 0.5 boundary: points left of 0.5 are blue and points right of it are red.

### (b)(i) Linear SVM: support vectors and y(X₁, X₂) [4]

**Picture:** the blue points nearest to red are (0,2) and (0,−2), both at X₁ = 0. (−1,0) sits further back. The nearest red is (2,0). The closest approach between the classes is from (2,0) to the blue segment X₁ = 0, a distance of 2. So the widest gap is the vertical strip 0 < X₁ < 2, and the **boundary is X₁ = 1**.

> **Support vectors: (2,0), (0,2), (0,−2)** [1]

**Equation:** the boundary is vertical, so **w₂ = 0**.
- At (2,0): 2w₁ + b = +1.
- At (0,±2): b = −1.
- So w₁ = 1.

> **y(X₁, X₂) = X₁ − 1** [3]

**Check:**
- y(2,0) = +1 ✓ and y(0,±2) = −1 ✓
- y(3,0) = +2 and y(−1,0) = −2, both beyond the margin, so not support vectors ✓
- Margin width 2/‖w‖ = 2 ✓

### (b)(ii) Lagrange multipliers α₁…α₅ for (2,0), (0,2), (0,−2), (3,0), (−1,0) [5]

The points that are not support vectors get zero: **α₄ = α₅ = 0**.

w = Σ αᵢ tᵢ xᵢ = α₁(+1)(2,0) + α₂(−1)(0,2) + α₃(−1)(0,−2) = (2α₁, −2α₂ + 2α₃) = (1, 0)

- X₁ component: α₁ = 0.5
- X₂ component: α₂ = α₃
- Balance condition Σ αᵢtᵢ = 0: α₁ − α₂ − α₃ = 0, so α₂ = α₃ = 0.25

> **α₁ = 0.5, α₂ = α₃ = 0.25, α₄ = α₅ = 0**

### (b)(iii) Which classifier is more accurate, k-NN or SVM? [2]

> **k-NN** [1]: it is a non-linear classifier whose decision boundary adapts to the local arrangement of the data, while the linear SVM is restricted to a single straight line [1].

**Honest caveat:** on these five training points, both classifiers have zero training error, so the question really tests "non-linear vs linear flexibility". If asked to discuss further, mention that 1-NN is sensitive to noise and outliers and the max-margin SVM is more robust. The expected 2-mark answer is "k-NN, because it's non-linear".

---

## Question 3 — Unsupervised learning (20 marks)

**Data (Fig 3.1):** three Gaussian-looking clusters.
- **Upper right:** elongated diagonally.
- **Left:** roundish.
- **Bottom:** a wide, horizontally stretched band.

Some clusters are **anisotropic** (stretched, with a different spread in different directions).

### (a) K-means with Euclidean distance: what happens? [3]

> The clusters look Gaussian, and some are anisotropic: stretched, with an unequal spread in different directions [1]. K-means uses Euclidean distance to the centroid, which implicitly assumes round (isotropic), equal-variance clusters, so it can't encode anisotropy. It will be only **partially effective** [1]. It will place the three centres roughly correctly, but points at the far ends of the stretched clusters are closer to a neighbouring centroid and will be misassigned [1].

### (b) Kernel K-means: does it help? [2]

> Yes (expected answer): a Gaussian (RBF) kernel lets K-means form non-linear boundaries and can accommodate the anisotropy in the data [1], so the recovered clusters would fit the ground truth closely [1].

(Compare 21/22 Fig 4, where the clusters have *different spreads* rather than just different shapes. There the model answer says the kernel does **not** help, because kernel K-means has no per-cluster variance parameter. Read the shape carefully.)

### (c) Mixture models: better than K-means? [3]

> **Yes. GMMs are the ideal method** for clusters generated by Gaussians [1]. Each component has its own mean μₖ, **full covariance Σₖ** (which captures stretch and tilt) and weight πₖ, fitted by EM, so each cluster's specific spread and orientation is modelled [1]. The clusters obtained will be a close fit, with the extra advantage of recovering the parameters of the generative process (means, covariances, mixing weights) [1].

### (d) PCA on Fig 3.2: describe PC1 [2]

The data forms two elongated clusters stacked vertically:
- one at x ≈ −2 to 2, y ≈ 6–14
- one at x ≈ 0 to 4, y ≈ 0–7

> PC1 lies along the direction of greatest variance [1]. The variance in y (0 to 14) is much larger than in x (about −2 to 4), so PC1 is an **almost vertical line** through the overall mean (≈ (1, 7)), tilted slightly to follow the drift of the clusters [1].

### (e) Describe PC2 [2]

> PCA components are orthogonal [1], so PC2 passes through the same mean and is **perpendicular to PC1**: an almost horizontal line, capturing the much smaller x-spread [1].

### (f) Choosing the number of clusters in a mixture model [3]

> 1. Use **k-fold cross-validation** [1].
> 2. For K = 1, 2, 3, …, fit the GMM (by EM) on the training folds and compute the **log-likelihood of the held-out fold**. Average over folds to get a curve of held-out log-likelihood against K [1].
> 3. Choose K at the **maximum** (or where the curve stops improving) [1].

**Why held-out data?** Training log-likelihood keeps rising as K grows, because more components can always fit the training points more tightly. Held-out likelihood falls once extra components start fitting noise.

### (g) Detecting outliers with a mixture model: pseudocode with each step explained [5]

```
1. Choose K (e.g. by the CV procedure in (f)).
2. Fit a GMM by EM. Parameters θ = {π_k, μ_k, Σ_k} for k = 1..K:     [2]
     - initialise θ (e.g. from a K-means solution)
     - E-step: compute responsibilities q_nk = P(cluster k | x_n)
     - M-step: update μ_k, Σ_k, π_k using the q_nk
     - repeat until the log-likelihood converges
3. For each point, compute how probable it is under the fitted model: [1]
     p(x_n) = Σ_k π_k N(x_n | μ_k, Σ_k)
   This falls as the point gets further from every cluster's distribution.
4. Set a threshold (e.g. a low percentile / p-value) and flag          [2]
     outliers O = { x_n : p(x_n) < threshold }
```

**Important subtlety:** the model solution writes "outliers = points with q_nk < thres". But q_nk are *relative* probabilities that sum to 1 over k. A point far from every cluster still gets q_nk ≈ 1 for its nearest cluster. The quantity that becomes tiny for an outlier is the **likelihood p(xₙ)**, so threshold that. Writing "low probability under the fitted model" covers both readings.

---

## Lessons from this paper
- **"Identify the rescaling" questions:** read the axis. Centred on 0 with a spread of about ±2 means standardisation; [0, 1] means min-max.
- **1-NN boundaries:** find the **triple points** (equidistant from three training points). That's where segments start and stop, and it gives you the ranges.
- **SVM:** do the picture first, then y = ±1 at the support vectors, then w = Σαtx with Σαt = 0. Check every support vector.
- **Q3:** decide whether the clusters are **curved** (use a kernel) or **stretched / different spread** (use a GMM).
