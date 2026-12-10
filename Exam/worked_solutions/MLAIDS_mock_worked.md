# MLAI4DS Mock Exam — Worked Solutions (explained simply)

Source: `Exam/papers/MLAIDS_mock_exam.pdf`
60 marks. The mock tests **core concepts** rather than reading plots: loss functions, the confusion matrix, AUC and K-means/GMM basics. It's a good check that the fundamentals are solid.

---

## Question 1 — Regression

### (a) Why do outliers affect the squared loss more than the absolute loss? [6]

**Simple idea:** define the error eₙ = tₙ − wᵀxₙ.
- The **squared loss** charges e².
- The **absolute loss** charges |e|.

For big errors, e² is *much* bigger than |e|:

| error e | absolute \|e\| | squared e² |
|---|---|---|
| 0.5 | 0.5 | 0.25 |
| 1 | 1 | 1 |
| 3 | 3 | 9 |
| 10 | 10 | **100** |

```
loss
 |        squared  /
 |               /
 |             /    absolute
 |          / ___---
 |       /---
 |___---/
 +------+--------------- |e|
        1
```

**Exam answer**
> For small errors (|eₙ| < 1), the absolute loss is actually **larger** than the squared loss [2]. But as |eₙ| grows, the squared loss grows **much faster** (quadratically rather than linearly) [2]. Outliers have very large eₙ, so they contribute a huge share of the total squared loss. The optimiser then shifts the line towards them to reduce that term, so outliers have far more influence on squared-loss fits than on absolute-loss fits [2].

### (b) Which statement is true? [2]

> **B: the squared loss is equivalent to assuming normally (Gaussian) distributed noise.**

**Why the others are false:**
- **A is false:** squared loss has an exact closed-form solution, w = (XᵀX)⁻¹Xᵀt. It is analytically tractable.
- **C and D are false:** regularisation penalises the **weights** (L1 = Σ|w|, L2 = Σw²). It isn't the absolute or squared *loss on the errors*.

**Why B is true:** if t = wᵀx + Gaussian noise, the likelihood is ∝ exp(−(t − wᵀx)²/2σ²). Maximising it means minimising Σ(t − wᵀx)², which is the squared loss.

### (c) Why can't the training squared loss be used to choose model complexity? [3]

> Training minimises the loss **on the training data** [1]. A more complex model (e.g. a higher polynomial order) can always fit the training data at least as well, so the training loss at its minimum **always decreases** as complexity grows [2]. So it would always pick the most complex model, the one that overfits. Use held-out data (a validation set or cross-validation) instead.

### (d) Model tₙ = w₁xₙ + w₂xₙ³ with w = [2, 1]ᵀ: predict for x_new = 3 [2]

> t = 2 × 3 + 1 × 3³ = 6 + 27 = **33**

### (e) RBF with given s: describe a procedure for choosing the centres μ_{d,k} and the number K [4]

**Exam answer**
> **Centres [2]:** a common choice is to put a centre at each training data point, μₖ = xₖ. Each basis function is then a bump sitting on a data point.
> **Number K [2]:** that choice gives K = N, one basis per point. The mock solution uses "every data point except the n-th", i.e. K = N − 1. Alternatives:
> - use a **subset** of the points
> - use **K-means cluster centres** as the μₖ
> - choose K (and hence which centres) by **cross-validation**: try several values of K and keep the one with the lowest held-out error

Any clear, reasonable procedure scores. The examiner wants to see *how K is chosen* and *what μ is*.

### (f) Difference between the functions RBF and the linear model wᵀxₙ can fit (with a graph) [3]

> The **RBF** model can produce **non-linear**, wiggly curves, because it is a sum of bumps [1]. The **linear model** wᵀxₙ can only produce **straight lines** (hyperplanes in higher dimensions) [1]. Graph: the same data points, with a straight line through them and a wiggly RBF curve bending through them [1].

---

## Question 2 — Classification

### (a) Using a classification algorithm, describe (i) generalisation and (ii) overfitting [2 + 2]

> **Generalisation:** the model's ability to make **accurate predictions on new, unseen data**, not just the training data. Example: a spam classifier that correctly labels new emails it has never seen.
> **Overfitting:** the model **memorises the training data**, noise included. Training accuracy is very high but test accuracy is poor. Example: a 1-NN classifier, or an SVM with a very flexible kernel, draws a wiggly boundary around every noisy training point and fails on new points.

### (b) Confusion matrix: compute the metrics [2 + 2 + 2]

| | Truth + | Truth − | Total |
|---|---|---|---|
| **Predicted +** | **TP = 23** | **FP = 5** | 28 |
| **Predicted −** | **FN = 10** | **TN = 12** | 22 |
| Total | 33 | 17 | 50 |

**Simple reading:** columns are the truth and rows are the prediction, the same layout as your crib sheet.

> (i) **Accuracy** = (TP + TN)/total = (23 + 12)/50 = **35/50 = 0.70**
> (ii) **Sensitivity (recall)** = TP/(TP + FN) = 23/33 ≈ **0.70**. "Of the real positives, how many did we catch?"
> (iii) **Specificity** = TN/(TN + FP) = 12/17 ≈ **0.71**. "Of the real negatives, how many did we correctly reject?"
>
> Bonus, in case they ask:
> - **Precision** = TP/(TP + FP) = 23/28 ≈ 0.82
> - **F1** = 2TP/(2TP + FP + FN) = 46/61 ≈ 0.75

**Trick:** the denominator of each "rate" is a **column total** (the truth). Sensitivity uses the positive column (33) and specificity uses the negative column (17). Precision uses a **row total** (the prediction).

### (c) Why can't you compute the AUC from a confusion matrix? [4]

> AUC is the **area under the ROC curve** [1]. The ROC curve is made by **varying the decision threshold** and plotting TPR against FPR at each threshold [1]. A confusion matrix comes from **one fixed threshold**, so it gives only a **single point** on the ROC curve [1]. One point can't define the curve or the area under it. You need the classifier's continuous scores to sweep the threshold [1].

### (d) AUC of two classifiers on six test points [4]

**Method:** AUC = (pairs where the positive scores higher)/(total positive–negative pairs). Ties count ½.

**Classifier 1:**
- Positives (true 1) score 1, 0.8, 0.6.
- Negatives score 0.4, 0.2, 0.0.
- Every positive beats every negative: 9/9.

> **AUC = 1** [2]

**Classifier 2:**
- Positives (true 1) score **0.8, 0.6, 0.2**.
- Negatives (true 0) score **0.8, 0.6, 0.2**.

| Positive | vs 0.8 | vs 0.6 | vs 0.2 | Wins |
|---|---|---|---|---|
| 0.8 | ½ (tie) | ✓ | ✓ | 2.5 |
| 0.6 | ✗ | ½ | ✓ | 1.5 |
| 0.2 | ✗ | ✗ | ½ | 0.5 |

> AUC = 4.5/9 = **0.5** [2]. The positives and negatives have identical score distributions, so the ranking is no better than random.

### (e) How the SVM is extended to non-linear classification with the kernel trick [2]

> In the SVM's (dual) objective and its prediction rule, the data only appear as **inner products** xᵢᵀxⱼ [1]. Replace every inner product with a **kernel function** k(xᵢ, xⱼ) = φ(xᵢ)ᵀφ(xⱼ). This equals an inner product in a (possibly much higher-dimensional) feature space, and you never compute φ explicitly [1]. A linear boundary in that feature space is a **non-linear** boundary in the original space. Example: an RBF kernel can separate a class enclosed inside another.

---

## Question 3 — Unsupervised learning

### (a) Pseudocode for K-means (K given) [5]

```
Given: data x_1..x_N, number of clusters K
1. Initialise centroids μ_1..μ_K (e.g. K random data points)
2. For each object n = 1..N:                                      [1]
     For each cluster k = 1..K:
       compute the distance d_nk = (x_n − μ_k)ᵀ(x_n − μ_k)          [1]
     assign object n to the cluster with the smallest distance       [1]
3. Update the mean of each cluster: μ_k = mean of its assigned points [1]
4. If any assignment changed, return to 2; else stop.               [1]
```

### (b) Is the total Euclidean distance between points and their centres a good way to choose K? [2]

> **No** [1]. A larger number of clusters always gives a smaller total distance. With K = N every point is its own centre and the distance is 0, so this criterion would always choose the largest K [1]. Use cross-validation (held-out distance) or the elbow method instead.

### (c) What does each step of EM estimate in a GMM? [4]

> **E-step:** the **assignment probabilities (responsibilities) qₙₖ**, the probability that each data point belongs to each Gaussian component [2].
> **M-step:** the **means μₖ, covariances Σₖ and mixing coefficients πₖ** of the components, re-estimated using the qₙₖ as weights [2].

**Simple picture:**
- The E-step asks "who belongs where, given the current Gaussians?"
- The M-step asks "where should the Gaussians be, given who belongs where?"
- Repeat until the log-likelihood stops increasing.

### (d) Three key differences between K-means and GMMs [4]

> 1. **Hard vs soft assignment:** K-means puts each point in exactly **one** cluster [1]. A GMM gives each point a **probability** of belonging to each cluster [1].
> 2. **Cluster centres and shape:** a GMM estimates the cluster centres (means) [2] **and a covariance matrix for each cluster** [1]. So clusters can be stretched, tilted and of different sizes. K-means only estimates centres and implicitly assumes round, equal clusters.
> 3. (Extra) A GMM also estimates **mixing weights πₖ** and is a probabilistic model, so it gives likelihoods you can use for model selection and outlier detection.

### (e) K-means often converges to a local optimum: a simple fix [3]

> For a fixed K, **run K-means many times from different random initialisations** (multiple restarts) [1]. For each run, compute the **total distance of the points from their cluster means** [1]. **Keep the solution with the smallest total distance** [1].

### (g) Two situations where you'd choose a mixture model over K-means [2]

> 1. **Non-round clusters:** when you don't want to be limited to isotropic (round, equal-spread) clusters, e.g. stretched, tilted or different-size clusters. A GMM's covariance matrices handle these.
> 2. **No natural distance:** when it's not obvious how to define a distance for the data type, but you *can* write a likelihood. For example, binary or count data can use a mixture of Bernoulli or Poisson distributions.
>
> (Also: when you want soft or probabilistic assignments, or likelihoods for outlier detection.)

---

## Lessons from the mock
- **Squared vs absolute loss:** squared grows as e², so outliers dominate it. Squared loss ⇔ Gaussian noise.
- **Training loss always falls with complexity**, so choose complexity by cross-validation. The same idea applies to K in K-means.
- **Confusion matrix:**
  - sensitivity and specificity divide by **truth (column)** totals
  - precision divides by a **prediction (row)** total
- **AUC:** use the pair-counting table, ties count ½. You can't get AUC from a confusion matrix, because that's a single threshold.
- **Kernel trick:** the data only appear as inner products, so swap in k(xᵢ, xⱼ).
- **EM:** the E-step gives qₙₖ; the M-step gives μₖ, Σₖ, πₖ.
