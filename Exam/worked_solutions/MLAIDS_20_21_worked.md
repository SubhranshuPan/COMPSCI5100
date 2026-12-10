# MLAI4DS 2020/21 — Worked Solutions (explained simply)

Source: `Exam/papers/MLAIDS_20_21_with_sol.pdf`
Format: 90 min · 60 marks · 3 questions. This paper has an older structure: Q3 is "describe the clustering results" from pictures.

---

## Question 1 — Regression (20 marks)

**Data (Fig 1):** Olympic men's 100 m winning time against year. The time falls from 12 s (1896) to about 9.7 s (2008), roughly linearly with some wobble.

### (a) To predict the *year* from the winning *time*: what are the target and the attribute? How and why would you rescale for polynomial regression? [6]

**Simple idea:** the **target** is what you want to predict and the **attribute** (input) is what you know. The question flips the usual direction.

**Exam answer**
> **Target = year** [1]. **Attribute = winning time** [1].
> **Rescaling (2 marks):** standardise the attribute, x′ = (time − mean(time)) / std(time). (Min-max to [0, 1] is also fine.)
> **Why (2 marks):** standardising centres the times at 0 with unit spread, so their powers (x′², x′³, …) stay moderate and comparable in size. This keeps the design matrix well conditioned, so the least-squares inversion is numerically stable. It also keeps all the polynomial terms on similar scales, so no single term dominates the fit or the regularisation.

### (b) Using models you've fitted to this data, predict which year might give a winning time of 9 s, and which 13 s. Explain [4]

**Simple idea:** this is **extrapolation**, predicting outside the range of the data. Any reasonable estimate backed by a model scores the marks. Saying how uncertain it is shows understanding.

**Exam answer**
> - **Linear model:** the standard fit to this data is roughly t = 36.4 − 0.0133 × year (times fall ~0.013 s per year).
>   - 9 s: year ≈ (36.4 − 9)/0.0133 ≈ **2060**
>   - 13 s: year ≈ (36.4 − 13)/0.0133 ≈ **1760**
> - **Cubic polynomial:** it fits the slight curvature better and predicts 9 s **after ~2040** and 13 s **before ~1860** [2 for reasonable estimates].
> - **Argument [2]:** both lie outside the data range (1896–2008), so they are extrapolations. Polynomial predictions can swing wildly outside the data, and RBF models fall back towards their bias (~0 effect) far from any centre, so they would give meaningless predictions there. The linear trend is the most defensible.
> - (Also: 13 s "happening" before 1896 is a back-prediction for a year with no Olympics, which shows the model has no physical meaning outside the data.)

### (c) RBF with centres μ at the data points: strength, risk, and how to mitigate the risk [5]

**Exam answer**
> **Strength:** flexibility. One basis function per data point means the model can fit almost any shape [1].
> **Risk:**
> - **Overfitting:** with N basis functions and N points, it can pass through every point, noise included [1].
> - **Numerical instability:** neighbouring centres give almost identical columns in the design matrix, so ΦᵀΦ is nearly singular and hard to invert [1].
> **Mitigation:**
> - Use **fewer centres** (e.g. a subset of the points, or K-means cluster centres) [1].
> - **Add a small value λ to the diagonal of ΦᵀΦ**, i.e. ridge regularisation, w = (ΦᵀΦ + λI)⁻¹Φᵀt. This makes the inversion stable and shrinks the weights to fight overfitting [1].
> - Choose s and λ by cross-validation.

### (d) Fourier-style model tₙ = Σⱼ Aⱼ cos(j xₙ + θⱼ): what is the basis function, and how do you handle the unknown Aⱼ and θⱼ? [5]

**Simple idea:** linear regression needs the model to be **linear in the unknown parameters**. Aⱼ is fine, but θⱼ sits *inside* the cosine, so the model is not linear in θⱼ. The trig identity pulls θⱼ out.

> **Note:** the paper's hint has the sign wrong. The correct identity is **cos(a + b) = cos a cos b − sin a sin b**.

**Exam answer (full marks route)**

> Expand each term with the identity:
> Aⱼ cos(jx + θⱼ) = Aⱼ cos θⱼ · cos(jx) − Aⱼ sin θⱼ · sin(jx) = **aⱼ cos(jx) + bⱼ sin(jx)**,
> where aⱼ = Aⱼ cos θⱼ and bⱼ = −Aⱼ sin θⱼ are just constants.
> So the model is linear regression with **two basis functions per j: cos(jx) and sin(jx)**, and **aⱼ, bⱼ are ordinary regression weights**. Solve for them by least squares, (ΦᵀΦ)⁻¹Φᵀt. θⱼ has been absorbed into the linear parameters.
> If needed, recover the originals with Aⱼ = √(aⱼ² + bⱼ²) and θⱼ = atan2(−bⱼ, aⱼ).

(Partial-mark route, 3/5: say the basis is cos(jx + θⱼ), Aⱼ is the regression weight, and choose θⱼ by cross-validation.)

---

## Question 2 — Classification (20 marks)

### (a) Use a small example to explain how the logistic regression likelihood tells you how well w fits the data [4]

**Simple idea:** for each point, the likelihood is **the probability the model gives to the label we actually saw**. Multiply over all points (they're independent). A good w gives high probability to every true label, so the product is large. A bad w gives a tiny product.

**Exam answer (with a worked example)**
> One point: p(tₙ | w, xₙ) = σ(wᵀxₙ)^tₙ (1 − σ(wᵀxₙ))^(1−tₙ). That is σ if t = 1 and 1 − σ if t = 0.
> Joint likelihood of all points = **product** of these [1 for constructing the joint].
> **Example** with 4 points (1 feature, z = w·x) [1 for using several (t, x) pairs]:
> - x = −2, t = 0
> - x = −1, t = 0
> - x = 1, t = 1
> - x = 2, t = 1
>
> **Good fit, w = 2 [1]:**
>
> | x | t | z | σ(z) | P(true label) |
> |---|---|---|---|---|
> | −2 | 0 | −4 | 0.018 | 0.982 |
> | −1 | 0 | −2 | 0.119 | 0.881 |
> | 1 | 1 | 2 | 0.881 | 0.881 |
> | 2 | 1 | 4 | 0.982 | 0.982 |
>
> Likelihood = 0.982 × 0.881 × 0.881 × 0.982 ≈ **0.75**
>
> **Bad fit, w = −1 (it gets the direction wrong) [1]:**
>
> | x | t | z | σ(z) | P(true label) |
> |---|---|---|---|---|
> | −2 | 0 | 2 | 0.881 | 0.119 |
> | −1 | 0 | 1 | 0.731 | 0.269 |
> | 1 | 1 | −1 | 0.269 | 0.269 |
> | 2 | 1 | −2 | 0.119 | 0.119 |
>
> Likelihood ≈ **0.001**
>
> **Higher likelihood = better fit.** Training logistic regression means finding the w that maximises it (equivalently, minimises the negative log-likelihood, as in the crib sheet's J(w)).

### (b) A weight table from three logistic regression models (columns): identify each [6]

What each column looks like:
- **Model 1:** several weights are **exactly 0.00000000e+00**; the rest are small.
- **Model 2:** **huge** weights (±10¹ to ±10², e.g. −146, +104).
- **Model 3:** all weights small (around 10⁻¹ to 10⁻³), but **none exactly zero**.

**Exam answer**
> **Model 1 = L1-regularised (lasso) logistic regression** [2]. Some parameters are exactly zero, and only L1 sets weights to exactly 0.
> **Model 2 = plain (unregularised) logistic polynomial regression** [2]. Some weights are very large in absolute value. With nothing penalising size, high-order polynomial terms get big weights, a sign of overfitting.
> **Model 3 = L2-regularised (ridge) logistic regression** [2]. Compared with Model 1, most parameters are small but non-zero: L2 shrinks every weight without eliminating any.

### (c) Compare how the three models in (b) behave when predicting [4]

> For the same input xₙ [1]:
> - **Model 2** (huge weights) gives extreme z values, so its probabilities are pushed to almost exactly 0 or 1. It is over-confident, has a wiggly decision boundary, and overfits.
> - **The L1 and L2 models** have small weights, so z is moderate and their probabilities are less extreme. The model solution phrases this as "likely to produce lower probability of being the positive class" [2].
> - The regularised models therefore **generalise better** to unseen data [1].

### (d) The labels were **swapped** during training (every 1 became 0 and vice versa)

| Correct label | 0 | 0 | 0 | 1 | 1 | 1 |
|---|---|---|---|---|---|---|
| False label (training) | 1 | 1 | 1 | 0 | 0 | 0 |
| P(positive) | 0.9 | 0.8 | 0.7 | ? | 0.2 | 0.1 |

#### (i) AUC with the correct labels, if the classifier learned the false labels perfectly? [2]

> **AUC = 0.**
> - The classifier ranks every *false*-positive above every *false*-negative, so its AUC on the false labels is 1.
> - The true labels are the exact opposite, so every true positive is ranked **below** every true negative: AUC = 1 − 1 = **0**.
> - Using the definition: AUC = P(a random positive scores higher than a random negative), and here that never happens.

#### (ii) Range of the missing "?" for that perfectly trained classifier [2]

> Under the false labels, the "?" point is a **negative** (false label 0). For AUC = 1 on the false labels, every false-positive (0.9, 0.8, 0.7) must score higher than every false-negative (?, 0.2, 0.1).
> So **? < 0.7**, and as a probability ? ≥ 0, giving **? ∈ [0, 0.7)**.

#### (iii) AUC with the correct labels for a *random* classifier trained on the false labels? [2]

> **0.5.** A random classifier has AUC 0.5 on any labels. Flipping the labels gives 1 − 0.5 = 0.5. Random stays random.

**Useful fact:** swapping the labels turns AUC into **1 − AUC**.

---

## Question 3 — Clustering (20 marks)

The pictures come from the sklearn clustering demo. The question asks you to **describe** what K-means and a GMM did, covering three things for each: **parameter estimates, initial conditions, and choosing the number of clusters.**

### (a) Fig 2: concentric rings (inner and outer). Both K-means (A) and the GMM (B) split the picture into left/right halves, each containing parts of both rings [6]

3 marks per method: 1 each for parameters, initialisation, and number of clusters.

> **K-means (A):**
> - **Parameters:** the two cluster centres sit somewhere between the two rings, roughly left and right of the middle (closer to the inner ring). The boundary is a straight line through the middle [1].
> - **Initialisation:** you can't tell which initial centres were used. Because of the symmetry, *many* splits (any straight cut through the centre) are equally good, so different initialisations give different results [1].
> - **Number of clusters:** model selection is hard for the same reason. Many splits are equally good, so the criterion doesn't clearly favour any K [1].
>
> **GMM (B):**
> - **Parameters:** the two means also lie between the rings. The two covariance matrices and mixing weights are almost identical (by symmetry each Gaussian covers half the picture) [1].
> - **Initialisation:** as with K-means, there are many equally good solutions, so the particular split depends on the initialisation [1].
> - **Number of clusters:** model selection is hard, because there are multiple equally good solutions for each choice of K [1].

### (b) Two ways to make a GMM never put an inner-ring point and an outer-ring point in the same cluster (you may use more than 2 clusters) [4]

> 1. **Project the data into a different space** [1] where the rings are well separated [1].
>    For example, use the radius r = √(x₁² + x₂²) (or polar coordinates). Inner points have small r and outer points large r, so a GMM on r separates them easily.
> 2. **Restrict each component's variance to be small** [1] **and use many more clusters** [1].
>    Each small Gaussian then covers only a short arc of *one* ring. None is wide enough to span the gap between the rings, so no cluster mixes inner and outer points. Afterwards, group the components that belong to each ring if you need exactly two clusters.

### (c) Fig 3: three long parallel tilted stripes. K-means (A) cuts across the stripes; the GMM (B) recovers the three stripes correctly [6]

> **K-means (A):**
> - **Parameters:** the three centres are arranged roughly vertically (stacked), each owning a horizontal-ish band that cuts across the tilted stripes [1].
> - **Initialisation:** the initial centres may also have been vertically arranged, though other initialisations are possible [1].
> - **Number of clusters:** cross-validation on the number of clusters might prefer **more than 3**, because round clusters need many pieces to tile long stripes [1].
>
> **GMM (B):**
> - **Parameters:** three very Gaussian-like stripes, with different means but **similar (tilted, elongated) covariance matrices** and similar mixing weights [1].
> - **Initialisation:** here the optimal solution is clear, so multiple initialisations give the **same** result, with only the cluster labels (identities) swapped [1].
> - **Number of clusters:** cross-validation or the marginal likelihood should favour a **3-cluster** solution [1].

### (d) You want the Fig 3(B) result, but must use K-means. Outline one approach in sufficient detail [4]

> **Kernel K-means** [2].
> - **How:** replace every Euclidean distance with a distance in a kernel-defined feature space, computed using **only kernel values** (the kernel trick on the distance) [1]:
>   d_nk = k(xₙ, xₙ) − (2/Nₖ) Σₘ zₘₖ k(xₙ, xₘ) + (1/Nₖ²) Σₘ Σₗ zₘₖ zₗₖ k(xₘ, xₗ)
> - The cluster means live in feature space and are never computed, so each iteration **only updates the assignments** zₙₖ: assign each point to its smallest d_nk, then repeat until nothing changes [1].

(A simpler valid alternative: first **transform/whiten** the data so that the stripes become round blobs, then run ordinary K-means.)

---

## Lessons from this paper
- **Target vs attribute:** the target is what you predict.
- **Extrapolation:** give a number, say which model it came from, and say why it's unreliable.
- **Fourier / trig models:** use the identity to make the model **linear in the parameters**, which gives basis functions cos(jx) and sin(jx).
- **Weight tables:** exact zeros mean L1, huge weights mean no regularisation, small non-zero weights mean L2.
- **Swapped labels:** AUC becomes 1 − AUC, and random stays at 0.5.
- **"Describe the clustering" questions:** always cover **parameters, initialisation, and number of clusters**, one mark each.
