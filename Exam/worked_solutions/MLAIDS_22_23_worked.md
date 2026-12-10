# MLAI4DS 2022/23 — Worked Solutions (with explanations)

Source: `Exam/papers/MLAIDS_22_23_with_sol.pdf`
Format: 90 min · 60 marks · 3 × 20. Rough pace: ~1.5 min per mark.

This paper uses the **older Q2 style**: an applied classifier design question (hate speech), weighted accuracy, a logistic regression calculation, then an SVM drawn on a picture. Q1 and Q3 follow the usual template.

---

## Question 1 — Regression (20 marks)

**Data (Fig 1):** world population growth rate (%), 1950–2021.
- **1950–58:** rises from ~1.73 to ~2.0.
- **~1959–61:** a sharp **drop** to ~1.57–1.7. This is the Chinese famine, but you don't need to know that.
- **~1963:** a **spike** to ~2.27, then ~2.0–2.1 through the late 1960s.
- **1970s–1990:** declines to ~1.75, with a small rise to ~1.82 around 1988.
- **After 1990:** a steady decline to ~1.27 by 2005, then flat until ~2013.
- **2015–2021:** falls steeply to ~0.83.

### (a) Propose a rescaling strategy for Year and explain why it is appropriate [4]

**Exam answer**
> **Strategy (2 marks):** standardise (whiten): x′ = (year − mean(year)) / std(year). This gives values of roughly −1.7 to +1.7 for 1950–2021. (Min-max scaling, x′ = (year − 1950)/(2021 − 1950) ∈ [0, 1], or subtracting a reference year and dividing by a scale, also earn these marks.)
> **Why (2 marks):** raw years are ~2000, so high-order polynomial terms (year^d) become enormous. Rescaling keeps the absolute values small, so high-order terms stay well behaved [1]. It also keeps the columns of the design matrix on a comparable scale, so the matrix inversion in the least-squares solution w = (ΦᵀΦ)⁻¹Φᵀt stays numerically stable [1].

### (b) Order-1 polynomial: identify the two most likely poorly fitted points and explain why [6]

**Exam answer**
> **Poorly fitted:** the ~1960 drop (y ≈ 1.57), the ~1963 spike (y ≈ 2.27) and the 2021 value (y ≈ 0.83). Name any two [2].
> **Reasoning:**
> - An order-1 polynomial is a **straight line** [1].
> - The data has two regimes:
>   - **Before ~1990**, the growth rate fluctuates a lot but stays roughly level on average (~1.8–2.1) [1].
>   - **After ~1990**, it declines consistently [1].
> - A single straight line has to average over both regimes, so it slopes gently downwards through the middle of the data. It cannot follow the dramatic drop and jump around 1960–63, which are the largest deviations from the line [1]. (Alternative final mark: it also misses the sharp fall towards 2021, which sits well below the line.)

**How to approach it:** a straight line can't bend. Find the **biggest vertical deviations** from a line through the middle of the cloud. Those are always the sharp, isolated features.

### (c) Sigmoid basis h = sigmoid((xₙ − μₖ)²/s): one advantage and one disadvantage vs polynomials [4]

**Exam answer**
> **Advantage:** the variability of the data is not uniform across x. There are large fluctuations in the early years (1950–1970) and a smooth decline later [1]. The sigmoid basis functions are **location-specific (local)**: each one only affects the fit near its centre μₖ. So they can model the sharp local features (the 1960 dip and the 1963 spike) without disturbing the smooth later section. Polynomials model a **global** effect, where every term affects all x values, so fitting the early wiggles would distort the whole curve [1].
> **Disadvantage:** you must choose the hyperparameters μₖ [1] and s [1]. Poor choices cause underfitting or overfitting, and they need tuning, e.g. by cross-validation.

### (d) μₖ = xₙ, s = 10, with plain linear regression, ridge and lasso: identify the method in Fig 2 A, B and C [6]

- **A:** follows the general shape but **misses many points between 1990 and 2010**. The curve sits off the data, with a kinked, stepped look.
- **B:** a smooth curve that follows the trend well but **ignores the extreme points on the left** (the 1960 dip and the spike).
- **C:** fits nearly every point, including the 1960 dip and the 1963 spike **exactly**.

**Exam answer**
> **Fig 2A = Lasso** [1]. The fit misses many points between 1990 and 2010, which suggests the weights of the basis functions centred in that region have been pushed **exactly to zero**, so nothing models those points [1]. Of the three methods, only lasso, with strong regularisation, does this [1].
> **Fig 2B = Ridge** [1]. The model ignores the extreme points on the left (the 1960–63 dip and spike) [1]. The weights controlling the corresponding basis functions have been shrunk to very small values, so the curve is smoothed over the extremes, but no region is completely switched off [1].
> **Fig 2C = Plain linear regression (least squares)** [1]. It fits almost every point, including the 1950–1970 fluctuations, perfectly [1]. With no penalty, a large number of basis functions actively contribute, so the fit can bend to every point. This is overfitting-prone [1].

| Signature | Method |
|---|---|
| Hits every point, including the extremes | Least squares |
| Smooth, follows the trend, ignores extremes | Ridge |
| Whole regions missed, flat or stepped segments | Lasso |

---

## Question 2 — Classification (20 marks)

**Scenario:** classify tweets as "hate" or "regular". The training set has **800 regular** and **100 hate** tweets, so it is **imbalanced, 8 : 1**.

### (a)(i) Describe 2 features, including their type [3]

1 mark per feature, plus 1 mark for stating the types.

> 1. **Presence/absence of words from a hate or slur lexicon:** a binary scalar (0/1).
> 2. **Count of strongly negative or profane words** (or a sentiment score): an integer or real-valued scalar.
> 3. *(Alternative)* **Word or sentence embedding** (e.g. an averaged word2vec, or a TF-IDF bag-of-words vector): a real-valued vector.

Any sensible feature counts. Always state "scalar/vector, binary/integer/real". That is the third mark.

### (a)(ii) A faulty classifier always predicts "regular": what is its weighted classification accuracy? [2]

> Regular-class accuracy = 800/800 = **100%**; hate-class accuracy = 0/100 = **0%**.
> Weighted (class-averaged) accuracy = (100% + 0%)/2 = **50%**.

**Why the question exists:** plain accuracy would be 800/900 ≈ **88.9%**, which looks great for a useless classifier. On imbalanced data you average per-class accuracy (equivalently, the mean of recall and specificity). This exposes a classifier that ignores the minority class. In confusion-matrix terms, if "hate" is the positive class, recall = TP/(TP + FN) = 0/100 = 0.

### (a)(iii) Logistic regression with w = [−1.8, 2.1, −0.3]ᵀ and x = [1, 1]ᵀ: compute the output probability [4]

> **Bias trick:** w has 3 entries [w₀, w₁, w₂] and x has 2, so augment x to [1, 1, 1].
> z = wᵀx = −1.8 + 2.1(1) − 0.3(1) = **0** [2]
> σ(z) = 1/(1 + e⁰) = **0.5** [2]

Interpretation: the point lies exactly on the decision boundary (z = 0), so the classifier is maximally uncertain.

### (a)(iv) Why is the linearity assumption of logistic regression a limitation? [2]

> Because z = wᵀx is linear in the features, the decision boundary σ(z) = 0.5, i.e. wᵀx = 0, is a **straight line / hyperplane**, so LR can only learn linear decision boundaries [1]. Many real problems need non-linear boundaries (e.g. one class surrounded by another), which plain LR cannot represent without engineered non-linear features such as polynomial terms or kernels [1].

### (a)(v) Could the piecewise-linear function g(z) in Fig 3 replace the sigmoid? [2]

g(z) is a "hard" sigmoid. It is flat-ish near 0 for very negative z, rises linearly through g(0) = 0.5, and is flat-ish near 1 for large z.

> **Yes** [1]. It shares the properties we need from a sigmoid: it is **bounded in [0, 1]** (so the output can be read as a probability), **monotonically increasing**, and gives g(0) = 0.5, so the decision boundary stays at z = 0 [1].
> Caveats worth a line: it is not smooth (it has kinks), so it isn't differentiable everywhere, which makes gradient-based optimisation of the likelihood harder (the model solution notes it's still solvable, e.g. via linear programming). If it reaches exactly 0 or 1, log-likelihood terms for misclassified points become −∞.

### (b) Linear hard-margin SVM on the 8 points of Fig 4

**Layout:**
- **Circles (one class):** points **2, 3, 5, 8**, all in a single vertical column on the left.
- **Triangles (the other class):** points **1, 4, 6, 7**, on the right.
- **Point 4** is the leftmost triangle. Its height lies between circles 2 and 5.

#### (i) Draw the decision boundary (solid) and the margins (dotted) [3]

> **Construction:**
> - The closest approach between the classes is the **horizontal gap** between the circle column and triangle 4. Because 4's height lies within the column's vertical range, the nearest circle-hull point to 4 is directly to its left.
> - **Negative margin (dotted):** the vertical line through circles 2, 3, 5, 8.
> - **Positive margin (dotted):** the vertical line through triangle 4.
> - **Decision boundary (solid):** the vertical line exactly halfway between the two dotted lines (distance b from each).
>
> If you can't draw, describe it: "a vertical line midway between the column of circles and triangle 4, with dotted vertical margins through the circles and through point 4."

#### (ii) Which points are the support vectors? [2]

> **2, 3, 5, 8 and 4.** All four circles lie exactly on the left margin line, and 4 lies on the right margin line. Missing even one support vector scores 0, so include every point that touches a margin.

**Why all four circles?** A support vector is any point lying exactly on a margin, i.e. with yᵢ(wᵀxᵢ + b) = 1. Because the circles are collinear and vertical, they all sit on the margin.

#### (iii) What is the training error? [1]

> **0.** The data is linearly separable and a hard-margin SVM separates it perfectly.

#### (iv) Removing which single point would change the decision boundary? [1]

> **Point 4.**
> - It is the *only* support vector on the triangle side. Without it, the nearest triangle is further right (point 7), so the margin widens and the boundary moves right.
> - Removing any one circle changes nothing, because the other circles still define the same left margin line.
> - Removing a non-support vector (1, 6, 7) never changes an SVM.

**General principle:** the SVM solution depends **only on the support vectors** (the points with αᵢ > 0). Removing a non-support vector never changes the boundary. Removing a support vector changes it only if no other point holds that margin in place.

---

## Question 3 — Unsupervised learning (20 marks)

**Data (A1/A2):** two interleaved crescent shapes ("moons"):
- an outer C-shaped band, opening to the right
- an inner crescent nested inside it

The goal is outer C = one cluster and inner crescent = the other.

### (a) K-means with Euclidean distance: what happens? [2]

> **No, K-means cannot achieve the two expected clusters** [1]. It assigns points to the nearest centroid by Euclidean distance, so the boundary between the two clusters is a **straight line** (the bisector of the two centroids). Points that are close together but belong to different crescents (the inner crescent sits right next to parts of the outer band) get clustered together. It splits the picture roughly into two halves, each containing pieces of both shapes [1].

### (b) Kernel K-means: does it help? [3]

> **Yes, it should help** [1]. A kernel (e.g. RBF) implicitly projects the data into a different feature space where the two crescents can be separated easily [1]. It also relaxes K-means' dependence on plain Euclidean distance in the original space, allowing a more appropriate similarity measure for curved, non-convex clusters [1].

### (c) Mixture models: better than K-means? [3]

> **Probably not** [1]. A GMM assumes each cluster is Gaussian, and captures each cluster's variation through its mean and covariance [1]. Each component is a single convex elliptical blob, and a curved crescent can't be approximated by one ellipse: the crescent's mean lies in its empty hollow. So a GMM with 2 components won't recover the shapes and will perform poorly [1].

### (d) Sketch D1 and the first principal component [2]

D1 is a single elongated cloud of points running from **top-left to bottom-right** (negative correlation).

> **PC1:** a line through the centre (mean) of the cloud, running from top-left to bottom-right **along the long axis of the cloud** [1 for the drawing/description]. PC1 is the direction of greatest variance, and the data is most spread out along that diagonal [1].

### (e) Sketch the second principal component [2]

> **PC2:** a line through the same mean, **perpendicular to PC1**, running from bottom-left to top-right [1 for the drawing/description], because PCA components are orthogonal. PC2 captures the remaining (much smaller) spread across the width of the cloud [1].

### (f) Why is PCA used (at least two applications), and how do you choose the number of components? [2]

> **Uses (1 mark):** dimensionality reduction (compress many correlated features into a few); visualising high-dimensional data in 2D or 3D; feature extraction before a classifier; de-noising and anomaly detection.
> **Choosing the number of components (1 mark):** cross-validation. Leave out data points (or entries) at random, reconstruct them using the first M components (the matrix-factorisation view, X ≈ ZWᵀ), and compute the held-out **mean squared reconstruction error** as M increases. Choose M where the error stops improving. (A simpler alternative: keep enough components to explain ~90–95% of the variance, or use the elbow of the scree plot.)

### (g) Feature selection by projection (PCA) vs by class discrimination: advantages and disadvantages [6]

Set up the two approaches before comparing them:
- **Projection (e.g. PCA):** builds new features as combinations of all the original ones, chosen to maximise **variance**.
- **Discriminative selection:** scores each original feature by how well it separates the two classes (e.g. a t-test or Fisher score) and keeps the top ones.

**Exam answer**
> **Projection methods: advantages**
> - They map the data into a new coordinate system and keep the components of maximum variance. They are **unsupervised**, so no class labels are needed [1].
> - Each new feature is a **combination of all the original features**. Nothing is discarded outright, and correlated or redundant features are merged into a compact representation [1].
> - Because no feature is completely excluded, they model the **intrinsic structure** of the dataset well in fewer dimensions [2].
>
> **Projection methods: disadvantages**
> - They depend on the intrinsic properties of the data (variance and correlations), not on the classes. The directions of **highest variance need not be the most discriminative**, so a low-variance but class-separating direction can be thrown away.
> - The components are **hard to interpret**, because each mixes all the features.
> - The optimal number of components can be **unstable and less meaningful** [2].
>
> **Discriminative selection, by contrast:**
> - It directly targets class separation and keeps **interpretable** original features.
> - But it **needs labels**.
> - It typically scores features one at a time, so it misses useful *combinations*.
> - It handles **highly correlated** features poorly: it may keep several redundant copies, or drop a feature that is only useful jointly with another.

**Decision rule for applied versions:** if the goal is interpretability (e.g. "which genes matter?"), use discriminative selection. If you need compression or visualisation, or you have no labels, use projection.

---

## Lessons from this paper
- **Imbalanced data:** always report per-class (weighted) accuracy or recall. A trivial "always majority" classifier scores 50% weighted.
- **Logistic regression:** use the bias trick, then z = wᵀx, then σ(z). Know σ(0) = 0.5 and that the boundary is wᵀx = 0, i.e. linear.
- **An SVM from a picture:** the support vectors are **every** point touching a margin. Only removing a support vector that is "alone on its margin" moves the boundary.
- **Q1(d) with three methods:** least squares hits everything, ridge smooths over the extremes, lasso switches off whole regions.
- **Q3:** curved shapes need a kernel. A GMM fails on curves because a Gaussian is a single ellipse.
