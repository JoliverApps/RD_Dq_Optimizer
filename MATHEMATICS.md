# Mathematical model and calculations

RD EQD2 Optimizer fits the Resilience–Depletion (RD) shoulder displacement Dq by comparing the equivalent doses of selected radiotherapy prescriptions. The running parameter is q, and its value at the selected minimum is reported as Dq. The survival model and BED formalism are described in J. Manuel Oliveira, *Resilience–depletion hypothesis: Unifying BED from conventional to ablative radiotherapy*, *Medical Physics* 53(5), e70490 (2026). [Published article](https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.70490)

The calibration and clinical evaluation behind the ten-prescription prostate preset are described in [Determining the Resilience–Depletion Parameters for BED Calculations Across the Full Fractionation Range in Prostate Cancer Using Established Radiotherapy Prescriptions](https://joliverapps.github.io/Resilience-Depletion_Params_for_Prostate_Cancer/).

## RD survival law

For an acute dose x, the cumulative hazard and surviving fraction are

$$
H(x)=k\left[x-\frac{r}{s}(1-e^{-sx})\right],
\qquad S(x)=e^{-H(x)}.
$$

The parameters obey k > 0, s > 0, and r < 1. Their classical descriptors are

$$
D_0=\frac1k,\qquad D_q=\frac rs,\qquad
\alpha=k(1-r),\qquad \beta=\frac{krs}{2}.
$$

These α and β are the coefficients of the strict low-dose expansion

$$
H(x)=\alpha x+\beta x^2+O(x^3).
$$

| Quantity | Units |
| --- | --- |
| Dose, q, Dq, D₀, α/β | Gy |
| r | Dimensionless |
| k, s, α | Gy⁻¹ |
| β | Gy⁻² |

The response follows from the sign of r:

| Response | r | β | Dq | α/β |
| --- | --- | --- | --- | --- |
| Standard shoulder | 0 < r < 1 | Positive | Positive | Positive |
| Single-hit linear law | 0 | 0 | 0 | Undefined |
| Inverted shoulder | r < 0 | Negative | Negative | Negative |

In all three cases α, k, and D₀ are positive. The derivative

$$
H'(x)=k(1-re^{-sx})>0
$$

ensures decreasing survival for increasing dose. The curvature H″(x) = krs exp(−sx) has the sign of r.

## Signed parameter reconstruction

Enter a positive α/β reference for the q ≥ 0 branch. Denote this input by a₊. For each nonzero candidate, the signed ratio a is selected as

$$
a(q)=\begin{cases}a_+,&q>0,\\-a_+,&q<0.\end{cases}
$$

The application then reconstructs the RD parameters from the signed values:

$$
r=\frac{\sqrt{q^2+2qa}-q}{a},
\qquad s=\frac rq.
$$

The square root is the nonnegative principal root. Both branches satisfy s > 0; positive q gives 0 < r < 1, and negative q gives r < 0. The identities

$$
a=\frac{2(1-r)}{rs},\qquad
\alpha D_0=1-r,\qquad
\beta=\frac{(1-\alpha D_0)^2}{2qD_0}
$$

retain the signs of the selected parameters. In particular, q < 0 gives β < 0 while α and D₀ remain positive.

For positive q, the expression for r is evaluated in the rationalized form

$$
r=\frac{2q}{\sqrt{q^2+2qa}+q}
$$

to avoid subtracting nearly equal numbers. Negative q uses the signed numerator directly. In both cases s is calculated as r/q.

### The single-hit case

At q = 0, the application evaluates the linear law directly:

$$
r=0,\qquad H(x)=kx,\qquad S(x)=e^{-kx}.
$$

Here β = 0 and α/β is undefined. The rate s cannot be determined from this response and is displayed as N/A. The α/β reference remains an input setting for the nonzero candidates.

For any fixed positive fraction dose, the nonzero branches approach this linear response continuously. Parameter reconstruction is skipped at zero, so the calculation never divides by q there.

## Fraction effects, BED, and EQD2

Write each prescription as $(D,n)$, where $D$ is the total dose in Gy and $n$ is the fraction count. For equal fractions, the dose per fraction is $d=D/n$. Define the fraction effect in dose units as

$$
F(d)=\frac{H(d)}k=d-q(1-e^{-sd}).
$$

For n equal fractions with the same response parameters, cumulative hazards add as $H_{\mathrm{course}}=nH(d)$. With α = k(1−r),

$$
\mathrm{BED}(D,n)=\frac{nH(D/n)}\alpha
=\frac{D-nq[1-e^{-sD/n}]}{1-r}.
$$

Using the reference fraction size d₀ = 2 Gy, equality of cumulative hazards gives

$$
\mathrm{EQD2}(D,n)=d_0n\frac{F(D/n)}{F(d_0)}.
$$

The reference effect F(d₀) is positive. The scale k cancels from both BED and EQD2, so neither calculation requires D₀ or k as an input. Their absolute values cannot be estimated from this optimization alone.

At q = 0, F(d) = d and

$$
\mathrm{BED}(D,n)=\mathrm{EQD2}(D,n)=D.
$$

### Numerical evaluation

The calculations use `expm1(-t)` for exp(−t)−1. This retains precision when t = sd is small.

For negative q, F(d) = d + q·expm1(−sd) is a sum of positive terms. Direct evaluation is also used for positive q ≤ d/4, where the subtracted term is bounded by one quarter of d.

For larger positive q, the implementation uses

$$
g(t)=1-\frac{1-e^{-t}}t,
\qquad F(d)=(1-r)d+rd\,g(sd).
$$

The terms are positive and avoid cancellation in d−q(1−exp(−sd)). For t < 0.01,

$$
g(t)=\frac t2-\frac{t^2}6+\frac{t^3}{24}
-\frac{t^4}{120}+\frac{t^5}{720}+O(t^6)
$$

is used, including g(0) = 0. Outside that interval, g(t) is evaluated as 1 + expm1(−t)/t.

The normalization 1−r is evaluated as ars/2 on the positive branch to retain precision when r approaches one. For negative r it is evaluated directly as 1−r. Its value is one in the linear case.

## Optimization and statistics

Let Eᵢ(q) be the EQD2 of prescription i, with N selected prescriptions and arithmetic mean μ(q). The two objectives are

$$
\mathrm{SSE}=\sum_i(E_i-\mu)^2,\qquad
\mathrm{Range}=\max_i E_i - \min_i E_i.
$$

For fixed N, sample SD = √(SSE/(N−1)) has the same minimizers as SSE. Both statistics are reported.

The positive reference magnitude $A=|\alpha/\beta|$ remains fixed. For $r<1$, the corresponding signed descriptor is

$$
D_q=\frac{A r|r|}{2(1-r)},\qquad s=\frac{2(1-r)}{A|r|}\quad (r\ne 0).
$$

At $r=0$, $D_q=0$ and the linear limit applies. The map from r to Dq is monotone, so equal physical bounds define the same continuous optimization problem. Uniform steps in the two coordinates generally sample different pairs.

Full grid search tests both endpoints, every grid node and zero when included. Grid + Brent adds bounded refinements around sampled minima. Bounded Brent searches each sign branch directly, including its endpoints, and assumes unimodality on each branch. Its separate display mesh does not determine the fit. Profile bounds and gradients in the numerical reports use Dq in Gy. The plot uses the chosen coordinate.

For a tolerance p%, the profile bounds delimit the connected interval around the selected minimum where the profile measure is at most (1+p/100) times its minimum. SSE optimization uses sample SD as the profile measure. Range optimization uses range. Bisection locates the nearest threshold crossing on each side of the optimum when the search grid brackets it. A missing bound indicates no bracketed crossing before the search endpoint.

Relative dispersion is reported as RSD = 100·SD/μ for the positive RD equivalent doses. A least-squares line E = intercept + b·d describes the trend against dose per fraction. The trend measure is

$$
\eta=100\,\frac{|b|(d_{\max}-d_{\min})}{\mu}.
$$

When all fraction doses are identical, the fitted slope and η are undefined. The analysis window also reports the 95% Student-t interval for the arithmetic mean,

$$
\mu\pm t_{0.975,N-1}\frac{\mathrm{SD}}{\sqrt N}.
$$

These quantities describe the selected prescription distribution.

### Robustness

For a profile minimum $m$ at $D_q$ and a tolerance of $V$ percent, the rise to either crossing is $h=mV/100$. Given the nearest lower and upper crossings $L$ and $U$, the span is $U-L$ and the signed mean gradients in order of increasing $q$ are $h/(L-D_q)$ and $h/(U-D_q)$. A missing crossing leaves the corresponding gradient and span undefined. The profile uses sample SD for SSE optimization and EQD2 span for range optimization. The leave-one-out limits below are separate from these profile crossings.

Leave-one-out recalibration omits each prescription in turn. At the refitted Dq, the held-out deviation $e_i$ is the omitted prescription's EQD2 minus the mean EQD2 of the retained prescriptions. The app reports the retained-set mean, sample SD, RSD, trend increment, and held-out deviation for each omission. It summarizes the errors with

$$
\mathrm{RMSE}_{\mathrm{LOO}}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}e_i^2}.
$$

The agreement summary counts deviations within two retained-set sample SDs. It also shows the largest standardized deviation and expresses that same deviation as a percentage of its retained-set mean when defined. The α/β sensitivity analysis repeats the calibration for each entered positive reference value, applying the q-dependent sign during every search.

## p-value test for EQD2 clustering

The Monte Carlo test compares the sample EQD2 SD after refitting $D_q$ with the original $\alpha/\beta$ input, search coordinate, method, bounds, applicable step and objective. Count the $B$ sets with fitted SD at or below the observed SD among $M$ sets, including the observed set. The lower-tail fraction is $p=B/M$.

Generate $M-1$ independent sets of size $N$. The reference sample SD, $N$ and $\alpha/\beta$ can be entered directly or obtained from the selected prescriptions. Sample total dose uniformly from the specified continuous interval and fraction count independently and uniformly from the inclusive integer bounds. Both ranges start at 1–100 and can be set to the observed extrema. By default, $M=1{,}000{,}000$ and the random seed is 0.

For the two grid methods, the rank calculation uses conservative SD bounds between trial values to exclude sets that cannot reach the observed dispersion. For the SSE objective, an original grid point below the threshold also certifies inclusion. The remaining sets use the original optimizer. Select **Fit all generated sets for SD export** to calculate each fitted SD and report the minimum and median in Gy.

## LQ comparison

The analysis window calculates comparison values from the selected reference a:

$$
\mathrm{BED}_{\mathrm{LQ}}(D,n)=D\left(1+\frac{D}{na}\right),
\qquad
\mathrm{EQD2}_{\mathrm{LQ}}(D,n)=D\frac{a+D/n}{a+d_0}.
$$

At q = 0, this comparison uses the entered reference value, while the RD result is the linear-law limit. LQ comparison values do not enter the RD optimization objective. For negative a, LQ extrapolations can become negative; at a = −d₀, LQ EQD2 is undefined and is displayed as N/A.

## Clinical evaluation

The clinical analysis uses one optional local tumor control percentage supplied by the creator of each prescription. Each recorded value provides one paired observation $(E_i,C_i)$, with $E_i$ the RD EQD2 in Gy evaluated at the fitted Dq and $C_i$ the observed percentage. Calibration uses the prescribed doses and fraction counts. Outcome summaries use the fitted EQD2 values and give each reported percentage equal weight.

The basic analysis reports the arithmetic mean and observed minimum and maximum for each variable. It fits a least-squares line for control as a function of EQD2 when EQD2 varies. R² is reported when the observed control values also vary.

### Enclosing rectangles and clusters

The EQD2 span on each scale is the maximum EQD2 minus the minimum EQD2, in Gy. The app compares the RD and LQ spans using the same prescriptions with recorded local control, both for the full set of observations and for the compact subgroup when present. It reports the ratio $\Delta E_{\mathrm{LQ}}/\Delta E_{\mathrm{RD}}$ when the LQ values are finite and the RD span is positive. The shaded rectangle marks the subgroup's observed ranges of RD EQD2 and local control.

On either axis, a candidate subgroup consists of consecutive observations in sorted order. It must contain at least three observations and a strict majority of all observed points. Each gap to an adjacent point outside the subgroup must exceed the subgroup's span on that axis. On the other axis, the subgroup span must be at most 75% of the full observed range. At least one outside point is required.

Among eligible subgroups, the app chooses the one with the most observations, then the smallest relative enclosing area, then the smallest sum of relative widths. Each relative width is the subgroup span divided by the full range on that axis. An axis with zero full range contributes zero relative width.

The app then checks whether a more compact subgroup is separated by a gap within the selected group. This second search measures the adjacent gaps within the selected group and uses the same ranking, strict-majority requirement, and relative widths based on all observations. If a subgroup meets these conditions, the shaded rectangle encloses its observed minima and maxima. Otherwise, the rectangle encloses the original group.

If the initial search finds no separated subgroup and both axes vary, the app also considers consecutive subgroups whose spans are at most half the full range on both axes. It uses the same ranking and strict-majority requirement.

### Logistic regression

Let $X_i$ be RD BED at the calibrated descriptors and $y_i$ the observed local control
as a proportion. The fitted probability $P(X)$ follows a logistic dose–response curve.

$$
\operatorname{logit} P(X)=a+b(X-\bar X),\qquad
\mathrm{BED}_{50}=\bar X-\frac{a}{b},\qquad
\gamma_{50}=\frac{b\,\mathrm{BED}_{50}}{4}.
$$

The fit minimizes $-\sum_i\{y_i\log P(X_i)+(1-y_i)\log[1-P(X_i)]\}$ with equal
weight per prescription. Both 0% and 100% observations enter directly. An increasing
fit requires variation in dose, a positive dose-response association, and sufficient
overlap of outcomes to yield a finite slope. The app reports the 50% dose and
dimensionless slope when the fitted midpoint is positive and marks extrapolation
when it falls outside the observed interval.
[Fractional logistic regression](https://doi.org/10.1002/%28SICI%291099-1255%28199611%2911%3A6%3C619%3A%3AAID-JAE418%3E3.0.CO%3B2-1)
· [Logistic dose–response parameterization](https://pmc.ncbi.nlm.nih.gov/articles/PMC9339232/)

For a fixed RD descriptor pair, BED is proportional to EQD2. The app uses this
conversion to report $\mathrm{EQD2}_{50}$ and to plot the fitted curve across the full
displayed EQD2 range. The optional pointwise 95% confidence band for the fitted mean
uses a prescription-level HC1 sandwich covariance. At each dose the app forms a Wald
interval for the fitted log odds and transforms both limits to percentages with the
inverse logit. This calculation requires more than two observations and a stable
covariance estimate. The RD calibration is held fixed.

## Implementation reference

The equations are implemented in [rd_eqd2_optimizer.py](rd_eqd2_optimizer.py).

| Function | Calculation |
| --- | --- |
| `_branch_alpha_beta` | Signed reference selection |
| `_signed_rd_parameters` | Reconstruction of a, r, and s |
| `_initial_hazard_factor` | α/k = 1−r |
| `_shoulder_weight` | Stable evaluation of g(sd) |
| `_fraction_effect_values` | F(d) = H(d)/k |
| `fraction_bed` | BED per fraction |
| `EQD2_FN`, `evaluate` | Prescription EQD2 values |
| `analyze` | Objective search, statistics, and profile bounds |
| `run_prescription_simulation` | Compare fitted sample SD with independently generated prescription sets |
| `clinical_evaluation` | EQD2 and observed local control summary |
| `_clinical_cluster` | Enclosing rectangle selection |
| `_fit_control_logistic`, `_logistic_control_prediction` | Fractional logistic regression fit and fitted control |

### Prescription data in Python

A `Prescription` stores a name, total dose in Gy, fraction count, and optional local control percentage. Dose per fraction is calculated from total dose and fraction count. Use `None` when local control is unknown. The observed endpoints 0% and 100% are both valid entries.

```python
from rd_eqd2_optimizer import Prescription

prescription = Prescription("Fuller SBRT", 38, 4, local_control_pct=99.0)
print(prescription.dose_per_fraction_gy)  # 9.5
```

Functions such as `analyze` and `PrescriptionStore.save_set` also accept three-value rows `(name, total_gy, fractions)` and four-value rows `(name, total_gy, fractions, local_control_pct)`. A three-value row represents a prescription with an unknown outcome.
