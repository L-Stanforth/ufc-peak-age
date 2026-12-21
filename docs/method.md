# Method: estimating the age at which UFC fighters peak

This note sets out the statistical method. It was written alongside the first models, not registered before them. The one later change, choosing σ by cross-validation, is marked below.

## The question, made precise
**Headline:** at what age is a UFC fighter at their best? That is the *total* effect of getting older: physical change, plus the skill and experience that come with it.

**Alongside it:** the same curve with experience held fixed (the number of previous UFC fights). The gap between the two curves shows how much experience offsets the physical decline.

## Why raw averages don't work
Notebook 02 shows win rate is roughly flat from 20 to 27 and then declines, but that curve mixes three things:
- **Survivorship:** declining fighters get cut, so the older age groups contain only the survivors.
- **Selection on entry:** young UFC fighters are hand-picked prospects.
- **Opponents:** every result is relative to who the fighter met.

So the models compare **each fighter with themselves over time, against opponents whose age is also modelled**.

## Model 1 (headline): Bradley–Terry win model
For a fight between fighter *i* and fighter *j*:

  logit P(*i* beats *j*) = f(age_i) − f(age_j) + θ_i − θ_j

- **f(age)** is a smooth age curve: a natural cubic spline with inner knots at 25, 29, 33 and 37 and boundary knots at 18 and 52, which cover every age in the data.
- **θ_i** is fighter *i*'s underlying ability, constant over the career. Including it means the age curve is learned from how each fighter's results change as they age, not from comparing young fighters with different, older fighters.
- θ gets a Gaussian penalty, θ ~ N(0, σ²) on the log-odds scale. This is a random-effects model fitted by penalised likelihood. **Only θ is penalised; the age-curve coefficients are not.** σ is chosen by cross-validation (see "Choosing σ" below); σ = 1 was the original fixed value.
- Draws and no-contests are excluded. Every modellable fight enters from both fighters' points of view. Because the features are antisymmetric and there's no intercept, the mirror row has exactly the same likelihood, so this equals counting each fight twice. It keeps the fighter-level bootstrap simple.
- The **experience variant** adds g(log(1 + prior UFC fights)) for each side, as the same kind of difference term. g is linear plus quadratic in log(1 + prior fights): a fixed polynomial, so the basis is identical in every bootstrap resample.

## Model 2: performance model
The outcome is significant-strike differential per minute: own strikes landed minus strikes absorbed, divided by fight minutes. It's modelled the same way:

  d_i = h(age_i) − h(age_j) + θ_i − θ_j + error

- This is penalised least squares, with the same spline and only θ penalised.
- The outcome is standardised (divided by its SD). σ for this model is chosen by its own cross-validation, on that scale.
- Rows are weighted by fight length, min(minutes, 15) / 15, so a 30-second knockout doesn't dominate.
- It's a second view of the same question. It uses the same fights and the same ability structure, so agreement is a consistency check, not independent confirmation.

## The identification problem, and the assumption that solves it
This is the classic **age–period–cohort (APC) problem**. In any fight, both fighters fight on the same date, so the gap in their ages equals the gap in their birth dates. A purely *linear* age effect can't be told apart from "fighters born later are better" (a cohort trend), because that would be absorbed into θ. Only the *bend* of the curve is learned from the data directly. The location of the peak also needs the linear part.

The model settles this with an explicit assumption: **underlying ability does not trend with birth year**. The N(0, σ²) penalty on θ, which doesn't depend on birth year, is what imposes it. If newer generations really are stronger, as the sport maturing would suggest, the estimated peak is **too young**, and the true peak is somewhat later. The README states this limitation plainly. The robustness checks (notebook 05) vary σ and the era, and show how much the answer moves.

## Choosing σ (added after the robustness checks)
The robustness checks (notebook 05) showed σ moves the peak most (23.4 at σ = 0.5, 26.9 at σ = 2), so σ is chosen from the data rather than fixed at 1:
- **Grid:** σ ∈ {0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5}.
- **Primary criterion:** 5-fold cross-validation over **fights** (seed 42). Both rows of a fight always go to the same fold, so a fight never trains and tests the model at once. Fighters with no training fights in a fold get θ = 0, the prior mean.
- **Score:** mean held-out log-loss per fight for the win model; weighted mean squared error (same weights as fitting) for the performance model, with held-out outcomes divided by the training fold's SD. Report the mean and standard error across folds.
- **Choice:** the σ with the lowest mean CV score. If neighbouring values are within one standard error, report that too, since it shows how sharply the data pins σ.
- **Secondary check:** a forward-in-time holdout, training on events before 2023-01-01 and testing on events from then on. This is the realistic "predict the next fights" case. It is reported, not used to choose.
- **What CV does and doesn't fix:** it picks the ability spread that predicts fights best. It doesn't resolve the cohort assumption, which still applies whatever σ is chosen.
- The chosen values are stored once in `models.py` (`HEADLINE_SIGMA_WIN`, `HEADLINE_SIGMA_PERF`), and every notebook uses them.

## Peak and uncertainty
- **Peak** = the age between 21 and 40 (0.1-year grid) where the fitted curve is highest (`peak_from_curve`). Curves are shown relative to age 30.
- **95% interval:** fighter-level bootstrap, 200 resamples of fighters with replacement (`bootstrap_by_fighter`). Each fight enters once for each time either fighter is drawn. The spline basis is fixed (same knots and bounds), so every resample estimates the same curve.
- Every estimate is reported with its number of fights and fighters.

## Sample
- `marts.fact_fighter_fight` where `is_modellable`: both fighters identified, both dates of birth known, result W or L.
- Model 2 also needs a non-null `sig_str_diff_per_min`.

## Robustness checks (notebooks 04 and 05)
1. Events from 2005 onwards only, the modern rules era with complete data.
2. Inner knots shifted by −1 and +1 year.
3. σ at half and double the cross-validated value, to show how strongly the assumption on θ drives the answer.
4. The with-experience variant, already reported alongside the headline.
5. Weight classes separately, where there are at least 150 fighters with a date of birth.

## What the result does and doesn't mean
- It is the typical age at which UFC fighters are at their best *relative to the UFC field*, not an absolute measure of physical ability.
- It is observational. Fighters choose when to retire, and pre-UFC fights are missing.
