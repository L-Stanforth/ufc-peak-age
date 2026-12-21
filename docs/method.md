# Method: estimating the age at which UFC fighters peak

This note fixes the statistical method before any model is fitted, so the results can't steer the choices. Decided on 21/12/2026.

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
- θ gets a Gaussian penalty, θ ~ N(0, σ²) with σ = 1 on the log-odds scale. This is a random-effects model fitted by penalised likelihood. **Only θ is penalised; the age-curve coefficients are not.**
- Draws and no-contests are excluded. Every modellable fight enters from both fighters' points of view. Because the features are antisymmetric and there's no intercept, the mirror row has exactly the same likelihood, so this equals counting each fight twice. It keeps the fighter-level bootstrap simple.
- The **experience variant** adds g(log(1 + prior UFC fights)) for each side, as the same kind of difference term. g is linear plus quadratic in log(1 + prior fights): a fixed polynomial, so the basis is identical in every bootstrap resample.

## Model 2: performance model
The outcome is significant-strike differential per minute: own strikes landed minus strikes absorbed, divided by fight minutes. It's modelled the same way:

  d_i = h(age_i) − h(age_j) + θ_i − θ_j + error

- This is penalised least squares, with the same spline and only θ penalised.
- The outcome is standardised (divided by its SD), with σ = 1 on that scale.
- Rows are weighted by fight length, min(minutes, 15) / 15, so a 30-second knockout doesn't dominate.
- It's a second, independent view of the same question. If the two models broadly agree, that strengthens the answer.

## The identification problem, and the assumption that solves it
This is the classic **age–period–cohort (APC) problem**. In any fight, both fighters fight on the same date, so the gap in their ages equals the gap in their birth dates. A purely *linear* age effect can't be told apart from "fighters born later are better" (a cohort trend), because that would be absorbed into θ. Only the *bend* of the curve is learned from the data directly. The location of the peak also needs the linear part.

The model settles this with an explicit assumption: **underlying ability does not trend with birth year**. The N(0, σ²) penalty on θ, which doesn't depend on birth year, is what imposes it. If newer generations really are stronger, as the sport maturing would suggest, the estimated peak is **too young**, and the true peak is somewhat later. The README states this limitation plainly. Sensitivity checks (Task 7) vary σ and the era, and show how much the answer moves.

## Peak and uncertainty
- **Peak** = the age between 21 and 40 (0.1-year grid) where the fitted curve is highest (`peak_from_curve`). Curves are shown relative to age 30.
- **95% interval:** fighter-level bootstrap, 200 resamples of fighters with replacement (`bootstrap_by_fighter`). Each fight enters once for each time either fighter is drawn. The spline basis is fixed (same knots and bounds), so every resample estimates the same curve.
- Every estimate is reported with its number of fights and fighters.

## Sample
- `marts.fact_fighter_fight` where `is_modellable`: both fighters identified, both dates of birth known, result W or L.
- Model 2 also needs a non-null `sig_str_diff_per_min`.

## Robustness checks (Task 7)
1. Events from 2005 onwards only, the modern rules era with complete data.
2. Inner knots shifted by −1 and +1 year.
3. σ = 0.5 and σ = 2, to show how strongly the assumption on θ drives the answer.
4. The with-experience variant, already reported alongside the headline.
5. Weight classes separately, where there are at least 150 fighters with a date of birth.

## What the result does and doesn't mean
- It is the typical age at which UFC fighters are at their best *relative to the UFC field*, not an absolute measure of physical ability.
- It is observational. Fighters choose when to retire, and pre-UFC fights are missing.
