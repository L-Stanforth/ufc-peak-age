# Method: estimating the age at which UFC fighters peak

This note sets out the statistical method. It was written alongside the first models, not registered before them. Two parts changed later: how σ is chosen, and how the interval is calculated. Both replaced methods that failed a check, as explained below.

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
- θ gets a Gaussian penalty, θ ~ N(0, σ²) on the log-odds scale. This is a random-effects model fitted by penalised likelihood. **Only θ is penalised; the age-curve coefficients are not.** σ is the standard deviation of ability between fighters, in log-odds. It is estimated from the data (see "Choosing σ" below).
- Draws and no-contests are excluded. Every modellable fight enters from both fighters' points of view. The mirror row has exactly the same likelihood, so each row gets half weight and a fight counts once. Without the half weight, σ would really be the ability SD divided by √2.
- The **experience variant** adds g(log(1 + prior UFC fights)) for each side, as the same kind of difference term. g is linear plus quadratic in log(1 + prior fights): a fixed polynomial, so the basis doesn't depend on the sample.

## Model 2: performance model
The outcome is significant-strike differential per minute: own strikes landed minus strikes absorbed, divided by fight minutes. It's modelled the same way:

  d_i = h(age_i) − h(age_j) + θ_i − θ_j + error

- This is penalised least squares, with the same spline and only θ penalised.
- The outcome is standardised (divided by its SD). This model has its own σ. Its loss doesn't divide by the noise variance, so here σ is the ability SD divided by the noise SD of a fight of 15 minutes or more.
- Rows are weighted by fight length, min(minutes, 15) / 15, so a 30-second knockout doesn't dominate. As in the win model, each of a fight's two rows gets half weight.
- It's a second view of the same question. It uses the same fights and the same ability structure, so agreement is a consistency check, not independent confirmation.

## The identification problem, and the assumption that solves it
This is the classic **age–period–cohort (APC) problem**. In any fight, both fighters fight on the same date, so the gap in their ages equals the gap in their birth dates. A purely *linear* age effect can't be told apart from "fighters born later are better" (a cohort trend), because that would be absorbed into θ. Only the *bend* of the curve is learned from the data directly. The location of the peak also needs the linear part.

The model settles this with an explicit assumption: **underlying ability does not trend with birth year**. The N(0, σ²) penalty on θ, which doesn't depend on birth year, is what imposes it. If newer generations really are stronger, as the sport maturing would suggest, the estimated peak is **too young**, and the true peak is somewhat later. The README states this limitation plainly. The robustness checks (notebook 05) vary σ and the era, and show how much the answer moves.

## Choosing σ
The robustness checks (notebook 05) showed σ moves the peak most (earlier for a smaller σ, later for a larger one), so σ comes from the data (notebook 06):
- **Grid:** σ ∈ {0.5, 0.6, 0.7, 0.85, 1, 1.2, 1.4, 1.7, 2, 2.8}, in steps of about 2^¼ where it matters.
- **Marginal likelihood:** how probable the observed results are at each σ, with the abilities integrated out (a Laplace approximation for the win model; exact for the strike model, with the noise variance profiled out). It picks 0.85 for the win model and 0.6 for the strike model.
- **Cross-validation:** 5 folds over **fights** (seed 42). Both rows of a fight always go to the same fold, so a fight never trains and tests the model at once. Fighters with no training fights in a fold get θ = 0, the prior mean. The score is mean held-out log-loss per fight for the win model, and weighted mean squared error (same weights as fitting, outcomes divided by the training fold's SD) for the strike model. It picks 1.2 and 0.85. The win-model pick depends on how the fights are split: 6 of 20 other seeds pick 1.4, which would raise the interval's upper limit from 27.3 to 27.5.
- **Choice:** every grid value from one pick to the other: {0.85, 1, 1.2} for the win model and {0.6, 0.7, 0.85} for the strike model. Intervals cover the whole range and single fits use the middle value.
- **Secondary check:** a forward-in-time holdout, training on events before 2023-01-01 and testing on events from then on. It is reported, not used to choose.
- **Why the two methods disagree (notebook 07):** the model assumes a fighter's results don't affect whether they stay in the UFC or who they meet. In fact losers are cut and winners meet winners. In simulated histories with both of those, cross-validation picks a larger σ than the likelihood 96% of the time, against 8% without them. The likelihood then tends to run low, while cross-validation runs high for a small true σ and is about right for a large one. That is why neither pick is used alone. The holdout's preference for σ = 0.5 is not unusual if the true σ is 0.85 (6 of 25 simulated histories) but is if it is 1.1 (1 of 25), so it hints at the low end of the range.
- **What this doesn't fix:** neither method tests the cohort assumption, which applies whatever σ is chosen.
- The values are stored once in `models.py` (`HEADLINE_SIGMAS_WIN`, `HEADLINE_SIGMAS_PERF`), and notebook 06 fails if the data no longer gives the same ranges.

## Peak and uncertainty
- **Peak** = the age between 21 and 40 (0.1-year grid) where the fitted curve is highest (`peak_from_curve`). Curves are shown relative to age 30.
- **Prime** = the ages where the curve is within 0.1 log-odds of its maximum. That is at most a 52.5% chance for a fighter at the peak age against an equal one.
- **95% interval:** for each σ in the range, draw 4,000 sets of age coefficients from their approximate posterior (`laplace_fit`, `draw_curves`). Pool the draws, find each curve's peak, and take the 2.5th and 97.5th percentiles. This covers sampling error and the choice of σ, but not the cohort assumption.
- **Known bias:** the win curve is centred on the joint best fit of the curve and the abilities, which makes it about 10% too flat. In 48 simulated datasets built from the model itself, with the true σ supplied, its 95% bands held the true curve 85% of the time at age 35 and 79% at 40. Integrating the abilities out when locating the curve removes most of the bias. On the real data that gives a 34% win chance at 35 and 17% at 40 (published: 36% and 20%), a peak of 24.9 and an interval of 21.0 to 26.9.
- **A limit of 21.0 or 40.0 is the edge of the search, not a finding.** It means the data doesn't bound the peak on that side.
- **Coverage (notebook 07):** in 100 simulated UFC histories the win-model interval held the true peak 99 times. In 200 redraws of the strike data, the strike-model interval held it 95% of the time. The strike check has no cuts or matchmaking that react to the simulated results.
- **Why not a bootstrap:** the first version resampled fighters with replacement at a single σ. In the same simulations, with each fight counted once, that interval held the true peak only about three times in four for both models. With the first version's weighting it was 84% for the win model.
- Every estimate is reported with its number of fights and fighters.

## Sample
- `marts.fact_fighter_fight` where `is_modellable`: both fighters identified, both dates of birth known, result W or L.
- Model 2 also needs a non-null `sig_str_diff_per_min`.

## Robustness checks (notebooks 04 and 05)
1. Events from 2005 onwards only, the modern rules era with complete data.
2. Inner knots shifted by −1 and +1 year.
3. σ at half and double the chosen values, to show how strongly the assumption on θ drives the answer.
4. The with-experience variant, already reported alongside the headline.
5. Weight classes separately, where there are at least 150 fighters with a date of birth.

## What the result does and doesn't mean
- It is the typical age at which UFC fighters are at their best *relative to the UFC field*, not an absolute measure of physical ability.
- It is observational. Fighters choose when to retire, and pre-UFC fights are missing.
