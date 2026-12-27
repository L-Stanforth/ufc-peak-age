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
- **Cross-validation:** 5 folds over **fights** (seed 42). Both rows of a fight always go to the same fold, so a fight never trains and tests the model at once. Fighters with no training fights in a fold get θ = 0, the prior mean. The score is mean held-out log-loss per fight for the win model, and weighted mean squared error (same weights as fitting, outcomes divided by the training fold's SD) for the strike model. It picks 1.2 and 0.85. The win-model pick depends on how the fights are split: 6 of 20 other seeds pick 1.4, which would raise the interval's upper limit from 27.0 to 27.1.
- **Choice:** every grid value from one pick to the other: {0.85, 1, 1.2} for the win model and {0.6, 0.7, 0.85} for the strike model. Intervals cover the whole range and single fits use the middle value.
- **Secondary check:** a forward-in-time holdout, training on events before 2023-01-01 and testing on events from then on. It is reported, not used to choose.
- **Why the two methods disagree (notebook 07):** the model assumes a fighter's results don't affect whether they stay in the UFC or who they meet. In fact losers are cut and winners meet winners. In simulated histories with both of those, cross-validation picks a larger σ than the likelihood 96% of the time, against 12% without them. The likelihood then tends to run low, while cross-validation runs high for a small true σ and is about right for a large one. That is why neither pick is used alone. The holdout's preference for σ = 0.5 is not unusual if the true σ is 0.85 (6 of 25 simulated histories) but is if it is 1.1 (2 of 25), so it hints at the low end of the range.
- **What this doesn't fix:** neither method tests the cohort assumption, which applies whatever σ is chosen.
- The values are stored once in `models.py` (`HEADLINE_SIGMAS_WIN`, `HEADLINE_SIGMAS_PERF`), and notebook 06 fails if the data no longer gives the same ranges.

## Peak and uncertainty
- **Peak** = the age between 21 and 40 (0.1-year grid) where the fitted curve is highest (`peak_from_curve`). Curves are shown relative to age 30.
- **Prime** = the ages where the curve is within 0.1 log-odds of its maximum. That is at most a 52.5% chance for a fighter at the peak age against an equal one.
- **95% interval:** for each σ in the range, draw 4,000 sets of age coefficients from their approximate posterior (`laplace_fit`, `draw_curves`). Pool the draws, find each curve's peak, and take the 2.5th and 97.5th percentiles. This covers sampling error and the choice of σ, but not the cohort assumption.
- **Centre of the win curve:** a win/loss likelihood is skewed, so the best fit is not the posterior mean, and centring on it makes the curve about 10% too flat. `laplace_fit` takes the standard first-order step from one to the other, and every published win curve and peak uses the result. In 160 redraws of the real fights from a known curve, the 95% bands then held that curve 94% of the time at age 35 and 95% at 40, against 86% and 81% without the step. The strike model doesn't need it, because its posterior is exactly normal at a given σ and noise variance. Choosing σ still uses the best fit.
- **Where the step is weak:** with little data it can overshoot. In 200 simulated datasets the size of the flyweight division, the peak interval still held the true peak 95% of the time, but the curve at 40 was further from the truth than without the step. Don't read win chances off a single weight class.
- **A limit of 21.0 or 40.0 is the edge of the search, not a finding.** It means the data doesn't bound the peak on that side.
- **Coverage (notebook 07):** in 100 simulated UFC histories the win-model interval held the true peak 93 times. The same check on 200 more, run outside the notebook, gave 185, so 278 of 300 (93%, with a 95% interval of 89% to 95%). The true peak was above the upper limit in 15 of the 300 (5%, where 2.5% is the target), half of them by 0.4 years or less. Without the step to the posterior mean, the interval held it in 192 of those 200, but the bands around the curve missed the truth too often (see above). In 200 redraws of the strike data, the strike-model interval held it 95% of the time. The strike check has no cuts or matchmaking that react to the simulated results.
- **Why not a bootstrap:** the first version resampled fighters with replacement at a single σ. In the same simulations, with each fight counted once, that interval held the true peak only about three times in four for both models. With the first version's weighting it was the same for the win model (38 of 50).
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
