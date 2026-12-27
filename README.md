# At what age do UFC fighters peak?

[![CI](https://github.com/L-Stanforth/ufc-peak-age/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/L-Stanforth/ufc-peak-age/actions/workflows/ci.yml)

**Short answer: in their mid-20s, and no later than about 27.** The best estimate is 25. Fighters stay close to their best until about 28, then decline clearly after 30. Against an equally able 30-year-old, the same fighter wins about 56% of the time at 26, 34% at 35 and 17% at 40.

| Model | Peak age | 95% interval |
|---|---|---|
| **Win model (headline)** | **24.9** | 21.0* – 27.0 |
| Strike-differential model | 25.3 | 22.9 – 26.6 |
| Win model, experience held fixed | 23.1 | 21.0* – 25.8 |

\* 21.0 is the lower limit of the age search, not a finding. The win curve is almost flat through the early 20s, so win/loss results show when the peak is over but not when it starts.

The intervals cover sampling error and the choice of the ability penalty σ, giving each σ equal weight. They don't cover the assumption that ability has no birth-year trend (see Limitations). The strike model's lower limit depends heavily on σ: it is 21.0 at its smallest value and 24.4 at its largest.

The estimates come from 8,563 UFC fights between 2,574 fighters (1993–2026).

![Win-model age curve](docs/figures/peak_age_win_model.png)

This is a portfolio project. It covers an end-to-end data pipeline (Docker, PostgreSQL, dbt, a medallion architecture and data tests) and a statistical model built around the main traps in this question: survivorship bias and opponent strength, which it reduces but can't fully remove, and the age–period–cohort problem, which it makes explicit as an assumption.

---

## Why the obvious approach gives the wrong answer
Plotting raw win rate by age shows a flat line to about 27, then a decline ([notebook 02](notebooks/02_naive_age_curves.ipynb)). That chart mixes up three things:

- **Survivorship:** declining fighters get cut. Of fighters who had debuted by each age, 47% are still fighting at 30 or later, 20% at 35 and 3% at 40, so the older age groups contain only the survivors.
- **Selection on entry:** young UFC fighters are hand-picked prospects.
- **Opponents:** every result depends on who you fought.

![Survivorship](docs/figures/survivorship.png)

## Method
Full specification: [docs/method.md](docs/method.md).

- **Win model (headline):** a Bradley–Terry model.

  logit P(*i* beats *j*) = f(ageᵢ) − f(ageⱼ) + θᵢ − θⱼ

  - **f** is a natural cubic spline in age.
  - **θ** is each fighter's underlying ability, treated as a random effect (a Gaussian penalty on θ only).
  - Because every fighter has their own θ, the age curve is learned mostly from how *the same fighter's* results change as they age, against opponents whose age is also modelled. The penalty shrinks θ towards zero, so some comparison between different fighters still feeds in, and more of it the smaller σ is.
- **Strike model:** the same design applied to significant-strike differential per minute. It's a second outcome from the same fights and the same ability structure, so it's a consistency check rather than independent confirmation.
- **Choosing the ability penalty σ:** two standard methods, marginal likelihood and five-fold cross-validation, give different answers: 0.85 and 1.2 ([notebook 06](notebooks/06_sigma_cross_validation.ipynb)). The analysis uses the whole range instead of picking a winner.
- **Uncertainty:** thousands of plausible age curves drawn from the fitted model (a Laplace approximation), in equal numbers for each σ in that range. The interval is where the middle 95% of their peaks fall.
- **Checking the method:** simulated UFC histories where the true peak is known ([notebook 07](notebooks/07_interval_check.ipynb)). The win-model interval held the true peak in 278 of 300 (93%), so it is slightly narrow for a 95% interval. The upper limit is the weak side: the true peak was above it in 5% of histories, where 2.5% is the target. The first version of this project used a fighter-level bootstrap, which was much too narrow (76% of 50 histories), so it was replaced.
- **Experience:** the headline curve does *not* hold experience fixed, because it answers "when is a fighter at their best?". A second version holds experience fixed. It peaks 1.7 years earlier (23.1), which would fit experience offsetting some early physical decline, but the two curves' bands overlap at every age.

### Limitations, stated plainly
- **Age–period–cohort problem.** In every fight both fighters fight on the same date, so their age gap equals their birth-date gap. The data alone can't separate "fighters decline with age" from "fighters born later are better". The model assumes **ability doesn't trend with birth year**. If newer generations really are stronger, the true peak is later than this estimate.
- **The answer depends on σ more than on any other choice tested.**
  - Using only events from 2005 onwards, or shifting the spline knots, moves the win model's peak by 0.36 years or less.
  - Halving σ moves it to the search limit (21), and doubling it gives 26.2 ([notebook 05](notebooks/05_sensitivity.ipynb)). Both are outside the range the two methods pick.
  - The two ways of choosing σ probably disagree because the UFC cuts losers and matches winners with winners, which the model ignores. Simulations with cuts and matchmaking reproduce the gap; without them it disappears.
  - A forward-in-time holdout (train before 2023, test after) prefers σ = 0.5, below the range used here. Simulations do the same in 6 of 25 histories when the true spread is 0.85, but in only 2 of 25 when it is 1.1. It hints that σ is at the low end, which would mean an earlier peak.
- **Weight classes can't be told apart.**
  - None of the eight men's divisions has enough data to pin down its own peak, and there's no clear light-to-heavy trend (Spearman 0.24, [notebook 04](notebooks/04_weight_classes.ipynb)).
  - Every women's division has fewer than 150 fighters. A pooled women's estimate is 26.2 (21.0–29.6, where 21.0 is again the search limit), which is not clearly different from the overall figure.
- **UFC fights only.** Pre-UFC careers are missing, and fighters choose when to retire. This is the peak *relative to the UFC field*, not an absolute physical peak.
- **Excluded rows.** 5.4% of fighter-fight rows are left out: draws and no-contests, rows where either fighter's date of birth is missing, and rows where a name can't be matched to exactly one fighter. Missing dates of birth are concentrated in the 1990s.

![Sensitivity](docs/figures/sensitivity.png)

## Architecture

```mermaid
flowchart LR
    A[GitHub CSVs<br/>Greco1899/scrape_ufc_stats<br/>pinned commit] -->|Python ingest<br/>validate headers| B[(Postgres raw<br/>bronze)]
    B -->|dbt staging| C[(staging<br/>silver: typed, cleaned)]
    C -->|dbt marts| D[(marts<br/>gold: star schema)]
    D --> E[Notebooks 01–07<br/>models + charts]
```

| Layer | What it holds |
|---|---|
| **Bronze** (`raw`) | The six source CSVs exactly as downloaded, stored as text, plus `_loaded_at` and `_source_file`. Each run truncates and reloads, so reruns are idempotent. |
| **Silver** (`staging`) | Typed and cleaned: dates parsed, `--` turned into nulls, heights in cm, and 122 weight-class labels mapped to 12 divisions (8 men's, 4 women's) plus "Other" (a dbt seed). Round length is parsed only from unambiguous formats. |
| **Gold** (`marts`) | A star schema: `dim_fighter`, `dim_event`, `dim_weight_class`, `fact_fight`, and `fact_fighter_fight`, which has one row per fighter per fight with age, opponent age, previous UFC fights (strictly earlier dates only, so no look-ahead) and strike differential. |

**Data quality:** 74 dbt tests cover keys, relationships and accepted values. Business-rule tests check:
- two rows per fight
- ages between 16 and 55
- at least 98% of fighter names matched
- no look-ahead in the experience count
- no per-minute stat when the fight duration is unknown

**Python tests:** 41 pytest tests. The models are tested on simulated data with a known peak, which they must recover. Both ways of choosing σ are tested the same way against a known ability spread, and the intervals must hold the true peak across repeated simulations.

**Data source and ethics.** ufcstats.com is not scraped. Its pages sit behind a bot-detection challenge, and getting around that wouldn't be appropriate. The data comes from the public CSVs in [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats) (GPL-3.0). Thanks to its maintainer. The pipeline downloads the CSVs at run time from a **pinned commit** (the 13/12/2026 refresh), so the results above can be reproduced. The data itself isn't redistributed in this repo.

## Tech stack
Python 3.12 (uv) · PostgreSQL 16 in Docker · dbt-postgres · pandas, NumPy, SciPy, patsy · matplotlib/seaborn · Jupyter · pytest · ruff

## Run it yourself
You need Docker and [uv](https://docs.astral.sh/uv/). Then:

```bash
git clone https://github.com/L-Stanforth/ufc-peak-age.git && cd ufc-peak-age
cp .env.example .env              # then set your own POSTGRES_PASSWORD
uv sync                           # install dependencies
docker compose up -d --wait       # start Postgres and wait until it's healthy
uv run python -m ufc_peak_age.ingest                                    # bronze: download + load
uv run --env-file .env dbt build --project-dir dbt --profiles-dir dbt   # silver + gold + data tests
uv run --env-file .env jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

- **Downloads** go to `data/raw/` in the repo (gitignored), whichever folder you run the ingest from.
- **Changing `POSTGRES_PASSWORD` later** has no effect on an existing database volume. Reset it with `docker compose down -v` (this deletes the local data), then start again.
- **Fresh data:** set `UFC_DATA_REF=main` in `.env` to use the latest daily refresh instead of the pinned commit. Results will then differ slightly from this README.
- **Runtime:** running all the notebooks takes about 7 minutes on a 14-core Apple Silicon Mac. Nearly all of that is the simulations in notebook 07.

## Tests
On every push and pull request to `main`, [GitHub Actions](.github/workflows/ci.yml) runs ruff, the ingest, `dbt build` and pytest against a throwaway Postgres 16 container.

```bash
uv run pytest                     # Python tests (integration tests skip if Postgres isn't running)
uv run --env-file .env dbt build --project-dir dbt --profiles-dir dbt   # dbt data tests
uv run ruff check . && uv run ruff format --check .
```

## Repository layout
```
src/ufc_peak_age/   ingestion, config, analysis (models, uncertainty, cross-validation, simulator)
dbt/                staging + marts models, seed, data tests
notebooks/          01 EDA · 02 naive curves · 03 peak-age models · 04 weight classes
                    05 sensitivity · 06 choosing sigma · 07 interval check
docs/method.md      the statistical specification
docs/figures/       charts used above
tests/              pytest
```

## Licence

The code is released under the [MIT licence](LICENSE).
