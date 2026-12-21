# At what age do UFC fighters peak?

[![CI](https://github.com/L-Stanforth/ufc-peak-age/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/L-Stanforth/ufc-peak-age/actions/workflows/ci.yml)

**Short answer: about 26.** UFC fighters are at their best from roughly 23 to 29, and decline clearly after 30. Against an equally able 30-year-old, the same fighter wins about 55% of the time at 26, 34% at 35 and 16% at 40.

| Model | Peak age | 95% interval |
|---|---|---|
| **Win model (headline)** | **26.0** | 24.0 – 27.1 |
| Strike-differential model | 25.8 | 25.3 – 26.4 |
| Win model, experience held fixed | 25.2 | 21.0* – 26.3 |

The intervals cover sampling error only. The biggest modelling choice, the ability penalty σ, moves the headline peak from 23.4 to 26.9 (see Limitations).

\* 21.0 is the lower limit of the age search, not a real bound: that curve is almost flat in the early 20s, and 10% of its bootstrap peaks sit at the limit.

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
- **Uncertainty:** a fighter-level bootstrap, 200 resamples of whole fighters. Resampling fights would understate the uncertainty, because one fighter's fights aren't independent of each other.
- **Choosing the ability penalty σ:** five-fold cross-validation over fights ([notebook 06](notebooks/06_sigma_cross_validation.ipynb)).
- **Experience:** the headline curve does *not* hold experience fixed, because it answers "when is a fighter at their best?". A second version holds experience fixed. It peaks 0.8 years earlier (25.2), which suggests experience offsets some early physical decline, though the two curves' bands overlap almost everywhere.

### Limitations, stated plainly
- **Age–period–cohort problem.** In every fight both fighters fight on the same date, so their age gap equals their birth-date gap. The data alone can't separate "fighters decline with age" from "fighters born later are better". The model assumes **ability doesn't trend with birth year**. If newer generations really are stronger, the true peak is somewhat later than 26.
- **The answer depends on σ more than on any other choice.**
  - Moving to an era cut-off of 2005 onwards, or shifting the spline knots, moves the peak by 0.12 years or less.
  - Halving σ gives 23.4, and doubling it gives 26.9 ([notebook 05](notebooks/05_sensitivity.ipynb)).
  - Cross-validation picks σ = 1 (σ = 0.75 scores almost as well). A forward-in-time holdout, training before 2023 and testing after, prefers σ = 0.5, though as a single split it can't show a significant difference.
  - A fair summary is "about 26, plausibly anywhere from the low-to-mid 20s to about 27".
- **Weight classes can't be told apart.**
  - Six of the eight men's divisions don't have enough data to pin down a peak, and there's no light-to-heavy trend (Spearman 0.02, [notebook 04](notebooks/04_weight_classes.ipynb)).
  - Every women's division has fewer than 150 fighters. A pooled women's estimate is 27.6 (21.0–29.1, where 21.0 is again the search limit), which is not clearly different from 26.
- **UFC fights only.** Pre-UFC careers are missing, and fighters choose when to retire. This is the peak *relative to the UFC field*, not an absolute physical peak.
- **Excluded rows.** 5.4% of fighter-fight rows are left out: draws and no-contests, rows where either fighter's date of birth is missing, and rows where a name can't be matched to exactly one fighter. Missing dates of birth are concentrated in the 1990s.

![Sensitivity](docs/figures/sensitivity.png)

## Architecture

```mermaid
flowchart LR
    A[GitHub CSVs<br/>Greco1899/scrape_ufc_stats<br/>pinned commit] -->|Python ingest<br/>validate headers| B[(Postgres raw<br/>bronze)]
    B -->|dbt staging| C[(staging<br/>silver: typed, cleaned)]
    C -->|dbt marts| D[(marts<br/>gold: star schema)]
    D --> E[Notebooks 01–06<br/>models + charts]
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

**Python tests:** 27 pytest tests. The models are tested on simulated data with a known peak, which they must recover. The cross-validation is tested the same way against a known ability spread.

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
- **Runtime:** running all the notebooks takes about 10 minutes on an Apple Silicon laptop, mostly the bootstraps.

## Tests
On every push and pull request to `main`, [GitHub Actions](.github/workflows/ci.yml) runs ruff, the ingest, `dbt build` and pytest against a throwaway Postgres 16 container.

```bash
uv run pytest                     # Python tests (integration tests skip if Postgres isn't running)
uv run --env-file .env dbt build --project-dir dbt --profiles-dir dbt   # dbt data tests
uv run ruff check . && uv run ruff format --check .
```

## Repository layout
```
src/ufc_peak_age/   ingestion, config, analysis (curves, models, cross-validation)
dbt/                staging + marts models, seed, data tests
notebooks/          01 EDA · 02 naive curves · 03 peak-age models · 04 weight classes
                    05 sensitivity · 06 sigma cross-validation
docs/method.md      the statistical specification
docs/figures/       charts used above
tests/              pytest
```

## Licence

The code is released under the [MIT licence](LICENSE).
