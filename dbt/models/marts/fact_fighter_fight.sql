-- Gold: two rows per fight, one per fighter (A side and B side).
-- Business rules:
--   * fighter_id / opponent_id: from the shared name lookup, NULL when ambiguous or unmatched.
--   * age_at_fight = (event_date - dob) / 365.25 years, 2 dp; NULL when dob is NULL (the
--     '--' DOBs). Such rows are kept but are not modellable.
--   * prior_ufc_fights: number of the fighter's fights (any result, incl. draws / no
--     contests) on STRICTLY earlier event dates. Same-date fights are not counted, so no
--     future information leaks into a fight's features. Fighter identity is fighter_id when
--     known, else the normalised name (those rows are not modellable anyway).
--     opponent_prior_ufc_fights is the opponent's value for the same fight.
--   * Strike stats: round rows are summed per (fight_key, normalised name).
--     sig_str_absorbed = the opponent's sig_str_landed in the same fight.
--     KNOWN ISSUE: a fight_key (event | bout) that maps to more than one fight_id (e.g.
--     'Ultimate Japan ... | Kazushi Sakuraba vs. Marcus Silveira') cannot be split between
--     those fights, so all stats for it are set to NULL rather than guessing.
--   * sig_str_diff_per_min = (landed - absorbed) / (fight_seconds / 60.0); NULL when
--     fight_seconds is NULL or 0 (early formats, unknown duration) or either stat is NULL.
--   * is_modellable: both fighter ids and both ages known AND result is W or L.
WITH fight_sides AS (
    -- Unpivot each fight into two rows: the A side and the B side.
    SELECT
        fights.fight_id,
        fights.fight_key,
        'A' AS side,
        fights.fighter_a_name AS fighter_name,
        fights.fighter_b_name AS opponent_name,
        fights.outcome_a AS result,
        facts.fighter_a_id AS fighter_id,
        facts.fighter_b_id AS opponent_id,
        facts.event_date,
        facts.weight_class,
        facts.fight_seconds
    FROM {{ ref('stg_fights') }} AS fights
    INNER JOIN {{ ref('fact_fight') }} AS facts
        ON fights.fight_id = facts.fight_id
    UNION ALL
    SELECT
        fights.fight_id,
        fights.fight_key,
        'B' AS side,
        fights.fighter_b_name AS fighter_name,
        fights.fighter_a_name AS opponent_name,
        fights.outcome_b AS result,
        facts.fighter_b_id AS fighter_id,
        facts.fighter_a_id AS opponent_id,
        facts.event_date,
        facts.weight_class,
        facts.fight_seconds
    FROM {{ ref('stg_fights') }} AS fights
    INNER JOIN {{ ref('fact_fight') }} AS facts
        ON fights.fight_id = facts.fight_id
),

with_keys AS (
    SELECT
        fight_sides.fight_id,
        fight_sides.fight_key,
        fight_sides.side,
        fight_sides.fighter_name,
        fight_sides.opponent_name,
        fight_sides.result,
        fight_sides.fighter_id,
        fight_sides.opponent_id,
        fight_sides.event_date,
        fight_sides.weight_class,
        fight_sides.fight_seconds,
        LOWER(TRIM(fight_sides.fighter_name)) AS name_key,
        LOWER(TRIM(fight_sides.opponent_name)) AS opponent_name_key,
        COALESCE(
            fight_sides.fighter_id,
            'name:' || LOWER(TRIM(fight_sides.fighter_name))
        ) AS fighter_key,
        ROW_NUMBER() OVER (
            PARTITION BY COALESCE(
                fight_sides.fighter_id,
                'name:' || LOWER(TRIM(fight_sides.fighter_name))
            )
            ORDER BY fight_sides.event_date
        ) AS fight_order
    FROM fight_sides
),

with_experience AS (
    SELECT
        with_keys.fight_id,
        with_keys.fight_key,
        with_keys.side,
        with_keys.fighter_name,
        with_keys.opponent_name,
        with_keys.result,
        with_keys.fighter_id,
        with_keys.opponent_id,
        with_keys.event_date,
        with_keys.weight_class,
        with_keys.fight_seconds,
        with_keys.name_key,
        with_keys.opponent_name_key,
        -- Fights on strictly earlier dates = (first row number among same-date fights) - 1.
        MIN(with_keys.fight_order) OVER (
            PARTITION BY with_keys.fighter_key, with_keys.event_date
        ) - 1 AS prior_ufc_fights
    FROM with_keys
),

-- Fight keys that cannot be tied to a single fight: their round stats are not used.
duplicate_fight_keys AS (
    SELECT fight_key
    FROM {{ ref('stg_fights') }}
    GROUP BY fight_key
    HAVING COUNT(DISTINCT fight_id) > 1
),

fighter_stats AS (
    SELECT
        fight_key,
        LOWER(TRIM(fighter_name)) AS name_key,
        SUM(sig_str_landed) AS sig_str_landed
    FROM {{ ref('stg_fight_round_stats') }}
    GROUP BY
        fight_key,
        LOWER(TRIM(fighter_name))
),

enriched AS (
    SELECT
        side_row.fight_id,
        side_row.side,
        side_row.event_date,
        side_row.weight_class,
        side_row.fighter_id,
        side_row.fighter_name,
        side_row.opponent_id,
        side_row.opponent_name,
        side_row.result,
        side_row.fight_seconds,
        side_row.prior_ufc_fights,
        ROUND(((side_row.event_date - own.dob) / 365.25)::NUMERIC, 2) AS age_at_fight,
        ROUND(((side_row.event_date - opp.dob) / 365.25)::NUMERIC, 2) AS opponent_age_at_fight,
        CASE WHEN dup.fight_key IS NULL THEN own_stats.sig_str_landed END AS sig_str_landed,
        CASE WHEN dup.fight_key IS NULL THEN opp_stats.sig_str_landed END AS sig_str_absorbed
    FROM with_experience AS side_row
    LEFT JOIN {{ ref('dim_fighter') }} AS own
        ON side_row.fighter_id = own.fighter_id
    LEFT JOIN {{ ref('dim_fighter') }} AS opp
        ON side_row.opponent_id = opp.fighter_id
    LEFT JOIN duplicate_fight_keys AS dup
        ON side_row.fight_key = dup.fight_key
    LEFT JOIN fighter_stats AS own_stats
        ON side_row.fight_key = own_stats.fight_key
        AND side_row.name_key = own_stats.name_key
    LEFT JOIN fighter_stats AS opp_stats
        ON side_row.fight_key = opp_stats.fight_key
        AND side_row.opponent_name_key = opp_stats.name_key
)

SELECT
    enriched.fight_id,
    enriched.event_date,
    enriched.weight_class,
    enriched.fighter_id,
    enriched.fighter_name,
    enriched.opponent_id,
    enriched.opponent_name,
    enriched.result,
    enriched.age_at_fight::NUMERIC(5, 2) AS age_at_fight,
    enriched.opponent_age_at_fight::NUMERIC(5, 2) AS opponent_age_at_fight,
    enriched.prior_ufc_fights::INT AS prior_ufc_fights,
    opponent_side.prior_ufc_fights::INT AS opponent_prior_ufc_fights,
    enriched.sig_str_landed,
    enriched.sig_str_absorbed,
    enriched.fight_seconds,
    CASE
        WHEN enriched.fight_seconds IS NULL OR enriched.fight_seconds = 0 THEN NULL
        WHEN enriched.sig_str_landed IS NULL OR enriched.sig_str_absorbed IS NULL THEN NULL
        ELSE (enriched.sig_str_landed - enriched.sig_str_absorbed)::NUMERIC
            / (enriched.fight_seconds / 60.0)
    END AS sig_str_diff_per_min,
    (
        enriched.fighter_id IS NOT NULL
        AND enriched.opponent_id IS NOT NULL
        AND enriched.age_at_fight IS NOT NULL
        AND enriched.opponent_age_at_fight IS NOT NULL
        AND enriched.result IN ('W', 'L')
    ) AS is_modellable
FROM enriched
INNER JOIN enriched AS opponent_side
    ON enriched.fight_id = opponent_side.fight_id
    AND enriched.side <> opponent_side.side
