-- Fight results identify fighters by name only, so a name mismatch would
-- silently drop fights from modelling. Fail if fewer than 98% of the distinct normalised
-- names appearing in stg_fights resolve to a fighter_id via the shared name lookup.
WITH fight_names AS (
    SELECT LOWER(TRIM(fighter_a_name)) AS name_key FROM {{ ref('stg_fights') }}
    UNION
    SELECT LOWER(TRIM(fighter_b_name)) AS name_key FROM {{ ref('stg_fights') }}
),

match_rate AS (
    SELECT
        COUNT(*) AS distinct_names,
        COUNT(lookup.fighter_id) AS matched_names,
        COUNT(lookup.fighter_id)::NUMERIC / NULLIF(COUNT(*), 0) AS rate
    FROM fight_names
    LEFT JOIN {{ ref('int_fighter_name_lookup') }} AS lookup
        ON fight_names.name_key = lookup.name_key
)

SELECT
    distinct_names,
    matched_names,
    rate
FROM match_rate
WHERE rate < 0.98
    OR rate IS NULL
