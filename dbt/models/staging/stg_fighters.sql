-- Silver: one row per fighter, from ufc_fighter_tott (the only file holding DOB).
-- Business rules:
--   * '--' / '---' / '' mean "unknown" and become NULL (about 17% of fighters have no DOB;
--     they are excluded from age analysis downstream, never imputed).
--   * Height like 5' 11" and reach like 72" are converted to centimetres.
--   * is_name_ambiguous flags names shared by more than one fighter_id, because fight
--     results identify fighters by name only (the marts must not guess between them).
WITH source_fighters AS (
    SELECT
        SPLIT_PART(RTRIM(url, '/'), '/', -1) AS fighter_id,
        TRIM(fighter) AS fighter_name,
        {{ null_if_dash('height') }} AS height_text,
        {{ null_if_dash('reach') }} AS reach_text,
        {{ null_if_dash('stance') }} AS stance,
        {{ null_if_dash('dob') }} AS dob_text
    FROM {{ source('raw', 'ufc_fighter_tott') }}
),

parsed AS (
    SELECT
        fighter_id,
        fighter_name,
        -- DOB format is 'Jul 13, 1978'
        TO_DATE(dob_text, 'FMMon FMDD, YYYY') AS dob,
        CASE
            WHEN height_text ~ '^\d+'' \d+"$'
                THEN ROUND(
                    (
                        SPLIT_PART(height_text, '''', 1)::NUMERIC * 12
                        + REPLACE(SPLIT_PART(height_text, '''', 2), '"', '')::NUMERIC
                    ) * 2.54,
                    1
                )
        END::NUMERIC(5, 1) AS height_cm,
        CASE
            WHEN reach_text ~ '^\d+(\.\d+)?"$'
                THEN ROUND(REPLACE(reach_text, '"', '')::NUMERIC * 2.54, 1)
        END::NUMERIC(5, 1) AS reach_cm,
        stance
    FROM source_fighters
),

name_counts AS (
    SELECT
        LOWER(fighter_name) AS name_key,
        COUNT(DISTINCT fighter_id) AS fighters_with_name
    FROM parsed
    GROUP BY LOWER(fighter_name)
)

SELECT
    parsed.fighter_id,
    parsed.fighter_name,
    parsed.dob,
    parsed.height_cm,
    parsed.reach_cm,
    parsed.stance,
    name_counts.fighters_with_name > 1 AS is_name_ambiguous
FROM parsed
INNER JOIN name_counts
    ON LOWER(parsed.fighter_name) = name_counts.name_key
