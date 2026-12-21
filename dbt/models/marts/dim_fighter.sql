-- Gold: one row per fighter. dob is NULL when unknown (never imputed).
SELECT
    fighter_id,
    fighter_name,
    dob,
    height_cm,
    reach_cm,
    stance,
    is_name_ambiguous
FROM {{ ref('stg_fighters') }}
