-- Unknown or zero fight duration must give a NULL per-minute metric,
-- never a divide-by-zero or a wrong value. Also NULL if either strike stat is NULL.
SELECT
    fight_id,
    fighter_name,
    fight_seconds,
    sig_str_diff_per_min
FROM {{ ref('fact_fighter_fight') }}
WHERE sig_str_diff_per_min IS NOT NULL
    AND (
        fight_seconds IS NULL
        OR fight_seconds = 0
        OR sig_str_landed IS NULL
        OR sig_str_absorbed IS NULL
    )
