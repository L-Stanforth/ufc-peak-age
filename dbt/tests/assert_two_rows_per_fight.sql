-- Every fight must appear exactly twice in fact_fighter_fight (one row per fighter).
-- Returns offending fight_ids; the test passes when no rows come back.
SELECT
    fight_id,
    COUNT(*) AS row_count
FROM {{ ref('fact_fighter_fight') }}
GROUP BY fight_id
HAVING COUNT(*) <> 2
