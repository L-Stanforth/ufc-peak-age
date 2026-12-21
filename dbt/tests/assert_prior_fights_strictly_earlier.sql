-- prior_ufc_fights may only count fights on STRICTLY earlier dates,
-- otherwise the model leaks the future. Checked for fighters with a known fighter_id:
--   (a) the earliest fight has prior_ufc_fights = 0
--   (b) rows for the same fighter on the same event_date share the same count
--   (c) the count never decreases as the date increases
WITH identified AS (
    SELECT
        fighter_id,
        fight_id,
        event_date,
        prior_ufc_fights,
        LAG(prior_ufc_fights) OVER (PARTITION BY fighter_id ORDER BY event_date) AS previous_prior,
        ROW_NUMBER() OVER (PARTITION BY fighter_id ORDER BY event_date) AS fight_order,
        MIN(event_date) OVER (PARTITION BY fighter_id) AS first_date
    FROM {{ ref('fact_fighter_fight') }}
    WHERE fighter_id IS NOT NULL
),

first_fight_not_zero AS (
    SELECT fighter_id, fight_id, 'first fight has prior > 0' AS violation
    FROM identified
    WHERE event_date = first_date
        AND prior_ufc_fights <> 0
),

same_date_mismatch AS (
    SELECT fighter_id, MIN(fight_id) AS fight_id, 'same date, different counts' AS violation
    FROM identified
    GROUP BY fighter_id, event_date
    HAVING COUNT(DISTINCT prior_ufc_fights) > 1
),

decreasing AS (
    SELECT fighter_id, fight_id, 'prior count decreased' AS violation
    FROM identified
    WHERE previous_prior IS NOT NULL
        AND prior_ufc_fights < previous_prior
)

SELECT fighter_id, fight_id, violation FROM first_fight_not_zero
UNION ALL
SELECT fighter_id, fight_id, violation FROM same_date_mismatch
UNION ALL
SELECT fighter_id, fight_id, violation FROM decreasing
