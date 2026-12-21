-- Gold: one row per fight.
-- fighter_a_id / fighter_b_id come from the shared name lookup: NULL when the name is
-- ambiguous (shared by two fighters) or has no match in the fighter file.
SELECT
    fights.fight_id,
    fights.event_id,
    events.event_date,
    fights.weight_class,
    fights.is_title_fight,
    fights.method,
    fights.end_round,
    fights.fight_seconds,
    lookup_a.fighter_id AS fighter_a_id,
    lookup_b.fighter_id AS fighter_b_id,
    fights.outcome_a
FROM {{ ref('stg_fights') }} AS fights
INNER JOIN {{ ref('stg_events') }} AS events
    ON fights.event_id = events.event_id
LEFT JOIN {{ ref('int_fighter_name_lookup') }} AS lookup_a
    ON LOWER(TRIM(fights.fighter_a_name)) = lookup_a.name_key
LEFT JOIN {{ ref('int_fighter_name_lookup') }} AS lookup_b
    ON LOWER(TRIM(fights.fighter_b_name)) = lookup_b.name_key
