-- prior_ufc_fights may only count fights on STRICTLY earlier dates, otherwise the model
-- leaks the future. For fighters with a known fighter_id, it must equal an independent
-- count: the number of that fighter's rows with an earlier event_date. The model uses a
-- window function, this test a self-join, so a bug in one is unlikely to repeat in the other.
WITH identified AS (
    SELECT
        fighter_id,
        fight_id,
        event_date,
        prior_ufc_fights
    FROM {{ ref('fact_fighter_fight') }}
    WHERE fighter_id IS NOT NULL
),

recounted AS (
    SELECT
        this_fight.fighter_id,
        this_fight.fight_id,
        this_fight.prior_ufc_fights,
        COUNT(earlier.fight_id) AS expected_prior_ufc_fights
    FROM identified AS this_fight
    LEFT JOIN identified AS earlier
        ON this_fight.fighter_id = earlier.fighter_id
        AND earlier.event_date < this_fight.event_date
    GROUP BY this_fight.fighter_id, this_fight.fight_id, this_fight.prior_ufc_fights
)

SELECT
    fighter_id,
    fight_id,
    prior_ufc_fights,
    expected_prior_ufc_fights
FROM recounted
WHERE prior_ufc_fights <> expected_prior_ufc_fights
