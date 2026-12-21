-- Business rule: a known age at fight (own or opponent) must be between 16 and 55 years.
-- Anything outside points to a bad DOB or a wrongly matched fighter.
SELECT
    fight_id,
    fighter_name,
    age_at_fight,
    opponent_age_at_fight
FROM {{ ref('fact_fighter_fight') }}
WHERE age_at_fight NOT BETWEEN 16 AND 55
    OR opponent_age_at_fight NOT BETWEEN 16 AND 55
