-- Business rule: the two fighters' outcomes must agree.
-- W pairs with L, L with W, D with D and NC with NC. Returns violating fights.
SELECT
    fight_id,
    outcome_a,
    outcome_b
FROM {{ ref('stg_fights') }}
WHERE NOT (
    (outcome_a = 'W' AND outcome_b = 'L')
    OR (outcome_a = 'L' AND outcome_b = 'W')
    OR (outcome_a = 'D' AND outcome_b = 'D')
    OR (outcome_a = 'NC' AND outcome_b = 'NC')
)
