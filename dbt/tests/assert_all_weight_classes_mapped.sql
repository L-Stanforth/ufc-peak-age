-- Every raw WEIGHTCLASS label must have a row in the weight_class_map seed.
-- Returns the unmapped labels; the test fails if any are returned.
SELECT DISTINCT
    TRIM(results.weightclass) AS unmapped_label
FROM {{ source('raw', 'ufc_fight_results') }} AS results
LEFT JOIN {{ ref('weight_class_map') }} AS class_map
    ON TRIM(results.weightclass) = class_map.raw_label
WHERE class_map.raw_label IS NULL
