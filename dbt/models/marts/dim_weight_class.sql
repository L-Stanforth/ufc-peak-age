-- Gold: one row per canonical weight class, including 'Other' (catch/open weight, tournaments).
-- sort_order: men's classes lightest to heaviest (1-9), then women's (10-13), Other = 99.
WITH classes AS (
    SELECT DISTINCT weight_class
    FROM {{ ref('weight_class_map') }}
)

SELECT
    weight_class,
    weight_class LIKE 'Women''s%' AS is_womens,
    CASE weight_class
        WHEN 'Strawweight' THEN 1
        WHEN 'Flyweight' THEN 2
        WHEN 'Bantamweight' THEN 3
        WHEN 'Featherweight' THEN 4
        WHEN 'Lightweight' THEN 5
        WHEN 'Welterweight' THEN 6
        WHEN 'Middleweight' THEN 7
        WHEN 'Light Heavyweight' THEN 8
        WHEN 'Heavyweight' THEN 9
        WHEN 'Women''s Strawweight' THEN 10
        WHEN 'Women''s Flyweight' THEN 11
        WHEN 'Women''s Bantamweight' THEN 12
        WHEN 'Women''s Featherweight' THEN 13
        ELSE 99
    END AS sort_order
FROM classes
