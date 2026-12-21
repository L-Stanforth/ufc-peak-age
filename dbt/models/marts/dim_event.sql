-- Gold: one row per UFC event.
SELECT
    event_id,
    event_name,
    event_date,
    location
FROM {{ ref('stg_events') }}
