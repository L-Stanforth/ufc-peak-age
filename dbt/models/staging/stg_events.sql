-- Silver: one row per UFC event.
-- event_id is the last path segment of the ufcstats event URL.
-- event_name is trimmed because the results file pads names with a trailing space.
WITH source_events AS (
    SELECT
        url,
        TRIM(event) AS event_name,
        date AS event_date_text,
        location
    FROM {{ source('raw', 'ufc_event_details') }}
)

SELECT
    SPLIT_PART(RTRIM(url, '/'), '/', -1) AS event_id,
    event_name,
    -- Source format is 'December 12, 2026'
    TO_DATE(event_date_text, 'FMMonth FMDD, YYYY') AS event_date,
    {{ null_if_dash('location') }} AS location
FROM source_events
