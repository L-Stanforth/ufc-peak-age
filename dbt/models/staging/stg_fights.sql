-- Silver: one row per fight (fight_id), deduplicated.
-- Business rules:
--   * The results file has no event id, only the event NAME (with a trailing space), so
--     events are attached by trimmed name (event names are unique in stg_events).
--   * Upstream lists fights of renamed events under both the old and new name with the same
--     fight URL. Only rows whose name matches an event in stg_events are kept (the current
--     name), then ROW_NUMBER keeps one row per fight_id.
--   * Fights whose event is missing from the events file are dropped (cannot be dated).
--   * round_length_minutes is only set when every round has the same length:
--       '3 Rnd (5-5-5)' -> 5, '1 Rnd (10)' -> 10, '3 Rnd (10-5-5)' -> NULL,
--       '1 Rnd + OT (12-3)' -> NULL, 'No Time Limit' -> NULL.
--     fight_seconds is NULL whenever the round length is NULL (no wrong per-minute metrics).
WITH results AS (
    SELECT
        SPLIT_PART(RTRIM(url, '/'), '/', -1) AS fight_id,
        TRIM(event) AS event_name,
        TRIM(bout) AS bout,
        TRIM(outcome) AS outcome,
        TRIM(weightclass) AS weightclass_label,
        {{ null_if_dash('method') }} AS method,
        {{ null_if_dash('round') }} AS end_round_text,
        {{ null_if_dash('time') }} AS end_time_text,
        TRIM(time_format) AS time_format
    FROM {{ source('raw', 'ufc_fight_results') }}
),

with_event AS (
    SELECT
        results.fight_id,
        events.event_id,
        events.event_name,
        results.bout,
        results.outcome,
        results.weightclass_label,
        results.method,
        results.end_round_text,
        results.end_time_text,
        results.time_format,
        ROW_NUMBER() OVER (
            PARTITION BY results.fight_id
            ORDER BY events.event_name
        ) AS row_num
    FROM results
    INNER JOIN {{ ref('stg_events') }} AS events
        ON results.event_name = events.event_name
),

deduplicated AS (
    SELECT
        fight_id,
        event_id,
        event_name,
        bout,
        outcome,
        weightclass_label,
        method,
        end_round_text,
        end_time_text,
        time_format,
        -- all round lengths from e.g. '3 Rnd (5-5-5)'; NULL for '+ OT' and other formats
        CASE
            WHEN time_format ~ '^\d+ Rnd \(([\d-]+)\)$'
                THEN STRING_TO_ARRAY(SUBSTRING(time_format FROM '\(([\d-]+)\)'), '-')
        END AS round_lengths
    FROM with_event
    WHERE row_num = 1
),

typed AS (
    SELECT
        fight_id,
        event_id,
        event_name,
        bout,
        SPLIT_PART(outcome, '/', 1) AS outcome_a,
        SPLIT_PART(outcome, '/', 2) AS outcome_b,
        weightclass_label,
        method,
        CASE WHEN end_round_text ~ '^\d+$' THEN end_round_text::INT END AS end_round,
        {{ mmss_to_seconds('end_time_text') }} AS end_time_seconds,
        CASE
            WHEN (SELECT COUNT(DISTINCT round_length) FROM UNNEST(round_lengths) AS round_length) = 1
                THEN round_lengths[1]::INT
        END AS round_length_minutes
    FROM deduplicated
)

SELECT
    typed.fight_id,
    typed.event_id,
    typed.event_name || ' | ' || typed.bout AS fight_key,
    TRIM(SPLIT_PART(typed.bout, ' vs. ', 1)) AS fighter_a_name,
    TRIM(SPLIT_PART(typed.bout, ' vs. ', 2)) AS fighter_b_name,
    typed.outcome_a,
    typed.outcome_b,
    class_map.weight_class,
    class_map.is_title_fight,
    typed.method,
    typed.end_round,
    typed.end_time_seconds,
    typed.round_length_minutes,
    CASE
        WHEN typed.round_length_minutes IS NOT NULL
            AND typed.end_round IS NOT NULL
            AND typed.end_time_seconds IS NOT NULL
            THEN (typed.end_round - 1) * typed.round_length_minutes * 60 + typed.end_time_seconds
    END AS fight_seconds
FROM typed
INNER JOIN {{ ref('weight_class_map') }} AS class_map
    ON typed.weightclass_label = class_map.raw_label
