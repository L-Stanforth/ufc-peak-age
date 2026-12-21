-- Silver: one row per fighter per round per fight.
-- Business rules:
--   * Rows with a blank fighter or round are dropped (42 in the source).
--   * fight_key = event_name || ' | ' || bout, built the same way as in stg_fights.
--   * Rows are kept only for events present in stg_events, which removes the duplicate
--     copies stored under an event's old name and events missing from the events file.
--   * "x of y" strings become landed / attempted integers, CTRL 'm:ss' becomes seconds,
--     '---' and '--' become NULL.
WITH stats AS (
    SELECT
        TRIM(event) AS event_name,
        TRIM(bout) AS bout,
        TRIM(fighter) AS fighter_name,
        TRIM(round) AS round_text,
        kd,
        sig_str,
        total_str,
        td,
        sub_att,
        ctrl,
        head,
        body,
        leg
    FROM {{ source('raw', 'ufc_fight_stats') }}
    WHERE TRIM(COALESCE(fighter, '')) <> ''
        AND TRIM(COALESCE(round, '')) <> ''
)

SELECT
    stats.event_name || ' | ' || stats.bout AS fight_key,
    stats.fighter_name,
    SUBSTRING(stats.round_text FROM '(\d+)')::INT AS round,
    CASE WHEN TRIM(stats.kd) ~ '^\d+$' THEN TRIM(stats.kd)::INT END AS kd,
    {{ of_landed('stats.sig_str') }} AS sig_str_landed,
    {{ of_attempted('stats.sig_str') }} AS sig_str_attempted,
    {{ of_landed('stats.total_str') }} AS total_str_landed,
    {{ of_attempted('stats.total_str') }} AS total_str_attempted,
    {{ of_landed('stats.td') }} AS td_landed,
    {{ of_attempted('stats.td') }} AS td_attempted,
    CASE WHEN TRIM(stats.sub_att) ~ '^\d+$' THEN TRIM(stats.sub_att)::INT END AS sub_att,
    {{ mmss_to_seconds('stats.ctrl') }} AS ctrl_seconds,
    {{ of_landed('stats.head') }} AS head_landed,
    {{ of_landed('stats.body') }} AS body_landed,
    {{ of_landed('stats.leg') }} AS leg_landed
FROM stats
INNER JOIN {{ ref('stg_events') }} AS events
    ON stats.event_name = events.event_name
WHERE stats.round_text ~ '\d+'
