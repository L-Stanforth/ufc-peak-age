{{ config(materialized='ephemeral') }}
-- Single place where a fighter NAME is resolved to a fighter_id.
-- Fight results and round stats identify fighters by name only, so every model that needs
-- a fighter_id uses this lookup (join on LOWER(TRIM(name))).
-- Business rule: a name resolves only when exactly one fighter carries it. Names shared by
-- two fighters (is_name_ambiguous) are excluded, so they get a NULL fighter_id rather than
-- a guess. Names with no tott match are also NULL.
SELECT
    LOWER(TRIM(fighter_name)) AS name_key,
    fighter_id
FROM {{ ref('stg_fighters') }}
WHERE NOT is_name_ambiguous
