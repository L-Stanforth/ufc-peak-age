{#- Helpers for the text values in the raw UFC CSVs. -#}

{#- Missing-value markers in the source are '--', '---' or an empty string. -#}
{% macro null_if_dash(col) -%}
    NULLIF(NULLIF(NULLIF(TRIM({{ col }}), '--'), '---'), '')
{%- endmacro %}

{#- "7 of 13" -> 7. Anything not in that shape (e.g. '---') -> NULL. -#}
{% macro of_landed(col) -%}
    CASE
        WHEN TRIM({{ col }}) ~ '^\d+ of \d+$'
            THEN SPLIT_PART(TRIM({{ col }}), ' of ', 1)::INT
    END
{%- endmacro %}

{#- "7 of 13" -> 13. -#}
{% macro of_attempted(col) -%}
    CASE
        WHEN TRIM({{ col }}) ~ '^\d+ of \d+$'
            THEN SPLIT_PART(TRIM({{ col }}), ' of ', 2)::INT
    END
{%- endmacro %}

{#- "m:ss" -> seconds ("1:30" -> 90). Anything else (e.g. '--') -> NULL. -#}
{% macro mmss_to_seconds(col) -%}
    CASE
        WHEN TRIM({{ col }}) ~ '^\d+:\d{2}$'
            THEN SPLIT_PART(TRIM({{ col }}), ':', 1)::INT * 60
                 + SPLIT_PART(TRIM({{ col }}), ':', 2)::INT
    END
{%- endmacro %}
