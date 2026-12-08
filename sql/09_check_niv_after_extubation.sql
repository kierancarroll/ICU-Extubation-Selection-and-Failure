-- =====================================================================
-- Outcome check: NIV after extubation, by outcome (for the Limitations).
-- Failures: NIV between extubation and reintubation. Non-failures: NIV within 48 h.
-- Started < 1 h after extubation = probably preventive; later = probably rescue.
-- Needs only failure_cohort (made by 01_build_cohorts.sql v2). Read-only: creates no tables.
-- Run the whole script once, then click "View results" on each of the 2 SELECT statements.
-- =====================================================================

DECLARE ett_device_ids ARRAY<INT64> DEFAULT [4097216];   -- same as 01 and 08
DECLARE niv_pattern STRING DEFAULT r'\bniv\b|non.?invasi|niet.?invasi';

-- 1. Check: which procedure items match the pattern? (only NIV items should appear)
SELECT procedure_source_value, COUNT(*) AS n
FROM `amsterdamumcdb.version1_5_0.procedure_occurrence`
WHERE provider_id >= 0                                     -- required: the table is partitioned on provider_id
  AND REGEXP_CONTAINS(LOWER(procedure_source_value), niv_pattern)
GROUP BY 1
ORDER BY n DESC;

-- 2. Patients with NIV after extubation, by outcome
WITH cohort AS (
  SELECT f.episode_id, f.person_id, f.extubation_dt, f.failure,
         -- end of the window: the reintubation for failures, otherwise extubation + 48 h
         IFNULL(MIN(r.start_dt), DATETIME_ADD(f.extubation_dt, INTERVAL 48 HOUR)) AS window_end
  FROM `project-71f189c0-e73d-403e-989.extubation.failure_cohort` f
  LEFT JOIN (
    SELECT person_id, CAST(device_exposure_start_datetime AS DATETIME) AS start_dt
    FROM `amsterdamumcdb.version1_5_0.device_exposure`
    WHERE device_concept_id IN UNNEST(ett_device_ids)
  ) r
    ON r.person_id = f.person_id
   AND r.start_dt > f.extubation_dt
   AND r.start_dt <= DATETIME_ADD(f.extubation_dt, INTERVAL 48 HOUR)
  WHERE NOT f.died_without_reintubation
  GROUP BY 1, 2, 3, 4
),
niv AS (
  SELECT c.episode_id,
         MIN(DATETIME_DIFF(CAST(p.procedure_datetime AS DATETIME), c.extubation_dt, MINUTE)) / 60 AS hours_to_niv
  FROM cohort c
  JOIN `amsterdamumcdb.version1_5_0.procedure_occurrence` p
    ON p.person_id = c.person_id
   AND CAST(p.procedure_datetime AS DATETIME) > c.extubation_dt
   AND CAST(p.procedure_datetime AS DATETIME) < c.window_end
  WHERE p.provider_id >= 0                                  -- same filter as in 08
    AND REGEXP_CONTAINS(LOWER(p.procedure_source_value), niv_pattern)
  GROUP BY 1
)
SELECT c.failure,
       COUNT(*)                     AS n_extubations,
       COUNT(n.episode_id)          AS n_with_niv,
       COUNTIF(n.hours_to_niv < 1)  AS niv_started_within_1h,   -- probably preventive
       COUNTIF(n.hours_to_niv >= 1) AS niv_started_later        -- probably rescue
FROM cohort c
LEFT JOIN niv n USING (episode_id)
GROUP BY 1
ORDER BY 1;
