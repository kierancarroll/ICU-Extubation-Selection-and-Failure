-- =====================================================================
-- 10: clinician cohort, one row per hour on the ventilator from hour 24 (min_vent_h)
-- Input : extubation.base_cohort (01_build_cohorts.sql v2) with n=5.074
-- Output: extubation.clinician_cohort_multi (multi since multiple hour timepoints per episode)
-- planned_extubation is calculated to distinguish borderline cases 
-- label_Xh = 1    planned extubation within the next X hours
--            0    full X-hour window observed without an extubation, death or trach (last two: extubation not longer possible so not censored)
--            NULL episode ended otherwise (unplanned, ...) inside the window
-- =====================================================================

DECLARE min_vent_h INT64 DEFAULT 24;   -- first prediction time = landmark of the base cohort

CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_cohort_multi` AS
WITH b AS (
  -- same definition as STEP 5b in 01: unplanned / terminal extubations count as censored
  SELECT *,
         (end_type = 'extubation' AND NOT (died_within_window AND NOT reintubated)) AS planned_extubation
  FROM `project-71f189c0-e73d-403e-989.extubation.base_cohort`
),
hours AS (
  -- one prediction time per full hour from hour 24 until the end of the episode
  SELECT b.person_id, b.visit_occurrence_id, b.episode_id,
         b.start_dt, b.end_dt, b.planned_extubation,
         DATETIME_ADD(b.start_dt, INTERVAL (min_vent_h + k) HOUR) AS pred_dt
  FROM b,
       UNNEST(GENERATE_ARRAY(0, CAST(FLOOR(b.duration_h - min_vent_h) AS INT64))) AS k
)
SELECT person_id, visit_occurrence_id, episode_id, pred_dt,
       DATETIME_DIFF(pred_dt, start_dt, MINUTE) / 60 AS hours_on_vent,
       DATETIME_DIFF(end_dt, pred_dt, MINUTE) / 60   AS hours_to_end,
       planned_extubation,
       -- no ELSE: a window that is cut off by a censored end gives NULL
       CASE WHEN planned_extubation AND end_dt <= DATETIME_ADD(pred_dt, INTERVAL 2 HOUR) THEN 1
            WHEN DATETIME_ADD(pred_dt, INTERVAL 2 HOUR) <= end_dt THEN 0 
            -- death and tracheostomy are competing events: no extubation happened, label 0
            WHEN end_type IN ('death_on_vent', 'tracheostomy') THEN 0 END AS label_2h

       CASE WHEN planned_extubation AND end_dt <= DATETIME_ADD(pred_dt, INTERVAL 4 HOUR) THEN 1
            WHEN DATETIME_ADD(pred_dt, INTERVAL 4 HOUR) <= end_dt THEN 0
            -- death and tracheostomy are competing events: no extubation happened, label 0
            WHEN end_type IN ('death_on_vent', 'tracheostomy') THEN 0 END AS label_4h

       CASE WHEN planned_extubation AND end_dt <= DATETIME_ADD(pred_dt, INTERVAL 6 HOUR) THEN 1
            WHEN DATETIME_ADD(pred_dt, INTERVAL 6 HOUR) <= end_dt THEN 0 
            -- death and tracheostomy are competing events: no extubation happened, label 0
            WHEN end_type IN ('death_on_vent', 'tracheostomy') THEN 0 END AS label_6h

       CASE WHEN planned_extubation AND end_dt <= DATETIME_ADD(pred_dt, INTERVAL 8 HOUR) THEN 1
            WHEN DATETIME_ADD(pred_dt, INTERVAL 8 HOUR) <= end_dt THEN 0 
            -- death and tracheostomy are competing events: no extubation happened, label 0
            WHEN end_type IN ('death_on_vent', 'tracheostomy') THEN 0 END AS label_8h



FROM hours
WHERE pred_dt < end_dt;   -- episodes of exactly 24 h have no prediction time so out

-- ---------------------------------------------------------------------
-- Checks (to run separately)
-- ---------------------------------------------------------------------
-- SELECT COUNT(*) AS n_rows, COUNT(DISTINCT episode_id) AS n_episodes,
--        COUNTIF(label_2h = 1) AS pos_2h, COUNTIF(label_4h = 1) AS pos_4h,
--        COUNTIF(label_6h = 1) AS pos_6h, COUNTIF(label_8h = 1) AS pos_8h,
--        COUNTIF(label_8h IS NULL) AS null_8h
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_cohort_multi`;

-- --> Row	n_rows	n_episodes	pos_2h	pos_4h	pos_6h	pos_8h	null_8h
--      1	767306	5070	    5994	11807	17480	23031	15495