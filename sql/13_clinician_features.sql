-- =====================================================================
-- 13: final feature table for the clinician model (one row per prediction time)
-- Input : clinician_cohort_multi (10), clinician_hourly_cat (11), clinician_feat_num / _sum (12),
--         base_cohort, AmsterdamUMCdb (drugs, conditions, procedures, observations, weight/height)
-- Output: extubation.clinician_features
-- Same features and definitions as the failure model (03 + 06), but relative to each
-- prediction time instead of the extubation cutoff. Only data before pred_dt is used.
-- Admission-level values (diagnoses, APACHE) are searched until the first prediction time
-- (hour 24), so no prediction time sees a value from its future.
-- Column names: stat first (last_fio2_set); prepare_clinician_data.py turns them into
-- fio2_set_last, the naming of the repo / feature_list.py.
-- =====================================================================

DECLARE win_h   INT64 DEFAULT 24;   -- look-back window (hours), same as 06
DECLARE short_h INT64 DEFAULT 6;    -- "currently running" window for drugs (hours), same as 06
DECLARE first_pred_h INT64 DEFAULT 24;   -- first prediction time (landmark)

-- ---------------------------------------------------------------------
-- 0. Prediction times and episode information
-- ---------------------------------------------------------------------
CREATE TEMP TABLE anchors AS
SELECT person_id, episode_id, pred_dt, hours_on_vent,
       CAST(hours_on_vent AS INT64) AS pred_hour,
       label_2h, label_4h, label_6h, label_8h
FROM `project-71f189c0-e73d-403e-989.extubation.clinician_cohort_multi`
WHERE label_8h IS NOT NULL;               -- same rows for all horizons

CREATE TEMP TABLE episode_info AS
SELECT person_id, episode_id, visit_occurrence_id, start_dt, end_dt,
       visit_start_datetime, visit_end_datetime,
       DATETIME_ADD(start_dt, INTERVAL first_pred_h HOUR) AS first_pred_dt
FROM `project-71f189c0-e73d-403e-989.extubation.base_cohort`
WHERE episode_id IN (SELECT DISTINCT episode_id FROM anchors);

-- ---------------------------------------------------------------------
-- 1. Numeric variables: long -> wide (columns like last_fio2_set, mean_6h_ph, ...)
--    PIVOT only creates columns for the variables listed in IN (...)
-- ---------------------------------------------------------------------
CREATE TEMP TABLE num_wide AS
SELECT * FROM (
  SELECT episode_id, pred_dt, feature,
         last_val, mean_6h, min_24h, max_24h, slope_24h, since_last
  FROM `project-71f189c0-e73d-403e-989.extubation.clinician_feat_num`
)
PIVOT (
  ANY_VALUE(last_val) AS last, ANY_VALUE(mean_6h) AS mean_6h,
  ANY_VALUE(min_24h) AS min_24h, ANY_VALUE(max_24h) AS max_24h,
  ANY_VALUE(slope_24h) AS slope_24h, ANY_VALUE(since_last) AS since_last
  FOR feature IN (
    -- ventilator
    'fio2_set', 'fio2_meas', 'peep_set', 'ps_set', 'rr_set',
    'rr_total', 'vt_exp', 'mv_exp', 'mv_spont', 'p_peak', 'p_mean', 'compliance',
    -- blood gas, monitoring
    'po2', 'pco2', 'ph', 'hco3', 'base_excess', 'lactate',
    'spo2', 'etco2', 'heart_rate', 'map', 'temperature',
    -- neuro / sedation
    'gcs_eye', 'gcs_motor', 'gcs_verbal', 'rass', 'ramsay',
    -- labs (new in 03)
    'hemoglobin', 'wbc', 'creatinine', 'sodium', 'potassium', 'chloride', 'albumin', 'anion_gap')
);

-- urine output (summed variable)
CREATE TEMP TABLE sum_wide AS
SELECT episode_id, pred_dt,
       sum_24h  AS urine_output_24h,
       per_hour AS urine_output_ml_h
FROM `project-71f189c0-e73d-403e-989.extubation.clinician_feat_sum`
WHERE feature = 'urine_output';

-- ---------------------------------------------------------------------
-- 2. Categorical variables: last value in the 24 h before the prediction time
-- ---------------------------------------------------------------------
CREATE TEMP TABLE cat_wide AS
SELECT a.episode_id, a.pred_dt,
  ARRAY_AGG(IF(h.feature = 'vent_mode', h.last_val, NULL) IGNORE NULLS
            ORDER BY h.hour_idx DESC LIMIT 1)[SAFE_OFFSET(0)] AS vent_mode_last,
  ARRAY_AGG(IF(h.feature = 'sputum', h.last_val, NULL) IGNORE NULLS
            ORDER BY h.hour_idx DESC LIMIT 1)[SAFE_OFFSET(0)] AS sputum_last,
  ARRAY_AGG(IF(h.feature = 'cough_reflex', h.last_val, NULL) IGNORE NULLS
            ORDER BY h.hour_idx DESC LIMIT 1)[SAFE_OFFSET(0)] AS cough_reflex_last,
  ARRAY_AGG(IF(h.feature = 'secretion_amount', h.last_val, NULL) IGNORE NULLS
            ORDER BY h.hour_idx DESC LIMIT 1)[SAFE_OFFSET(0)] AS secretion_amount_last
FROM anchors a
JOIN `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_cat` h
  ON h.episode_id = a.episode_id
 AND h.hour_idx >= a.pred_hour - win_h
 AND h.hour_idx <  a.pred_hour
GROUP BY a.episode_id, a.pred_dt;

-- ---------------------------------------------------------------------
-- 3. Medication (ingredient groups copied 1:1 from 06)
-- ---------------------------------------------------------------------
CREATE TEMP TABLE ingr AS
SELECT * FROM UNNEST(ARRAY<STRUCT<ingredient_id INT64, grp STRING>>[
  (1321341,  'norepinephrine'),
  (1337720,  'inotrope'), (1337860, 'inotrope'), (1343916, 'inotrope'),  -- dobutamine, dopamine, epinephrine
  (753626,   'propofol'),
  (708298,   'midazolam'),
  (791967,   'lorazepam'),
  (1154029,  'opioid'), (1110410, 'opioid'), (19016749, 'opioid'),       -- fentanyl, morphine, remifentanil
  (1398937,  'clonidine'),
  (766529,   'haloperidol'),
  (956874,   'furosemide'),
  (1518254,  'dexamethasone'),                                           -- often given to prevent laryngeal edema
  (975125,   'other_steroid'), (1550557, 'other_steroid'), (1506270, 'other_steroid')
]);


-- all exposures of these drugs for the patients in the cohort
CREATE TEMP TABLE rx_all AS
SELECT DISTINCT d.person_id, i.grp,
       CAST(d.drug_exposure_start_datetime AS DATETIME) AS s,
       CAST(COALESCE(d.drug_exposure_end_datetime, d.drug_exposure_start_datetime) AS DATETIME) AS e
FROM `amsterdamumcdb.version1_5_0.drug_exposure` d
JOIN `amsterdamumcdb.version1_5_0.concept_ancestor` ca ON ca.descendant_concept_id = d.drug_concept_id
JOIN ingr i ON i.ingredient_id = ca.ancestor_concept_id
WHERE d.person_id IN (SELECT DISTINCT person_id FROM anchors);

-- per prediction time: which drugs ran in the last 6 h / 24 h (same flags as 06)
CREATE TEMP TABLE meds AS
SELECT a.episode_id, a.pred_dt,
  LOGICAL_OR(r.grp = 'norepinephrine' AND r.e > DATETIME_SUB(a.pred_dt, INTERVAL short_h HOUR)) AS norepi_6h,
  LOGICAL_OR(r.grp = 'inotrope'       AND r.e > DATETIME_SUB(a.pred_dt, INTERVAL short_h HOUR)) AS inotrope_6h,
  LOGICAL_OR(r.grp = 'propofol'       AND r.e > DATETIME_SUB(a.pred_dt, INTERVAL short_h HOUR)) AS propofol_6h,
  LOGICAL_OR(r.grp = 'midazolam'      AND r.e > DATETIME_SUB(a.pred_dt, INTERVAL short_h HOUR)) AS midazolam_6h,
  LOGICAL_OR(r.grp = 'opioid'         AND r.e > DATETIME_SUB(a.pred_dt, INTERVAL short_h HOUR)) AS opioid_6h,
  LOGICAL_OR(r.grp = 'lorazepam')     AS lorazepam_24h,
  LOGICAL_OR(r.grp = 'clonidine')     AS clonidine_24h,
  LOGICAL_OR(r.grp = 'haloperidol')   AS haloperidol_24h,
  LOGICAL_OR(r.grp = 'furosemide')    AS furosemide_24h,
  LOGICAL_OR(r.grp = 'dexamethasone') AS dexamethasone_24h,
  LOGICAL_OR(r.grp = 'other_steroid') AS other_steroid_24h,
  -- hours since propofol/midazolam was last running (0 = still running)
  MIN(IF(r.grp IN ('propofol', 'midazolam'),
         GREATEST(DATETIME_DIFF(a.pred_dt, r.e, MINUTE) / 60, 0), NULL)) AS hours_since_sedation
FROM anchors a
JOIN rx_all r
  ON r.person_id = a.person_id
 AND r.s <  a.pred_dt
 AND r.e >  DATETIME_SUB(a.pred_dt, INTERVAL win_h HOUR)
GROUP BY a.episode_id, a.pred_dt;

-- sedation days (as in 06): calendar days since intubation with propofol/midazolam running.
-- Step 1, per episode and day: the first moment sedation was running on that day
CREATE TEMP TABLE sed_day AS
SELECT e.episode_id, day,
       MIN(GREATEST(r.s, e.start_dt, DATETIME(day))) AS first_sed_dt
FROM episode_info e
JOIN rx_all r
  ON r.person_id = e.person_id
 AND r.grp IN ('propofol', 'midazolam')
 AND r.s <  e.end_dt
 AND r.e >= e.start_dt,
UNNEST(GENERATE_DATE_ARRAY(DATE(GREATEST(r.s, e.start_dt)), DATE(LEAST(r.e, e.end_dt)))) AS day
GROUP BY e.episode_id, day;

-- Step 2, per prediction time: count the days on which sedation had started before pred_dt
CREATE TEMP TABLE sed AS
SELECT a.episode_id, a.pred_dt, COUNT(*) AS sedation_days
FROM anchors a
JOIN sed_day s
  ON s.episode_id = a.episode_id
 AND s.first_sed_dt < a.pred_dt
GROUP BY a.episode_id, a.pred_dt;

-- ---------------------------------------------------------------------
-- 4. Bedside observations and suctioning in the 24 h before the prediction time (as in 03/06)
-- ---------------------------------------------------------------------
CREATE TEMP TABLE obs_all AS
SELECT person_id, condition_concept_id, CAST(condition_start_datetime AS DATETIME) AS t
FROM `amsterdamumcdb.version1_5_0.condition_occurrence`
WHERE condition_concept_id IN (4102774, 373995, 313217,
                               4093685, 4179292, 4092731, 4097166, 4093683, 4092729)
  AND person_id IN (SELECT DISTINCT person_id FROM anchors);

CREATE TEMP TABLE obs AS
SELECT a.episode_id, a.pred_dt,
  LOGICAL_OR(o.condition_concept_id = 4102774) AS productive_cough_24h,   -- "Productief"
  LOGICAL_OR(o.condition_concept_id = 373995)  AS delirium_pos_24h,
  LOGICAL_OR(o.condition_concept_id = 313217)  AS atrial_fib_24h,
  -- weakest muscle strength on the MRC scale (0-5)
  MIN(CASE o.condition_concept_id
        WHEN 4093685 THEN 5 WHEN 4179292 THEN 4 WHEN 4092731 THEN 3
        WHEN 4097166 THEN 2 WHEN 4093683 THEN 1 WHEN 4092729 THEN 0
      END) AS muscle_strength_min_24h
FROM anchors a
JOIN obs_all o
  ON o.person_id = a.person_id
 AND o.t >  DATETIME_SUB(a.pred_dt, INTERVAL win_h HOUR)
 AND o.t <  a.pred_dt
GROUP BY a.episode_id, a.pred_dt;

CREATE TEMP TABLE proc_all AS
SELECT person_id, procedure_concept_id, CAST(procedure_datetime AS DATETIME) AS t, quantity
FROM `amsterdamumcdb.version1_5_0.procedure_occurrence`
WHERE provider_id >= 0
  AND procedure_concept_id IN (4239191, 4043669, 4337734)
  AND person_id IN (SELECT DISTINCT person_id FROM anchors);

CREATE TEMP TABLE airway AS
SELECT a.episode_id, a.pred_dt,
  -- tracheobronchial suctioning
  SUM(IF(p.procedure_concept_id IN (4239191, 4043669), COALESCE(p.quantity, 1), 0)) AS suction_24h,
  -- saline instillation: sign of thick secretions
  COUNTIF(p.procedure_concept_id = 4337734) AS saline_instill_24h
FROM anchors a
JOIN proc_all p
  ON p.person_id = a.person_id
 AND p.t >  DATETIME_SUB(a.pred_dt, INTERVAL win_h HOUR)
 AND p.t <  a.pred_dt
GROUP BY a.episode_id, a.pred_dt;

-- ---------------------------------------------------------------------
-- 5. Static per episode: diagnoses, APACHE, weight/height, demographics
--    searched until the first prediction time (hour 24)
-- ---------------------------------------------------------------------
CREATE TEMP TABLE dx AS
SELECT e.episode_id,
  LOGICAL_OR(co.condition_concept_id IN (257004, 317009, 257581, 45769438, 4110048, 4050961)) AS dx_copd_asthma,
  LOGICAL_OR(co.condition_concept_id IN (319835, 4023479, 321319))          AS dx_heart_failure,
  LOGICAL_OR(co.condition_concept_id IN (44812002, 76685, 4164770))         AS dx_neuromuscular,
  LOGICAL_OR(co.condition_concept_id IN (44783658, 4120088))                AS dx_cardiac_arrest,
  LOGICAL_OR(co.condition_concept_id = 132797)                              AS dx_sepsis,
  LOGICAL_OR(co.condition_concept_id IN (255848, 257315, 4170143, 4112341)) AS dx_pneumonia,
  LOGICAL_OR(co.condition_concept_id = 4256228)                             AS dx_resp_failure,
  LOGICAL_OR(co.condition_concept_id IN (4132546, 381316))                  AS dx_brain_injury_stroke,
  -- admission type from the diagnosis prefix (fallback if APACHE is missing)
  LOGICAL_OR(REGEXP_CONTAINS(co.condition_source_value, r'^(Post-operative|Post-operatief|Operatief)')) AS surgical,
  LOGICAL_OR(REGEXP_CONTAINS(co.condition_source_value, r'^(Non-operative|Non-operatief)'))            AS nonsurgical
FROM episode_info e
JOIN `amsterdamumcdb.version1_5_0.condition_occurrence` co
  ON co.person_id = e.person_id
 AND CAST(co.condition_start_datetime AS DATETIME)
     BETWEEN DATETIME_SUB(e.visit_start_datetime, INTERVAL 1 DAY) AND e.first_pred_dt
GROUP BY e.episode_id;

-- APACHE (charted at admission, observation table), same source names as 06
CREATE TEMP TABLE apache AS
SELECT e.episode_id,
  ARRAY_AGG(IF(o.observation_source_value IN ('A_Apache_Score', 'NICE Apache II Score', 'MCA_Apache_Score')
               AND o.value_as_number BETWEEN 0 AND 71, o.value_as_number, NULL)
            IGNORE NULLS ORDER BY o.observation_datetime LIMIT 1)[SAFE_OFFSET(0)] AS apache_ii_score,
  ARRAY_AGG(IF(o.observation_source_value = 'Apache II Hoofdgroep', o.value_source_value, NULL)
            IGNORE NULLS ORDER BY o.observation_datetime LIMIT 1)[SAFE_OFFSET(0)] AS apache_ii_group,
  ARRAY_AGG(IF(o.observation_source_value = 'APACHE IV Groepen', o.value_source_value, NULL)
            IGNORE NULLS ORDER BY o.observation_datetime LIMIT 1)[SAFE_OFFSET(0)] AS apache_iv_group
FROM episode_info e
JOIN `amsterdamumcdb.version1_5_0.observation` o
  ON o.person_id = e.person_id
 AND CAST(o.observation_datetime AS DATETIME)
     BETWEEN DATETIME_SUB(e.visit_start_datetime, INTERVAL 1 DAY) AND e.first_pred_dt
WHERE o.provider_id >= 0
  AND o.observation_source_value IN ('A_Apache_Score', 'NICE Apache II Score', 'MCA_Apache_Score',
                                     'Apache II Hoofdgroep', 'APACHE IV Groepen')
GROUP BY e.episode_id;

-- weight and height: admission-level values (as in 03). Prefer a value from before the
-- first prediction time, then the one closest to the start of the admission.
CREATE TEMP TABLE wt AS
SELECT episode_id, weight_kg FROM (
  SELECT e.episode_id, x.value_as_number AS weight_kg,
         ROW_NUMBER() OVER (
           PARTITION BY e.episode_id
           ORDER BY IF(x.dt <= e.first_pred_dt, 0, 1),
                    ABS(DATETIME_DIFF(x.dt, e.visit_start_datetime, MINUTE))
         ) AS rn
  FROM episode_info e
  JOIN (
    SELECT person_id, value_as_number,
           COALESCE(CAST(measurement_datetime AS DATETIME), CAST(measurement_date AS DATETIME)) AS dt
    FROM `amsterdamumcdb.version1_5_0.measurement`
    WHERE (provider_id IS NULL OR provider_id >= 0)
      AND measurement_concept_id IN (3023166, 3026600, 3025315, 3013762)  -- body weight
      AND value_as_number BETWEEN 30 AND 250                               -- plausible kg
  ) x
    ON x.person_id = e.person_id
   AND x.dt BETWEEN DATETIME_SUB(e.visit_start_datetime, INTERVAL 7 DAY)
                AND COALESCE(e.visit_end_datetime, e.end_dt)
)
WHERE rn = 1;

CREATE TEMP TABLE ht AS
SELECT episode_id, height_cm FROM (
  SELECT e.episode_id, x.value_as_number AS height_cm,
         ROW_NUMBER() OVER (
           PARTITION BY e.episode_id
           ORDER BY IF(x.dt <= e.first_pred_dt, 0, 1),
                    ABS(DATETIME_DIFF(x.dt, e.visit_start_datetime, MINUTE))
         ) AS rn
  FROM episode_info e
  JOIN (
    SELECT person_id, value_as_number,
           COALESCE(CAST(measurement_datetime AS DATETIME), CAST(measurement_date AS DATETIME)) AS dt
    FROM `amsterdamumcdb.version1_5_0.measurement`
    WHERE (provider_id IS NULL OR provider_id >= 0)
      AND measurement_concept_id IN (3019171, 3035463, 3036277, 3023540)  -- body height
      AND value_as_number BETWEEN 120 AND 220                              -- plausible cm
  ) x
    ON x.person_id = e.person_id
   AND x.dt BETWEEN DATETIME_SUB(e.visit_start_datetime, INTERVAL 7 DAY)
                AND COALESCE(e.visit_end_datetime, e.end_dt)
)
WHERE rn = 1;

CREATE TEMP TABLE static AS
SELECT e.episode_id,
       e.visit_start_datetime AS adm_start,
       EXTRACT(YEAR FROM e.visit_start_datetime) - pe.year_of_birth AS age,
       pe.gender_concept_id = 8507 AS is_male,
       CASE
         WHEN v.admitted_from_source_value IS NULL THEN 'unknown'
         WHEN REGEXP_CONTAINS(v.admitted_from_source_value, r'ander ziekenhuis') THEN 'other_hospital'
         WHEN REGEXP_CONTAINS(v.admitted_from_source_value, r'^Eerste Hulp') THEN 'emergency'
         WHEN REGEXP_CONTAINS(v.admitted_from_source_value, r'^(Verpleegafdeling|Andere locatie)') THEN 'ward'
         WHEN REGEXP_CONTAINS(v.admitted_from_source_value, r'^(CCU/IC|Special/Medium|Recovery)') THEN 'icu_ccu_recovery'
         ELSE 'other'
       END AS admitted_from,
       -- surgical admission: APACHE II main group first, then the diagnosis prefix; NULL = unknown
       CASE WHEN STARTS_WITH(ap.apache_ii_group, 'Operatief')     THEN 1
            WHEN STARTS_WITH(ap.apache_ii_group, 'Non-Operatief') THEN 0
            WHEN dx.surgical    THEN 1
            WHEN dx.nonsurgical THEN 0 END AS adm_surgical,
       ap.apache_ii_score,
       ap.apache_iv_group AS admission_reason,   -- proxy for the reason for intubation
       w.weight_kg,
       h.height_cm,
       w.weight_kg / POW(h.height_cm / 100, 2) AS bmi,
       IFNULL(dx.dx_copd_asthma, FALSE)         AS dx_copd_asthma,
       IFNULL(dx.dx_heart_failure, FALSE)       AS dx_heart_failure,
       IFNULL(dx.dx_neuromuscular, FALSE)       AS dx_neuromuscular,
       IFNULL(dx.dx_cardiac_arrest, FALSE)      AS dx_cardiac_arrest,
       IFNULL(dx.dx_sepsis, FALSE)              AS dx_sepsis,
       IFNULL(dx.dx_pneumonia, FALSE)           AS dx_pneumonia,
       IFNULL(dx.dx_resp_failure, FALSE)        AS dx_resp_failure,
       IFNULL(dx.dx_brain_injury_stroke, FALSE) AS dx_brain_injury_stroke
FROM episode_info e
JOIN `amsterdamumcdb.version1_5_0.visit_occurrence` v ON v.visit_occurrence_id = e.visit_occurrence_id
JOIN `amsterdamumcdb.version1_5_0.person` pe ON pe.person_id = e.person_id
LEFT JOIN dx        ON dx.episode_id = e.episode_id
LEFT JOIN apache ap ON ap.episode_id = e.episode_id
LEFT JOIN wt w      ON w.episode_id = e.episode_id
LEFT JOIN ht h      ON h.episode_id = e.episode_id;

-- ---------------------------------------------------------------------
-- 6. One row per prediction time
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_features` AS
SELECT a.person_id, a.episode_id, a.pred_dt,
       a.label_2h, a.label_4h, a.label_6h, a.label_8h,
       a.hours_on_vent,
       DATETIME_DIFF(a.pred_dt, s.adm_start, MINUTE) / 60 AS hours_since_admission,
       s.* EXCEPT (episode_id, adm_start),
       n.* EXCEPT (episode_id, pred_dt),
       u.urine_output_24h, u.urine_output_ml_h,   -- NULL = nothing registered
       c.vent_mode_last, c.sputum_last, c.cough_reflex_last, c.secretion_amount_last,
       -- medication flags: no record = FALSE
       IFNULL(m.norepi_6h, FALSE)         AS norepi_6h,
       IFNULL(m.inotrope_6h, FALSE)       AS inotrope_6h,
       IFNULL(m.propofol_6h, FALSE)       AS propofol_6h,
       IFNULL(m.midazolam_6h, FALSE)      AS midazolam_6h,
       IFNULL(m.opioid_6h, FALSE)         AS opioid_6h,
       IFNULL(m.lorazepam_24h, FALSE)     AS lorazepam_24h,
       IFNULL(m.clonidine_24h, FALSE)     AS clonidine_24h,
       IFNULL(m.haloperidol_24h, FALSE)   AS haloperidol_24h,
       IFNULL(m.furosemide_24h, FALSE)    AS furosemide_24h,
       IFNULL(m.dexamethasone_24h, FALSE) AS dexamethasone_24h,
       IFNULL(m.other_steroid_24h, FALSE) AS other_steroid_24h,
       IFNULL(m.hours_since_sedation, win_h) AS hours_since_sedation,   -- capped at 24 h (as in 06)
       IFNULL(sd.sedation_days, 0)        AS sedation_days,
       -- observation flags: no record = FALSE
       IFNULL(o.productive_cough_24h, FALSE) AS productive_cough_24h,
       IFNULL(o.delirium_pos_24h, FALSE)     AS delirium_pos_24h,
       IFNULL(o.atrial_fib_24h, FALSE)       AS atrial_fib_24h,
       o.muscle_strength_min_24h,                                         -- NULL = not assessed
       IFNULL(w.suction_24h, 0)        AS suction_24h,
       IFNULL(w.saline_instill_24h, 0) AS saline_instill_24h
FROM anchors a
JOIN static s       USING (episode_id)
LEFT JOIN num_wide n USING (episode_id, pred_dt)
LEFT JOIN sum_wide u USING (episode_id, pred_dt)
LEFT JOIN cat_wide c USING (episode_id, pred_dt)
LEFT JOIN meds m     USING (episode_id, pred_dt)
LEFT JOIN sed sd     USING (episode_id, pred_dt)
LEFT JOIN obs o      USING (episode_id, pred_dt)
LEFT JOIN airway w   USING (episode_id, pred_dt);

-- ---------------------------------------------------------------------
-- Checks (run separately)
-- ---------------------------------------------------------------------
-- SELECT COUNT(*) AS n_rows, COUNT(DISTINCT person_id) AS n_patients,
--        ROUND(AVG(label_4h), 4) AS prevalence_4h,
--        COUNTIF(weight_kg IS NOT NULL) AS has_weight,
--        COUNTIF(apache_ii_score IS NOT NULL) AS has_apache,
--        COUNTIF(last_hemoglobin IS NOT NULL) AS has_hemoglobin,
--        COUNTIF(urine_output_24h IS NOT NULL) AS has_urine,
--        ROUND(AVG(sedation_days), 1) AS mean_sedation_days
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_features`;
--
-- SELECT COUNT(*) AS n_columns
-- FROM `project-71f189c0-e73d-403e-989.extubation.INFORMATION_SCHEMA.COLUMNS`
-- WHERE table_name = 'clinician_features';