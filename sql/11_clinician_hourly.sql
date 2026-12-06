-- =====================================================================
-- 11: hourly summaries of all measurements while ventilated (for model 1 = clinician model)
-- Input : extubation.base_cohort ( n= 5074), AmsterdamUMCdb measurement + observation
-- Output: extubation.clinician_hourly_num  episode x variable x hour: mean, min, max, last, count
--         extubation.clinician_hourly_sum  episode x variable x hour: sum (urine output)
--         extubation.clinician_hourly_cat  episode x variable x hour: last value (text)
-- hour_idx = full hours since intubation (0 = first hour)
-- vars and gcs_map are copied 1:1 from 03_failure_features.sql, so both models use the same variables and plausible ranges
-- --> script 10 has prepared the episodes, script 11 the measuremtns; both tables are not yet connected. find this in script 12
-- =====================================================================

CREATE TEMP TABLE vars AS
SELECT * FROM UNNEST(ARRAY<STRUCT<concept_id INT64, feature STRING, kind STRING, lo FLOAT64, hi FLOAT64>>[
  -- ventilator settings (how much support)
  (3024882,  'fio2_set',    'num', 0.21, 1.0),   -- fraction (% converted below)
  (3025408,  'fio2_meas',   'num', 0.21, 1.0),
  (3022875,  'peep_set',    'num', 0,    30),    -- cmH2O
  (3000461,  'ps_set',      'num', 0,    50),    -- cmH2O
  (3007469,  'rr_set',      'num', 0,    60),    -- /min
  -- ventilator measurements (the patient's own breathing)
  (3007646,  'rr_total',    'num', 1,    80),    -- /min
  (3015016,  'vt_exp',      'num', 50,   2000),  -- mL
  (42527120, 'mv_exp',      'num', 0.5,  40),    -- L/min
  (4108000,  'mv_spont',    'num', 0,    40),    -- L/min (0 = no spontaneous breathing)
  (3016078,  'p_peak',      'num', 1,    80),    -- cmH2O
  (42527086, 'p_mean',      'num', 1,    50),    -- cmH2O
  (21490582, 'compliance',  'num', 1,    500),   -- mL/cmH2O
  (3004921,  'vent_mode',   'cat', NULL, NULL),
  -- blood gas (mmHg in this database)
  (3027315,  'po2',         'num', 20,   700),
  (3013290,  'pco2',        'num', 10,   150),
  (3010421,  'ph',          'num', 6.5,  8.0),
  (3006576,  'hco3',        'num', 2,    60),
  (3012501,  'base_excess', 'num', -40,  40),
  (3047181,  'lactate',     'num', 0.1,  30),
  -- monitoring
  (40762499, 'spo2',        'num', 50,   100),
  (3035357,  'etco2',       'num', 5,    150),   -- mmHg
  -- several concepts can share one feature name; they are combined
  (21490872, 'heart_rate',  'num', 20,   250),   -- heart rate beat-to-beat by EKG
  (3027018,  'heart_rate',  'num', 20,   250),   -- heart rate (other source)
  (21490852, 'map',         'num', 20,   200),   -- invasive mean blood pressure
  (21492241, 'map',         'num', 20,   200),   -- non-invasive mean blood pressure
  (21490586, 'temperature', 'num', 25,   45),    -- blood
  (21490588, 'temperature', 'num', 25,   45),    -- esophageal
  (21490870, 'temperature', 'num', 25,   45),    -- bladder
  (3022060,  'temperature', 'num', 25,   45),    -- rectal
  (3025163,  'temperature', 'num', 25,   45),    -- tympanic
  (3025085,  'temperature', 'num', 25,   45),    -- axillary
  (4189949,  'temperature', 'num', 25,   45),    -- groin
  (3006322,  'temperature', 'num', 25,   45),    -- oral
  -- (skin/extremity temperature left out: peripheral, not core temperature)
  -- neuro / sedation (GCS text -> score via gcs_map below)
  (3016335,  'gcs_eye',     'num', 1,    4),
  (3008223,  'gcs_motor',   'num', 1,    6),
  (3009094,  'gcs_verbal',  'num', 1,    5),     -- "Intubated" = not assessable -> missing
  (36684829, 'rass',        'num', -5,   4),
  (4105091,  'ramsay',      'num', 1,    6),
  -- airway
  (4080582,  'sputum',      'cat', NULL, NULL),
  -- labs (Dutch SI units: mmol/L, umol/L, g/L); blood-gas and serum values combined
  (40762351, 'hemoglobin',  'num', 1.5,  15),    -- mmol/L (normal ~7.5-10)
  (3010813,  'wbc',         'num', 0.1,  200),   -- 10^9/L
  (3020564,  'creatinine',  'num', 10,   2000),  -- umol/L
  (3000285,  'sodium',      'num', 100,  190),   -- mmol/L, blood (gas)
  (3019550,  'sodium',      'num', 100,  190),   -- mmol/L, serum/plasma
  (3005456,  'potassium',   'num', 1.5,  10),    -- mmol/L, blood (gas)
  (3023103,  'potassium',   'num', 1.5,  10),    -- mmol/L, serum/plasma
  (3018572,  'chloride',    'num', 60,   150),   -- mmol/L, blood (gas)
  (3014576,  'chloride',    'num', 60,   150),   -- mmol/L, serum/plasma
  (3024561,  'albumin',     'num', 5,    60),    -- g/L
  (3039000,  'anion_gap',   'num', -10,  50),    -- mmol/L, measured
  -- urine output: summed over 24 h (kind 'sum'), not last/mean
  (3014315,  'urine_output', 'sum', 0,   3000),  -- mL per registration
  (3007123,  'urine_output', 'sum', 0,   3000),  -- post void
  (3016267,  'urine_output', 'sum', 0,   3000),  -- in-and-out catheter
  (21491173, 'urine_output', 'sum', 0,   3000)   -- nephrostomy
  -- removed: rr_spont (3026892) and resistance (21490740), ~98% missing
]);

-- GCS is stored as text (value concept), not as a number: translate to the score
CREATE TEMP TABLE gcs_map AS
SELECT * FROM UNNEST(ARRAY<STRUCT<concept_id INT64, value_name STRING, score FLOAT64>>[
  -- eye opening (E1-E4)
  (3016335, 'Eyes open spontaneously', 4),
  (3016335, 'Opens eyes in response to verbal stimulation', 3),
  (3016335, 'Eye opening to verbal command', 3),
  (3016335, 'Opens eyes in response to painful stimulation', 2),
  (3016335, 'Eye opening to pain', 2),
  (3016335, 'No eye opening', 1),
  -- motor response (M1-M6)
  (3008223, 'Obeys commands', 6),
  (3008223, 'Localizing pain', 5),
  (3008223, 'Withdrawal from pain', 4),
  (3008223, 'Flexion to pain', 3),
  (3008223, 'Extension to pain', 2),
  (3008223, 'No motor response', 1),
  -- verbal response (V1-V5); 'Intubated' is deliberately not mapped
  (3009094, 'Oriented', 5),
  (3009094, 'Confused', 4),
  (3009094, 'Inappropriate words', 3),
  (3009094, 'Incomprehensible sounds', 2),
  (3009094, 'No verbal response (>2 yrs); no vocal response (<=2 yrs)', 1)
]);

-- ---------------------------------------------------------------------
-- 1. All measurements of these variables between intubation and end of the episode
-- clean formats, value ranges, etc.
-- output: 1 row per single measurement with episode, measurement-variable-name, hour, clean value/text
-- ---------------------------------------------------------------------
CREATE TEMP TABLE m AS
SELECT DISTINCT                                    -- drops duplicate rows (same time and value)
  episode_id, feature, kind, dt, hour_idx,
  IF(num BETWEEN lo AND hi, num, NULL) AS num,     -- implausible values -> missing
  txt
FROM (
  SELECT episode_id, feature, kind, lo, hi, dt, hour_idx, txt,
         IF(feature LIKE 'fio2%' AND num > 1, num / 100, num) AS num   -- FiO2 in % -> fraction
  FROM (
    SELECT b.episode_id, v.feature, v.kind, v.lo, v.hi,
           CAST(x.measurement_datetime AS DATETIME) AS dt,
           -- full hours since intubation
           CAST(FLOOR(DATETIME_DIFF(CAST(x.measurement_datetime AS DATETIME), b.start_dt, MINUTE) / 60) AS INT64) AS hour_idx,
           -- numeric value; for scores stored as text (e.g. "4 Spontaan") take the leading number
           COALESCE(x.value_as_number,
                    g.score,                                  -- GCS text -> score
                    SAFE_CAST(REGEXP_EXTRACT(x.value_source_value, r'^\s*(-?\d+(?:\.\d+)?)') AS FLOAT64)) AS num,
           COALESCE(c.concept_name, x.value_source_value) AS txt
    FROM `project-71f189c0-e73d-403e-989.extubation.base_cohort` b
    -- filter measurement for our patients only
    JOIN `amsterdamumcdb.version1_5_0.measurement` x
      ON x.person_id = b.person_id
     AND CAST(x.measurement_datetime AS DATETIME) >= b.start_dt
     AND CAST(x.measurement_datetime AS DATETIME) <  b.end_dt
    -- filter measurements x patients for our variables only
    JOIN vars v ON v.concept_id = x.measurement_concept_id
    LEFT JOIN `amsterdamumcdb.version1_5_0.concept` c ON c.concept_id = x.value_as_concept_id
    LEFT JOIN gcs_map g ON g.concept_id = x.measurement_concept_id AND g.value_name = c.concept_name
    WHERE x.provider_id >= 0                       -- required partition filter
      -- NICE GCS describes the state at admission, not the current state (same as 03)
      AND NOT (v.feature LIKE 'gcs%' AND IFNULL(x.measurement_source_value, '') LIKE '%NICE%')
  )
);

-- ---------------------------------------------------------------------
-- 2. Numeric variables: summaries per hour
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_num` AS
SELECT episode_id, feature, hour_idx,
       AVG(num)                                           AS mean_val,
       MIN(num)                                           AS min_val,
       MAX(num)                                           AS max_val,
       ARRAY_AGG(num ORDER BY dt DESC LIMIT 1)[OFFSET(0)] AS last_val,
       COUNT(*)                                           AS n_meas   -- needed for the weighted 6 h mean in 12: example: Hour 28 | 60 measurements | hourly mean: 80
                                                                      --                                                  Hour 29 | 1 measurement   | hourly mean: 120
                                                                      -- for the total 61 measurements mean we would receive: (80 + 120)/2 = 100
                                                                      -- correct however is (80*60 + 120*1)/61 = 80.7
                                                                      -- for this we have SUM(mean_val * n_meas) / SUM(n_meas) in script 12

FROM m
WHERE kind = 'num' AND num IS NOT NULL
GROUP BY episode_id, feature, hour_idx;

-- ---------------------------------------------------------------------
-- 3. Summed variables (urine output): total per hour
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_sum` AS
SELECT episode_id, feature, hour_idx,
       SUM(num) AS sum_val
FROM m
WHERE kind = 'sum' AND num IS NOT NULL
GROUP BY episode_id, feature, hour_idx;

-- ---------------------------------------------------------------------
-- 4. Categorical variables: last value per hour
--    vent_mode and sputum from measurement, cough reflex and secretion amount from
--    observation (selected by source name, same as 03)
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_cat` AS
SELECT episode_id, feature, hour_idx,
       ARRAY_AGG(txt ORDER BY dt DESC LIMIT 1)[OFFSET(0)] AS last_val
FROM (
  SELECT episode_id, feature, hour_idx, dt, txt
  FROM m
  WHERE kind = 'cat' AND txt IS NOT NULL

  UNION ALL

  SELECT b.episode_id,
         CASE o.observation_source_value
           WHEN 'Hoeveelheid Sputum' THEN 'secretion_amount'
           WHEN 'Hoestprikkel'       THEN 'cough_reflex'
         END AS feature,
         CAST(FLOOR(DATETIME_DIFF(CAST(o.observation_datetime AS DATETIME), b.start_dt, MINUTE) / 60) AS INT64) AS hour_idx,
         CAST(o.observation_datetime AS DATETIME) AS dt,
         TRIM(o.value_source_value) AS txt
  FROM `project-71f189c0-e73d-403e-989.extubation.base_cohort` b
  JOIN `amsterdamumcdb.version1_5_0.observation` o
    ON o.person_id = b.person_id
   AND CAST(o.observation_datetime AS DATETIME) >= b.start_dt
   AND CAST(o.observation_datetime AS DATETIME) <  b.end_dt
  WHERE o.provider_id >= 0
    AND o.observation_source_value IN ('Hoeveelheid Sputum', 'Hoestprikkel')
    AND o.value_source_value IS NOT NULL
)
GROUP BY episode_id, feature, hour_idx;

-- ---------------------------------------------------------------------
-- Checks (run separately)
-- ---------------------------------------------------------------------

-- SELECT COUNT(*) AS n_rows, COUNT(DISTINCT episode_id) AS n_episodes,
--        COUNT(DISTINCT feature) AS n_features, MAX(hour_idx) AS max_hour
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_num`
-- --> Row	n_rows	  n_episodes	n_features	max_hour
--      1	  13996763	5074	      36	        2178		


-- SELECT 'sum' AS tbl, feature, COUNT(DISTINCT episode_id) AS n_episodes
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_sum` GROUP BY feature
-- UNION ALL
-- SELECT 'cat', feature, COUNT(DISTINCT episode_id)
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_cat` GROUP BY feature
-- --> Row	tbl	feature	n_episodes
--      1	  cat	cough_reflex	4720
--      2	  cat	sputum	4238
--      3	  cat	secretion_amount	4748
--      4	  cat	vent_mode	5069
--      5	  sum	urine_output	5061	