-- =====================================================================
-- 12: 24 h look-back windows per prediction time (clinician model)
-- Input : extubation.clinician_cohort_multi (10), clinician_hourly_num / _cat / _sum (11)
-- Output: extubation.clinician_feat_num  prediction time x variable:
--                                        last, mean_6h, min_24h, max_24h, slope_24h, since_last
--         extubation.clinician_feat_sum  prediction time x variable: 24 h sum, mean per hour
-- Only hours strictly before the prediction time are used (hour_idx < pred_hour).
-- Cheap: only the small hourly tables are read.
-- =====================================================================

DECLARE win_h   INT64 DEFAULT 24;   -- look-back window (hours), same as 03
DECLARE short_h INT64 DEFAULT 6;    -- window for the recent mean (hours), same as 03

-- prediction times that go into training (same rows for all horizons)
CREATE TEMP TABLE anchors AS
SELECT episode_id, pred_dt,
       CAST(hours_on_vent AS INT64) AS pred_hour
FROM `project-71f189c0-e73d-403e-989.extubation.clinician_cohort_multi`
WHERE label_8h IS NOT NULL;

-- ---------------------------------------------------------------------
-- 1. Numeric variables
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_feat_num` AS
WITH windowed AS (
  SELECT a.episode_id, a.pred_dt, a.pred_hour,
         h.feature, h.hour_idx, h.mean_val, h.min_val, h.max_val, h.last_val, h.n_meas
  FROM anchors a
  JOIN `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_num` h
    ON h.episode_id = a.episode_id
   AND h.hour_idx >= a.pred_hour - win_h     -- 24 h look-back
   AND h.hour_idx <  a.pred_hour             -- never the current hour
)
SELECT episode_id, pred_dt, feature,
       ARRAY_AGG(last_val ORDER BY hour_idx DESC LIMIT 1)[OFFSET(0)] AS last_val,
       -- weighted by the number of measurements = mean of the raw measurements (as in 03)
       SAFE_DIVIDE(SUM(IF(hour_idx >= pred_hour - short_h, mean_val * n_meas, 0)),
                   SUM(IF(hour_idx >= pred_hour - short_h, n_meas, 0)))   AS mean_6h,
       MIN(min_val)                                                       AS min_24h,
       MAX(max_val)                                                       AS max_24h,
       -- change per hour; from the hourly means (03 uses the raw measurements)
       SAFE_DIVIDE(COVAR_SAMP(hour_idx, mean_val), VAR_SAMP(hour_idx))    AS slope_24h,
       ANY_VALUE(pred_hour) - MAX(hour_idx)                               AS since_last  -- age of the last value (h)
FROM windowed
GROUP BY episode_id, pred_dt, feature;

-- ---------------------------------------------------------------------
-- 2. Summed variables (urine output), same definition as 03
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `project-71f189c0-e73d-403e-989.extubation.clinician_feat_sum` AS
SELECT a.episode_id, a.pred_dt, h.feature,
       SUM(h.sum_val) AS sum_24h,
       -- mL per hour over the registered period: first registration in the window until now (at least 1 h)
       SUM(h.sum_val) / GREATEST(a.pred_hour - MIN(h.hour_idx), 1) AS per_hour
FROM anchors a
JOIN `project-71f189c0-e73d-403e-989.extubation.clinician_hourly_sum` h
  ON h.episode_id = a.episode_id
 AND h.hour_idx >= a.pred_hour - win_h
 AND h.hour_idx <  a.pred_hour
GROUP BY a.episode_id, a.pred_dt, a.pred_hour, h.feature;

-- ---------------------------------------------------------------------
-- Checks (run separately)
-- ---------------------------------------------------------------------
-- SELECT COUNT(*) AS n_rows,
--        COUNT(DISTINCT CONCAT(episode_id, CAST(pred_dt AS STRING))) AS n_prediction_times,
--        COUNT(DISTINCT feature) AS n_features
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_feat_num`;
--
-- SELECT COUNT(*) AS n_rows, ROUND(AVG(sum_24h)) AS mean_urine_24h_ml
-- FROM `project-71f189c0-e73d-403e-989.extubation.clinician_feat_sum`;