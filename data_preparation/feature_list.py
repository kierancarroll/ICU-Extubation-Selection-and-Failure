"""
Shared feature list for all models: more specifically, the XGBoost "list" run and ExpertRuleFit.

A column name selects the column itself AND all its summaries, e.g. "heart_rate" ->
heart_rate_last, heart_rate_mean_6h, heart_rate_min_24h, heart_rate_max_24h.
Importantly, columns ending in one of EXCLUDE_SUFFIXES are never used (slopes, measurement counts).
Chosen on clinical / guideline grounds before looking at model results.
"""

FEATURES = [
    # 1. demographics
    "age", "is_male", "weight_kg", "height_cm", "bmi",
    # 2. medical history & reason for ventilation
    "dx_copd_asthma", "dx_heart_failure",
    "dx_pneumonia",                 # Frutos-Vivar 2006
    "dx_neuromuscular",             # weak cough and breathing muscles
    "admission_reason",             # APACHE IV group: proxy for the reason for intubation
    "adm_surgical",
    # 3. severity, neurological & muscle status (GCS verbal left out: not assessable while intubated)
    "apache_ii_score", "gcs_eye", "gcs_motor",
    "rass", "delirium_pos_24h",     # mentation / sedation level (readiness criterion)
    "muscle_strength_min_24h",      # ICU-acquired weakness
    # 4. mechanical ventilation
    "hours_on_vent", "vent_controlled_last", "fio2_set", "peep_set", "ps_set", "vt_exp",
    "vt_per_pbw_mean_6h",           # tidal volume per kg predicted body weight
    # 5. respiratory / gas exchange
    "rr_total", "po2", "pco2", "pf_ratio_last",
    "sf_ratio_last",                # SpO2/FiO2: oxygenation without a blood gas
    # 6. SBT proxy (SBT itself not identifiable)
    "rsbi_mean_6h",
    # 7. vital signs & circulation
    "heart_rate", "map",
    "temperature",                  # readiness: T <= 38 C (MacIntyre 2001)
    "norepi_6h",                    # readiness: no / minimal vasopressors (MacIntyre 2001)
    # 8. laboratory
    "hemoglobin", "albumin", "anion_gap_last", "anion_gap_corr_last",
    # 9. airway protection & secretions (Khamiees 2001, Salam 2004)
    "cough_reflex_last", "secretion_amount_last",
    "suction_24h", "saline_instill_24h", "productive_cough_24h",
    # 10. renal (fluid balance not available)
    "urine_output_24h",
    # 11. sedation
    "propofol_6h", "midazolam_6h", "opioid_6h", "hours_since_sedation", "sedation_days",
]

EXCLUDE_SUFFIXES = ["_slope_24h", "_n_24h"]   # no slopes, no measurement counts


def select_columns(columns):
    """Return (columns that belong to FEATURES minus EXCLUDE_SUFFIXES, FEATURES names that matched no column)."""
    def matches(col, name):
        return col == name or col.startswith(name + "_")
    keep = [c for c in columns
            if any(matches(c, f) for f in FEATURES) and not any(c.endswith(s) for s in EXCLUDE_SUFFIXES)]
    missing = [f for f in FEATURES if not any(matches(c, f) for c in columns)]
    return keep, missing
