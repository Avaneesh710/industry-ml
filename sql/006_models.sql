-- How each ML model was tuned and what it relied on
-- One row per (model, test_yr, candidate setting)
-- val_ic is avg IC on 5 validation yrs; chosen marks the winner

CREATE TABLE IF NOT EXISTS results.model_tuning (
    model text NOT NULL,
    test_year integer NOT NULL,
    params text NOT NULL,
    val_ic double precision NOT NULL,
    chosen boolean NOT NULL,
    PRIMARY KEY (model, test_year, params)
);

-- Permutation importance: fall in test IC when one input is scrambled, averaged over all test yrs

CREATE TABLE IF NOT EXISTS results.feature_importance (
    model text NOT NULL,
    feature text NOT NULL,
    ic_drop double precision NOT NULL,
    PRIMARY KEY (model, feature)
);


