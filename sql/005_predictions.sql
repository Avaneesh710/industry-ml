
-- Out-of-sample predictions and their scores, written by the Python model code.

-- One row per (model, month, industry). target is NULL in the latest month, whose outcome isn't known yet.


CREATE TABLE IF NOT EXISTS results.predictions (
    model text NOT NULL,
    month date NOT NULL,
    industry text NOT NULL,
    prediction double precision NOT NULL,
    target double precision,
    PRIMARY KEY (model, month, industry)
);

CREATE TABLE IF NOT EXISTS results.model_scores (
    model text NOT NULL,
    metric text NOT NULL,
    value double precision NOT NULL,
    PRIMARY KEY (model, metric)
);