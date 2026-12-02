
-- one row per (model, industry, coefficient), term is 'alpha' or a factor name
--  long format, like  FRED table: the CAPM has 2 coefficients and the five-factor model 6, 
--  so one row per coefficient fits every model without empty columns.
CREATE TABLE IF NOT EXISTS results.factor_loadings (
    model text NOT NULL,
    industry text NOT NULL,
    term text NOT NULL,
    estimate double precision NOT NULL,
    se double precision NOT NULL CHECK (se > 0),       -- classical standard error always positive
    se_nw double precision NOT NULL CHECK (se_nw > 0), -- Newey-West standard error
    t_nw double precision NOT NULL,                    -- estimate / se_nw
    PRIMARY KEY (model, industry, term)
);

CREATE TABLE IF NOT EXISTS results.factor_fits (
    model text NOT NULL,
    industry text NOT NULL,
    r2 double precision NOT NULL CHECK (r2 >= 0 AND r2 <= 1), -- R^2 is fraction of variance explained by model, so between 0 and 1 for regression with intercept
    n_months integer NOT NULL, -- no. of onths userd to fit model 
    nw_lags integer NOT NULL, -- Newey-West lag length used to compute se_nw and t_nw
    PRIMARY KEY (model, industry)
);

-- Eigenvalues of the 49 x 49 correlation matrix of the 49 industry returns, one row per eigenvalue, largest first

CREATE TABLE IF NOT EXISTS results.pca_spectrum (
    component integer PRIMARY KEY,
    eigenvalue double precision NOT NULL,
    explained_share double precision NOT NULL, -- fraction of variance explained by this component, so between 0 and 1
    shuffled_eigenvalue double precision NOT NULL, -- eigenvalue of the same component in a PCA of the same data with the rows shuffled, so no correlation between industries
    mp_lower double precision NOT NULL, -- lower bound of Marchenko-Pastur distribution for the same data, so no correlation between industries
    mp_upper double precision NOT NULL  -- upper bound of Marchenko-Pastur distribution for the same data, so no correlation between industries
);

CREATE TABLE IF NOT EXISTS results.pca_loadings (
    component integer NOT NULL,
    industry text NOT NULL,
    loading double precision NOT NULL,
    PRIMARY KEY (component, industry)
);
-- numbers will be written in python as a pandas dataframe to csv and then loaded into this table, so no need for a load_log table for this layer

-- CAPM summary per industry: the inputs to the security market line.
-- Views are rebuilt on every run. This one reads the raw tables, not features.industry_returns: 003 drops and recreates that view
-- on every run, which Postgres refuses to do while another view depends on it.

DROP VIEW IF EXISTS results.capm_summary;
CREATE VIEW results.capm_summary AS
WITH averages AS (
    SELECT m.industry, avg(m.ret_vw - f.rf) AS avg_excess
    FROM raw.industry_monthly  AS m
    JOIN raw.ff5_factors AS f  USING (month)
    WHERE m.month >= DATE '1969-07-01' AND m.ret_vw IS NOT NULL
    GROUP BY m.industry
)
SELECT
    l.industry,
    max(l.estimate) FILTER (WHERE l.term = 'mkt_rf') AS beta,
    max(l.estimate) FILTER (WHERE l.term = 'alpha') AS alpha,
    max(l.t_nw)     FILTER (WHERE l.term = 'alpha') AS alpha_t_nw,
    a.avg_excess
FROM results.factor_loadings AS l
JOIN averages AS a USING (industry)
WHERE l.model = 'capm'
GROUP BY l.industry, a.avg_excess;

-- The view gathers each industry's CAPM beta, alpha and average excess return into one row, ready to plot.
-- max(…) FILTER (WHERE term = 'mkt_rf') is the long-to-wide pivot from macro view