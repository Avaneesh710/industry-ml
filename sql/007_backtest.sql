-- Results of turning each model's predictions into a monthly long-short portfolio.

-- One row per strategy and HOLDING month (the month after the prediction).
-- gross: return before costs; turnover: amount traded at the start of the
-- month, per $1 in each leg; net: gross minus costs at the headline level.
CREATE TABLE IF NOT EXISTS results.portfolio_returns (
    model text NOT NULL,
    month date NOT NULL CHECK (extract(day FROM month) = 1),
    gross double precision NOT NULL,
    -- At most 4 (both legs replaced completely). The 1e-9 allows for rounding:
    -- adding up 20 weights in floating point can give 4.000000000000001.
    turnover double precision NOT NULL CHECK (turnover >= 0 AND turnover <= 4 + 1e-9),
    net double precision NOT NULL,
    PRIMARY KEY (model, month)
);

-- Summary statistics in long format: one row per strategy and statistic.
CREATE TABLE IF NOT EXISTS results.backtest_summary (
    model text NOT NULL,
    metric text NOT NULL,
    value double precision NOT NULL,
    PRIMARY KEY (model, metric)
);

-- Regressions of each strategy's monthly return on factor returns.
-- term is 'alpha' (yearly), a factor name (loading), or 'r2'.
CREATE TABLE IF NOT EXISTS results.factor_attribution (
    model text NOT NULL,
    factor_set text NOT NULL,
    term text NOT NULL,
    estimate double precision NOT NULL,
    t_nw double precision,  -- NULL for r2, which has no t-statistic
    PRIMARY KEY (model, factor_set, term)
);