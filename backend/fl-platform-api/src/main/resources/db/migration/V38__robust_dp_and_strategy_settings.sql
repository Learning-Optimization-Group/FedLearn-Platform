-- V38: Robust central-DP run options, strategy hyperparameters, ADFedAdam tau fix,
-- and persistent DP release ledger table.

ALTER TABLE runs ADD COLUMN dp_accountant           VARCHAR(16);
ALTER TABLE runs ADD COLUMN dp_adjacency            VARCHAR(16);
ALTER TABLE runs ADD COLUMN dp_noise_multiplier     DOUBLE PRECISION;
ALTER TABLE runs ADD COLUMN dp_sampling_rate        DOUBLE PRECISION;
ALTER TABLE runs ADD COLUMN dp_allow_sampled_opt_in BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE runs ADD COLUMN strict_dp_ledger        BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE runs ADD COLUMN proximal_mu             DOUBLE PRECISION;
ALTER TABLE runs ADD COLUMN server_learning_rate    DOUBLE PRECISION;

ALTER TABLE runs ADD CONSTRAINT chk_runs_dp_accountant
    CHECK (dp_accountant IS NULL OR dp_accountant IN ('rdp', 'gdp'));

ALTER TABLE runs ADD CONSTRAINT chk_runs_dp_adjacency
    CHECK (dp_adjacency IS NULL OR dp_adjacency IN ('add_remove', 'replace_one'));

ALTER TABLE runs ADD CONSTRAINT chk_runs_dp_noise_multiplier
    CHECK (dp_noise_multiplier IS NULL OR dp_noise_multiplier > 0);

ALTER TABLE runs ADD CONSTRAINT chk_runs_dp_sampling_rate
    CHECK (dp_sampling_rate IS NULL OR (dp_sampling_rate > 0 AND dp_sampling_rate <= 1));

ALTER TABLE runs ADD CONSTRAINT chk_runs_proximal_mu
    CHECK (proximal_mu IS NULL OR proximal_mu >= 0);

ALTER TABLE runs ADD CONSTRAINT chk_runs_server_learning_rate
    CHECK (server_learning_rate IS NULL OR (server_learning_rate > 0 AND server_learning_rate <= 10));

-- Allow ADFedAdam runs to persist centered_clip_tau alongside Robust runs.
ALTER TABLE runs DROP CONSTRAINT chk_runs_robust_settings_only_for_robust;
ALTER TABLE runs ADD CONSTRAINT chk_runs_robust_settings_only_for_robust
    CHECK ((robust_method IS NULL
            AND robust_byzantine_fraction IS NULL
            AND robust_trim_ratio IS NULL
            AND (centered_clip_tau IS NULL OR strategy = 'ADFedAdam'))
           OR strategy = 'Robust');

CREATE TABLE dp_release_ledger (
    id               UUID                     PRIMARY KEY,
    run_id           UUID                     NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    server_round     INTEGER                  NOT NULL,
    accountant       VARCHAR(16)              NOT NULL,
    adjacency        VARCHAR(16)              NOT NULL,
    epsilon_spent    DOUBLE PRECISION         NOT NULL,
    delta            DOUBLE PRECISION         NOT NULL,
    noise_multiplier DOUBLE PRECISION         NOT NULL,
    clip_norm        DOUBLE PRECISION         NOT NULL,
    sampling_rate    DOUBLE PRECISION         NOT NULL DEFAULT 1.0,
    strict_ledger    BOOLEAN                  NOT NULL DEFAULT TRUE,
    released_at      TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT uq_dp_release_ledger_run_round UNIQUE (run_id, server_round),
    CONSTRAINT chk_dp_release_ledger_accountant CHECK (accountant IN ('rdp', 'gdp')),
    CONSTRAINT chk_dp_release_ledger_adjacency CHECK (adjacency IN ('add_remove', 'replace_one')),
    CONSTRAINT chk_dp_release_ledger_eps CHECK (epsilon_spent >= 0),
    CONSTRAINT chk_dp_release_ledger_delta CHECK (delta > 0 AND delta < 1),
    CONSTRAINT chk_dp_release_ledger_z CHECK (noise_multiplier >= 0),
    CONSTRAINT chk_dp_release_ledger_clip CHECK (clip_norm > 0),
    CONSTRAINT chk_dp_release_ledger_q CHECK (sampling_rate > 0 AND sampling_rate <= 1)
);

ALTER TABLE projects ADD COLUMN dp_consumed_epsilon DOUBLE PRECISION NOT NULL DEFAULT 0;

ALTER TABLE projects ADD CONSTRAINT chk_projects_dp_consumed_epsilon
    CHECK (dp_consumed_epsilon >= 0);

CREATE INDEX idx_dp_release_ledger_run_id ON dp_release_ledger(run_id);
