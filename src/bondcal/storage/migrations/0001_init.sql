CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);

CREATE TABLE model_versions (
  id TEXT PRIMARY KEY,                -- first 12 chars of artifact sha256
  created_at TEXT NOT NULL,
  artifact_path TEXT NOT NULL,
  artifact_sha256 TEXT NOT NULL UNIQUE,
  data_fingerprint TEXT NOT NULL,     -- sha256 of training data + config
  train_rows INTEGER NOT NULL CHECK (train_rows > 0),
  config_json TEXT NOT NULL,
  metrics_json TEXT NOT NULL,
  is_active INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0,1))
);
CREATE UNIQUE INDEX one_active_model ON model_versions(is_active) WHERE is_active = 1;

CREATE TABLE price_requests (
  id TEXT PRIMARY KEY,                -- uuid4 = request_id
  created_at TEXT NOT NULL,
  model_version TEXT NOT NULL REFERENCES model_versions(id),
  bond_id TEXT,
  tier TEXT NOT NULL CHECK (tier IN ('T0','T1','T2','T3')),
  point_price REAL,
  lower_80 REAL, upper_80 REAL, lower_95 REAL, upper_95 REAL,
  ood INTEGER NOT NULL CHECK (ood IN (0,1)),
  abstained INTEGER NOT NULL CHECK (abstained IN (0,1)),
  latency_ms REAL NOT NULL,
  input_json TEXT NOT NULL,
  CHECK (abstained = 1 OR (lower_95 <= lower_80 AND lower_80 <= point_price
         AND point_price <= upper_80 AND upper_80 <= upper_95))
);
CREATE INDEX ix_req_bond_time ON price_requests(bond_id, created_at);
CREATE INDEX ix_req_model ON price_requests(model_version);

CREATE TABLE observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  request_id TEXT NOT NULL UNIQUE REFERENCES price_requests(id),
  observed_at TEXT NOT NULL,
  realized_price REAL NOT NULL CHECK (realized_price > 0),
  covered_80 INTEGER NOT NULL CHECK (covered_80 IN (0,1)),
  covered_95 INTEGER NOT NULL CHECK (covered_95 IN (0,1)),
  abs_error REAL NOT NULL
);

CREATE TABLE calibration_state (
  model_version TEXT NOT NULL REFERENCES model_versions(id),
  tier TEXT NOT NULL, level REAL NOT NULL,
  alpha_t REAL NOT NULL CHECK (alpha_t > 0 AND alpha_t < 1),
  n_updates INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (model_version, tier, level)
);
