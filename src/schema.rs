//! Full DDL copied from Python `schema.py` (byte-compatible tables/indexes),
//! plus additive migrations run after DDL (mirroring Store._ensure_columns).

pub const DDL: &str = r#"
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS items (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
  structured TEXT, source_type TEXT NOT NULL,
  authority TEXT NOT NULL DEFAULT 'unknown', provenance TEXT,
  tainted INTEGER NOT NULL DEFAULT 0, source_ref TEXT,
  source_trust REAL NOT NULL, tier TEXT NOT NULL, importance REAL NOT NULL,
  importance_llm REAL, confidence REAL NOT NULL, created_at REAL NOT NULL,
  last_access REAL NOT NULL, access_count INTEGER NOT NULL DEFAULT 0,
  decay_rate REAL NOT NULL, negative INTEGER NOT NULL DEFAULT 0,
  hash TEXT NOT NULL, archived_at REAL, compiled_at REAL,
  split TEXT NOT NULL DEFAULT 'dev',
  valid_from REAL, valid_to REAL, depth TEXT, slot TEXT,
  polarity INTEGER NOT NULL DEFAULT 0, scope TEXT NOT NULL DEFAULT 'default',
  support INTEGER NOT NULL DEFAULT 0, version INTEGER NOT NULL DEFAULT 0,
  node_type TEXT NOT NULL DEFAULT 'concept',
  memory_type TEXT NOT NULL DEFAULT 'normal',
  protected INTEGER NOT NULL DEFAULT 0,
  network TEXT NOT NULL DEFAULT 'semantic',
  memory_tier TEXT NOT NULL DEFAULT 'long_term',
  schema_unit INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS refs (
  from_id TEXT NOT NULL, to_id TEXT NOT NULL, relation TEXT NOT NULL,
  weight REAL DEFAULT 0.02, valid_from REAL, valid_to REAL,
  PRIMARY KEY (from_id, to_id, relation));
CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY, start_ts REAL NOT NULL, end_ts REAL);
CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY, episode_id TEXT NOT NULL,
  start_ts REAL NOT NULL, end_ts REAL NOT NULL, summary TEXT,
  importance REAL NOT NULL DEFAULT 0.5,
  source_trust REAL NOT NULL DEFAULT 0.5,
  decay_rate REAL NOT NULL DEFAULT 0.001,
  last_access REAL, access_count INTEGER NOT NULL DEFAULT 0,
  tier TEXT NOT NULL DEFAULT 'long',
  parents TEXT, tainted INTEGER NOT NULL DEFAULT 0,
  authority TEXT NOT NULL DEFAULT 'unknown',
  provenance TEXT, raw TEXT,
  valid_from REAL, valid_to REAL,
  scope TEXT NOT NULL DEFAULT 'default',
  support INTEGER NOT NULL DEFAULT 0,
  node_type TEXT NOT NULL DEFAULT 'concept',
  memory_type TEXT NOT NULL DEFAULT 'normal',
  network TEXT NOT NULL DEFAULT 'semantic',
  memory_tier TEXT NOT NULL DEFAULT 'long_term',
  content_bg TEXT);
CREATE TABLE IF NOT EXISTS tombstones (
  id TEXT PRIMARY KEY, item_id TEXT NOT NULL, content_hash TEXT,
  ts REAL NOT NULL, reason TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS item_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL,
  version INTEGER NOT NULL, content TEXT, content_hash TEXT,
  ts REAL NOT NULL, op TEXT, parents TEXT);
CREATE INDEX IF NOT EXISTS ix_versions_item ON item_versions(item_id);
CREATE TABLE IF NOT EXISTS task_traces (
  trace_id TEXT PRIMARY KEY, ts REAL NOT NULL, session TEXT,
  generation INTEGER NOT NULL DEFAULT 0, harness_version TEXT,
  snapshot_id TEXT, query TEXT, retrieved_ids TEXT, answer TEXT, gold TEXT,
  outcome INTEGER, tokens INTEGER,
  split TEXT NOT NULL DEFAULT 'dev', relation_type TEXT, source TEXT,
  parent_trace TEXT, detail TEXT, steps TEXT, failure_component TEXT);
CREATE INDEX IF NOT EXISTS ix_traces_ts ON task_traces(ts);
CREATE INDEX IF NOT EXISTS ix_traces_split ON task_traces(split);
CREATE INDEX IF NOT EXISTS ix_traces_gen ON task_traces(generation);
CREATE INDEX IF NOT EXISTS ix_traces_session ON task_traces(session);
CREATE TABLE IF NOT EXISTS provenance_chain (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
  memory_id TEXT NOT NULL, op TEXT NOT NULL, actor TEXT,
  content_hash TEXT, prev_hash TEXT NOT NULL, current_hash TEXT NOT NULL,
  detail TEXT);
CREATE INDEX IF NOT EXISTS ix_chain_memory ON provenance_chain(memory_id);
CREATE TABLE IF NOT EXISTS mechanism_effects (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, name TEXT NOT NULL,
  effect REAL, pair_id TEXT,
  execution_mode TEXT NOT NULL DEFAULT 'regular', effect_status TEXT,
  outcome REAL, detail TEXT);
CREATE INDEX IF NOT EXISTS ix_effects_name ON mechanism_effects(name, ts);
CREATE INDEX IF NOT EXISTS ix_effects_pair ON mechanism_effects(pair_id);
CREATE TABLE IF NOT EXISTS recall_events (
  recall_id TEXT PRIMARY KEY, ts REAL NOT NULL, query TEXT NOT NULL,
  query_hash TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'query', scope TEXT,
  k INTEGER NOT NULL, n_hits INTEGER NOT NULL,
  selected_ids TEXT NOT NULL DEFAULT '[]', scores TEXT NOT NULL DEFAULT '[]',
  used_ids TEXT, zero_result INTEGER NOT NULL DEFAULT 0, budget_used INTEGER,
  dropped_for_budget INTEGER NOT NULL DEFAULT 0,
  skipped INTEGER NOT NULL DEFAULT 0, route_stats TEXT,
  parent_id TEXT, policy_id TEXT, later_effect REAL, effect_status TEXT,
  created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ix_recall_events_ts ON recall_events(ts);
CREATE INDEX IF NOT EXISTS ix_recall_events_mode ON recall_events(mode, ts);
CREATE TABLE IF NOT EXISTS gate_state (
  key TEXT PRIMARY KEY, value REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memory_quarantine (
  hash TEXT PRIMARY KEY, channel TEXT NOT NULL, reason TEXT NOT NULL,
  chars INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS maintenance_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
  item_id TEXT NOT NULL, decision TEXT NOT NULL,
  reasons TEXT NOT NULL DEFAULT '[]', policy TEXT,
  purged INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS belief_state (
  item_id TEXT PRIMARY KEY, topic TEXT NOT NULL, stance TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 0.5,
  support_count INTEGER NOT NULL DEFAULT 0,
  contradict_count INTEGER NOT NULL DEFAULT 0,
  source_trust REAL NOT NULL DEFAULT 0.5,
  evidence_refs TEXT NOT NULL DEFAULT '[]',
  last_confirmed REAL, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ix_belief_topic ON belief_state(topic, updated_at);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL,
  payload TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  priority INTEGER NOT NULL DEFAULT 100, run_at REAL NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  lease_until REAL, idempotency_key TEXT, last_error TEXT,
  created_at REAL NOT NULL, updated_at REAL NOT NULL,
  UNIQUE(kind, idempotency_key));
CREATE INDEX IF NOT EXISTS ix_jobs_due ON jobs(status, run_at, priority);
CREATE TABLE IF NOT EXISTS item_vectors (
  item_id TEXT NOT NULL, model_id TEXT NOT NULL, dim INTEGER NOT NULL,
  vector BLOB NOT NULL, content_hash TEXT NOT NULL, created_at REAL NOT NULL,
  PRIMARY KEY (item_id, model_id));
CREATE INDEX IF NOT EXISTS ix_item_vectors_model ON item_vectors(model_id);
CREATE TABLE IF NOT EXISTS entities (
  id TEXT PRIMARY KEY, canonical_name TEXT NOT NULL,
  entity_type TEXT NOT NULL DEFAULT 'unknown',
  aliases TEXT NOT NULL DEFAULT '[]',
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS ux_entities_name_type
  ON entities(canonical_name, entity_type);
CREATE TABLE IF NOT EXISTS entity_mentions (
  entity_id TEXT NOT NULL, item_id TEXT NOT NULL, surface TEXT NOT NULL,
  span_start INTEGER, span_end INTEGER,
  confidence REAL NOT NULL DEFAULT 0.5, created_at REAL NOT NULL,
  PRIMARY KEY (entity_id, item_id, surface, span_start));
CREATE INDEX IF NOT EXISTS ix_mentions_item ON entity_mentions(item_id);
CREATE TABLE IF NOT EXISTS entity_relations (
  id TEXT PRIMARY KEY, from_entity TEXT NOT NULL, to_entity TEXT NOT NULL,
  relation TEXT NOT NULL, valid_from REAL, valid_to REAL,
  asserted_at REAL NOT NULL, confidence REAL NOT NULL DEFAULT 0.5,
  source_item_id TEXT, provenance TEXT,
  UNIQUE(from_entity, to_entity, relation, asserted_at));
CREATE INDEX IF NOT EXISTS ix_relations_from ON entity_relations(from_entity);
CREATE INDEX IF NOT EXISTS ix_relations_to ON entity_relations(to_entity);
CREATE TABLE IF NOT EXISTS schema_links (
  id TEXT PRIMARY KEY, from_item_id TEXT NOT NULL, to_item_id TEXT NOT NULL,
  relation TEXT NOT NULL, confidence REAL NOT NULL,
  reason TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '',
  model_id TEXT NOT NULL DEFAULT '', prompt_version TEXT NOT NULL DEFAULT '',
  source_rank INTEGER, source_score REAL,
  scope TEXT NOT NULL DEFAULT 'default', provenance TEXT,
  valid_from REAL, valid_to REAL, created_at REAL NOT NULL,
  UNIQUE(from_item_id, to_item_id, relation));
CREATE INDEX IF NOT EXISTS ix_schema_links_from
  ON schema_links(from_item_id, valid_to);
CREATE INDEX IF NOT EXISTS ix_schema_links_to
  ON schema_links(to_item_id, valid_to);
CREATE INDEX IF NOT EXISTS ix_schema_links_scope
  ON schema_links(scope, valid_to);
CREATE TABLE IF NOT EXISTS ingest_runs (
  id TEXT PRIMARY KEY, turn_hash TEXT NOT NULL, extractor TEXT NOT NULL,
  model_id TEXT NOT NULL, prompt_version TEXT NOT NULL, status TEXT NOT NULL,
  candidates INTEGER NOT NULL DEFAULT 0, written INTEGER NOT NULL DEFAULT 0,
  merged INTEGER NOT NULL DEFAULT 0, rejected INTEGER NOT NULL DEFAULT 0,
  detail TEXT, created_at REAL NOT NULL,
  UNIQUE(turn_hash, extractor, model_id, prompt_version));
CREATE TABLE IF NOT EXISTS working_state (
  session TEXT PRIMARY KEY, goal TEXT,
  step INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL DEFAULT '{}',
  updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS importance_queue (
  item_id TEXT PRIMARY KEY, importance REAL NOT NULL,
  enqueued_at REAL NOT NULL, labeled INTEGER NOT NULL DEFAULT 0,
  labeled_at REAL);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
  action TEXT NOT NULL, target TEXT, detail TEXT);
"#;
