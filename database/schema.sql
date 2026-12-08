-- EvoGraph + DBMS foundation (SQLite)
-- Based on teammates' Part 2 ER model, extended for live solve / evolve / enforce.

PRAGMA foreign_keys = ON;

-- Acme support desk tasks (string keys from env/fixtures/tasks.json)
CREATE TABLE IF NOT EXISTS acme_task (
    task_key TEXT PRIMARY KEY,
    split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    prompt TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT 'support',
    goal_json TEXT,
    created_at TEXT NOT NULL
);

-- Procedure catalog (stable ids map to graph nodes / tools)
CREATE TABLE IF NOT EXISTS procedure_catalog (
    procedure_key TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('tool', 'reason', 'status')),
    label TEXT NOT NULL,
    tool_name TEXT
);

-- Immutable graph versions (procedural memory snapshots)
CREATE TABLE IF NOT EXISTS graph_version (
    version INTEGER PRIMARY KEY,
    parent INTEGER,
    status TEXT NOT NULL CHECK (
        status IN ('candidate', 'committed', 'rejected', 'invalid')
    ),
    val_score REAL,
    test_score REAL,
    train_score REAL,
    edits_json TEXT NOT NULL DEFAULT '[]',
    reason TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    node_count INTEGER,
    edge_count INTEGER,
    created_at TEXT NOT NULL,
    committed_at TEXT
);

CREATE TABLE IF NOT EXISTS graph_live (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    version INTEGER NOT NULL REFERENCES graph_version(version)
);

CREATE TABLE IF NOT EXISTS graph_node (
    version INTEGER NOT NULL,
    node_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    tool_name TEXT,
    embedding_json TEXT,
    PRIMARY KEY (version, node_id),
    FOREIGN KEY (version) REFERENCES graph_version(version) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS graph_edge (
    version INTEGER NOT NULL,
    edge_id TEXT NOT NULL,
    from_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    to_id TEXT NOT NULL,
    condition_text TEXT NOT NULL DEFAULT '',
    guidance TEXT NOT NULL DEFAULT '',
    pitfalls TEXT NOT NULL DEFAULT '',
    enforced INTEGER NOT NULL DEFAULT 0 CHECK (enforced IN (0, 1)),
    embedding_json TEXT,
    PRIMARY KEY (version, edge_id),
    FOREIGN KEY (version) REFERENCES graph_version(version) ON DELETE CASCADE
);

-- Allowed transitions mirror (per graph version) — teammates' Transition concept
CREATE TABLE IF NOT EXISTS transition (
    transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    graph_version INTEGER NOT NULL,
    source_procedure_key TEXT NOT NULL,
    target_procedure_key TEXT NOT NULL,
    relation TEXT,
    condition_text TEXT,
    enforced INTEGER NOT NULL DEFAULT 0 CHECK (enforced IN (0, 1)),
    UNIQUE (graph_version, source_procedure_key, target_procedure_key),
    FOREIGN KEY (graph_version) REFERENCES graph_version(version) ON DELETE CASCADE
);

-- Solve runs (maps to legacy Trace documents + teammates Execution)
CREATE TABLE IF NOT EXISTS execution (
    execution_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_key TEXT NOT NULL REFERENCES acme_task(task_key),
    graph_version INTEGER NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    evolve_round INTEGER NOT NULL DEFAULT 0,
    score REAL NOT NULL,
    steps INTEGER NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    guidance_cache_hits INTEGER NOT NULL DEFAULT 0,
    enforced_blocks INTEGER NOT NULL DEFAULT 0,
    outcome TEXT NOT NULL CHECK (
        outcome IN ('success', 'failed_goal', 'policy_violation')
    ),
    success INTEGER NOT NULL CHECK (success IN (0, 1)),
    messages_json TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS execution_step (
    execution_id INTEGER NOT NULL REFERENCES execution(execution_id) ON DELETE CASCADE,
    step_number INTEGER NOT NULL CHECK (step_number >= 1),
    procedure_key TEXT NOT NULL,
    tool_name TEXT,
    args_json TEXT,
    observation TEXT,
    ok INTEGER NOT NULL CHECK (ok IN (0, 1)),
    harness_block INTEGER NOT NULL DEFAULT 0 CHECK (harness_block IN (0, 1)),
    node_id TEXT,
    duration_ms INTEGER,
    PRIMARY KEY (execution_id, step_number)
);

CREATE TABLE IF NOT EXISTS enforcer_decision (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    execution_id INTEGER NOT NULL REFERENCES execution(execution_id) ON DELETE CASCADE,
    step_number INTEGER NOT NULL,
    from_node TEXT,
    attempted_tool TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evolve_round (
    round_id INTEGER PRIMARY KEY AUTOINCREMENT,
    round_number INTEGER NOT NULL,
    parent_version INTEGER NOT NULL,
    candidate_version INTEGER,
    status TEXT NOT NULL CHECK (status IN ('committed', 'rejected', 'invalid')),
    val_score REAL,
    test_score REAL,
    train_score REAL,
    rationale TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rejected_edit (
    rejected_id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_version INTEGER NOT NULL,
    proposed_version INTEGER NOT NULL,
    edits_json TEXT NOT NULL DEFAULT '[]',
    val_score_before REAL NOT NULL,
    val_score_after REAL NOT NULL,
    train_context_excerpt TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS guidance_cache (
    graph_version INTEGER NOT NULL,
    node_id TEXT NOT NULL,
    query_hash TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (graph_version, node_id, query_hash)
);

CREATE INDEX IF NOT EXISTS idx_execution_task ON execution(task_key);
CREATE INDEX IF NOT EXISTS idx_execution_version ON execution(graph_version);
CREATE INDEX IF NOT EXISTS idx_execution_split ON execution(split);
CREATE INDEX IF NOT EXISTS idx_execution_round ON execution(evolve_round);
CREATE INDEX IF NOT EXISTS idx_step_execution ON execution_step(execution_id);
CREATE INDEX IF NOT EXISTS idx_step_procedure ON execution_step(procedure_key);
CREATE INDEX IF NOT EXISTS idx_enforcer_execution ON enforcer_decision(execution_id);
CREATE INDEX IF NOT EXISTS idx_graph_node_version ON graph_node(version);
CREATE INDEX IF NOT EXISTS idx_graph_edge_version ON graph_edge(version);
CREATE INDEX IF NOT EXISTS idx_transition_version ON transition(graph_version);