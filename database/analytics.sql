-- Six aggregate analytics (adapted from teammates queries.sql for EvoGraph executions)

-- path-length
WITH lengths AS (
    SELECT e.execution_id, e.graph_version, e.success, COUNT(s.step_number) AS step_count
    FROM execution AS e
    LEFT JOIN execution_step AS s ON s.execution_id = e.execution_id
    GROUP BY e.execution_id, e.graph_version, e.success
)
SELECT
    graph_version,
    CASE WHEN success = 1 THEN 'success' ELSE 'failure' END AS outcome,
    COUNT(*) AS executions,
    ROUND(AVG(step_count), 2) AS avg_steps,
    MIN(step_count) AS min_steps,
    MAX(step_count) AS max_steps
FROM lengths
GROUP BY graph_version, success
ORDER BY graph_version, success DESC;

-- procedures
SELECT
    e.graph_version,
    CASE WHEN e.success = 1 THEN 'success' ELSE 'failure' END AS outcome,
    s.procedure_key AS procedure_name,
    COUNT(*) AS occurrences,
    COUNT(DISTINCT e.execution_id) AS runs_containing_procedure
FROM execution_step AS s
JOIN execution AS e ON e.execution_id = s.execution_id
GROUP BY e.graph_version, e.success, s.procedure_key
ORDER BY e.graph_version, e.success DESC, occurrences DESC;

-- transitions
SELECT
    e.graph_version,
    CASE WHEN e.success = 1 THEN 'success' ELSE 'failure' END AS outcome,
    s1.procedure_key AS from_procedure,
    s2.procedure_key AS to_procedure,
    COUNT(*) AS times_taken
FROM execution_step AS s1
JOIN execution_step AS s2
    ON s2.execution_id = s1.execution_id AND s2.step_number = s1.step_number + 1
JOIN execution AS e ON e.execution_id = s1.execution_id
GROUP BY e.graph_version, e.success, s1.procedure_key, s2.procedure_key
ORDER BY e.graph_version, e.success DESC, times_taken DESC;

-- failures
WITH last_steps AS (
    SELECT execution_id, MAX(step_number) AS final_step
    FROM execution_step
    GROUP BY execution_id
)
SELECT
    e.graph_version,
    s.procedure_key AS stopping_procedure,
    COUNT(*) AS failed_runs
FROM execution AS e
JOIN last_steps AS last ON last.execution_id = e.execution_id
JOIN execution_step AS s
    ON s.execution_id = last.execution_id AND s.step_number = last.final_step
WHERE e.success = 0
GROUP BY e.graph_version, s.procedure_key
ORDER BY e.graph_version, failed_runs DESC;

-- task-types
SELECT
    e.graph_version,
    t.split AS task_type,
    COUNT(*) AS total_attempts,
    ROUND(100.0 * AVG(e.success), 1) AS success_percent
FROM execution AS e
JOIN acme_task AS t ON t.task_key = e.task_key
GROUP BY e.graph_version, t.split
ORDER BY e.graph_version, t.split;

-- blocks
SELECT
    e.graph_version,
    ed.attempted_tool,
    COUNT(*) AS block_count
FROM enforcer_decision AS ed
JOIN execution AS e ON e.execution_id = ed.execution_id
GROUP BY e.graph_version, ed.attempted_tool
ORDER BY e.graph_version, block_count DESC;

-- evolution
SELECT
    version,
    parent,
    status,
    val_score,
    test_score,
    train_score,
    notes
FROM graph_version
ORDER BY version;