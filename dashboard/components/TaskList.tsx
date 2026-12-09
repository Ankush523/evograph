"use client";

import type { TaskRow } from "@/lib/api";

type Props = {
  tasks: TaskRow[];
  selectedTaskId: string | null;
  onSelect: (taskId: string) => void;
  onRun: (taskId: string) => void;
  busy?: boolean;
};

function splitClass(split: string) {
  if (split === "train") return "split-tag split-tag--train";
  if (split === "val") return "split-tag split-tag--val";
  return "split-tag split-tag--test";
}

export function TaskList({ tasks, selectedTaskId, onSelect, onRun, busy }: Props) {
  return (
    <section className="panel panel--tasks" aria-labelledby="tasks-heading">
      <div className="panel-header--split">
        <div className="panel-header-main">
          <h2 id="tasks-heading" className="panel-title">
            Tasks
          </h2>
          <p className="panel-subtitle">
            {tasks.length > 0
              ? "Click a row to run. Test split for classroom demo."
              : "Waiting for task list from API…"}
          </p>
        </div>
        <div className="panel-header-actions">
          <span className="badge badge--version">{tasks.length} loaded</span>
        </div>
      </div>
      <ul className="task-list" role="list">
        {tasks.map((t) => {
          const active = selectedTaskId === t.id;
          return (
            <li key={t.id}>
              <button
                type="button"
                className={`task-card${active ? " task-card--active" : ""}`}
                disabled={busy}
                onClick={() => {
                  onSelect(t.id);
                  onRun(t.id);
                }}
              >
                <div className="task-card__row">
                  <span className={splitClass(t.split)}>{t.split}</span>
                  <span className="task-card__id mono">{t.id}</span>
                  <span className="task-card__cta" aria-hidden>
                    Run
                  </span>
                </div>
                <p className="task-card__prompt">{t.prompt}</p>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}