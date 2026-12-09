"use client";

import { Component, type ErrorInfo, type ReactNode } from "react";

type Props = { children: ReactNode };

type State = { error: Error | null };

export class DashboardErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Dashboard render error", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="panel error-boundary-shell">
          <h1 className="panel-title">Dashboard error</h1>
          <p className="muted">
            Something broke in the UI layer. The API may still be running — try retry or reload.
          </p>
          <pre className="pre-json">{this.state.error.message}</pre>
          <div className="error-boundary-actions">
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => this.setState({ error: null })}
            >
              Try again
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}