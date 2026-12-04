import { useEffect, useId, useMemo, useState } from "react";
import { Brain, Code2, MessageSquare, RefreshCw, Search, Trash2, Wrench, Zap } from "lucide-react";
import { api, type RequestLogDetail, type RequestLogSummary } from "../api";
import { ModalDialog } from "./ModalDialog";

function formatTime(ts: number): string {
  return new Date(ts * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function safeParseJson(raw: string | null): unknown {
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function prettyJson(raw: string | null): string {
  if (!raw) return "—";
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
}

interface ParsedTurn {
  role: string;
  text: string;
  thinking?: string;
  toolCalls?: Array<{ id?: string; name: string; arguments: string }>;
}

function extractRequestTurns(reqObj: unknown): ParsedTurn[] {
  if (!reqObj || typeof reqObj !== "object") return [];
  const obj = reqObj as Record<string, unknown>;
  const turns: ParsedTurn[] = [];

  if (obj.system) {
    const sysText =
      typeof obj.system === "string"
        ? obj.system
        : Array.isArray(obj.system)
          ? obj.system
              .map((b) =>
                typeof b === "object" && b && "text" in b ? String((b as { text: unknown }).text) : ""
              )
              .filter(Boolean)
              .join("\n")
          : String(obj.system);
    if (sysText) turns.push({ role: "system", text: sysText });
  }

  const msgs = Array.isArray(obj.messages)
    ? obj.messages
    : Array.isArray(obj.input)
      ? obj.input
      : typeof obj.input === "string"
        ? [{ role: "user", content: obj.input }]
        : [];

  for (const m of msgs) {
    if (!m || typeof m !== "object") continue;
    const rec = m as Record<string, unknown>;
    const role = String(rec.role || "user");
    const content = rec.content;
    let text = "";
    const toolCalls: Array<{ id?: string; name: string; arguments: string }> = [];

    if (typeof content === "string") {
      text = content;
    } else if (Array.isArray(content)) {
      const parts: string[] = [];
      for (const block of content) {
        if (!block || typeof block !== "object") continue;
        const b = block as Record<string, unknown>;
        if (b.type === "text" || b.type === "input_text" || b.type === "output_text") {
          parts.push(String(b.text || ""));
        } else if (b.type === "tool_use") {
          toolCalls.push({
            id: String(b.id || ""),
            name: String(b.name || "tool"),
            arguments: JSON.stringify(b.input ?? {}, null, 2),
          });
        } else if (b.type === "tool_result") {
          parts.push(
            `[tool_result ${b.tool_use_id || ""}]\n${
              typeof b.content === "string" ? b.content : JSON.stringify(b.content)
            }`
          );
        }
      }
      text = parts.join("\n");
    }

    if (Array.isArray(rec.tool_calls)) {
      for (const tc of rec.tool_calls) {
        if (!tc || typeof tc !== "object") continue;
        const fn = ((tc as Record<string, unknown>).function || {}) as Record<string, unknown>;
        toolCalls.push({
          id: String((tc as Record<string, unknown>).id || ""),
          name: String(fn.name || "tool"),
          arguments: String(fn.arguments || "{}"),
        });
      }
    }
    turns.push({ role, text, toolCalls: toolCalls.length ? toolCalls : undefined });
  }
  return turns;
}

function extractResponseTurn(respObj: unknown): ParsedTurn | null {
  if (!respObj || typeof respObj !== "object") return null;
  const obj = respObj as Record<string, unknown>;

  // Stream summary format from telemetry.py
  if ("text" in obj || "thinking" in obj || "tool_calls" in obj) {
    const tcs = Array.isArray(obj.tool_calls)
      ? obj.tool_calls.map((t) => {
          const rec = t as Record<string, unknown>;
          return {
            id: String(rec.id || ""),
            name: String(rec.name || "tool"),
            arguments: String(rec.arguments || ""),
          };
        })
      : undefined;
    return {
      role: "assistant",
      text: String(obj.text || ""),
      thinking: obj.thinking ? String(obj.thinking) : undefined,
      toolCalls: tcs && tcs.length ? tcs : undefined,
    };
  }

  // OpenAI Chat Completion non-stream
  if (Array.isArray(obj.choices) && obj.choices[0]) {
    const msg = ((obj.choices[0] as Record<string, unknown>).message || {}) as Record<
      string,
      unknown
    >;
    const tcs = Array.isArray(msg.tool_calls)
      ? msg.tool_calls.map((t) => {
          const rec = t as Record<string, unknown>;
          const fn = (rec.function || {}) as Record<string, unknown>;
          return {
            id: String(rec.id || ""),
            name: String(fn.name || "tool"),
            arguments: String(fn.arguments || ""),
          };
        })
      : undefined;
    return {
      role: "assistant",
      text: String(msg.content || ""),
      thinking: msg.reasoning_content
        ? String(msg.reasoning_content)
        : msg.reasoning
          ? String(msg.reasoning)
          : undefined,
      toolCalls: tcs && tcs.length ? tcs : undefined,
    };
  }

  // Anthropic Message non-stream
  if (Array.isArray(obj.content)) {
    const texts: string[] = [];
    const thinkings: string[] = [];
    const tcs: Array<{ id?: string; name: string; arguments: string }> = [];
    for (const block of obj.content) {
      if (!block || typeof block !== "object") continue;
      const b = block as Record<string, unknown>;
      if (b.type === "text") texts.push(String(b.text || ""));
      if (b.type === "thinking") thinkings.push(String(b.thinking || ""));
      if (b.type === "tool_use") {
        tcs.push({
          id: String(b.id || ""),
          name: String(b.name || "tool"),
          arguments: JSON.stringify(b.input ?? {}, null, 2),
        });
      }
    }
    return {
      role: "assistant",
      text: texts.join("\n"),
      thinking: thinkings.length ? thinkings.join("\n") : undefined,
      toolCalls: tcs.length ? tcs : undefined,
    };
  }

  return null;
}

export function RequestInspector() {
  const [rows, setRows] = useState<RequestLogSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [protocolFilter, setProtocolFilter] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<RequestLogDetail | null>(null);
  const [viewMode, setViewMode] = useState<"formatted" | "raw">("formatted");
  const captionId = useId();

  const load = async () => {
    setLoading(true);
    try {
      const res = await api.requests(150);
      setRows(res.requests);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
    const id = setInterval(() => void load(), 5000);
    return () => clearInterval(id);
  }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => {
      if (protocolFilter !== "all" && r.protocol !== protocolFilter) return false;
      if (!q) return true;
      return (
        r.resolved_model.toLowerCase().includes(q) ||
        r.requested_model.toLowerCase().includes(q) ||
        r.endpoint.toLowerCase().includes(q) ||
        (r.error || "").toLowerCase().includes(q)
      );
    });
  }, [rows, protocolFilter, query]);

  const openDetail = async (id: string) => {
    const res = await api.requestDetail(id);
    setSelected(res.request);
    setViewMode("formatted");
  };

  const handleClear = async () => {
    await api.clearRequests();
    setRows([]);
  };

  const parsedReqTurns = useMemo(
    () => (selected ? extractRequestTurns(safeParseJson(selected.request_body)) : []),
    [selected]
  );
  const parsedRespTurn = useMemo(
    () => (selected ? extractResponseTurn(safeParseJson(selected.response_body)) : null),
    [selected]
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-[var(--ink)]">Proxy Request Inspector</h2>
          <p className="text-xs text-[var(--ink-muted)]">
            Live OpenAI, Anthropic, and Responses traffic. Click any row to inspect formatted turns,
            thinking blocks, and tool calls.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void load()}
            className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
          </button>
          {rows.length > 0 && (
            <button
              type="button"
              onClick={() => void handleClear()}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear
            </button>
          )}
        </div>
      </div>

      {/* Filter toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-0.5">
          {[
            { id: "all", label: "All" },
            { id: "anthropic", label: "Anthropic" },
            { id: "openai", label: "OpenAI Chat" },
            { id: "openai_responses", label: "Responses" },
          ].map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => setProtocolFilter(p.id)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                protocolFilter === p.id
                  ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-faint)]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by model or error..."
            className="input-control w-full py-1.5 pl-8 pr-3 text-xs"
          />
        </div>
      </div>

      <div tabIndex={0} role="region" aria-labelledby={captionId} className="table-wrapper">
        <table className="data-table">
          <caption id={captionId} className="sr-only">
            Recent proxied OpenAI, Anthropic, and Responses requests
          </caption>
          <thead>
            <tr>
              <th scope="col">Time</th>
              <th scope="col">Protocol</th>
              <th scope="col">Model</th>
              <th scope="col">Status</th>
              <th scope="col">Tokens (In / Out)</th>
              <th scope="col">TTFT</th>
              <th scope="col">Speed</th>
              <th scope="col">Latency</th>
              <th scope="col">Tools</th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={9} className="py-10 text-center text-[var(--ink-muted)]">
                  No matching requests logged yet.
                </td>
              </tr>
            ) : (
              filtered.map((r) => {
                const protoBadge =
                  r.protocol === "anthropic"
                    ? { background: "var(--warn-soft)", color: "var(--warn-ink)" }
                    : r.protocol === "openai_responses"
                      ? { background: "var(--info-soft)", color: "var(--info-ink)" }
                      : { background: "var(--accent-soft)", color: "var(--accent-ink)" };
                return (
                  <tr
                    key={r.id}
                    onClick={() => void openDetail(r.id)}
                    className="cursor-pointer"
                  >
                    <th scope="row" className="font-mono tabular-nums text-[var(--ink-muted)]">
                      {formatTime(r.created_at)}
                    </th>
                    <td data-label="Protocol">
                      <span
                        style={protoBadge}
                        className="inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium"
                      >
                        {r.protocol === "openai_responses" ? "responses" : r.protocol}
                      </span>
                      {r.stream ? (
                        <span className="ml-1.5 text-[10px] text-[var(--ink-faint)]">SSE</span>
                      ) : null}
                    </td>
                    <td data-label="Model" className="font-mono text-[var(--ink)]">
                      {r.resolved_model || r.requested_model}
                      {r.requested_model !== r.resolved_model && r.resolved_model && (
                        <span className="ml-1 text-[var(--ink-faint)]">← {r.requested_model}</span>
                      )}
                    </td>
                    <td data-label="Status" className="font-mono font-semibold tabular-nums">
                      <span
                        style={{
                          color: r.status_code < 400 ? "var(--accent)" : "var(--danger-ink)",
                        }}
                      >
                        {r.status_code}
                      </span>
                    </td>
                    <td data-label="Tokens" className="font-mono tabular-nums text-[var(--ink)]">
                      {r.prompt_tokens.toLocaleString()} / {r.completion_tokens.toLocaleString()}
                      {r.cached_tokens > 0 && r.prompt_tokens > 0 && (
                        <span
                          style={{ background: "var(--accent-soft)", color: "var(--accent-ink)" }}
                          className="ml-1.5 rounded px-1.5 py-0.5 text-[10px] font-semibold"
                          title={`${r.cached_tokens.toLocaleString()} of ${r.prompt_tokens.toLocaleString()} prompt tokens served from prefix cache`}
                        >
                          {Math.round((r.cached_tokens / r.prompt_tokens) * 100)}% cached
                        </span>
                      )}
                    </td>
                    <td data-label="TTFT" className="font-mono tabular-nums text-[var(--ink-muted)]">
                      {r.ttft_ms != null ? `${Math.round(r.ttft_ms)} ms` : "—"}
                    </td>
                    <td
                      data-label="Speed"
                      className="font-mono font-medium tabular-nums text-[var(--accent)]"
                    >
                      {r.tokens_per_sec != null ? (
                        <span className="inline-flex items-center gap-1">
                          <Zap className="h-3 w-3" />
                          {r.tokens_per_sec.toFixed(1)} tok/s
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td
                      data-label="Latency"
                      className="font-mono tabular-nums text-[var(--ink-muted)]"
                    >
                      {(r.latency_ms / 1000).toFixed(2)}s
                    </td>
                    <td data-label="Tools" className="font-mono tabular-nums text-[var(--ink-muted)]">
                      {r.tool_calls_count > 0 ? (
                        <span className="inline-flex items-center gap-1 text-[var(--info-ink)]">
                          <Wrench className="h-3 w-3" /> {r.tool_calls_count}
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Formatted / Raw Request Detail Dialog */}
      <ModalDialog
        open={Boolean(selected)}
        onClose={() => setSelected(null)}
        title={selected ? `Request ${selected.id}` : "Request Detail"}
        subtitle={
          selected
            ? `${selected.protocol.toUpperCase()} ${selected.endpoint} · HTTP ${selected.status_code} · ${(selected.latency_ms / 1000).toFixed(2)}s${
                selected.tokens_per_sec ? ` · ${selected.tokens_per_sec.toFixed(1)} tok/s` : ""
              }`
            : undefined
        }
        footer={
          <div className="flex w-full items-center justify-between">
            <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-surface)] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode("formatted")}
                className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium ${
                  viewMode === "formatted"
                    ? "bg-[var(--bg-subtle)] text-[var(--ink)]"
                    : "text-[var(--ink-muted)]"
                }`}
              >
                <MessageSquare className="h-3.5 w-3.5" /> Formatted
              </button>
              <button
                type="button"
                onClick={() => setViewMode("raw")}
                className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium ${
                  viewMode === "raw"
                    ? "bg-[var(--bg-subtle)] text-[var(--ink)]"
                    : "text-[var(--ink-muted)]"
                }`}
              >
                <Code2 className="h-3.5 w-3.5" /> Raw JSON
              </button>
            </div>
            <button
              type="button"
              onClick={() => setSelected(null)}
              className="btn-secondary px-3 py-1.5 text-xs"
            >
              Close
            </button>
          </div>
        }
      >
        {selected && (
          <div className="space-y-4">
            {selected.error && (
              <div
                style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
                className="rounded-lg p-3 text-xs"
              >
                {selected.error}
              </div>
            )}

            {viewMode === "formatted" ? (
              <div className="space-y-3">
                {parsedReqTurns.slice(-8).map((turn, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-3"
                  >
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                        {turn.role}
                      </span>
                      {turn.role === "system" && turn.text.length > 400 && (
                        <span className="text-[11px] text-[var(--ink-faint)]">
                          {turn.text.length.toLocaleString()} chars
                        </span>
                      )}
                    </div>
                    {turn.role === "system" && turn.text.length > 400 ? (
                      <details className="text-xs text-[var(--ink)]">
                        <summary className="cursor-pointer font-medium text-[var(--accent)]">
                          Expand system prompt ({turn.text.length.toLocaleString()} chars)
                        </summary>
                        <pre className="mt-2 max-h-60 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-[var(--ink-muted)]">
                          {turn.text}
                        </pre>
                      </details>
                    ) : (
                      turn.text && (
                        <div className="max-h-56 overflow-auto whitespace-pre-wrap break-words text-xs leading-relaxed text-[var(--ink)]">
                          {turn.text}
                        </div>
                      )
                    )}
                    {turn.toolCalls && (
                      <div className="mt-2 space-y-1.5">
                        {turn.toolCalls.map((tc, tIdx) => (
                          <div
                            key={tIdx}
                            className="rounded-md border border-[var(--border)] bg-[var(--bg-surface)] p-2 text-xs"
                          >
                            <div className="flex items-center gap-1.5 font-mono font-semibold text-[var(--info-ink)]">
                              <Wrench className="h-3 w-3" /> {tc.name}
                            </div>
                            <pre className="mt-1 overflow-x-auto font-mono text-[11px] text-[var(--ink-muted)]">
                              {tc.arguments}
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}

                {parsedRespTurn && (
                  <div className="rounded-lg border border-[var(--accent)]/40 bg-[var(--bg-surface)] p-3.5">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--accent)]">
                        Assistant Response
                      </span>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--ink-muted)]">
                        {selected.prompt_tokens.toLocaleString()} in ·{" "}
                        {selected.completion_tokens.toLocaleString()} out
                      </span>
                    </div>

                    {parsedRespTurn.thinking && (
                      <details
                        open={!parsedRespTurn.text}
                        className="mb-3 rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] p-2.5 text-xs"
                      >
                        <summary className="flex cursor-pointer items-center gap-1.5 font-medium text-[var(--ink-muted)]">
                          <Brain className="h-3.5 w-3.5 text-[var(--info-ink)]" />
                          Thinking / Reasoning ({parsedRespTurn.thinking.length.toLocaleString()}{" "}
                          chars)
                        </summary>
                        <div className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-[var(--ink-muted)]">
                          {parsedRespTurn.thinking}
                        </div>
                      </details>
                    )}

                    {parsedRespTurn.text && (
                      <div className="max-h-72 overflow-auto whitespace-pre-wrap break-words text-xs leading-relaxed text-[var(--ink)]">
                        {parsedRespTurn.text}
                      </div>
                    )}

                    {parsedRespTurn.toolCalls && (
                      <div className="mt-2.5 space-y-2">
                        {parsedRespTurn.toolCalls.map((tc, idx) => (
                          <div
                            key={idx}
                            className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] p-2.5 text-xs"
                          >
                            <div className="flex items-center gap-1.5 font-mono font-semibold text-[var(--info-ink)]">
                              <Wrench className="h-3.5 w-3.5" /> {tc.name}
                            </div>
                            <pre className="mt-1.5 overflow-x-auto font-mono text-[11px] text-[var(--ink-muted)]">
                              {prettyJson(tc.arguments)}
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                <div>
                  <h2 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                    Request Payload
                  </h2>
                  <pre className="terminal-surface max-h-64 overflow-auto p-3 font-mono text-xs whitespace-pre-wrap break-words">
                    {prettyJson(selected.request_body)}
                  </pre>
                </div>
                <div>
                  <h2 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-[var(--ink-muted)]">
                    Response / Stream Summary
                  </h2>
                  <pre className="terminal-surface max-h-72 overflow-auto p-3 font-mono text-xs whitespace-pre-wrap break-words">
                    {prettyJson(selected.response_body)}
                  </pre>
                </div>
              </div>
            )}
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
