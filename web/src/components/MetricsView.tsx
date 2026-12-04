import { useEffect, useId, useState } from "react";
import { Ban, FilterX } from "lucide-react";
import { api, type BlockedHost, type MetricsBreakdownRow, type MetricsSummary } from "../api";

type GroupBy = "server" | "model" | "protocol" | "recipe";

function formatUsdPer1M(val: number): string {
  if (val > 0 && val < 0.01) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(2)}`;
}

function readInitialQuery() {
  const sp = new URLSearchParams(window.location.search);
  const rawHours = sp.get("hours");
  const hours = rawHours !== null && !Number.isNaN(Number(rawHours)) ? Number(rawHours) : 24;
  const gb = sp.get("group_by");
  const groupBy: GroupBy =
    gb === "server" || gb === "model" || gb === "protocol" || gb === "recipe" ? gb : "server";
  return {
    hours,
    model: sp.get("model") || "",
    instanceId: sp.get("instance") || "",
    protocol: sp.get("protocol") || "",
    groupBy,
    includeIdle: sp.get("idle") !== "0",
  };
}

function AreaLineChart({
  points,
  color,
  unit,
  emptyLabel,
}: {
  points: Array<{ label: string; value: number; detail: string }>;
  color: string;
  unit: string;
  emptyLabel: string;
}) {
  if (points.length === 0) {
    return (
      <div className="flex h-40 items-center justify-center text-xs text-[var(--ink-faint)]">
        {emptyLabel}
      </div>
    );
  }

  const width = 560;
  const height = 148;
  const padX = 12;
  const padY = 14;
  const maxVal = Math.max(1, ...points.map((p) => p.value));
  const coords = points.map((p, i) => {
    const x =
      points.length === 1
        ? width / 2
        : padX + (i / (points.length - 1)) * (width - padX * 2);
    const y = height - padY - (p.value / maxVal) * (height - padY * 2);
    return { ...p, x, y };
  });

  const linePath = coords.map((c, i) => `${i === 0 ? "M" : "L"} ${c.x} ${c.y}`).join(" ");
  const areaPath =
    coords.length > 1
      ? `${linePath} L ${coords[coords.length - 1].x} ${height - padY} L ${coords[0].x} ${height - padY} Z`
      : "";

  return (
    <div className="space-y-1.5">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-36 w-full overflow-visible"
        role="img"
        aria-label="Time series chart"
      >
        {[0.25, 0.5, 0.75, 1].map((frac) => {
          const y = height - padY - frac * (height - padY * 2);
          return (
            <line
              key={frac}
              x1={padX}
              x2={width - padX}
              y1={y}
              y2={y}
              stroke="var(--border)"
              strokeDasharray="3 3"
              strokeWidth="1"
            />
          );
        })}

        {areaPath && <path d={areaPath} fill={color} fillOpacity="0.14" />}
        {coords.length > 1 && (
          <path d={linePath} fill="none" stroke={color} strokeWidth="2.2" strokeLinecap="round" />
        )}
        {coords.map((c, idx) => (
          <g key={idx}>
            <circle cx={c.x} cy={c.y} r="3.5" fill={color}>
              <title>
                {c.label}: {c.value.toLocaleString()} {unit} ({c.detail})
              </title>
            </circle>
          </g>
        ))}
      </svg>
      <div className="flex items-center justify-between font-mono text-[10px] text-[var(--ink-faint)]">
        <span>{points[0]?.label}</span>
        <span>
          Peak: {maxVal.toLocaleString()} {unit}
        </span>
        <span>{points[points.length - 1]?.label}</span>
      </div>
    </div>
  );
}

export function MetricsView({
  blockedHosts = [],
  onBlockedChange,
}: {
  blockedHosts?: BlockedHost[];
  onBlockedChange?: () => void;
}) {
  const initial = readInitialQuery();
  const [hours, setHours] = useState(initial.hours);
  const [model, setModel] = useState(initial.model);
  const [instanceId, setInstanceId] = useState(initial.instanceId);
  const [protocol, setProtocol] = useState(initial.protocol);
  const [groupBy, setGroupBy] = useState<GroupBy>(initial.groupBy);
  const [includeIdle, setIncludeIdle] = useState(initial.includeIdle);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [blockingHost, setBlockingHost] = useState<string | null>(null);
  const captionId = useId();

  const blockedSet = new Set(blockedHosts.map((b) => `${b.provider}:${b.host_id}`));

  const toggleBlockHost = async (provider: string, hostId: string, label: string) => {
    const key = `${provider}:${hostId}`;
    setBlockingHost(key);
    try {
      if (blockedSet.has(key)) {
        await api.unblockHost(provider, hostId);
      } else {
        await api.blockHost(provider, hostId, `Blocked from ${label}`);
      }
      onBlockedChange?.();
    } finally {
      setBlockingHost(null);
    }
  };

  // Keep filters reflected in URL query params so refreshing preserves the exact view
  useEffect(() => {
    const sp = new URLSearchParams();
    if (hours !== 24) sp.set("hours", String(hours));
    if (groupBy !== "server") sp.set("group_by", groupBy);
    if (model) sp.set("model", model);
    if (instanceId) sp.set("instance", instanceId);
    if (protocol) sp.set("protocol", protocol);
    if (!includeIdle) sp.set("idle", "0");
    const qs = sp.toString();
    const target = qs ? `${window.location.pathname}?${qs}` : window.location.pathname;
    if (target !== `${window.location.pathname}${window.location.search}`) {
      window.history.replaceState(null, "", target);
    }
  }, [hours, groupBy, model, instanceId, protocol, includeIdle]);

  useEffect(() => {
    let active = true;
    const load = async () => {
      const data = await api.metrics({
        hours,
        model: model || undefined,
        instanceId: instanceId || undefined,
        protocol: protocol || undefined,
        groupBy,
      });
      if (active) setMetrics(data);
    };
    void load();
    const id = setInterval(() => void load(), 10000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [hours, model, instanceId, protocol, groupBy]);

  if (!metrics) {
    return (
      <div className="py-10 text-center text-sm text-[var(--ink-muted)]">Loading metrics...</div>
    );
  }

  const totalTokens = metrics.requests.prompt_tokens + metrics.requests.completion_tokens;
  const effectiveCacheHit = metrics.cache?.effective_hit_rate_pct ?? null;
  const tokensSaved = metrics.cache?.tokens_saved ?? 0;
  const displayInRate = includeIdle
    ? metrics.spend.effective_all_in_usd_per_1m_input
    : metrics.spend.effective_usd_per_1m_input;
  const displayOutRate = includeIdle
    ? metrics.spend.effective_all_in_usd_per_1m_output
    : metrics.spend.effective_usd_per_1m_output;

  const formatBucket = (ts: number) => {
    const d = new Date(ts * 1000);
    if (hours === 0 || hours > 72) {
      return d.toLocaleDateString([], { month: "short", day: "numeric" });
    }
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };

  const tokenSeries = metrics.timeseries.map((b) => ({
    label: formatBucket(b.bucket_ts),
    value: b.tokens,
    detail: `${b.requests} reqs`,
  }));

  const speedSeries = metrics.timeseries
    .filter((b) => b.avg_tok_s != null)
    .map((b) => ({
      label: formatBucket(b.bucket_ts),
      value: Math.round((b.avg_tok_s || 0) * 10) / 10,
      detail: b.avg_ttft_ms ? `TTFT ${Math.round(b.avg_ttft_ms)} ms` : `${b.requests} reqs`,
    }));

  const cacheSeries = metrics.timeseries
    .filter((b) => b.cache_hit_rate_pct != null)
    .map((b) => ({
      label: formatBucket(b.bucket_ts),
      value: b.cache_hit_rate_pct || 0,
      detail: `${(b.cached_tokens || 0).toLocaleString()} cached tok`,
    }));

  const hasFilters = Boolean(model || instanceId || protocol);

  const handleRowDrilldown = (row: MetricsBreakdownRow) => {
    if (groupBy === "server") {
      setInstanceId((prev) => (prev === row.key ? "" : row.key));
    } else if (groupBy === "model") {
      setModel((prev) => (prev === row.key ? "" : row.key));
    } else if (groupBy === "protocol") {
      setProtocol((prev) => (prev === row.key ? "" : row.key));
    }
  };

  return (
    <div className="space-y-6">
      {/* Header + Filter Controls */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-[var(--ink)]">
              Usage, Throughput & Spend
            </h2>
            <p className="text-xs text-[var(--ink-muted)]">
              Slice by server, model, protocol, or time window. Click any breakdown row to filter.
            </p>
          </div>

          <div className="inline-flex items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-0.5">
            {(
              [
                { id: "server", label: "By Server" },
                { id: "model", label: "By Model" },
                { id: "recipe", label: "By Recipe" },
                { id: "protocol", label: "By Protocol" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setGroupBy(opt.id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  groupBy === opt.id
                    ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="card flex flex-wrap items-center gap-2.5 p-3 text-xs">
          <select
            aria-label="Time window"
            value={hours}
            onChange={(e) => setHours(Number(e.target.value))}
            className="input-control px-2.5 py-1.5 text-xs"
          >
            <option value={1}>Last 1 hour</option>
            <option value={6}>Last 6 hours</option>
            <option value={24}>Last 24 hours</option>
            <option value={168}>Last 7 days</option>
            <option value={720}>Last 30 days</option>
            <option value={0}>All time</option>
          </select>

          <select
            aria-label="Filter by server"
            value={instanceId}
            onChange={(e) => setInstanceId(e.target.value)}
            className="input-control max-w-[260px] px-2.5 py-1.5 text-xs"
          >
            <option value="">All servers ({metrics.filters.instances.length})</option>
            {metrics.filters.instances.map((inst) => (
              <option key={inst.id} value={inst.id}>
                {inst.id} · {inst.num_gpus}× {inst.gpu_name || inst.provider} ({inst.status})
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by model"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="input-control max-w-[220px] px-2.5 py-1.5 text-xs"
          >
            <option value="">All models ({metrics.filters.models.length})</option>
            {metrics.filters.models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by protocol"
            value={protocol}
            onChange={(e) => setProtocol(e.target.value)}
            className="input-control px-2.5 py-1.5 text-xs"
          >
            <option value="">All protocols</option>
            <option value="anthropic">Anthropic (/v1/messages)</option>
            <option value="openai">OpenAI Chat</option>
            <option value="openai_responses">OpenAI Responses</option>
          </select>

          <div
            className="inline-flex items-center gap-0.5 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-0.5"
            role="group"
            aria-label="Token pricing mode"
          >
            <button
              type="button"
              onClick={() => setIncludeIdle(true)}
              className={`rounded-md px-2 py-1 text-[11px] font-medium transition ${
                includeIdle
                  ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
              title="Include idle GPU rent in $/1M token rates (real out-of-pocket cost)"
            >
              Include idle
            </button>
            <button
              type="button"
              onClick={() => setIncludeIdle(false)}
              className={`rounded-md px-2 py-1 text-[11px] font-medium transition ${
                !includeIdle
                  ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
              title="Active GPU compute time only (marginal cost at 100% utilization)"
            >
              Compute only
            </button>
          </div>

          {hasFilters && (
            <button
              type="button"
              onClick={() => {
                setModel("");
                setInstanceId("");
                setProtocol("");
              }}
              className="btn-secondary ml-auto inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs"
            >
              <FilterX className="h-3.5 w-3.5" /> Reset Filters
            </button>
          )}
        </div>
      </div>

      {/* KPI cards */}
      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <div className="card p-4">
          <div className="text-xs font-medium text-[var(--ink-muted)]">Filtered GPU Spend</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--accent)]">
            ${metrics.spend.total_usd.toFixed(3)}
          </div>
          <div className="mt-1 font-mono text-xs tabular-nums text-[var(--ink-faint)]">
            Active burn: ${metrics.spend.active_dph.toFixed(3)}/hr
          </div>
        </div>

        <div
          className="card p-4"
          title={
            displayInRate != null || displayOutRate != null
              ? `${
                  includeIdle
                    ? "All-in cost including idle GPU rent, allocated by measured prefill (TTFT) vs decode time."
                    : "Active compute rate = actual GPU seconds spent in prefill (TTFT) & decode (latency − TTFT) × $/sec, excluding idle GPU time."
                }${
                  metrics.spend.active_compute_usd != null
                    ? ` Active compute: $${metrics.spend.active_compute_usd.toFixed(3)} of $${metrics.spend.total_usd.toFixed(3)} total.`
                    : ""
                }${
                  metrics.spend.input_time_pct != null && metrics.spend.output_time_pct != null
                    ? ` GPU time split: ${metrics.spend.input_time_pct.toFixed(1)}% prefill / ${metrics.spend.output_time_pct.toFixed(1)}% decode.`
                    : ""
                }`
              : "All-in blended cost = GPU spend ÷ total (input + output) tokens."
          }
        >
          <div className="flex items-center justify-between text-xs font-medium text-[var(--ink-muted)]">
            <span>{includeIdle ? "All-In Cost / 1M" : "Compute Cost / 1M"}</span>
            {metrics.spend.gpu_utilization_pct != null && (
              <span className="font-mono text-[10px] text-[var(--ink-faint)]">
                {metrics.spend.gpu_utilization_pct.toFixed(1)}% GPU busy
              </span>
            )}
          </div>
          <div className="mt-1.5 flex flex-wrap items-baseline gap-x-2 gap-y-0.5 font-mono tabular-nums">
            {displayInRate != null || displayOutRate != null ? (
              <>
                <span className="text-lg font-semibold text-[var(--ink)]">
                  {displayInRate != null ? formatUsdPer1M(displayInRate) : "—"}
                  <span className="ml-0.5 text-xs font-normal text-[var(--ink-muted)]">in</span>
                </span>
                <span className="text-xs text-[var(--ink-faint)]">/</span>
                <span className="text-lg font-semibold text-[var(--ink)]">
                  {displayOutRate != null ? formatUsdPer1M(displayOutRate) : "—"}
                  <span className="ml-0.5 text-xs font-normal text-[var(--ink-muted)]">out</span>
                </span>
              </>
            ) : metrics.spend.effective_usd_per_1m_tokens != null ? (
              <span className="text-2xl font-semibold text-[var(--ink)]">
                {formatUsdPer1M(metrics.spend.effective_usd_per_1m_tokens)}
              </span>
            ) : (
              <span className="text-2xl font-semibold text-[var(--ink)]">—</span>
            )}
          </div>
          <div className="mt-1 font-mono text-xs tabular-nums text-[var(--ink-faint)]">
            {metrics.spend.effective_usd_per_1m_tokens != null
              ? `Blended ${formatUsdPer1M(metrics.spend.effective_usd_per_1m_tokens)}/1M · ${totalTokens.toLocaleString()} tok`
              : `${totalTokens.toLocaleString()} total tokens`}
          </div>
        </div>

        <div className="card p-4">
          <div className="text-xs font-medium text-[var(--ink-muted)]">Avg Decode Speed</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--ink)]">
            {metrics.requests.avg_tokens_per_sec != null
              ? `${metrics.requests.avg_tokens_per_sec.toFixed(1)} tok/s`
              : "—"}
          </div>
          <div className="mt-1 font-mono text-xs tabular-nums text-[var(--ink-faint)]">
            Avg TTFT:{" "}
            {metrics.requests.avg_ttft_ms != null
              ? `${Math.round(metrics.requests.avg_ttft_ms)} ms`
              : "—"}
          </div>
        </div>

        <div className="card p-4">
          <div className="text-xs font-medium text-[var(--ink-muted)]">Prompt Cache Hit Rate</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[var(--accent)]">
            {effectiveCacheHit != null ? `${effectiveCacheHit.toFixed(1)}%` : "—"}
          </div>
          <div className="mt-1 font-mono text-xs tabular-nums text-[var(--ink-faint)]">
            {tokensSaved >= 1_000_000
              ? `${(tokensSaved / 1_000_000).toFixed(2)}M`
              : tokensSaved.toLocaleString()}{" "}
            tok saved
            {metrics.cache?.avg_spec_decode_accept_rate
              ? ` · MTP ${metrics.cache.avg_spec_decode_accept_rate.toFixed(2)}×`
              : ` · ${metrics.requests.total} reqs`}
          </div>
        </div>
      </div>

      {/* SVG Charts */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="card p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold text-[var(--ink)]">Token Volume</span>
            <span className="text-[11px] text-[var(--ink-faint)]">prompt + output</span>
          </div>
          <AreaLineChart
            points={tokenSeries}
            color="var(--accent)"
            unit="tokens"
            emptyLabel="No token traffic recorded for this selection."
          />
        </div>

        <div className="card p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold text-[var(--ink)]">Decode Throughput</span>
            <span className="text-[11px] text-[var(--ink-faint)]">tokens / sec</span>
          </div>
          <AreaLineChart
            points={speedSeries}
            color="#6366f1"
            unit="tok/s"
            emptyLabel="Run streaming requests or click Benchmark to chart tok/s."
          />
        </div>

        <div className="card p-4">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold text-[var(--ink)]">
              Prefix Cache Efficiency
            </span>
            <span className="text-[11px] text-[var(--ink-faint)]">% prompt cached</span>
          </div>
          <AreaLineChart
            points={cacheSeries}
            color="#0ea5e9"
            unit="% cached"
            emptyLabel="Per-request cache efficiency appears as requests complete."
          />
        </div>
      </div>

      {/* Flexible Breakdown Table */}
      <div tabIndex={0} role="region" aria-labelledby={captionId} className="table-wrapper">
        <table className="data-table">
          <caption id={captionId} className="sr-only">
            Usage and spend breakdown grouped by {groupBy}
          </caption>
          <thead>
            <tr>
              <th scope="col" className="capitalize">
                {groupBy}
              </th>
              <th scope="col">Spend</th>
              <th scope="col">In / Out ($/1M)</th>
              <th scope="col">Requests</th>
              <th scope="col">Cache Hit</th>
              <th scope="col">Prompt Tok</th>
              <th scope="col">Output Tok</th>
              <th scope="col">Avg Speed</th>
              <th scope="col">Avg TTFT</th>
            </tr>
          </thead>
          <tbody>
            {metrics.breakdown.length === 0 ? (
              <tr>
                <td colSpan={9} className="py-8 text-center text-[var(--ink-muted)]">
                  No data matches the current filters.
                </td>
              </tr>
            ) : (
              metrics.breakdown.map((row) => {
                const isActiveFilter =
                  (groupBy === "server" && instanceId === row.key) ||
                  (groupBy === "model" && model === row.key) ||
                  (groupBy === "protocol" && protocol === row.key);
                const rowInRate = includeIdle
                  ? row.all_in_usd_per_1m_input
                  : row.usd_per_1m_input;
                const rowOutRate = includeIdle
                  ? row.all_in_usd_per_1m_output
                  : row.usd_per_1m_output;
                return (
                  <tr
                    key={row.key}
                    onClick={() => handleRowDrilldown(row)}
                    style={isActiveFilter ? { background: "var(--accent-soft)" } : undefined}
                    className={groupBy !== "recipe" ? "cursor-pointer" : undefined}
                  >
                    <th scope="row">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs font-medium text-[var(--ink)]">
                          {row.label}
                        </span>
                        {groupBy === "server" && row.host_id && row.provider === "vast" && (
                          <button
                            type="button"
                            disabled={blockingHost === `${row.provider}:${row.host_id}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              void toggleBlockHost(row.provider!, row.host_id!, row.key);
                            }}
                            style={
                              blockedSet.has(`${row.provider}:${row.host_id}`)
                                ? { background: "var(--danger-soft)", color: "var(--danger-ink)" }
                                : undefined
                            }
                            className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                              blockedSet.has(`${row.provider}:${row.host_id}`)
                                ? ""
                                : "border border-[var(--border)] bg-[var(--bg-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                            }`}
                            title={
                              blockedSet.has(`${row.provider}:${row.host_id}`)
                                ? `Click to unblock Vast host #${row.host_id}`
                                : `Blacklist Vast host #${row.host_id} from future launches`
                            }
                          >
                            <Ban className="h-2.5 w-2.5" />
                            {blockedSet.has(`${row.provider}:${row.host_id}`)
                              ? `Host #${row.host_id} Blocked`
                              : `Avoid #${row.host_id}`}
                          </button>
                        )}
                      </div>
                      {row.sublabel && (
                        <div className="text-[11px] font-normal text-[var(--ink-faint)]">
                          {row.sublabel}
                        </div>
                      )}
                    </th>
                    <td
                      data-label="Spend"
                      className="font-mono font-medium tabular-nums text-[var(--accent)]"
                    >
                      {row.spend_usd != null ? `$${row.spend_usd.toFixed(3)}` : "—"}
                    </td>
                    <td
                      data-label="In / Out ($/1M)"
                      className="font-mono tabular-nums"
                      title={
                        row.usd_per_1m_tokens != null
                          ? `All-in blended (incl. idle): ${formatUsdPer1M(row.usd_per_1m_tokens)}/1M${
                              row.gpu_utilization_pct != null
                                ? ` · GPU busy: ${row.gpu_utilization_pct.toFixed(1)}%`
                                : ""
                            }${
                              row.active_compute_usd != null
                                ? ` · Active compute: $${row.active_compute_usd.toFixed(3)}`
                                : ""
                            }`
                          : undefined
                      }
                    >
                      {rowInRate != null || rowOutRate != null ? (
                        <div>
                          <div className="text-xs text-[var(--ink)]">
                            {rowInRate != null ? `${formatUsdPer1M(rowInRate)} in` : "—"}
                            {" / "}
                            {rowOutRate != null ? `${formatUsdPer1M(rowOutRate)} out` : "—"}
                          </div>
                          {row.usd_per_1m_tokens != null && (
                            <div className="text-[10px] text-[var(--ink-faint)]">
                              blended {formatUsdPer1M(row.usd_per_1m_tokens)}
                              {row.gpu_utilization_pct != null
                                ? ` · ${row.gpu_utilization_pct.toFixed(1)}% busy`
                                : ""}
                            </div>
                          )}
                        </div>
                      ) : row.usd_per_1m_tokens != null ? (
                        <div className="text-xs text-[var(--ink)]">
                          {formatUsdPer1M(row.usd_per_1m_tokens)} blended
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td data-label="Requests" className="font-mono tabular-nums">
                      {row.requests.toLocaleString()}
                    </td>
                    <td
                      data-label="Cache Hit"
                      className="font-mono font-medium tabular-nums text-[var(--accent)]"
                    >
                      {row.cache_hit_rate_pct != null ? `${row.cache_hit_rate_pct.toFixed(1)}%` : "—"}
                    </td>
                    <td data-label="Prompt Tok" className="font-mono tabular-nums">
                      {row.prompt_tokens.toLocaleString()}
                    </td>
                    <td data-label="Output Tok" className="font-mono tabular-nums">
                      {row.completion_tokens.toLocaleString()}
                    </td>
                    <td
                      data-label="Avg Speed"
                      className="font-mono font-medium tabular-nums text-[var(--accent)]"
                    >
                      {row.avg_tok_s != null ? `${row.avg_tok_s.toFixed(1)} tok/s` : "—"}
                    </td>
                    <td data-label="Avg TTFT" className="font-mono tabular-nums">
                      {row.avg_ttft_ms != null ? `${Math.round(row.avg_ttft_ms)} ms` : "—"}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
