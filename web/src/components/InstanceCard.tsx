import { useState } from "react";
import {
  Ban,
  CheckCircle2,
  Clock,
  Cpu,
  DollarSign,
  Gauge,
  Globe,
  Loader2,
  Lock,
  Play,
  ShieldCheck,
  Square,
  Star,
  Terminal,
  Trash2,
  Zap,
} from "lucide-react";
import {
  api,
  type BenchmarkResult,
  type ManagedInstance,
  type VerificationReport,
} from "../api";

interface InstanceCardProps {
  instance: ManagedInstance;
  onChanged: () => void;
  onOpenLogs: (instance: ManagedInstance) => void;
}

function formatContext(tokens: number): string {
  if (tokens >= 1048576) {
    const m = tokens / 1048576;
    return `${Number.isInteger(m) ? m : m.toFixed(2).replace(/\.?0+$/, "")}M ctx`;
  }
  if (tokens % 1024 === 0) return `${tokens / 1024}K ctx`;
  return `${Math.round(tokens / 1000)}K ctx`;
}

function formatCountdown(seconds: number | null): string {
  if (seconds === null) return "—";
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

const STARTUP_STEPS: Array<{ key: ManagedInstance["startup_stage"]; label: string }> = [
  { key: "provisioning", label: "Provision" },
  { key: "pulling_image", label: "Pull Image" },
  { key: "downloading_weights", label: "Download Weights" },
  { key: "loading_engine", label: "Load vLLM" },
  { key: "ready", label: "Ready" },
];

function formatCompactTokens(tokens: number): string {
  if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(2)}M`;
  if (tokens >= 1_000) return `${(tokens / 1_000).toFixed(1)}K`;
  return String(tokens);
}

function MeterBar({
  label,
  value,
  max,
  unit,
  extra,
}: {
  label: string;
  value: number | null;
  max: number | null;
  unit: string;
  extra?: string;
}) {
  if (value === null && max === null) return null;
  const pct =
    value !== null && max && max > 0 ? Math.min(100, Math.max(2, Math.round((value / max) * 100))) : 0;
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="font-medium text-[var(--ink-muted)]">{label}</span>
        <span className="font-mono tabular-nums text-[var(--ink)]">
          {value !== null ? value.toFixed(1) : "—"}
          {max ? ` / ${max.toFixed(0)} ${unit}` : ` ${unit}`}
          {extra ? <span className="ml-1.5 text-[var(--ink-faint)]">{extra}</span> : null}
        </span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-hover)]">
        <div
          className="h-full rounded-full bg-[var(--accent)] transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function InstanceCard({ instance, onChanged, onOpenLogs }: InstanceCardProps) {
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmDestroy, setConfirmDestroy] = useState(false);
  const [editingIdle, setEditingIdle] = useState(false);
  const [idleMins, setIdleMins] = useState(instance.idle_timeout_minutes);
  const [idleAction, setIdleAction] = useState<"destroy" | "stop">(instance.idle_action);
  const [maxSpend, setMaxSpend] = useState(
    instance.max_spend_usd != null ? String(instance.max_spend_usd) : ""
  );
  const [bench, setBench] = useState<BenchmarkResult | null>(null);
  const [benchErr, setBenchErr] = useState<string | null>(null);
  const [verification, setVerification] = useState<VerificationReport | null>(null);
  const [verifyErr, setVerifyErr] = useState<string | null>(null);
  const [hostBlockedNotice, setHostBlockedNotice] = useState(false);

  const runAction = async (name: string, fn: () => Promise<unknown>) => {
    setBusy(name);
    try {
      await fn();
      onChanged();
    } finally {
      setBusy(null);
      setConfirmDestroy(false);
    }
  };

  const runBenchmark = async () => {
    setBusy("bench");
    setBenchErr(null);
    try {
      const res = await api.benchmarkInstance(instance.id);
      setBench(res);
      onChanged();
    } catch (err) {
      setBenchErr(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const runVerify = async () => {
    setBusy("verify");
    setVerifyErr(null);
    try {
      const res = await api.verifyInstance(instance.id);
      setVerification(res);
      onChanged();
    } catch (err) {
      setVerifyErr(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const handleBlockHost = async () => {
    if (!instance.host_id) return;
    setBusy("block");
    try {
      await api.blockHost(instance.provider, instance.host_id, `Blocked from ${instance.id}`);
      setHostBlockedNotice(true);
    } finally {
      setBusy(null);
    }
  };

  const isDestroyed = instance.status === "destroyed";
  const isStopped = instance.status === "stopped";
  const isBooting = ["launching", "starting", "downloading"].includes(instance.status);

  const badgeStyle =
    instance.status === "ready"
      ? { background: "var(--accent-soft)", color: "var(--accent-ink)" }
      : isBooting
        ? { background: "var(--warn-soft)", color: "var(--warn-ink)" }
        : isDestroyed
          ? { background: "var(--danger-soft)", color: "var(--danger-ink)" }
          : { background: "var(--bg-subtle)", color: "var(--ink-muted)" };

  const activeStepIdx = STARTUP_STEPS.findIndex((s) => s.key === instance.startup_stage);

  return (
    <article className="card p-5 transition-shadow hover:shadow-md">
      {/* Top row: identity + action buttons */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span
              style={badgeStyle}
              className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold capitalize"
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  instance.status === "ready"
                    ? "bg-emerald-500"
                    : isBooting
                      ? "animate-pulse bg-amber-500"
                      : "bg-current opacity-60"
                }`}
              />
              {instance.status}
            </span>

            <h2 className="text-base font-semibold tracking-tight text-[var(--ink)]">
              {instance.served_model_name}
            </h2>

            {instance.is_default && (
              <span
                style={{ background: "var(--info-soft)", color: "var(--info-ink)" }}
                className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium"
              >
                <Star className="h-3 w-3 fill-current" />
                Default Route
              </span>
            )}

            <span className="rounded-md bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
              {instance.provider} · {instance.provider_instance_id} · {instance.engine}
            </span>

            {(instance.actual_context_length || instance.effective_context_length) && (
              <span
                style={{ background: "var(--info-soft)", color: "var(--info-ink)" }}
                title={
                  instance.actual_context_length
                    ? `Live context window reported by /v1/models: ${instance.actual_context_length.toLocaleString()} tokens`
                    : `Recipe max context: ${instance.effective_context_length?.toLocaleString()} tokens (live value will update once ready)`
                }
                className="rounded-md px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums"
              >
                {formatContext(
                  (instance.actual_context_length ?? instance.effective_context_length) as number
                )}
                {instance.actual_context_length ? " live" : ""}
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[var(--ink-muted)]">
            {instance.status_detail || instance.model_id}
          </p>
        </div>

        {/* Action buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          {instance.status === "ready" && (
            <>
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => void runBenchmark()}
                className="btn-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs"
                title="Run a live streaming latency & tok/s test through the proxy"
              >
                {busy === "bench" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Zap className="h-3.5 w-3.5 text-[var(--accent)]" aria-hidden="true" />
                )}
                Benchmark
              </button>
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => void runVerify()}
                className="btn-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs"
                title="Run full 6-check recipe verification suite (models, stream, reasoning, tools, Anthropic, metrics)"
              >
                {busy === "verify" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <ShieldCheck className="h-3.5 w-3.5 text-[var(--accent)]" aria-hidden="true" />
                )}
                Verify
              </button>
            </>
          )}

          {!instance.is_default && !isDestroyed && !isStopped && (
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => void runAction("default", () => api.setDefaultInstance(instance.id))}
              className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-xs"
            >
              <Star className="h-3.5 w-3.5" /> Set Default
            </button>
          )}

          <button
            type="button"
            onClick={() => onOpenLogs(instance)}
            className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-xs"
          >
            <Terminal className="h-3.5 w-3.5" /> Logs
          </button>

          {instance.host_id && instance.provider === "vast" && !hostBlockedNotice && (
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => void handleBlockHost()}
              title={`Block Vast host ${instance.host_id} from future offer searches`}
              className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-xs text-[var(--ink-muted)]"
            >
              <Ban className="h-3.5 w-3.5" /> Avoid Host
            </button>
          )}

          {isStopped ? (
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => void runAction("start", () => api.startInstance(instance.id))}
              className="btn-primary inline-flex items-center gap-1 px-2.5 py-1.5 text-xs"
            >
              <Play className="h-3.5 w-3.5" /> Start
            </button>
          ) : (
            !isDestroyed && (
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => void runAction("stop", () => api.stopInstance(instance.id))}
                className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-xs"
              >
                <Square className="h-3.5 w-3.5" /> Stop
              </button>
            )
          )}

          {!isDestroyed &&
            (confirmDestroy ? (
              <div className="inline-flex items-center gap-1">
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={() => void runAction("destroy", () => api.destroyInstance(instance.id))}
                  className="rounded-lg bg-red-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-red-500"
                >
                  Confirm Destroy ($0)
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmDestroy(false)}
                  className="btn-secondary px-2.5 py-1.5 text-xs"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => setConfirmDestroy(true)}
                style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
                className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium hover:opacity-90"
              >
                <Trash2 className="h-3.5 w-3.5" /> Destroy
              </button>
            ))}
        </div>
      </div>

      {/* Startup Progress Stepper (visible while booting) */}
      {isBooting && (
        <div className="mt-4 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-3.5 py-3">
          <div className="grid grid-cols-5 gap-2">
            {STARTUP_STEPS.map((step, idx) => {
              const done = activeStepIdx > idx;
              const current = activeStepIdx === idx;
              const stepLabel =
                step.key === "loading_engine"
                  ? instance.engine === "sglang"
                    ? "Load SGLang"
                    : instance.engine === "vllm"
                      ? "Load vLLM"
                      : "Load Engine"
                  : step.label;
              return (
                <div key={step.key} className="space-y-1.5">
                  <div className="flex items-center gap-1.5 text-[11px] font-medium">
                    {done ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                    ) : current ? (
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent)]" />
                    ) : (
                      <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--border-strong)]" />
                    )}
                    <span
                      className={
                        done || current ? "text-[var(--ink)]" : "text-[var(--ink-faint)]"
                      }
                    >
                      {stepLabel}
                    </span>
                  </div>
                  <div
                    className={`h-1 rounded-full ${
                      done
                        ? "bg-[var(--accent)]"
                        : current
                          ? "animate-pulse bg-[var(--accent)]/60"
                          : "bg-[var(--border)]"
                    }`}
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Benchmark result strip */}
      {bench && (
        <div
          style={{
            background: bench.ok ? "var(--accent-soft)" : "var(--danger-soft)",
            color: bench.ok ? "var(--accent-ink)" : "var(--danger-ink)",
          }}
          className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg px-3.5 py-2 text-xs"
        >
          <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums">
            <span className="font-semibold">
              {bench.ok ? "Benchmark OK" : `HTTP ${bench.status_code}`}
            </span>
            {bench.ttft_ms != null && <span>TTFT {Math.round(bench.ttft_ms)} ms</span>}
            {bench.tokens_per_sec != null && (
              <span className="font-semibold">{bench.tokens_per_sec.toFixed(1)} tok/s</span>
            )}
            <span>
              {bench.prompt_tokens} in / {bench.completion_tokens} out
            </span>
            {bench.reasoning_detected && <span>· Reasoning active</span>}
          </div>
          <button
            type="button"
            onClick={() => setBench(null)}
            className="text-[11px] underline opacity-80 hover:opacity-100"
          >
            Dismiss
          </button>
        </div>
      )}
      {benchErr && (
        <div
          style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
          className="mt-3 rounded-lg px-3.5 py-2 text-xs"
        >
          Benchmark failed: {benchErr}
        </div>
      )}
      {verification && (
        <div
          role="status"
          style={{
            background: verification.passed ? "var(--accent-soft)" : "var(--danger-soft)",
            color: verification.passed ? "var(--accent-ink)" : "var(--danger-ink)",
          }}
          className="mt-3 space-y-2 rounded-lg px-3.5 py-2.5 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2.5 font-mono tabular-nums">
              <span className="inline-flex items-center gap-1 font-semibold">
                <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                Verify {verification.passed ? "PASS" : "FAIL"} ({verification.passed_count}/
                {verification.total_count})
              </span>
              {verification.tokens_per_sec != null && (
                <span>{verification.tokens_per_sec.toFixed(1)} tok/s</span>
              )}
              {verification.ttft_ms != null && (
                <span>TTFT {Math.round(verification.ttft_ms)} ms</span>
              )}
              {verification.actual_context_length != null && (
                <span>{formatContext(verification.actual_context_length)}</span>
              )}
            </div>
            <button
              type="button"
              onClick={() => setVerification(null)}
              className="text-[11px] underline opacity-80 hover:opacity-100"
            >
              Dismiss
            </button>
          </div>
          <ul className="space-y-1 border-t border-current/15 pt-2 text-[11px]">
            {verification.checks.map((c) => (
              <li key={c.name} className="flex flex-wrap items-baseline gap-2">
                <span className="font-mono font-semibold uppercase">[{c.status}]</span>
                <span className="font-medium">{c.label}:</span>
                <span className="opacity-90">{c.detail}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
      {verifyErr && (
        <div
          style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
          className="mt-3 rounded-lg px-3.5 py-2 text-xs"
        >
          Verification failed: {verifyErr}
        </div>
      )}
      {hostBlockedNotice && (
        <div
          style={{ background: "var(--warn-soft)", color: "var(--warn-ink)" }}
          className="mt-3 rounded-lg px-3.5 py-2 text-xs"
        >
          Host <span className="font-mono">{instance.host_id}</span> added to your blocklist — it
          will be skipped in future searches.
        </div>
      )}

      {/* Hardware & Engine Cache Telemetry Bars */}
      {(instance.vmem_usage_gb !== null ||
        instance.ram_usage_gb !== null ||
        instance.gpu_util !== null ||
        instance.prefix_cache_hit_rate_pct !== null ||
        instance.kv_cache_usage_pct !== null) &&
        !isDestroyed && (
          <div className="mt-4 grid gap-3 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-3 sm:grid-cols-2 lg:grid-cols-4">
            <MeterBar
              label="GPU VRAM"
              value={instance.vmem_usage_gb}
              max={instance.vmem_total_gb}
              unit="GB"
              extra={instance.gpu_temp ? `${Math.round(instance.gpu_temp)}°C` : undefined}
            />
            <MeterBar
              label="Host RAM"
              value={instance.ram_usage_gb}
              max={instance.ram_total_gb}
              unit="GB"
              extra={
                instance.cpu_util !== null ? `CPU ${Math.round(instance.cpu_util)}%` : undefined
              }
            />
            <MeterBar
              label="Prefix Cache Hit"
              value={instance.prefix_cache_hit_rate_pct}
              max={100}
              unit="%"
              extra={
                instance.prefix_cache_queries > 0
                  ? `${formatCompactTokens(instance.prefix_cache_hits)} / ${formatCompactTokens(instance.prefix_cache_queries)}`
                  : undefined
              }
            />
            <MeterBar
              label="KV Cache Usage"
              value={instance.kv_cache_usage_pct}
              max={100}
              unit="%"
              extra={
                instance.kv_cache_size_tokens
                  ? `${formatCompactTokens(instance.kv_cache_size_tokens)} cap${
                      instance.spec_decode_accept_rate
                        ? ` · MTP ${instance.spec_decode_accept_rate.toFixed(2)}×`
                        : ""
                    }`
                  : instance.spec_decode_accept_rate
                    ? `MTP ${instance.spec_decode_accept_rate.toFixed(2)}×`
                    : undefined
              }
            />
          </div>
        )}

      {/* Key metrics row */}
      <div className="mt-4 grid gap-3 border-t border-[var(--border)] pt-3.5 text-xs sm:grid-cols-4">
        <div className="flex items-start gap-2">
          <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-[var(--ink-faint)]" />
          <div>
            <div className="text-[var(--ink-muted)]">Hardware</div>
            <div className="font-medium text-[var(--ink)]">
              {instance.num_gpus}× {instance.gpu_name || "Pending..."}
            </div>
          </div>
        </div>

        <div className="flex items-start gap-2">
          <DollarSign className="mt-0.5 h-4 w-4 shrink-0 text-[var(--ink-faint)]" />
          <div>
            <div className="text-[var(--ink-muted)]">Rate / Spend</div>
            <div className="font-mono font-medium tabular-nums text-[var(--ink)]">
              ${instance.dph_total.toFixed(3)}/hr ·{" "}
              <span className="text-[var(--accent)]">
                ${instance.estimated_cost_usd.toFixed(3)}
              </span>
              {instance.max_spend_usd ? (
                <span className="ml-1 text-[var(--ink-faint)]">
                  / ${instance.max_spend_usd.toFixed(2)} cap
                </span>
              ) : null}
            </div>
          </div>
        </div>

        <div className="flex items-start gap-2">
          {instance.connection_mode === "ssh_tunnel" ? (
            <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
          ) : (
            <Globe className="mt-0.5 h-4 w-4 shrink-0 text-[var(--info-ink)]" />
          )}
          <div className="min-w-0">
            <div className="text-[var(--ink-muted)]">Endpoint</div>
            <div className="truncate font-mono text-[var(--ink)]">
              {instance.connection_mode === "ssh_tunnel"
                ? instance.tunnel_alive && instance.local_port
                  ? `SSH :${instance.local_port}`
                  : instance.backend_url || "Connecting..."
                : instance.backend_url || "Direct pending..."}
            </div>
          </div>
        </div>

        <div className="flex items-start gap-2">
          <Clock className="mt-0.5 h-4 w-4 shrink-0 text-[var(--ink-faint)]" />
          <div className="flex-1">
            <div className="flex items-center justify-between text-[var(--ink-muted)]">
              <span>Guardrails</span>
              {!isDestroyed && (
                <button
                  type="button"
                  onClick={() => setEditingIdle((v) => !v)}
                  className="text-[11px] font-medium text-[var(--accent)] hover:underline"
                >
                  {editingIdle ? "Close" : "Edit"}
                </button>
              )}
            </div>
            {editingIdle ? (
              <div className="mt-1.5 space-y-1.5">
                <div className="flex items-center gap-1">
                  <input
                    type="number"
                    min={0}
                    value={idleMins}
                    onChange={(e) => setIdleMins(Math.max(0, Number(e.target.value)))}
                    aria-label="Idle timeout minutes"
                    className="input-control w-14 px-1.5 py-0.5 text-xs"
                  />
                  <select
                    value={idleAction}
                    onChange={(e) => setIdleAction(e.target.value as "destroy" | "stop")}
                    aria-label="Idle action"
                    className="input-control px-1.5 py-0.5 text-xs"
                  >
                    <option value="destroy">destroy</option>
                    <option value="stop">stop</option>
                  </select>
                </div>
                <div className="flex items-center gap-1">
                  <input
                    type="number"
                    step="0.5"
                    min={0}
                    placeholder="Max $"
                    value={maxSpend}
                    onChange={(e) => setMaxSpend(e.target.value)}
                    aria-label="Max spend cap USD"
                    className="input-control w-20 px-1.5 py-0.5 text-xs"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      void runAction("idle", async () => {
                        const parsedCap = maxSpend.trim() ? Number(maxSpend) : null;
                        await api.updateIdle(
                          instance.id,
                          idleMins,
                          idleAction,
                          parsedCap && !Number.isNaN(parsedCap) ? parsedCap : null
                        );
                        setEditingIdle(false);
                      })
                    }
                    className="btn-primary px-2 py-0.5 text-[11px]"
                  >
                    Save
                  </button>
                </div>
              </div>
            ) : (
              <div className="font-mono font-medium tabular-nums text-[var(--ink)]">
                {instance.idle_timeout_minutes === 0
                  ? "Idle off"
                  : instance.status === "ready"
                    ? `${formatCountdown(instance.idle_remaining_seconds)} → ${instance.idle_action}`
                    : `${instance.idle_timeout_minutes}m ${instance.idle_action}`}
              </div>
            )}
          </div>
        </div>
      </div>
    </article>
  );
}
