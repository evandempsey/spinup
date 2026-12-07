import { useCallback, useEffect, useState, type MouseEvent } from "react";
import {
  Activity,
  AlertTriangle,
  Ban,
  BarChart3,
  BookOpen,
  Check,
  Copy,
  History,
  Plug,
  RefreshCw,
  Rocket,
  Server,
} from "lucide-react";
import {
  api,
  type AccountStatus,
  type BlockedHost,
  type HealthStatus,
  type ManagedInstance,
  type Recipe,
  type RuntimeSettings,
} from "./api";
import { AgentSnippets } from "./components/AgentSnippets";
import { BrandMark } from "./components/BrandMark";
import { InstanceCard } from "./components/InstanceCard";
import { LaunchDialog } from "./components/LaunchDialog";
import { LogDialog } from "./components/LogDialog";
import { MetricsView } from "./components/MetricsView";
import { ModalDialog } from "./components/ModalDialog";
import { RecipesView } from "./components/RecipesView";
import { RequestInspector } from "./components/RequestInspector";
import { ThemeToggle } from "./components/ThemeToggle";

type View = "instances" | "requests" | "metrics" | "recipes";

const VIEW_PATHS: Record<View, string> = {
  instances: "/instances",
  requests: "/requests",
  metrics: "/metrics",
  recipes: "/recipes",
};

function viewFromPathname(pathname: string): View {
  const seg = pathname.replace(/^\/+|\/+$/g, "").split("/")[0]?.toLowerCase();
  if (seg === "requests" || seg === "metrics" || seg === "recipes" || seg === "instances") {
    return seg;
  }
  return "instances";
}

export function App() {
  const [view, setView] = useState<View>(() => viewFromPathname(window.location.pathname));
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [providersStatus, setProvidersStatus] = useState<Record<string, AccountStatus>>({});
  const [recipes, setRecipes] = useState<Recipe[]>([]);
  const [instances, setInstances] = useState<ManagedInstance[]>([]);
  const [historyInstances, setHistoryInstances] = useState<ManagedInstance[]>([]);
  const [showHistory, setShowHistory] = useState(false);
  const [blockedHosts, setBlockedHosts] = useState<BlockedHost[]>([]);
  const [runtimeSettings, setRuntimeSettings] = useState<RuntimeSettings | null>(null);
  const [syncing, setSyncing] = useState(false);

  const [launchOpen, setLaunchOpen] = useState(false);
  const [launchRecipeId, setLaunchRecipeId] = useState<string | undefined>(undefined);
  const [connectOpen, setConnectOpen] = useState(false);
  const [logInstance, setLogInstance] = useState<ManagedInstance | null>(null);
  const [addingSshKey, setAddingSshKey] = useState(false);
  const [sshKeyMsg, setSshKeyMsg] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  // Real browser history routing (refresh, back/forward, and middle-click all work)
  useEffect(() => {
    const onPopState = () => setView(viewFromPathname(window.location.pathname));
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigate = useCallback((next: View, e?: MouseEvent<HTMLAnchorElement>) => {
    if (e) {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
        return; // allow native new-tab / middle-click
      }
      e.preventDefault();
    }
    const targetPath = VIEW_PATHS[next];
    if (window.location.pathname !== targetPath) {
      window.history.pushState(null, "", targetPath);
    }
    setView(next);
  }, []);

  const refreshCore = useCallback(async () => {
    try {
      const [h, r, iAll, s, bh] = await Promise.all([
        api.health(),
        api.recipes(),
        api.instances(true),
        api.settings(),
        api.blockedHosts(),
      ]);
      setHealth(h);
      setRecipes(r.recipes);
      setInstances(iAll.instances.filter((x) => x.status !== "destroyed"));
      setHistoryInstances(iAll.instances.filter((x) => x.status === "destroyed").slice(0, 15));
      setRuntimeSettings(s);
      setBlockedHosts(bh.blocked_hosts);
    } catch {
      // keep existing UI state if polling momentarily fails
    }
  }, []);

  useEffect(() => {
    void refreshCore();
    void api
      .providers()
      .then((res) => setProvidersStatus(res.providers))
      .catch(() => {});
    const id = setInterval(() => void refreshCore(), 5000);
    return () => clearInterval(id);
  }, [refreshCore]);

  const handleManualSync = async () => {
    setSyncing(true);
    try {
      await api.syncInstances();
      await refreshCore();
    } finally {
      setSyncing(false);
    }
  };

  const openLaunch = (recipeId?: string) => {
    setLaunchRecipeId(recipeId);
    setLaunchOpen(true);
  };

  const handleToggleRouteUnknown = async (next: boolean) => {
    const updated = await api.updateSettings({ route_unknown_models_to_default: next });
    setRuntimeSettings(updated);
  };

  const handleAddLocalSshKey = async () => {
    setAddingSshKey(true);
    setSshKeyMsg(null);
    try {
      const res = await api.addSshKey();
      setProvidersStatus((prev) => ({ ...prev, vast: { ...res.account, configured: true } }));
      setSshKeyMsg(
        res.already_present
          ? `Key (${res.source}) was already registered on Vast.`
          : `Added ${res.source} to your Vast.ai account.`
      );
    } catch (err) {
      setSshKeyMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setAddingSshKey(false);
    }
  };

  const copyQuickCmd = async (cmd: string) => {
    await navigator.clipboard.writeText(cmd);
    setCopiedCmd(cmd);
    setTimeout(() => setCopiedCmd(null), 1500);
  };

  const vastAccount = providersStatus.vast;
  const runpodAccount = providersStatus.runpod;

  const activeBurn = instances
    .filter((i) => ["launching", "starting", "downloading", "ready"].includes(i.status))
    .reduce((sum, i) => sum + i.dph_total, 0);

  const readyInstance =
    instances.find((i) => i.status === "ready" && i.is_default) ||
    instances.find((i) => i.status === "ready");

  const navItems: Array<{ id: View; label: string; icon: typeof Server; badge?: number }> = [
    { id: "instances", label: "Instances", icon: Server, badge: instances.length },
    { id: "requests", label: "Requests", icon: Activity },
    { id: "metrics", label: "Metrics", icon: BarChart3 },
    { id: "recipes", label: "Recipes", icon: BookOpen, badge: recipes.length },
  ];

  return (
    <div className="min-h-dvh">
      {/* Header */}
      <header className="sticky top-0 z-10 border-b border-[var(--border)] bg-[var(--bg-surface)]/92 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <a
            href={VIEW_PATHS.instances}
            onClick={(e) => navigate("instances", e)}
            className="flex items-center gap-3 no-underline"
          >
            <BrandMark active={Boolean(readyInstance)} />
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-semibold tracking-tight text-[var(--ink)]">
                  Model Hosting
                </h1>
                {readyInstance ? (
                  <span
                    style={{ background: "var(--accent-soft)", color: "var(--accent-ink)" }}
                    className="hidden items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[11px] font-medium sm:inline-flex"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                    {readyInstance.served_model_name}
                  </span>
                ) : null}
              </div>
              <p className="text-[11px] text-[var(--ink-muted)]">
                Vast.ai & Runpod · OpenAI, Anthropic & Responses Proxy
              </p>
            </div>
          </a>

          <div className="flex flex-wrap items-center gap-2">
            {vastAccount?.connected && (
              <div className="rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1 text-xs text-[var(--ink-muted)]">
                Vast{" "}
                <span className="font-mono font-semibold tabular-nums text-[var(--accent)]">
                  ${Number(vastAccount.credit ?? vastAccount.balance ?? 0).toFixed(2)}
                </span>
              </div>
            )}

            {runpodAccount?.connected && (
              <div className="rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1 text-xs text-[var(--ink-muted)]">
                Runpod <span className="font-mono font-medium text-[var(--accent)]">ready</span>
              </div>
            )}

            <div className="rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1 font-mono text-xs tabular-nums text-[var(--ink-muted)]">
              Burn{" "}
              <span
                className="font-semibold"
                style={{ color: activeBurn > 0 ? "var(--warn-ink)" : "var(--ink-faint)" }}
              >
                ${activeBurn.toFixed(3)}/hr
              </span>
            </div>

            <button
              type="button"
              onClick={() => setConnectOpen(true)}
              className="btn-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs"
            >
              <Plug className="h-3.5 w-3.5" /> Connect Agent
            </button>

            <ThemeToggle />

            <button
              type="button"
              onClick={() => openLaunch(recipes[0]?.id)}
              className="btn-primary inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs"
            >
              <Rocket className="h-3.5 w-3.5" /> Spin Up Model
            </button>
          </div>
        </div>

        {/* Semantic primary navigation with real <a href> routes */}
        <nav
          aria-label="Primary"
          className="mx-auto flex max-w-6xl items-center gap-1 overflow-x-auto px-4 sm:px-6"
        >
          {navItems.map((item) => {
            const Icon = item.icon;
            const current = view === item.id;
            return (
              <a
                key={item.id}
                href={VIEW_PATHS[item.id]}
                aria-current={current ? "page" : undefined}
                onClick={(e) => navigate(item.id, e)}
                className={`nav-pill inline-flex shrink-0 items-center gap-2 px-3.5 py-2.5 text-xs font-medium no-underline transition ${
                  current
                    ? "text-[var(--accent)]"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
                {item.badge !== undefined && (
                  <span className="rounded-full bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[var(--ink-muted)]">
                    {item.badge}
                  </span>
                )}
              </a>
            );
          })}
        </nav>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        {health && !health.vast_configured && !health.runpod_configured && (
          <div
            style={{ background: "var(--warn-soft)", color: "var(--warn-ink)" }}
            className="flex items-start gap-3 rounded-xl border border-[var(--border)] p-4 text-xs"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <strong className="font-semibold">No cloud API key configured.</strong> Add{" "}
              <code className="font-mono font-semibold">VAST_API_KEY</code> (or{" "}
              <code className="font-mono font-semibold">RUNPOD_API_KEY</code>) to{" "}
              <code className="font-mono">.env</code> and restart{" "}
              <code className="font-mono">mh serve</code>.
            </div>
          </div>
        )}

        {vastAccount?.connected && vastAccount.ssh_keys_count === 0 && (
          <div
            style={{ background: "var(--warn-soft)", color: "var(--warn-ink)" }}
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border)] p-4 text-xs"
          >
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <strong className="font-semibold">No SSH key registered on Vast.ai.</strong> Add
                your local public key so encrypted SSH tunneling works automatically.
              </div>
            </div>
            <button
              type="button"
              disabled={addingSshKey}
              onClick={() => void handleAddLocalSshKey()}
              className="btn-primary px-3 py-1.5 text-xs"
            >
              {addingSshKey ? "Uploading..." : "Add Local SSH Key to Vast"}
            </button>
          </div>
        )}

        {sshKeyMsg && (
          <div className="card px-4 py-2.5 text-xs text-[var(--ink)]">{sshKeyMsg}</div>
        )}

        {view === "instances" && (
          <div className="space-y-5">
            {/* Compact quick-launch strip when a GPU is ready */}
            {readyInstance && (
              <div className="card flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span
                    style={{ background: "var(--accent-soft)", color: "var(--accent-ink)" }}
                    className="rounded-full px-2 py-0.5 font-semibold"
                  >
                    Active Proxy
                  </span>
                  <code className="font-mono text-[var(--ink)]">
                    {health?.proxy_anthropic_url || "http://127.0.0.1:41880"}
                  </code>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {[
                    "mh run kolega-code",
                    "mh run claude",
                    "mh run codex",
                    "mh run opencode",
                    "mh run pi",
                    "mh run omp",
                  ].map((cmd) => (
                    <button
                      key={cmd}
                      type="button"
                      onClick={() => void copyQuickCmd(cmd)}
                      className="btn-secondary inline-flex items-center gap-1.5 px-2.5 py-1 font-mono text-[11px]"
                    >
                      {copiedCmd === cmd ? (
                        <Check className="h-3 w-3 text-[var(--accent)]" />
                      ) : (
                        <Copy className="h-3 w-3 text-[var(--ink-faint)]" />
                      )}
                      {cmd}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-[var(--ink)]">Active & Stopped GPUs</h2>
              <button
                type="button"
                onClick={handleManualSync}
                disabled={syncing}
                className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${syncing ? "animate-spin" : ""}`} />
                Sync Cloud
              </button>
            </div>

            {instances.length === 0 ? (
              <div className="card border-dashed px-6 py-14 text-center">
                <div className="mx-auto flex justify-center">
                  <BrandMark active={false} />
                </div>
                <h3 className="mt-3 text-sm font-semibold text-[var(--ink)]">No GPUs running</h3>
                <p className="mx-auto mt-1 max-w-md text-xs text-[var(--ink-muted)]">
                  Spin up <span className="font-mono text-[var(--ink)]">Qwen4-35B-A3B-FP8</span>{" "}
                  with full 1M context on a single 96 GB RTX PRO 6000 in one click.
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {recipes.slice(0, 3).map((r, idx) => (
                    <button
                      key={r.id}
                      type="button"
                      onClick={() => openLaunch(r.id)}
                      className={
                        idx === 0
                          ? "btn-primary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
                          : "btn-secondary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
                      }
                    >
                      <Rocket className="h-3.5 w-3.5" /> {r.id}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="space-y-3.5">
                {instances.map((inst) => (
                  <InstanceCard
                    key={inst.id}
                    instance={inst}
                    onChanged={() => void refreshCore()}
                    onOpenLogs={setLogInstance}
                  />
                ))}
              </div>
            )}

            {/* Collapsible Session History */}
            {historyInstances.length > 0 && (
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => setShowHistory((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--ink-muted)] hover:text-[var(--ink)]"
                >
                  <History className="h-3.5 w-3.5" />
                  {showHistory ? "Hide" : "Show"} Past GPU Sessions ({historyInstances.length})
                </button>
                {showHistory && (
                  <div className="card mt-2.5 divide-y divide-[var(--border)] overflow-hidden">
                    {historyInstances.map((h) => {
                      const isBlocked = Boolean(
                        h.host_id &&
                          blockedHosts.some(
                            (b) => b.provider === h.provider && b.host_id === h.host_id
                          )
                      );
                      return (
                        <div
                          key={h.id}
                          className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-xs"
                        >
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono text-[var(--ink-muted)]">{h.id}</span>
                            <span className="font-medium text-[var(--ink)]">
                              {h.served_model_name}
                            </span>
                            <span className="text-[var(--ink-muted)]">
                              {h.num_gpus}× {h.gpu_name}
                            </span>
                            {h.host_id && (
                              <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-faint)]">
                                host #{h.host_id}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-3 font-mono tabular-nums">
                            {h.provider === "vast" && h.host_id && (
                              <button
                                type="button"
                                onClick={async () => {
                                  if (isBlocked) {
                                    await api.unblockHost(h.provider, h.host_id);
                                  } else {
                                    await api.blockHost(
                                      h.provider,
                                      h.host_id,
                                      `Blacklisted from destroyed session ${h.id}`
                                    );
                                  }
                                  void refreshCore();
                                }}
                                style={
                                  isBlocked
                                    ? {
                                        background: "var(--danger-soft)",
                                        color: "var(--danger-ink)",
                                      }
                                    : undefined
                                }
                                className={
                                  isBlocked
                                    ? "inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-sans text-[11px] font-medium hover:opacity-85"
                                    : "btn-secondary inline-flex items-center gap-1 px-2 py-0.5 font-sans text-[11px]"
                                }
                                title={
                                  isBlocked
                                    ? `Click to unblock Vast host #${h.host_id}`
                                    : `Blacklist Vast host #${h.host_id} from future searches`
                                }
                              >
                                <Ban className="h-3 w-3" />
                                {isBlocked ? "Blocked (Unblock)" : "Avoid Host"}
                              </button>
                            )}
                            <span className="text-[var(--ink-faint)]">
                              {new Date(h.created_at * 1000).toLocaleDateString()}
                            </span>
                            <span className="font-semibold text-[var(--ink)]">
                              ${h.estimated_cost_usd.toFixed(3)}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {view === "requests" && <RequestInspector />}

        {view === "metrics" && (
          <MetricsView blockedHosts={blockedHosts} onBlockedChange={() => void refreshCore()} />
        )}

        {view === "recipes" && (
          <RecipesView
            recipes={recipes}
            blockedHosts={blockedHosts}
            onRefresh={() => void refreshCore()}
            onLaunchRecipe={(id) => openLaunch(id)}
          />
        )}
      </main>

      {/* Modals */}
      <LaunchDialog
        open={launchOpen}
        recipes={recipes}
        initialRecipeId={launchRecipeId}
        runpodConfigured={Boolean(health?.runpod_configured)}
        defaultIdleMinutes={health?.default_idle_timeout_minutes ?? 30}
        defaultIdleAction={health?.default_idle_action ?? "destroy"}
        defaultMaxSpend={health?.default_max_spend_usd ?? null}
        onClose={() => setLaunchOpen(false)}
        onLaunched={() => {
          navigate("instances");
          void refreshCore();
        }}
      />

      <ModalDialog
        open={connectOpen}
        onClose={() => setConnectOpen(false)}
        title="Connect Coding Agents"
        subtitle="Point Kolega Code, Claude Code, Codex, OpenCode, Pi, or OMP at your local proxy."
      >
        <AgentSnippets
          openaiUrl={health?.proxy_openai_url || "http://127.0.0.1:41880/v1"}
          anthropicUrl={health?.proxy_anthropic_url || "http://127.0.0.1:41880"}
          activeModel={health?.default_model || "qwen4-35b-a3b"}
          contextLength={
            readyInstance?.actual_context_length ??
            readyInstance?.effective_context_length ??
            health?.default_context_length ??
            262144
          }
          contextIsLive={Boolean(
            readyInstance?.actual_context_length ?? health?.default_actual_context_length
          )}
          vision={health?.default_vision ?? true}
          routeUnknown={runtimeSettings?.route_unknown_models_to_default ?? true}
          onToggleRouteUnknown={handleToggleRouteUnknown}
        />
      </ModalDialog>

      <LogDialog instance={logInstance} onClose={() => setLogInstance(null)} />
    </div>
  );
}
