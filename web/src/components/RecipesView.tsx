import { useId, useMemo, useState } from "react";
import {
  Ban,
  CheckCircle2,
  Copy,
  Flame,
  Loader2,
  Pencil,
  Plus,
  Rocket,
  Search,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import {
  api,
  isUncensoredRecipe,
  type BlockedHost,
  type PreflightReport,
  type Recipe,
} from "../api";
import { ModalDialog } from "./ModalDialog";

interface RecipesViewProps {
  recipes: Recipe[];
  blockedHosts: BlockedHost[];
  onRefresh: () => void;
  onLaunchRecipe: (recipeId: string) => void;
}

const LAB_DISPLAY_NAMES: Record<string, string> = {
  qwen: "Qwen",
  thinkingmachines: "Thinking Machines",
  openbmb: "OpenBMB",
  krafton: "KRAFTON",
  "zai-org": "Z.ai / GLM",
  thudm: "Z.ai / GLM",
  nvidia: "NVIDIA",
  "stepfun-ai": "StepFun",
  baidu: "Baidu ERNIE",
  minimaxai: "MiniMax",
  "deepseek-ai": "DeepSeek",
  openuncensored: "OpenUncensored",
  nokeepai: "nokeepai",
  "huihui-ai": "Huihui",
  sakamakismile: "Huihui (sakamakismile)",
  dealignai: "DealignAI",
  mistralai: "Mistral",
  "meta-llama": "Meta Llama",
  google: "Google",
};

function getRecipeOrg(recipe: Recipe): string {
  const slash = recipe.model_id.indexOf("/");
  return slash > 0 ? recipe.model_id.slice(0, slash) : "local";
}

function getRecipeLabLabel(recipe: Recipe): string {
  const org = getRecipeOrg(recipe);
  return LAB_DISPLAY_NAMES[org.toLowerCase()] ?? org;
}

function getRecipeSearchBlob(recipe: Recipe): string {
  const org = getRecipeOrg(recipe);
  const lab = getRecipeLabLabel(recipe);
  return [
    recipe.id,
    recipe.name,
    recipe.model_id,
    recipe.served_model_name || "",
    org,
    lab,
    recipe.engine,
    recipe.description,
    recipe.notes || "",
    ...(recipe.tags || []),
    ...(recipe.hardware.preferred_gpus || []),
    ...(recipe.hardware.allowed_gpus || []),
  ]
    .join(" ")
    .toLowerCase();
}

function formatContext(tokens: number): string {
  if (tokens >= 1048576) {
    const m = tokens / 1048576;
    return `${Number.isInteger(m) ? m : m.toFixed(1)}M ctx`;
  }
  if (tokens % 1024 === 0) return `${tokens / 1024}K ctx`;
  return `${Math.round(tokens / 1000)}K ctx`;
}

const BLANK_RECIPE: Recipe = {
  id: "my-custom-model",
  name: "My Custom Model (vLLM)",
  description: "Custom OpenAI & Anthropic compatible model recipe.",
  tags: ["custom"],
  model_id: "Qwen/Qwen3.8-27B-FP8",
  served_model_name: "my-custom-model",
  engine: "vllm",
  image: "vllm/vllm-openai:latest",
  port: 8000,
  anthropic_native: true,
  context_length: 131072,
  max_output_tokens: 32768,
  vision: false,
  env: {},
  args: ["--trust-remote-code", "--enable-prefix-caching", "--enable-auto-tool-choice"],
  hardware: {
    num_gpus: 1,
    min_vram_gb: 48,
    min_compute_capability: 8.9,
    min_host_ram_gb: 32,
    min_disk_gb: 120,
    min_inet_down_mbps: 500,
    min_reliability: 0.98,
    verified_only: true,
    max_dph: null,
    cpu_arch: "amd64",
    preferred_gpus: [],
    allowed_gpus: [],
    excluded_gpus: ["GB10"],
  },
  notes: "",
};

export function RecipesView({
  recipes,
  blockedHosts,
  onRefresh,
  onLaunchRecipe,
}: RecipesViewProps) {
  const [filter, setFilter] = useState<"all" | "stock" | "uncensored">("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [labFilter, setLabFilter] = useState<string>("all");
  const [engineFilter, setEngineFilter] = useState<string>("all");
  const [editing, setEditing] = useState<Recipe | null>(null);
  const [argsText, setArgsText] = useState("");
  const [envText, setEnvText] = useState("");
  const [tagsText, setTagsText] = useState("");
  const [allowedGpusText, setAllowedGpusText] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveErr, setSaveErr] = useState<string | null>(null);
  const [manualHostId, setManualHostId] = useState("");
  const [manualReason, setManualReason] = useState("");
  const [checkingRecipeId, setCheckingRecipeId] = useState<string | null>(null);
  const [preflightReports, setPreflightReports] = useState<Record<string, PreflightReport>>({});
  const [preflightErrors, setPreflightErrors] = useState<Record<string, string>>({});
  const searchInputId = useId();
  const labSelectId = useId();
  const engineSelectId = useId();

  const handlePreflightCheck = async (recipeId: string) => {
    setCheckingRecipeId(recipeId);
    setPreflightErrors((prev) => {
      const next = { ...prev };
      delete next[recipeId];
      return next;
    });
    try {
      const report = await api.checkRecipe(recipeId, { checkOffers: true });
      setPreflightReports((prev) => ({ ...prev, [recipeId]: report }));
    } catch (err) {
      setPreflightErrors((prev) => ({
        ...prev,
        [recipeId]: err instanceof Error ? err.message : String(err),
      }));
    } finally {
      setCheckingRecipeId(null);
    }
  };

  const uncensoredCount = useMemo(
    () => recipes.filter((r) => isUncensoredRecipe(r)).length,
    [recipes]
  );
  const stockCount = recipes.length - uncensoredCount;

  const labOptions = useMemo(() => {
    const counts = new Map<string, number>();
    for (const r of recipes) {
      const lab = getRecipeLabLabel(r);
      counts.set(lab, (counts.get(lab) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [recipes]);

  const engineOptions = useMemo(() => {
    const counts = new Map<string, number>();
    for (const r of recipes) {
      counts.set(r.engine, (counts.get(r.engine) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [recipes]);

  const hasActiveFilters =
    filter !== "all" ||
    searchQuery.trim().length > 0 ||
    labFilter !== "all" ||
    engineFilter !== "all";

  const clearFilters = () => {
    setFilter("all");
    setSearchQuery("");
    setLabFilter("all");
    setEngineFilter("all");
  };

  const filteredRecipes = useMemo(() => {
    const tokens = searchQuery
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);

    return recipes.filter((r) => {
      if (filter === "uncensored" && !isUncensoredRecipe(r)) return false;
      if (filter === "stock" && isUncensoredRecipe(r)) return false;
      if (labFilter !== "all" && getRecipeLabLabel(r) !== labFilter) return false;
      if (engineFilter !== "all" && r.engine !== engineFilter) return false;
      if (tokens.length > 0) {
        const blob = getRecipeSearchBlob(r);
        if (!tokens.every((tok) => blob.includes(tok))) return false;
      }
      return true;
    });
  }, [recipes, filter, searchQuery, labFilter, engineFilter]);

  const handleManualBlock = async () => {
    const trimmed = manualHostId.trim();
    if (!trimmed) return;
    await api.blockHost("vast", trimmed, manualReason.trim() || "Manually blocked");
    setManualHostId("");
    setManualReason("");
    onRefresh();
  };

  const openEditor = (recipe: Recipe) => {
    setEditing(structuredClone(recipe));
    setArgsText((recipe.args || []).join("\n"));
    setEnvText(
      Object.entries(recipe.env || {})
        .map(([k, v]) => `${k}=${v}`)
        .join("\n")
    );
    setTagsText((recipe.tags || []).join(", "));
    setAllowedGpusText((recipe.hardware.allowed_gpus || []).join(", "));
    setSaveErr(null);
  };

  const handleSave = async () => {
    if (!editing) return;
    setSaving(true);
    setSaveErr(null);
    try {
      const envObj: Record<string, string> = {};
      for (const line of envText.split("\n")) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.includes("=")) continue;
        const idx = trimmed.indexOf("=");
        envObj[trimmed.slice(0, idx).trim()] = trimmed.slice(idx + 1).trim();
      }
      const parsedArgs = argsText
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedAllowed = allowedGpusText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedTags = Array.from(
        new Set(
          tagsText
            .split(",")
            .map((s) => s.trim().toLowerCase())
            .filter(Boolean)
        )
      );

      const payload: Recipe = {
        ...editing,
        tags: parsedTags,
        env: envObj,
        args: parsedArgs,
        hardware: {
          ...editing.hardware,
          allowed_gpus: parsedAllowed,
        },
      };
      await api.saveRecipe(payload);
      setEditing(null);
      onRefresh();
    } catch (err) {
      setSaveErr(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (id: string) => {
    await api.deleteRecipe(id);
    onRefresh();
  };

  const handleUnblock = async (provider: string, hostId: string) => {
    await api.unblockHost(provider, hostId);
    onRefresh();
  };

  return (
    <div className="space-y-8">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-[var(--ink)]">Model Recipes</h2>
            <p className="text-xs text-[var(--ink-muted)]">
              Stored as YAML files in <code className="font-mono">recipes/</code>. Add, duplicate,
              or tweak serving flags directly from the UI.
            </p>
          </div>
          <button
            type="button"
            onClick={() => openEditor(BLANK_RECIPE)}
            className="btn-primary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" /> New Recipe
          </button>
        </div>

        <search
          aria-label="Search and filter model recipes"
          className="card flex flex-wrap items-center gap-2.5 p-3"
        >
          <div className="relative min-w-[220px] flex-1">
            <label htmlFor={searchInputId} className="sr-only">
              Search recipes by name, lab, model ID, or tag
            </label>
            <Search
              className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-faint)]"
              aria-hidden="true"
            />
            <input
              id={searchInputId}
              name="q"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by name, lab, model ID, tag, or GPU..."
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              enterKeyHint="search"
              className="input-control w-full py-1.5 pr-7 pl-8 text-xs"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Clear search query"
                className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded p-0.5 text-[var(--ink-faint)] hover:text-[var(--ink)]"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5">
              <label htmlFor={labSelectId} className="text-[11px] font-medium text-[var(--ink-muted)]">
                Lab
              </label>
              <select
                id={labSelectId}
                name="lab"
                value={labFilter}
                onChange={(e) => setLabFilter(e.target.value)}
                className="input-control px-2 py-1.5 text-xs"
              >
                <option value="all">All labs ({recipes.length})</option>
                {labOptions.map(([lab, count]) => (
                  <option key={lab} value={lab}>
                    {lab} ({count})
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1.5">
              <label
                htmlFor={engineSelectId}
                className="text-[11px] font-medium text-[var(--ink-muted)]"
              >
                Engine
              </label>
              <select
                id={engineSelectId}
                name="engine"
                value={engineFilter}
                onChange={(e) => setEngineFilter(e.target.value)}
                className="input-control px-2 py-1.5 text-xs"
              >
                <option value="all">All</option>
                {engineOptions.map(([engine, count]) => (
                  <option key={engine} value={engine}>
                    {engine} ({count})
                  </option>
                ))}
              </select>
            </div>

            <div
              role="group"
              aria-label="Filter by safety profile"
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-1 text-xs"
            >
              {(
                [
                  { id: "all", label: `All (${recipes.length})` },
                  { id: "stock", label: `Stock (${stockCount})` },
                  { id: "uncensored", label: `Uncensored (${uncensoredCount})` },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={filter === opt.id}
                  onClick={() => setFilter(opt.id)}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition ${
                    filter === opt.id
                      ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {opt.id === "uncensored" && (
                    <Flame className="h-3 w-3 text-[var(--warn-ink)]" aria-hidden="true" />
                  )}
                  {opt.label}
                </button>
              ))}
            </div>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={clearFilters}
                className="btn-secondary px-2.5 py-1.5 text-xs"
              >
                Reset
              </button>
            )}
          </div>
        </search>

        {hasActiveFilters && (
          <p role="status" aria-live="polite" className="text-xs text-[var(--ink-muted)]">
            Showing {filteredRecipes.length} of {recipes.length} recipes
          </p>
        )}
      </div>

      {filteredRecipes.length === 0 ? (
        <div className="card p-8 text-center">
          <p className="text-sm font-medium text-[var(--ink)]">No recipes match your filters</p>
          <p className="mt-1 text-xs text-[var(--ink-muted)]">
            Try a different lab, engine, or search term.
          </p>
          <button
            type="button"
            onClick={clearFilters}
            className="btn-secondary mt-3 px-3 py-1.5 text-xs"
          >
            Clear filters
          </button>
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
        {filteredRecipes.map((recipe) => {
          const uncensored = isUncensoredRecipe(recipe);
          const recommended = (recipe.tags || []).includes("recommended");
          return (
            <article key={recipe.id} className="card flex flex-col justify-between p-4">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-[var(--ink)]">{recipe.name}</h3>
                    <p className="mt-0.5 font-mono text-xs text-[var(--accent)]">
                      {recipe.model_id}
                    </p>
                  </div>
                  <div className="flex shrink-0 flex-wrap items-center justify-end gap-1.5">
                    {recipe.latest_verification?.passed && (
                      <span
                        style={{ background: "var(--accent-soft)", color: "var(--accent-ink)" }}
                        className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold"
                        title={`Verified ${new Date(recipe.latest_verification.verified_at * 1000).toLocaleDateString()} on ${recipe.latest_verification.gpu_name || "GPU"}${recipe.latest_verification.tokens_per_sec ? ` · ${recipe.latest_verification.tokens_per_sec.toFixed(1)} tok/s` : ""}`}
                      >
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" /> Verified
                      </span>
                    )}
                    {uncensored && (
                      <span
                        style={{ background: "var(--warn-soft)", color: "var(--warn-ink)" }}
                        className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-semibold"
                        title="Abliterated / uncensored weights"
                      >
                        <Flame className="h-3 w-3" /> Uncensored
                      </span>
                    )}
                    {recommended && !uncensored && (
                      <span
                        style={{ background: "var(--accent-soft)", color: "var(--accent-ink)" }}
                        className="rounded-md px-2 py-0.5 text-[11px] font-medium"
                      >
                        Recommended
                      </span>
                    )}
                    <span className="rounded-md bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
                      {recipe.engine}
                    </span>
                  </div>
                </div>

              <p className="mt-2 text-xs leading-relaxed text-[var(--ink-muted)]">
                {recipe.description}
              </p>

              <div className="mt-3 flex flex-wrap gap-1.5">
                <span
                  style={{ background: "var(--info-soft)", color: "var(--info-ink)" }}
                  className="rounded-md px-2 py-0.5 font-mono text-[11px] font-medium"
                >
                  {formatContext(recipe.context_length)}
                </span>
                <span className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] tabular-nums text-[var(--ink)]">
                  {recipe.hardware.num_gpus}× ≥{recipe.hardware.min_vram_gb}GB VRAM
                </span>
                <span className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] tabular-nums text-[var(--ink)]">
                  CC ≥{recipe.hardware.min_compute_capability}
                </span>
                <span className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] tabular-nums text-[var(--ink)]">
                  ≥{recipe.hardware.min_host_ram_gb}GB RAM
                </span>
                <span className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] tabular-nums text-[var(--ink)]">
                  {recipe.hardware.min_disk_gb}GB disk
                </span>
                {recipe.vision && (
                  <span className="rounded-md border border-[var(--border)] bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] text-[var(--ink)]">
                    Vision
                  </span>
                )}
                {uncensored && (recipe.tags || []).includes("abliterated") && (
                  <span
                    style={{ background: "var(--warn-soft)", color: "var(--warn-ink)" }}
                    className="rounded-md px-2 py-0.5 text-[11px] font-medium"
                  >
                    Abliterated
                  </span>
                )}
              </div>

              {recipe.notes && (
                <p className="mt-3 rounded-lg bg-[var(--bg-subtle)] p-2.5 text-[11px] text-[var(--ink-muted)]">
                  {recipe.notes}
                </p>
              )}

              {recipe.latest_verification && (
                <div className="mt-2.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--ink-muted)]">
                  <span
                    className={
                      recipe.latest_verification.passed
                        ? "font-semibold text-[var(--accent-ink)]"
                        : "font-semibold text-[var(--danger-ink)]"
                    }
                  >
                    {recipe.latest_verification.passed ? "Verified" : "Verify failed"} (
                    {recipe.latest_verification.passed_count}/
                    {recipe.latest_verification.total_count})
                  </span>
                  {recipe.latest_verification.gpu_name && (
                    <span>{recipe.latest_verification.gpu_name}</span>
                  )}
                  {recipe.latest_verification.tokens_per_sec != null && (
                    <span>{recipe.latest_verification.tokens_per_sec.toFixed(1)} tok/s</span>
                  )}
                  {recipe.latest_verification.actual_context_length != null && (
                    <span>{formatContext(recipe.latest_verification.actual_context_length)}</span>
                  )}
                </div>
              )}

              {preflightErrors[recipe.id] && (
                <div
                  role="status"
                  style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
                  className="mt-2.5 rounded-lg p-2.5 text-[11px]"
                >
                  Pre-flight check failed: {preflightErrors[recipe.id]}
                </div>
              )}

              {preflightReports[recipe.id] && (
                <div
                  role="status"
                  style={{
                    background: preflightReports[recipe.id].passed
                      ? preflightReports[recipe.id].warnings > 0
                        ? "var(--warn-soft)"
                        : "var(--accent-soft)"
                      : "var(--danger-soft)",
                    color: preflightReports[recipe.id].passed
                      ? preflightReports[recipe.id].warnings > 0
                        ? "var(--warn-ink)"
                        : "var(--accent-ink)"
                      : "var(--danger-ink)",
                  }}
                  className="mt-2.5 space-y-1.5 rounded-lg p-2.5 text-[11px]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">
                      Pre-flight {preflightReports[recipe.id].passed ? "PASS" : "FAIL"}
                      {preflightReports[recipe.id].warnings > 0
                        ? ` (${preflightReports[recipe.id].warnings} warn)`
                        : ""}
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setPreflightReports((prev) => {
                          const next = { ...prev };
                          delete next[recipe.id];
                          return next;
                        })
                      }
                      className="underline opacity-80 hover:opacity-100"
                    >
                      Dismiss
                    </button>
                  </div>
                  <ul className="space-y-0.5">
                    {preflightReports[recipe.id].checks.map((c) => (
                      <li key={c.name} className="flex flex-wrap gap-1.5">
                        <span className="font-mono font-semibold uppercase">[{c.status}]</span>
                        <span className="font-medium">{c.label}:</span>
                        <span className="opacity-90">{c.detail}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-3">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  disabled={checkingRecipeId === recipe.id}
                  onClick={() => void handlePreflightCheck(recipe.id)}
                  title="Run free pre-flight check (bash syntax, HF weights/VRAM, config, Docker tag, offers)"
                  className="btn-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px]"
                >
                  {checkingRecipeId === recipe.id ? (
                    <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                  ) : (
                    <ShieldCheck className="h-3 w-3 text-[var(--accent)]" aria-hidden="true" />
                  )}
                  Check
                </button>
                <button
                  type="button"
                  onClick={() => openEditor(recipe)}
                  className="btn-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px]"
                >
                  <Pencil className="h-3 w-3" aria-hidden="true" /> Edit
                </button>
                <button
                  type="button"
                  onClick={() =>
                    openEditor({
                      ...recipe,
                      id: `${recipe.id}-copy`,
                      name: `${recipe.name} (Copy)`,
                    })
                  }
                  className="btn-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px]"
                >
                  <Copy className="h-3 w-3" /> Duplicate
                </button>
                <button
                  type="button"
                  onClick={() => void handleDelete(recipe.id)}
                  title="Delete recipe YAML"
                  className="rounded-md p-1 text-[var(--ink-faint)] hover:bg-[var(--danger-soft)] hover:text-[var(--danger-ink)]"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
                <button
                  type="button"
                  onClick={() => onLaunchRecipe(recipe.id)}
                  className="btn-primary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
                >
                  <Rocket className="h-3.5 w-3.5" /> Browse Offers
                </button>
              </div>
            </article>
          );
        })}
        </div>
      )}

      {/* Blocked Hosts Panel */}
      <section className="card p-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-[var(--ink)]">
              <Ban className="h-4 w-4 text-[var(--ink-faint)]" /> Blocked Cloud Hosts
            </h3>
            <p className="text-xs text-[var(--ink-muted)]">
              Flaky Vast.ai machines you chose to avoid are automatically excluded from offer
              searches.
            </p>
          </div>
          <span className="rounded-full bg-[var(--bg-subtle)] px-2.5 py-0.5 font-mono text-xs text-[var(--ink-muted)]">
            {blockedHosts.length}
          </span>
        </div>

        {blockedHosts.length === 0 ? (
          <p className="mt-3 text-xs text-[var(--ink-faint)]">
            No hosts blocked. Click <strong>Avoid Host</strong> on any instance, past session,
            metrics row, or offer — or add a Vast host ID below.
          </p>
        ) : (
          <div className="mt-3 divide-y divide-[var(--border)] rounded-lg border border-[var(--border)]">
            {blockedHosts.map((bh) => (
              <div
                key={`${bh.provider}-${bh.host_id}`}
                className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
                    {bh.provider}
                  </span>
                  <span className="font-mono font-medium text-[var(--ink)]">{bh.host_id}</span>
                  {bh.reason && <span className="text-[var(--ink-muted)]">· {bh.reason}</span>}
                </div>
                <button
                  type="button"
                  onClick={() => void handleUnblock(bh.provider, bh.host_id)}
                  className="btn-secondary px-2 py-1 text-[11px]"
                >
                  Unblock
                </button>
              </div>
            ))}
          </div>
        )}

        <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[var(--border)] pt-3">
          <input
            type="text"
            value={manualHostId}
            onChange={(e) => setManualHostId(e.target.value)}
            placeholder="Vast Host ID (e.g. 88261)"
            className="input-control w-44 px-2.5 py-1.5 font-mono text-xs"
          />
          <input
            type="text"
            value={manualReason}
            onChange={(e) => setManualReason(e.target.value)}
            placeholder="Reason (optional)"
            className="input-control min-w-[180px] flex-1 px-2.5 py-1.5 text-xs"
          />
          <button
            type="button"
            disabled={!manualHostId.trim()}
            onClick={() => void handleManualBlock()}
            className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
          >
            <Ban className="h-3.5 w-3.5" /> Block Host
          </button>
        </div>
      </section>

      {/* In-UI Recipe Editor Modal */}
      <ModalDialog
        open={Boolean(editing)}
        onClose={() => setEditing(null)}
        title={editing ? `Recipe Editor · ${editing.id}` : "Recipe Editor"}
        subtitle="Saves cleanly as a YAML file in recipes/."
        footer={
          <>
            <button
              type="button"
              onClick={() => setEditing(null)}
              className="btn-secondary px-3.5 py-2 text-xs"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => void handleSave()}
              className="btn-primary px-4 py-2 text-xs"
            >
              {saving ? "Saving..." : "Save Recipe YAML"}
            </button>
          </>
        }
      >
        {editing && (
          <div className="space-y-4 text-xs">
            {saveErr && (
              <div
                style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
                className="rounded-lg p-3"
              >
                {saveErr}
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">Recipe ID (slug)</span>
                <input
                  value={editing.id}
                  onChange={(e) => setEditing({ ...editing, id: e.target.value })}
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">Display Name</span>
                <input
                  value={editing.name}
                  onChange={(e) => setEditing({ ...editing, name: e.target.value })}
                  className="input-control w-full px-2.5 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">Hugging Face Model ID</span>
                <input
                  value={editing.model_id}
                  onChange={(e) => setEditing({ ...editing, model_id: e.target.value })}
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">Served Model Alias</span>
                <input
                  value={editing.served_model_name || ""}
                  onChange={(e) => setEditing({ ...editing, served_model_name: e.target.value })}
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">Docker Image</span>
                <input
                  value={editing.image}
                  onChange={(e) => setEditing({ ...editing, image: e.target.value })}
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <div className="grid grid-cols-3 gap-2">
                <label className="space-y-1">
                  <span className="font-medium text-[var(--ink-muted)]">Engine</span>
                  <select
                    value={editing.engine}
                    onChange={(e) =>
                      setEditing({ ...editing, engine: e.target.value as Recipe["engine"] })
                    }
                    className="input-control w-full px-2 py-1.5"
                  >
                    <option value="vllm">vllm</option>
                    <option value="sglang">sglang</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[var(--ink-muted)]">Context</span>
                  <input
                    type="number"
                    value={editing.context_length}
                    onChange={(e) =>
                      setEditing({ ...editing, context_length: Number(e.target.value) || 32768 })
                    }
                    className="input-control w-full px-2 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium text-[var(--ink-muted)]">Max Out</span>
                  <input
                    type="number"
                    value={editing.max_output_tokens}
                    onChange={(e) =>
                      setEditing({ ...editing, max_output_tokens: Number(e.target.value) || 8192 })
                    }
                    className="input-control w-full px-2 py-1.5 font-mono"
                  />
                </label>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-3 sm:grid-cols-6">
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-muted)]">GPUs</span>
                <input
                  type="number"
                  min={1}
                  value={editing.hardware.num_gpus}
                  onChange={(e) =>
                    setEditing({
                      ...editing,
                      hardware: { ...editing.hardware, num_gpus: Number(e.target.value) || 1 },
                    })
                  }
                  className="input-control w-full px-2 py-1 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-muted)]">Min VRAM</span>
                <input
                  type="number"
                  value={editing.hardware.min_vram_gb}
                  onChange={(e) =>
                    setEditing({
                      ...editing,
                      hardware: { ...editing.hardware, min_vram_gb: Number(e.target.value) || 24 },
                    })
                  }
                  className="input-control w-full px-2 py-1 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-muted)]">Min CC</span>
                <input
                  type="number"
                  step="0.1"
                  value={editing.hardware.min_compute_capability}
                  onChange={(e) =>
                    setEditing({
                      ...editing,
                      hardware: {
                        ...editing.hardware,
                        min_compute_capability: Number(e.target.value) || 8.0,
                      },
                    })
                  }
                  className="input-control w-full px-2 py-1 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-muted)]">Host RAM</span>
                <input
                  type="number"
                  value={editing.hardware.min_host_ram_gb}
                  onChange={(e) =>
                    setEditing({
                      ...editing,
                      hardware: {
                        ...editing.hardware,
                        min_host_ram_gb: Number(e.target.value) || 32,
                      },
                    })
                  }
                  className="input-control w-full px-2 py-1 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-muted)]">Disk GB</span>
                <input
                  type="number"
                  value={editing.hardware.min_disk_gb}
                  onChange={(e) =>
                    setEditing({
                      ...editing,
                      hardware: { ...editing.hardware, min_disk_gb: Number(e.target.value) || 100 },
                    })
                  }
                  className="input-control w-full px-2 py-1 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[11px] text-[var(--ink-muted)]">Min Mbps</span>
                <input
                  type="number"
                  value={editing.hardware.min_inet_down_mbps}
                  onChange={(e) =>
                    setEditing({
                      ...editing,
                      hardware: {
                        ...editing.hardware,
                        min_inet_down_mbps: Number(e.target.value) || 300,
                      },
                    })
                  }
                  className="input-control w-full px-2 py-1 font-mono"
                />
              </label>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">
                  Tags (comma-separated)
                </span>
                <input
                  value={tagsText}
                  onChange={(e) => setTagsText(e.target.value)}
                  placeholder="coding, moe, uncensored, abliterated"
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">
                  Allowed GPUs (comma-separated, optional)
                </span>
                <input
                  value={allowedGpusText}
                  onChange={(e) => setAllowedGpusText(e.target.value)}
                  placeholder="RTX PRO 6000, H100 SXM"
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex items-center gap-1.5 text-[var(--ink)]">
                <input
                  type="checkbox"
                  checked={editing.vision}
                  onChange={(e) => setEditing({ ...editing, vision: e.target.checked })}
                />
                Vision capable
              </label>
              <label className="inline-flex items-center gap-1.5 text-[var(--ink)]">
                <input
                  type="checkbox"
                  checked={editing.anthropic_native}
                  onChange={(e) => setEditing({ ...editing, anthropic_native: e.target.checked })}
                />
                Anthropic native
              </label>
              <label className="inline-flex items-center gap-1.5 text-[var(--ink)]">
                <input
                  type="checkbox"
                  checked={tagsText
                    .split(",")
                    .map((t) => t.trim().toLowerCase())
                    .some((t) => t === "uncensored" || t === "abliterated")}
                  onChange={(e) => {
                    const current = tagsText
                      .split(",")
                      .map((t) => t.trim().toLowerCase())
                      .filter(Boolean);
                    const next = e.target.checked
                      ? Array.from(new Set([...current, "uncensored", "abliterated"]))
                      : current.filter((t) => t !== "uncensored" && t !== "abliterated");
                    setTagsText(next.join(", "));
                  }}
                />
                Uncensored / Abliterated
              </label>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">
                  Engine CLI Args (one token per line)
                </span>
                <textarea
                  rows={6}
                  value={argsText}
                  onChange={(e) => setArgsText(e.target.value)}
                  className="input-control w-full p-2.5 font-mono text-[11px]"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-[var(--ink-muted)]">
                  Environment Variables (KEY=VALUE per line)
                </span>
                <textarea
                  rows={6}
                  value={envText}
                  onChange={(e) => setEnvText(e.target.value)}
                  placeholder="VLLM_USE_RUST_FRONTEND=1"
                  className="input-control w-full p-2.5 font-mono text-[11px]"
                />
              </label>
            </div>
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
