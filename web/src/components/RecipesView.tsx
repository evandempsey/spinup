import { useState } from "react";
import { Ban, Copy, Pencil, Plus, Rocket, Trash2 } from "lucide-react";
import { api, type BlockedHost, type Recipe } from "../api";
import { ModalDialog } from "./ModalDialog";

interface RecipesViewProps {
  recipes: Recipe[];
  blockedHosts: BlockedHost[];
  onRefresh: () => void;
  onLaunchRecipe: (recipeId: string) => void;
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
  model_id: "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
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
  const [editing, setEditing] = useState<Recipe | null>(null);
  const [argsText, setArgsText] = useState("");
  const [envText, setEnvText] = useState("");
  const [allowedGpusText, setAllowedGpusText] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveErr, setSaveErr] = useState<string | null>(null);
  const [manualHostId, setManualHostId] = useState("");
  const [manualReason, setManualReason] = useState("");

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

      const payload: Recipe = {
        ...editing,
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
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-[var(--ink)]">Model Recipes</h2>
          <p className="text-xs text-[var(--ink-muted)]">
            Stored as YAML files in <code className="font-mono">recipes/</code>. Add, duplicate, or
            tweak serving flags directly from the UI.
          </p>
        </div>
        <button
          type="button"
          onClick={() => openEditor(BLANK_RECIPE)}
          className="btn-primary inline-flex items-center gap-1.5 px-3.5 py-2 text-xs"
        >
          <Plus className="h-3.5 w-3.5" /> New Recipe
        </button>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        {recipes.map((recipe) => (
          <article key={recipe.id} className="card flex flex-col justify-between p-4">
            <div>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[var(--ink)]">{recipe.name}</h3>
                  <p className="mt-0.5 font-mono text-xs text-[var(--accent)]">{recipe.model_id}</p>
                </div>
                <span className="rounded-md bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--ink-muted)]">
                  {recipe.engine}
                </span>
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
              </div>

              {recipe.notes && (
                <p className="mt-3 rounded-lg bg-[var(--bg-subtle)] p-2.5 text-[11px] text-[var(--ink-muted)]">
                  {recipe.notes}
                </p>
              )}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-3">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => openEditor(recipe)}
                  className="btn-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px]"
                >
                  <Pencil className="h-3 w-3" /> Edit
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
        ))}
      </div>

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
                  Allowed GPUs (comma-separated, optional)
                </span>
                <input
                  value={allowedGpusText}
                  onChange={(e) => setAllowedGpusText(e.target.value)}
                  placeholder="RTX PRO 6000, H100 SXM"
                  className="input-control w-full px-2.5 py-1.5 font-mono"
                />
              </label>
              <div className="flex items-end gap-4 pb-1.5">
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
              </div>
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
