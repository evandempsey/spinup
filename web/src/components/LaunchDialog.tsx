import { useEffect, useId, useRef, useState } from "react";
import { Ban, Flame, Loader2, RefreshCw, Rocket, ShieldCheck, Wifi } from "lucide-react";
import {
  api,
  isUncensoredRecipe,
  type GPUOffer,
  type ManagedInstance,
  type Recipe,
} from "../api";
import { ModalDialog } from "./ModalDialog";

interface LaunchDialogProps {
  open: boolean;
  recipes: Recipe[];
  initialRecipeId?: string;
  runpodConfigured: boolean;
  defaultIdleMinutes: number;
  defaultIdleAction: "destroy" | "stop";
  defaultMaxSpend: number | null;
  onClose: () => void;
  onLaunched: (instance: ManagedInstance) => void;
}

export function LaunchDialog({
  open,
  recipes,
  initialRecipeId,
  runpodConfigured,
  defaultIdleMinutes,
  defaultIdleAction,
  defaultMaxSpend,
  onClose,
  onLaunched,
}: LaunchDialogProps) {
  const [provider, setProvider] = useState<"vast" | "runpod">("vast");
  const [recipeId, setRecipeId] = useState(initialRecipeId || recipes[0]?.id || "");
  const [offers, setOffers] = useState<GPUOffer[]>([]);
  const [selectedOfferId, setSelectedOfferId] = useState<string>("");
  const [loadingOffers, setLoadingOffers] = useState(false);
  const [offerError, setOfferError] = useState<string | null>(null);

  const [maxDph, setMaxDph] = useState<string>("");
  const [verifiedOnly, setVerifiedOnly] = useState(true);
  const [region, setRegion] = useState<string>("all");
  const [regionMode, setRegionMode] = useState<"prefer" | "only">("prefer");
  const [idleMinutes, setIdleMinutes] = useState(defaultIdleMinutes);
  const [idleAction, setIdleAction] = useState<"destroy" | "stop">(defaultIdleAction);
  const [maxSpend, setMaxSpend] = useState<string>(
    defaultMaxSpend != null ? String(defaultMaxSpend) : ""
  );
  const [connectionMode, setConnectionMode] = useState<"ssh_tunnel" | "direct">("ssh_tunnel");
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);

  const fetchSeqRef = useRef(0);
  const wasOpenRef = useRef(false);
  const tableCaptionId = useId();
  const activeRecipe = recipes.find((r) => r.id === recipeId) || recipes[0];

  useEffect(() => {
    if (open && !wasOpenRef.current) {
      const next = initialRecipeId || recipes[0]?.id || "";
      if (next) setRecipeId(next);
    }
    wasOpenRef.current = open;
  }, [open, initialRecipeId, recipes]);

  const fetchOffers = async (targetRecipeId: string, targetProvider: "vast" | "runpod") => {
    if (!targetRecipeId) return;
    const seq = ++fetchSeqRef.current;
    setLoadingOffers(true);
    setOfferError(null);
    setOffers([]);
    setSelectedOfferId("");
    try {
      const parsedMax = maxDph.trim() ? Number(maxDph) : undefined;
      const res = await api.offers(targetRecipeId, {
        provider: targetProvider,
        maxDph: parsedMax && !Number.isNaN(parsedMax) ? parsedMax : undefined,
        verifiedOnly,
        region: region !== "all" ? region : undefined,
        regionMode,
      });
      if (seq !== fetchSeqRef.current) return;
      setOffers(res.offers);
      if (res.offers[0]) setSelectedOfferId(res.offers[0].offer_id);
    } catch (err) {
      if (seq !== fetchSeqRef.current) return;
      setOfferError(err instanceof Error ? err.message : String(err));
      setOffers([]);
    } finally {
      if (seq === fetchSeqRef.current) {
        setLoadingOffers(false);
      }
    }
  };

  useEffect(() => {
    if (open && recipeId) {
      void fetchOffers(recipeId, provider);
    }
  }, [open, recipeId, provider, verifiedOnly, region, regionMode]);

  const handleBlockOfferHost = async (offer: GPUOffer) => {
    if (!offer.host_id) return;
    await api.blockHost(offer.provider, offer.host_id, `Blocked from offer ${offer.offer_id}`);
    setOffers((prev) => prev.filter((o) => o.host_id !== offer.host_id));
    if (selectedOfferId === offer.offer_id) setSelectedOfferId("");
  };

  const handleLaunch = async () => {
    if (!recipeId) return;
    setLaunching(true);
    setLaunchError(null);
    try {
      const parsedCap = maxSpend.trim() ? Number(maxSpend) : null;
      const res = await api.launch({
        recipe_id: recipeId,
        provider,
        offer_id: selectedOfferId || null,
        idle_timeout_minutes: idleMinutes,
        idle_action: idleAction,
        max_spend_usd: parsedCap && !Number.isNaN(parsedCap) ? parsedCap : null,
        connection_mode: provider === "runpod" ? "direct" : connectionMode,
        make_default: true,
      });
      onLaunched(res.instance);
      onClose();
    } catch (err) {
      setLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  const selectedOffer = offers.find((o) => o.offer_id === selectedOfferId);

  return (
    <ModalDialog
      open={open}
      onClose={onClose}
      title="Spin Up Remote GPU Model"
      subtitle="Select a recipe, choose Vast.ai or Runpod, pick an offer, and set idle & spend guardrails."
      footer={
        <>
          <button type="button" onClick={onClose} className="btn-secondary px-3.5 py-2 text-xs">
            Cancel
          </button>
          <button
            type="button"
            disabled={launching || !recipeId}
            onClick={handleLaunch}
            className="btn-primary inline-flex items-center gap-2 px-4 py-2 text-xs"
          >
            {launching ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Rocket className="h-3.5 w-3.5" />
            )}
            {selectedOffer
              ? `Launch ${selectedOffer.num_gpus}× ${selectedOffer.gpu_name} ($${selectedOffer.dph_total.toFixed(2)}/hr)`
              : "Launch Best Matching GPU"}
          </button>
        </>
      }
    >
      <div className="space-y-4">
        {/* Provider + Recipe row */}
        <div className="grid gap-4 md:grid-cols-12">
          <div className="md:col-span-3">
            <label className="block text-xs font-medium text-[var(--ink-muted)]">Provider</label>
            <div className="mt-1.5 grid grid-cols-2 gap-1 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-1">
              <button
                type="button"
                onClick={() => setProvider("vast")}
                className={`rounded-md py-1.5 text-xs font-medium transition ${
                  provider === "vast"
                    ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                Vast.ai
              </button>
              <button
                type="button"
                onClick={() => setProvider("runpod")}
                title={runpodConfigured ? "Runpod Secure Cloud" : "Set RUNPOD_API_KEY in .env"}
                className={`rounded-md py-1.5 text-xs font-medium transition ${
                  provider === "runpod"
                    ? "bg-[var(--bg-surface)] text-[var(--ink)] shadow-xs"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                Runpod
              </button>
            </div>
          </div>

          <div className="md:col-span-9">
            <label className="block text-xs font-medium text-[var(--ink-muted)]">
              Model Recipe
            </label>
            <select
              autoFocus
              value={recipeId}
              onChange={(e) => setRecipeId(e.target.value)}
              className="input-control mt-1.5 w-full px-3 py-2 text-sm"
            >
              {recipes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                  {isUncensoredRecipe(r) ? " [Uncensored]" : ""}
                </option>
              ))}
            </select>
            {activeRecipe && (
              <div className="mt-1.5 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-xs text-[var(--ink-muted)]">
                {isUncensoredRecipe(activeRecipe) && (
                  <span
                    style={{ background: "var(--warn-soft)", color: "var(--warn-ink)" }}
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-semibold"
                  >
                    <Flame className="h-3 w-3" /> Uncensored
                  </span>
                )}
                <span className="font-mono text-[var(--ink)]">{activeRecipe.model_id}</span>
                <span>·</span>
                <span className="font-mono font-medium text-[var(--info-ink)]">
                  {activeRecipe.context_length >= 1048576
                    ? `${Math.round(activeRecipe.context_length / 1048576)}M`
                    : `${Math.round(activeRecipe.context_length / 1024)}K`}{" "}
                  ctx
                </span>
                <span>
                  · {activeRecipe.hardware.num_gpus}× ≥{activeRecipe.hardware.min_vram_gb}GB VRAM ·
                  ≥{activeRecipe.hardware.min_host_ram_gb}GB RAM · {activeRecipe.hardware.min_disk_gb}
                  GB disk
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Guardrails row */}
        <div className="grid grid-cols-2 gap-3 rounded-lg border border-[var(--border)] bg-[var(--bg-subtle)] p-3 sm:grid-cols-4">
          <div>
            <label className="block text-[11px] font-medium text-[var(--ink-muted)]">
              Idle Timeout (min)
            </label>
            <input
              type="number"
              min={0}
              max={1440}
              value={idleMinutes}
              onChange={(e) => setIdleMinutes(Math.max(0, Number(e.target.value)))}
              className="input-control mt-1 w-full px-2.5 py-1.5 text-xs"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-[var(--ink-muted)]">On Idle</label>
            <select
              value={idleAction}
              onChange={(e) => setIdleAction(e.target.value as "destroy" | "stop")}
              className="input-control mt-1 w-full px-2.5 py-1.5 text-xs"
            >
              <option value="destroy">Destroy ($0)</option>
              <option value="stop">Stop (keep disk)</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-[var(--ink-muted)]">
              Max Spend Cap ($)
            </label>
            <input
              type="number"
              step="0.5"
              min={0}
              placeholder="No cap"
              value={maxSpend}
              onChange={(e) => setMaxSpend(e.target.value)}
              className="input-control mt-1 w-full px-2.5 py-1.5 text-xs"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-[var(--ink-muted)]">
              Connection
            </label>
            <select
              disabled={provider === "runpod"}
              value={provider === "runpod" ? "direct" : connectionMode}
              onChange={(e) => setConnectionMode(e.target.value as "ssh_tunnel" | "direct")}
              className="input-control mt-1 w-full px-2.5 py-1.5 text-xs disabled:opacity-60"
            >
              <option value="ssh_tunnel">SSH Tunnel (auto-fallback)</option>
              <option value="direct">Direct Port (Bearer key)</option>
            </select>
          </div>
        </div>

        {/* Offer filter toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            {provider === "vast" && (
              <label className="inline-flex items-center gap-1.5 text-xs text-[var(--ink-muted)]">
                <input
                  type="checkbox"
                  checked={verifiedOnly}
                  onChange={(e) => setVerifiedOnly(e.target.checked)}
                />
                Verified hosts only
              </label>
            )}
            <div className="flex items-center gap-1.5 text-xs text-[var(--ink-muted)]">
              <span>Max $/hr:</span>
              <input
                type="number"
                step="0.25"
                min="0.1"
                placeholder="Any"
                value={maxDph}
                onChange={(e) => setMaxDph(e.target.value)}
                className="input-control w-20 px-2 py-1 text-xs"
              />
            </div>
            {provider === "vast" && (
              <div className="flex items-center gap-1.5 text-xs text-[var(--ink-muted)]">
                <span>Region:</span>
                <select
                  aria-label="Region filter"
                  value={region}
                  onChange={(e) => setRegion(e.target.value)}
                  className="input-control px-2 py-1 text-xs"
                >
                  <option value="all">All Regions</option>
                  <option value="eu">Europe</option>
                  <option value="na">North America</option>
                  <option value="us">United States</option>
                  <option value="apac">Asia-Pacific</option>
                </select>
                {region !== "all" && (
                  <select
                    aria-label="Region matching mode"
                    value={regionMode}
                    onChange={(e) => setRegionMode(e.target.value as "prefer" | "only")}
                    className="input-control px-2 py-1 text-xs"
                  >
                    <option value="prefer">Prioritize</option>
                    <option value="only">Only</option>
                  </select>
                )}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => void fetchOffers(recipeId, provider)}
            disabled={loadingOffers}
            className="btn-secondary inline-flex items-center gap-1.5 px-2.5 py-1 text-xs"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingOffers ? "animate-spin" : ""}`} />
            Refresh Offers
          </button>
        </div>

        {offerError && (
          <div
            style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
            className="rounded-lg px-3.5 py-2.5 text-xs"
          >
            {offerError}
          </div>
        )}
        {launchError && (
          <div
            style={{ background: "var(--danger-soft)", color: "var(--danger-ink)" }}
            className="rounded-lg px-3.5 py-2.5 text-xs"
          >
            {launchError}
          </div>
        )}

        {/* Live offers responsive table */}
        <div tabIndex={0} role="region" aria-labelledby={tableCaptionId} className="table-wrapper">
          <table className="data-table">
            <caption id={tableCaptionId} className="sr-only">
              Live {provider} GPU offers matching {activeRecipe?.name}
            </caption>
            <thead>
              <tr>
                <th scope="col">GPU</th>
                <th scope="col">VRAM</th>
                <th scope="col">Host RAM</th>
                <th scope="col">Download</th>
                <th scope="col">Reliability</th>
                <th scope="col">Location</th>
                <th scope="col">Price</th>
                {provider === "vast" && <th scope="col">Host</th>}
              </tr>
            </thead>
            <tbody>
              {loadingOffers ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-[var(--ink-muted)]">
                    <span className="inline-flex items-center gap-2">
                      <Loader2 className="h-4 w-4 animate-spin" /> Searching {provider} GPUs...
                    </span>
                  </td>
                </tr>
              ) : offers.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-[var(--ink-muted)]">
                    No matching offers found. Try unchecking verified hosts or raising max $/hr.
                  </td>
                </tr>
              ) : (
                offers.map((offer) => {
                  const isSelected = offer.offer_id === selectedOfferId;
                  return (
                    <tr
                      key={offer.offer_id}
                      onClick={() => setSelectedOfferId(offer.offer_id)}
                      style={isSelected ? { background: "var(--accent-soft)" } : undefined}
                      className="cursor-pointer"
                    >
                      <th scope="row">
                        <div className="flex items-center gap-2">
                          <input
                            type="radio"
                            name="gpu-offer"
                            checked={isSelected}
                            onChange={() => setSelectedOfferId(offer.offer_id)}
                          />
                          <span className="font-medium text-[var(--ink)]">
                            {offer.num_gpus}× {offer.gpu_name}
                          </span>
                          {offer.verified && (
                            <ShieldCheck
                              className="h-3.5 w-3.5 text-[var(--accent)]"
                              aria-label="Verified host"
                            />
                          )}
                        </div>
                      </th>
                      <td data-label="VRAM" className="tabular-nums">
                        {offer.total_vram_gb.toFixed(0)} GB{" "}
                        <span className="text-[var(--ink-faint)]">
                          (CC {offer.compute_capability})
                        </span>
                      </td>
                      <td data-label="Host RAM" className="tabular-nums">
                        {offer.host_ram_gb.toFixed(0)} GB
                      </td>
                      <td data-label="Download" className="tabular-nums">
                        <span className="inline-flex items-center gap-1">
                          <Wifi className="h-3 w-3 text-[var(--ink-faint)]" />
                          {offer.inet_down_mbps.toFixed(0)} Mbps
                        </span>
                      </td>
                      <td data-label="Reliability" className="tabular-nums">
                        {(offer.reliability * 100).toFixed(1)}%
                      </td>
                      <td data-label="Location" className="text-[var(--ink-muted)]">
                        {offer.geolocation || "—"}
                      </td>
                      <td
                        data-label="Price"
                        className="font-mono font-semibold tabular-nums text-[var(--accent)]"
                      >
                        ${offer.dph_total.toFixed(3)}/hr
                      </td>
                      {provider === "vast" && (
                        <td data-label="Host" onClick={(e) => e.stopPropagation()}>
                          {offer.host_id ? (
                            <button
                              type="button"
                              onClick={() => void handleBlockOfferHost(offer)}
                              title={`Block host ${offer.host_id}`}
                              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[var(--ink-faint)] hover:bg-[var(--danger-soft)] hover:text-[var(--danger-ink)]"
                            >
                              <Ban className="h-3 w-3" />
                            </button>
                          ) : (
                            "—"
                          )}
                        </td>
                      )}
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </ModalDialog>
  );
}
