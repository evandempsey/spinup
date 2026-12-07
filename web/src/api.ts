export interface HardwareRequirements {
  num_gpus: number;
  min_vram_gb: number;
  min_compute_capability: number;
  min_host_ram_gb: number;
  min_disk_gb: number;
  min_inet_down_mbps: number;
  min_reliability: number;
  verified_only: boolean;
  max_dph: number | null;
  cpu_arch?: string | null;
  preferred_gpus: string[];
  allowed_gpus?: string[];
  excluded_gpus?: string[];
}

export type CheckStatus = "pass" | "warn" | "fail" | "skip";

export interface CheckResult {
  name: string;
  label: string;
  status: CheckStatus;
  detail: string;
  duration_ms: number | null;
  metrics: Record<string, unknown>;
}

export interface PreflightReport {
  recipe_id: string;
  passed: boolean;
  warnings: number;
  failures: number;
  checks: CheckResult[];
  checked_at: number;
}

export interface VerificationReport {
  id?: string;
  recipe_id: string;
  instance_id: string;
  passed: boolean;
  passed_count: number;
  failed_count: number;
  warn_count: number;
  total_count: number;
  gpu_name: string | null;
  actual_context_length: number | null;
  tokens_per_sec: number | null;
  ttft_ms: number | null;
  spec_decode_accept_rate: number | null;
  checks: CheckResult[];
  verified_at: number;
}

export interface Recipe {
  id: string;
  name: string;
  description: string;
  tags: string[];
  model_id: string;
  served_model_name: string | null;
  engine: "vllm" | "sglang" | "custom";
  image: string;
  port: number;
  anthropic_native: boolean;
  context_length: number;
  max_output_tokens: number;
  vision: boolean;
  env?: Record<string, string>;
  args: string[];
  hardware: HardwareRequirements;
  notes: string;
  latest_verification?: VerificationReport | null;
}

export function isUncensoredRecipe(recipe: Pick<Recipe, "tags">): boolean {
  const lower = (recipe.tags || []).map((t) => t.toLowerCase());
  return lower.includes("uncensored") || lower.includes("abliterated");
}

export interface GPUOffer {
  provider: string;
  offer_id: string;
  host_id: string;
  gpu_name: string;
  num_gpus: number;
  vram_per_gpu_gb: number;
  total_vram_gb: number;
  compute_capability: number;
  host_ram_gb: number;
  disk_space_gb: number;
  inet_down_mbps: number;
  inet_up_mbps: number;
  dph_total: number;
  storage_cost_per_gb_month: number;
  reliability: number;
  verified: boolean;
  geolocation: string;
  direct_port_count: number;
  cpu_arch: string;
}

export interface ManagedInstance {
  id: string;
  provider: string;
  provider_instance_id: string;
  host_id: string;
  recipe_id: string;
  model_id: string;
  served_model_name: string;
  engine: string;
  anthropic_native: boolean;
  status: "launching" | "starting" | "downloading" | "ready" | "stopped" | "destroyed";
  startup_stage:
    | "provisioning"
    | "pulling_image"
    | "downloading_weights"
    | "loading_engine"
    | "ready"
    | "stopped"
    | "destroyed";
  status_detail: string;
  gpu_name: string;
  num_gpus: number;
  dph_total: number;
  disk_gb: number;
  connection_mode: "ssh_tunnel" | "direct";
  remote_port: number;
  local_port: number | null;
  backend_url: string | null;
  tunnel_alive: boolean;
  ssh_host: string | null;
  ssh_port: number | null;
  idle_timeout_minutes: number;
  idle_action: "destroy" | "stop";
  max_spend_usd: number | null;
  is_default: boolean;
  created_at: number;
  ready_at: number | null;
  last_request_at: number | null;
  destroyed_at: number | null;
  estimated_cost_usd: number;
  idle_seconds: number | null;
  idle_remaining_seconds: number | null;
  gpu_util: number | null;
  gpu_temp: number | null;
  vmem_usage_gb: number | null;
  vmem_total_gb: number | null;
  cpu_util: number | null;
  ram_usage_gb: number | null;
  ram_total_gb: number | null;
  prefix_cache_queries: number;
  prefix_cache_hits: number;
  prefix_cache_hit_rate_pct: number | null;
  kv_cache_usage_pct: number | null;
  kv_cache_size_tokens: number | null;
  spec_decode_accept_rate: number | null;
  actual_context_length: number | null;
  effective_context_length: number | null;
}

export interface BenchmarkResult {
  ok: boolean;
  status_code: number;
  ttft_ms: number | null;
  latency_ms: number;
  tokens_per_sec: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_detected: boolean;
  sample_text: string;
  error: string | null;
}

export interface BlockedHost {
  provider: string;
  host_id: string;
  reason: string;
  created_at: number;
}

export interface RequestLogSummary {
  id: string;
  created_at: number;
  instance_id: string | null;
  recipe_id: string | null;
  protocol: "openai" | "openai_responses" | "anthropic";
  endpoint: string;
  requested_model: string;
  resolved_model: string;
  stream: number;
  status_code: number;
  ttft_ms: number | null;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  tokens_per_sec: number | null;
  tool_calls_count: number;
  error: string | null;
}

export interface RequestLogDetail extends RequestLogSummary {
  request_body: string | null;
  response_body: string | null;
}

export interface HealthStatus {
  status: string;
  vast_configured: boolean;
  runpod_configured: boolean;
  hf_token_configured: boolean;
  providers: string[];
  proxy_openai_url: string;
  proxy_anthropic_url: string;
  active_instances: number;
  ready_instances: number;
  default_model: string | null;
  default_context_length: number | null;
  default_actual_context_length: number | null;
  default_vision: boolean | null;
  default_idle_timeout_minutes: number;
  default_idle_action: "destroy" | "stop";
  default_max_spend_usd: number | null;
  notifications_enabled: boolean;
}

export interface AccountStatus {
  provider: string;
  connected: boolean;
  configured?: boolean;
  email?: string;
  credit?: number;
  balance?: number;
  ssh_keys_count?: number;
  pods_count?: number;
  error?: string;
}

export interface MetricsBreakdownRow {
  key: string;
  host_id?: string;
  label: string;
  sublabel?: string;
  model?: string;
  gpu_name?: string;
  num_gpus?: number;
  provider?: string;
  status?: string;
  dph_total?: number;
  requests: number;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  avg_tok_s: number | null;
  avg_ttft_ms: number | null;
  spend_usd: number | null;
  usd_per_1m_tokens: number | null;
  usd_per_1m_input: number | null;
  usd_per_1m_output: number | null;
  all_in_usd_per_1m_input: number | null;
  all_in_usd_per_1m_output: number | null;
  usd_per_1m_output_all_in: number | null;
  input_time_pct: number | null;
  output_time_pct: number | null;
  active_compute_usd: number | null;
  gpu_utilization_pct: number | null;
  cache_hit_rate_pct: number | null;
}

export interface MetricsSummary {
  window_hours: number;
  group_by: "server" | "model" | "protocol" | "recipe";
  applied_filters: {
    model: string | null;
    instance_id: string | null;
    protocol: string | null;
  };
  filters: {
    models: string[];
    instances: Array<{
      id: string;
      served_model_name: string;
      gpu_name: string;
      num_gpus: number;
      provider: string;
      status: string;
      dph_total: number;
      accrued_cost_usd: number;
    }>;
  };
  requests: {
    total: number;
    errors: number;
    prompt_tokens: number;
    completion_tokens: number;
    cached_tokens: number;
    avg_ttft_ms: number | null;
    avg_latency_ms: number | null;
    avg_tokens_per_sec: number | null;
  };
  cache: {
    request_cached_tokens: number;
    request_prompt_tokens: number;
    request_hit_rate_pct: number | null;
    engine_queries: number;
    engine_hits: number;
    engine_hit_rate_pct: number | null;
    effective_hit_rate_pct: number | null;
    tokens_saved: number;
    avg_spec_decode_accept_rate: number | null;
    active_kv_cache_usage_pct: number | null;
  };
  spend: {
    total_usd: number;
    active_dph: number;
    effective_usd_per_1m_tokens: number | null;
    effective_usd_per_1m_input: number | null;
    effective_usd_per_1m_output: number | null;
    effective_all_in_usd_per_1m_input: number | null;
    effective_all_in_usd_per_1m_output: number | null;
    effective_usd_per_1m_output_all_in: number | null;
    input_time_pct: number | null;
    output_time_pct: number | null;
    active_compute_usd: number | null;
    gpu_utilization_pct: number | null;
  };
  breakdown: MetricsBreakdownRow[];
  timeseries: Array<{
    bucket_ts: number;
    requests: number;
    tokens: number;
    prompt_tokens?: number;
    cached_tokens?: number;
    cache_hit_rate_pct?: number | null;
    avg_tok_s: number | null;
    avg_ttft_ms: number | null;
  }>;
}

export interface RuntimeSettings {
  route_unknown_models_to_default: boolean;
  default_idle_timeout_minutes: number;
  default_idle_action: "destroy" | "stop";
  default_max_spend_usd: number | null;
  default_connection_mode: "ssh_tunnel" | "direct";
  notifications_enabled: boolean;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || data.error || msg;
    } catch {
      const txt = await res.text();
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => apiFetch<HealthStatus>("/api/health"),
  account: (provider = "vast") =>
    apiFetch<AccountStatus>(`/api/account?provider=${encodeURIComponent(provider)}`),
  providers: () => apiFetch<{ providers: Record<string, AccountStatus> }>("/api/providers"),
  addSshKey: (sshKey?: string) =>
    apiFetch<{
      source: string;
      already_present: boolean;
      ssh_keys_count: number;
      account: AccountStatus;
    }>("/api/account/ssh-key", {
      method: "POST",
      body: JSON.stringify(sshKey ? { ssh_key: sshKey } : {}),
    }),
  recipes: () => apiFetch<{ recipes: Recipe[] }>("/api/recipes"),
  saveRecipe: (recipe: Recipe) =>
    apiFetch<{ recipe: Recipe; path: string }>("/api/recipes", {
      method: "POST",
      body: JSON.stringify(recipe),
    }),
  deleteRecipe: (id: string) =>
    apiFetch<{ deleted: string }>(`/api/recipes/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  offers: (
    recipeId: string,
    opts?: {
      provider?: string;
      maxDph?: number;
      verifiedOnly?: boolean;
      region?: string;
      regionMode?: "prefer" | "only";
    }
  ) => {
    const params = new URLSearchParams({
      limit: "20",
      provider: opts?.provider || "vast",
    });
    if (opts?.maxDph) params.set("max_dph", String(opts.maxDph));
    if (opts?.verifiedOnly !== undefined) params.set("verified_only", String(opts.verifiedOnly));
    if (opts?.region && opts.region !== "all") {
      params.set("region", opts.region);
      if (opts?.regionMode) params.set("region_mode", opts.regionMode);
    }
    return apiFetch<{ recipe_id: string; provider: string; offers: GPUOffer[] }>(
      `/api/recipes/${encodeURIComponent(recipeId)}/offers?${params}`
    );
  },
  checkRecipe: (
    recipeId: string,
    opts?: { checkOffers?: boolean; provider?: string; region?: string }
  ) => {
    const params = new URLSearchParams();
    if (opts?.checkOffers !== undefined) params.set("check_offers", String(opts.checkOffers));
    if (opts?.provider) params.set("provider", opts.provider);
    if (opts?.region && opts.region !== "all") params.set("region", opts.region);
    const qs = params.toString();
    return apiFetch<PreflightReport>(
      `/api/recipes/${encodeURIComponent(recipeId)}/check${qs ? `?${qs}` : ""}`,
      { method: "POST" }
    );
  },
  blockedHosts: () => apiFetch<{ blocked_hosts: BlockedHost[] }>("/api/blocked-hosts"),
  blockHost: (provider: string, host_id: string, reason = "") =>
    apiFetch<{ blocked_hosts: BlockedHost[] }>("/api/blocked-hosts", {
      method: "POST",
      body: JSON.stringify({ provider, host_id, reason }),
    }),
  unblockHost: (provider: string, host_id: string) =>
    apiFetch<{ deleted: number; blocked_hosts: BlockedHost[] }>(
      `/api/blocked-hosts/${encodeURIComponent(provider)}/${encodeURIComponent(host_id)}`,
      { method: "DELETE" }
    ),
  instances: (includeDestroyed = false) =>
    apiFetch<{ instances: ManagedInstance[] }>(
      `/api/instances?include_destroyed=${includeDestroyed}`
    ),
  syncInstances: () =>
    apiFetch<{ instances: ManagedInstance[] }>("/api/instances/sync", { method: "POST" }),
  launch: (body: {
    recipe_id: string;
    provider?: string;
    offer_id?: string | null;
    idle_timeout_minutes?: number;
    idle_action?: "destroy" | "stop";
    max_spend_usd?: number | null;
    connection_mode?: "ssh_tunnel" | "direct";
    disk_gb?: number;
    make_default?: boolean;
  }) =>
    apiFetch<{ instance: ManagedInstance }>("/api/instances/launch", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  stopInstance: (id: string) =>
    apiFetch<{ instance: ManagedInstance }>(`/api/instances/${encodeURIComponent(id)}/stop`, {
      method: "POST",
    }),
  startInstance: (id: string) =>
    apiFetch<{ instance: ManagedInstance }>(`/api/instances/${encodeURIComponent(id)}/start`, {
      method: "POST",
    }),
  destroyInstance: (id: string) =>
    apiFetch<{ instance: ManagedInstance }>(`/api/instances/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  setDefaultInstance: (id: string) =>
    apiFetch<{ instance: ManagedInstance }>(`/api/instances/${encodeURIComponent(id)}/default`, {
      method: "POST",
    }),
  updateIdle: (
    id: string,
    idle_timeout_minutes: number,
    idle_action: "destroy" | "stop",
    max_spend_usd?: number | null
  ) =>
    apiFetch<{ instance: ManagedInstance }>(`/api/instances/${encodeURIComponent(id)}/idle`, {
      method: "PATCH",
      body: JSON.stringify({
        idle_timeout_minutes,
        idle_action,
        max_spend_usd: max_spend_usd ?? null,
        update_max_spend: true,
      }),
    }),
  benchmarkInstance: (id: string) =>
    apiFetch<BenchmarkResult>(`/api/instances/${encodeURIComponent(id)}/benchmark`, {
      method: "POST",
    }),
  verifyInstance: (id: string, only?: string) => {
    const qs = only ? `?only=${encodeURIComponent(only)}` : "";
    return apiFetch<VerificationReport>(
      `/api/instances/${encodeURIComponent(id)}/verify${qs}`,
      { method: "POST" }
    );
  },
  logs: (id: string, tail = 250, filterNoise = true) =>
    apiFetch<{ instance_id: string; logs: string; filter_noise: boolean }>(
      `/api/instances/${encodeURIComponent(id)}/logs?tail=${tail}&filter_noise=${filterNoise}`
    ),
  requests: (limit = 150) =>
    apiFetch<{ requests: RequestLogSummary[] }>(`/api/requests?limit=${limit}`),
  requestDetail: (id: string) =>
    apiFetch<{ request: RequestLogDetail }>(`/api/requests/${encodeURIComponent(id)}`),
  clearRequests: () => apiFetch<{ deleted: number }>("/api/requests", { method: "DELETE" }),
  metrics: (opts?: {
    hours?: number;
    model?: string;
    instanceId?: string;
    protocol?: string;
    groupBy?: "server" | "model" | "protocol" | "recipe";
  }) => {
    const params = new URLSearchParams();
    params.set("hours", String(opts?.hours ?? 24));
    if (opts?.model) params.set("model", opts.model);
    if (opts?.instanceId) params.set("instance_id", opts.instanceId);
    if (opts?.protocol) params.set("protocol", opts.protocol);
    if (opts?.groupBy) params.set("group_by", opts.groupBy);
    return apiFetch<MetricsSummary>(`/api/metrics?${params}`);
  },
  settings: () => apiFetch<RuntimeSettings>("/api/settings"),
  updateSettings: (body: Partial<RuntimeSettings>) =>
    apiFetch<RuntimeSettings>("/api/settings", {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
};
