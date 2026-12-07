import { useId, useState } from "react";
import { Check, Copy } from "lucide-react";

interface AgentSnippetsProps {
  openaiUrl: string;
  anthropicUrl: string;
  activeModel: string;
  contextLength: number;
  contextIsLive: boolean;
  vision: boolean;
  routeUnknown: boolean;
  onToggleRouteUnknown: (next: boolean) => void;
}

type SnippetTab = "launch" | "claude" | "codex" | "kolega" | "opencode" | "pi_omp";

export function AgentSnippets({
  openaiUrl,
  anthropicUrl,
  activeModel,
  contextLength,
  contextIsLive,
  vision,
  routeUnknown,
  onToggleRouteUnknown,
}: AgentSnippetsProps) {
  const [tab, setTab] = useState<SnippetTab>("launch");
  const [copied, setCopied] = useState(false);
  const baseId = useId();

  const snippets: Record<SnippetTab, string> = {
    launch: `# Installed globally as \`mh\` — run from any project directory:
mh run kolega-code
mh run claude
mh run codex
mh run opencode
mh run pi
mh run omp

# Target a specific directory or model, or preview exact flags:
mh run opencode --dir ~/git/my-project --model ${activeModel}
mh run pi --dry-run`,
    claude: `# Claude Code (or just run: mh run claude)
export ANTHROPIC_BASE_URL=${anthropicUrl}
export ANTHROPIC_API_KEY=local-proxy
export ANTHROPIC_MODEL=${activeModel}
claude --model ${activeModel}`,
    codex: `# OpenAI Codex CLI via /v1/responses (or just run: mh run codex)
OPENAI_API_KEY=local-proxy codex \\
  -c model_provider='"model-hosting"' \\
  -c model='"${activeModel}"' \\
  -c model_providers.model-hosting.name='"Model Hosting Proxy"' \\
  -c model_providers.model-hosting.base_url='"${openaiUrl}"' \\
  -c model_providers.model-hosting.wire_api='"responses"' \\
  -c model_providers.model-hosting.env_key='"OPENAI_API_KEY"'`,
    kolega: `# Kolega Code TUI (or just run: mh run kolega-code — auto-reads ${contextLength.toLocaleString()} ctx${contextIsLive ? " live from /v1/models" : ""})
kolega-code tui \\
  --endpoint-url ${openaiUrl} \\
  --endpoint-style openai_chat \\
  --endpoint-api-key local-proxy \\
  --provider custom:cli \\
  --model ${activeModel} \\
  --fast-provider custom:cli \\
  --fast-model ${activeModel} \\
  --endpoint-context ${contextLength} \\
  --endpoint-reasoning auto${vision ? " \\\n  --endpoint-vision" : ""}`,
    opencode: `# OpenCode (auto-injects ephemeral OPENCODE_CONFIG_CONTENT)
mh run opencode --dir ~/git/my-project

# Or pass a specific model:
mh run opencode --model ${activeModel}`,
    pi_omp: `# Pi & Oh-My-Pi (auto-registers 'model-hosting' provider & launches)
mh run pi --dir ~/git/my-project
mh run omp --dir ~/git/my-project

# Preview the exact config merge + CLI command:
mh run pi --dry-run
mh run omp --dry-run`,
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(snippets[tab]);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const tabItems: Array<{ id: SnippetTab; label: string }> = [
    { id: "launch", label: "mh run (All)" },
    { id: "kolega", label: "Kolega Code" },
    { id: "claude", label: "Claude Code" },
    { id: "codex", label: "Codex" },
    { id: "opencode", label: "OpenCode" },
    { id: "pi_omp", label: "Pi / OMP" },
  ];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-2">
        <div
          role="tablist"
          aria-label="Agent endpoint configuration snippets"
          className="flex items-center gap-1 overflow-x-auto"
        >
          {tabItems.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              id={`${baseId}-tab-${item.id}`}
              aria-selected={tab === item.id}
              onClick={() => setTab(item.id)}
              className={`snippet-tab shrink-0 px-3 py-1.5 text-xs font-medium transition ${
                tab === item.id
                  ? "text-[var(--accent)]"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={handleCopy}
          className="btn-secondary inline-flex items-center gap-1.5 px-2.5 py-1 text-xs"
        >
          {copied ? (
            <Check className="h-3.5 w-3.5 text-[var(--accent)]" />
          ) : (
            <Copy className="h-3.5 w-3.5" />
          )}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>

      {tabItems.map((item) => (
        <div
          key={item.id}
          role="tabpanel"
          aria-labelledby={`${baseId}-tab-${item.id}`}
          hidden={tab !== item.id}
        >
          <pre className="terminal-surface overflow-x-auto p-3.5 font-mono text-xs leading-relaxed">
            {snippets[item.id]}
          </pre>
        </div>
      ))}

      <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[var(--ink-muted)]">
        <input
          type="checkbox"
          checked={routeUnknown}
          onChange={(e) => onToggleRouteUnknown(e.target.checked)}
        />
        Route unknown model names (e.g. <code className="font-mono">claude-sonnet-*</code>) to the
        default active GPU
      </label>
    </div>
  );
}
