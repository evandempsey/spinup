import { useEffect, useMemo, useState } from "react";
import { Check, Copy, RefreshCw, Search } from "lucide-react";
import { api, type ManagedInstance } from "../api";
import { ModalDialog } from "./ModalDialog";

interface LogDialogProps {
  instance: ManagedInstance | null;
  onClose: () => void;
}

export function LogDialog({ instance, onClose }: LogDialogProps) {
  const [logs, setLogs] = useState("");
  const [loading, setLoading] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [filterNoise, setFilterNoise] = useState(true);
  const [query, setQuery] = useState("");
  const [copied, setCopied] = useState(false);

  const load = async () => {
    if (!instance) return;
    setLoading(true);
    try {
      const res = await api.logs(instance.id, 400, filterNoise);
      setLogs(res.logs || "No log output yet.");
    } catch (err) {
      setLogs(`Failed to fetch logs: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!instance) return;
    void load();
    if (!autoRefresh) return;
    const id = setInterval(() => void load(), 4000);
    return () => clearInterval(id);
  }, [instance?.id, autoRefresh, filterNoise]);

  const filteredLogs = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return logs;
    return logs
      .split("\n")
      .filter((line) => line.toLowerCase().includes(q))
      .join("\n");
  }, [logs, query]);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(filteredLogs);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <ModalDialog
      open={Boolean(instance)}
      onClose={onClose}
      title={instance ? `Logs · ${instance.id}` : "Logs"}
      subtitle={instance ? `${instance.served_model_name} (${instance.status})` : undefined}
      footer={
        <div className="flex w-full flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4 text-xs text-[var(--ink-muted)]">
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={autoRefresh}
                onChange={(e) => setAutoRefresh(e.target.checked)}
              />
              Auto-refresh (4s)
            </label>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={filterNoise}
                onChange={(e) => setFilterNoise(e.target.checked)}
              />
              Hide Vast SSH noise
            </label>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-[var(--accent)]" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              Copy
            </button>
            <button
              type="button"
              onClick={() => void load()}
              disabled={loading}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-xs"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>
      }
    >
      <div className="space-y-3">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-faint)]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter log lines (e.g. error, Fetching, vllm, 1048576)..."
            className="input-control w-full py-1.5 pl-8 pr-3 text-xs"
          />
        </div>
        <pre className="terminal-surface max-h-[58vh] overflow-auto p-3.5 font-mono text-xs leading-relaxed whitespace-pre-wrap break-words">
          {filteredLogs || "Loading logs..."}
        </pre>
      </div>
    </ModalDialog>
  );
}
