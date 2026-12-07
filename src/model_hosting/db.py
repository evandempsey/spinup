"""Async SQLite storage for managed instances, proxy request logs, and settings."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS instances (
    id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    provider_instance_id TEXT NOT NULL,
    recipe_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    served_model_name TEXT NOT NULL,
    engine TEXT NOT NULL,
    anthropic_native INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    status_detail TEXT NOT NULL DEFAULT '',
    gpu_name TEXT NOT NULL DEFAULT '',
    num_gpus INTEGER NOT NULL DEFAULT 1,
    dph_total REAL NOT NULL DEFAULT 0.0,
    disk_gb REAL NOT NULL DEFAULT 0.0,
    connection_mode TEXT NOT NULL DEFAULT 'ssh_tunnel',
    remote_port INTEGER NOT NULL DEFAULT 8000,
    local_port INTEGER,
    direct_url TEXT,
    ssh_host TEXT,
    ssh_port INTEGER,
    api_key TEXT NOT NULL DEFAULT '',
    idle_timeout_minutes INTEGER NOT NULL DEFAULT 30,
    idle_action TEXT NOT NULL DEFAULT 'destroy',
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    ready_at REAL,
    last_request_at REAL,
    stopped_at REAL,
    destroyed_at REAL,
    accrued_cost_usd REAL NOT NULL DEFAULT 0.0,
    last_billed_at REAL NOT NULL,
    host_id TEXT NOT NULL DEFAULT '',
    max_spend_usd REAL,
    gpu_util REAL,
    gpu_temp REAL,
    vmem_usage_gb REAL,
    vmem_total_gb REAL,
    cpu_util REAL,
    ram_usage_gb REAL,
    ram_total_gb REAL,
    startup_stage TEXT NOT NULL DEFAULT 'provisioning',
    idle_warned INTEGER NOT NULL DEFAULT 0,
    prefix_cache_queries INTEGER NOT NULL DEFAULT 0,
    prefix_cache_hits INTEGER NOT NULL DEFAULT 0,
    prefix_cache_hit_rate_pct REAL,
    kv_cache_usage_pct REAL,
    kv_cache_size_tokens INTEGER,
    spec_decode_accept_rate REAL,
    actual_context_length INTEGER
);

CREATE INDEX IF NOT EXISTS idx_instances_status ON instances(status);
CREATE INDEX IF NOT EXISTS idx_instances_provider_id ON instances(provider, provider_instance_id);

CREATE TABLE IF NOT EXISTS blocked_hosts (
    provider TEXT NOT NULL,
    host_id TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (provider, host_id)
);

CREATE TABLE IF NOT EXISTS request_logs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    instance_id TEXT,
    recipe_id TEXT,
    protocol TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    resolved_model TEXT NOT NULL,
    stream INTEGER NOT NULL DEFAULT 0,
    status_code INTEGER NOT NULL,
    ttft_ms REAL,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    tokens_per_sec REAL,
    tool_calls_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    request_body TEXT,
    response_body TEXT
);

CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_request_logs_instance_id ON request_logs(instance_id);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recipe_verifications (
    id TEXT PRIMARY KEY,
    recipe_id TEXT NOT NULL,
    instance_id TEXT NOT NULL,
    passed INTEGER NOT NULL,
    passed_count INTEGER NOT NULL,
    failed_count INTEGER NOT NULL DEFAULT 0,
    warn_count INTEGER NOT NULL DEFAULT 0,
    total_count INTEGER NOT NULL,
    gpu_name TEXT,
    actual_context_length INTEGER,
    tokens_per_sec REAL,
    ttft_ms REAL,
    spec_decode_accept_rate REAL,
    checks_json TEXT NOT NULL,
    verified_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_recipe_verifications_recipe_time
    ON recipe_verifications(recipe_id, verified_at DESC);
"""


def _instance_window_spend(
    row: dict[str, Any], since: float, now: float, hours: int
) -> tuple[float, bool]:
    """Compute GPU spend accrued strictly within [since, now] and whether the instance overlapped it."""
    status = str(row.get("status") or "")
    is_active = status in ("launching", "starting", "downloading", "ready")
    accrued = float(row.get("accrued_cost_usd") or 0.0)
    dph = float(row.get("dph_total") or 0.0)
    if is_active:
        last_billed = float(row.get("last_billed_at") or now)
        accrued += max(0.0, (now - last_billed) / 3600.0) * dph

    if hours <= 0:
        return accrued, True

    start = float(row.get("created_at") or now)
    if is_active:
        end = now
    else:
        end = float(
            row.get("destroyed_at") or row.get("stopped_at") or row.get("last_billed_at") or start
        )
    if end <= since or start >= now:
        return 0.0, False
    if start >= since:
        # Entire lifetime falls inside [since, now]
        return accrued, True

    overlap_sec = max(0.0, min(end, now) - max(start, since))
    total_span_sec = max(0.0, end - start)
    if total_span_sec <= 0 or overlap_sec <= 0:
        return 0.0, False
    prorated = accrued * (overlap_sec / total_span_sec)
    if dph > 0:
        return min(prorated, (overlap_sec / 3600.0) * dph), True
    return prorated, True


_VALID_SPLIT_COND = (
    "r.ttft_ms IS NOT NULL "
    "AND r.latency_ms > r.ttft_ms "
    "AND ((r.latency_ms - r.ttft_ms) >= 50 OR r.completion_tokens <= 10) "
    "AND (r.completion_tokens <= 0 OR (r.completion_tokens / ((r.latency_ms - r.ttft_ms) / 1000.0)) <= 2000.0)"
)
_COMPUTE_COST_COLS_SQL = f"""
    COALESCE(SUM(CASE WHEN {_VALID_SPLIT_COND} THEN r.ttft_ms ELSE 0.0 END), 0.0) AS prefill_ms,
    COALESCE(SUM(CASE WHEN {_VALID_SPLIT_COND} THEN (r.latency_ms - r.ttft_ms) ELSE 0.0 END), 0.0) AS decode_ms,
    COALESCE(SUM(CASE WHEN {_VALID_SPLIT_COND} THEN (r.ttft_ms / 3600000.0) * COALESCE(i.dph_total, 0.0) ELSE 0.0 END), 0.0) AS prefill_cost_usd,
    COALESCE(SUM(CASE WHEN {_VALID_SPLIT_COND} THEN ((r.latency_ms - r.ttft_ms) / 3600000.0) * COALESCE(i.dph_total, 0.0) ELSE 0.0 END), 0.0) AS decode_cost_usd,
    COALESCE(SUM((r.latency_ms / 3600000.0) * COALESCE(i.dph_total, 0.0)), 0.0) AS active_compute_cost_usd,
    COALESCE(SUM(CASE WHEN {_VALID_SPLIT_COND} THEN r.prompt_tokens ELSE 0 END), 0) AS valid_prompt_tokens,
    COALESCE(SUM(CASE WHEN {_VALID_SPLIT_COND} THEN r.completion_tokens ELSE 0 END), 0) AS valid_completion_tokens
""".strip()


def _compute_token_pricing(
    spend_usd: float,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    prefill_ms: float = 0.0,
    decode_ms: float = 0.0,
    prefill_cost_usd: float = 0.0,
    decode_cost_usd: float = 0.0,
    active_compute_cost_usd: float = 0.0,
    valid_prompt_tokens: int | None = None,
    valid_completion_tokens: int | None = None,
) -> dict[str, float | None]:
    """Compute real active-compute input/output $/1M pricing and all-in blended $/1M + GPU utilization.

    - usd_per_1m_input  = (actual prefill GPU seconds * $/sec) / (input tokens / 1M)
    - usd_per_1m_output = (actual decode GPU seconds * $/sec) / (output tokens / 1M)
    - usd_per_1m_tokens = total window GPU spend (incl. idle) / (total tokens / 1M)
    - gpu_utilization_pct = active_compute_cost_usd / spend_usd * 100
    """
    total_tokens = prompt_tokens + completion_tokens
    blended = (
        round(spend_usd / (total_tokens / 1_000_000), 4)
        if spend_usd > 0 and total_tokens > 0
        else None
    )
    usd_out_all_in = (
        round(spend_usd / (completion_tokens / 1_000_000), 4)
        if spend_usd > 0 and completion_tokens > 0
        else None
    )

    v_prompt = prompt_tokens if valid_prompt_tokens is None else valid_prompt_tokens
    v_comp = completion_tokens if valid_completion_tokens is None else valid_completion_tokens

    usd_in = (
        round(prefill_cost_usd / (v_prompt / 1_000_000), 4)
        if prefill_cost_usd > 0 and v_prompt > 0
        else None
    )
    usd_out = (
        round(decode_cost_usd / (v_comp / 1_000_000), 4)
        if decode_cost_usd > 0 and v_comp > 0
        else None
    )

    total_compute_ms = max(0.0, prefill_ms) + max(0.0, decode_ms)
    in_share = (max(0.0, prefill_ms) / total_compute_ms) if total_compute_ms > 0 else None
    out_share = (max(0.0, decode_ms) / total_compute_ms) if total_compute_ms > 0 else None
    input_time_pct = round(in_share * 100.0, 1) if in_share is not None else None
    output_time_pct = round(out_share * 100.0, 1) if out_share is not None else None

    all_in_usd_in = (
        round((spend_usd * in_share) / (prompt_tokens / 1_000_000), 4)
        if spend_usd > 0 and in_share is not None and prompt_tokens > 0
        else None
    )
    all_in_usd_out = (
        round((spend_usd * out_share) / (completion_tokens / 1_000_000), 4)
        if spend_usd > 0 and out_share is not None and completion_tokens > 0
        else None
    )
    gpu_util_pct = (
        round(min(100.0, (active_compute_cost_usd / spend_usd) * 100.0), 1)
        if spend_usd > 0 and active_compute_cost_usd >= 0
        else None
    )

    return {
        "usd_per_1m_tokens": blended,
        "usd_per_1m_input": usd_in,
        "usd_per_1m_output": usd_out,
        "all_in_usd_per_1m_input": all_in_usd_in,
        "all_in_usd_per_1m_output": all_in_usd_out,
        "usd_per_1m_output_all_in": usd_out_all_in,
        "input_time_pct": input_time_pct,
        "output_time_pct": output_time_pct,
        "active_compute_usd": round(active_compute_cost_usd, 4)
        if active_compute_cost_usd > 0
        else 0.0,
        "gpu_utilization_pct": gpu_util_pct,
    }


class Database:
    """Thin async wrapper around SQLite for instances, logs, and settings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        await self._migrate_instances_columns()
        await self._conn.commit()

    async def _migrate_instances_columns(self) -> None:
        cur = await self.conn.execute("PRAGMA table_info(instances)")
        existing = {row["name"] for row in await cur.fetchall()}
        additions = {
            "host_id": "TEXT NOT NULL DEFAULT ''",
            "max_spend_usd": "REAL",
            "gpu_util": "REAL",
            "gpu_temp": "REAL",
            "vmem_usage_gb": "REAL",
            "vmem_total_gb": "REAL",
            "cpu_util": "REAL",
            "ram_usage_gb": "REAL",
            "ram_total_gb": "REAL",
            "startup_stage": "TEXT NOT NULL DEFAULT 'provisioning'",
            "idle_warned": "INTEGER NOT NULL DEFAULT 0",
            "prefix_cache_queries": "INTEGER NOT NULL DEFAULT 0",
            "prefix_cache_hits": "INTEGER NOT NULL DEFAULT 0",
            "prefix_cache_hit_rate_pct": "REAL",
            "kv_cache_usage_pct": "REAL",
            "kv_cache_size_tokens": "INTEGER",
            "spec_decode_accept_rate": "REAL",
            "actual_context_length": "INTEGER",
        }
        for col, col_def in additions.items():
            if col not in existing:
                await self.conn.execute(f"ALTER TABLE instances ADD COLUMN {col} {col_def}")

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    # ---- Instances ----

    async def upsert_instance(self, data: dict[str, Any]) -> None:
        cols = list(data.keys())
        placeholders = ", ".join(["?"] * len(cols))
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "id")
        sql = (
            f"INSERT INTO instances ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}"
        )
        await self.conn.execute(sql, [data[c] for c in cols])
        await self.conn.commit()

    async def update_instance(self, instance_id: str, **fields: Any) -> None:
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        vals = list(fields.values()) + [instance_id]
        await self.conn.execute(f"UPDATE instances SET {sets} WHERE id=?", vals)
        await self.conn.commit()

    async def get_instance(self, instance_id: str) -> dict[str, Any] | None:
        cur = await self.conn.execute("SELECT * FROM instances WHERE id=?", (instance_id,))
        row = await cur.fetchone()
        return dict(row) if row else None

    async def get_instance_by_provider_id(
        self, provider: str, provider_instance_id: str
    ) -> dict[str, Any] | None:
        cur = await self.conn.execute(
            "SELECT * FROM instances WHERE provider=? AND provider_instance_id=?",
            (provider, provider_instance_id),
        )
        row = await cur.fetchone()
        return dict(row) if row else None

    async def list_instances(self, include_destroyed: bool = False) -> list[dict[str, Any]]:
        if include_destroyed:
            cur = await self.conn.execute("SELECT * FROM instances ORDER BY created_at DESC")
        else:
            cur = await self.conn.execute(
                "SELECT * FROM instances WHERE status != 'destroyed' ORDER BY created_at DESC"
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def set_default_instance(self, instance_id: str) -> None:
        await self.conn.execute("UPDATE instances SET is_default=0")
        await self.conn.execute("UPDATE instances SET is_default=1 WHERE id=?", (instance_id,))
        await self.conn.commit()

    async def touch_instance_activity(self, instance_id: str, ts: float | None = None) -> None:
        now = ts if ts is not None else time.time()
        await self.conn.execute(
            "UPDATE instances SET last_request_at=?, idle_warned=0 WHERE id=?",
            (now, instance_id),
        )
        await self.conn.commit()

    # ---- Blocked Hosts ----

    async def list_blocked_hosts(self, provider: str | None = None) -> list[dict[str, Any]]:
        if provider:
            cur = await self.conn.execute(
                "SELECT * FROM blocked_hosts WHERE provider=? ORDER BY created_at DESC",
                (provider,),
            )
        else:
            cur = await self.conn.execute("SELECT * FROM blocked_hosts ORDER BY created_at DESC")
        return [dict(r) for r in await cur.fetchall()]

    async def get_blocked_host_ids(self, provider: str) -> set[str]:
        rows = await self.list_blocked_hosts(provider=provider)
        return {str(r["host_id"]) for r in rows}

    async def block_host(self, provider: str, host_id: str, reason: str = "") -> None:
        await self.conn.execute(
            "INSERT INTO blocked_hosts (provider, host_id, reason, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(provider, host_id) DO UPDATE SET reason=excluded.reason, created_at=excluded.created_at",
            (provider, str(host_id), reason, time.time()),
        )
        await self.conn.commit()

    async def unblock_host(self, provider: str, host_id: str) -> int:
        cur = await self.conn.execute(
            "DELETE FROM blocked_hosts WHERE provider=? AND host_id=?",
            (provider, str(host_id)),
        )
        await self.conn.commit()
        return cur.rowcount

    # ---- Request Logs ----

    async def insert_request_log(self, log: dict[str, Any]) -> None:
        cols = list(log.keys())
        placeholders = ", ".join(["?"] * len(cols))
        sql = f"INSERT INTO request_logs ({', '.join(cols)}) VALUES ({placeholders})"
        await self.conn.execute(sql, [log[c] for c in cols])
        await self.conn.commit()

    async def list_request_logs(
        self,
        limit: int = 100,
        offset: int = 0,
        instance_id: str | None = None,
        protocol: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = []
        params: list[Any] = []
        if instance_id:
            clauses.append("instance_id=?")
            params.append(instance_id)
        if protocol:
            clauses.append("protocol=?")
            params.append(protocol)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, created_at, instance_id, recipe_id, protocol, endpoint,
                   requested_model, resolved_model, stream, status_code,
                   ttft_ms, latency_ms, prompt_tokens, completion_tokens,
                   cached_tokens, tokens_per_sec, tool_calls_count, error
            FROM request_logs
            {where}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        cur = await self.conn.execute(sql, params)
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_request_log(self, log_id: str) -> dict[str, Any] | None:
        cur = await self.conn.execute("SELECT * FROM request_logs WHERE id=?", (log_id,))
        row = await cur.fetchone()
        return dict(row) if row else None

    async def clear_request_logs(self) -> int:
        cur = await self.conn.execute("DELETE FROM request_logs")
        await self.conn.commit()
        return cur.rowcount

    # ---- Metrics ----

    async def get_metrics_summary(
        self,
        hours: int = 24,
        *,
        model: str | None = None,
        instance_id: str | None = None,
        protocol: str | None = None,
        group_by: str = "server",
    ) -> dict[str, Any]:
        now = time.time()
        since = (now - (hours * 3600)) if hours > 0 else 0.0

        req_clauses = ["created_at >= ?"]
        req_params: list[Any] = [since]
        if model:
            req_clauses.append("(resolved_model = ? OR requested_model = ?)")
            req_params.extend([model, model])
        if instance_id:
            req_clauses.append("instance_id = ?")
            req_params.append(instance_id)
        if protocol:
            req_clauses.append("protocol = ?")
            req_params.append(protocol)
        req_where = " AND ".join(req_clauses)
        req_where_r = " AND ".join(
            c.replace("created_at", "r.created_at")
            .replace("resolved_model", "r.resolved_model")
            .replace("requested_model", "r.requested_model")
            .replace("instance_id", "r.instance_id")
            .replace("protocol", "r.protocol")
            for c in req_clauses
        )

        cur = await self.conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_requests,
                SUM(CASE WHEN r.status_code >= 400 THEN 1 ELSE 0 END) AS error_count,
                COALESCE(SUM(r.prompt_tokens), 0) AS total_prompt_tokens,
                COALESCE(SUM(r.completion_tokens), 0) AS total_completion_tokens,
                COALESCE(SUM(r.cached_tokens), 0) AS total_cached_tokens,
                AVG(r.ttft_ms) AS avg_ttft_ms,
                AVG(r.latency_ms) AS avg_latency_ms,
                AVG(r.tokens_per_sec) AS avg_tokens_per_sec,
                {_COMPUTE_COST_COLS_SQL}
            FROM request_logs r
            LEFT JOIN instances i ON i.id = r.instance_id
            WHERE {req_where_r}
            """,
            req_params,
        )
        req_row = dict(await cur.fetchone() or {})

        # Load matching instances and compute exact window-clipped spend for [since, now]
        inst_clauses: list[str] = []
        inst_params: list[Any] = []
        if instance_id:
            inst_clauses.append("id = ?")
            inst_params.append(instance_id)
        if model:
            inst_clauses.append("(served_model_name = ? OR model_id = ? OR recipe_id = ?)")
            inst_params.extend([model, model, model])
        inst_where = f"WHERE {' AND '.join(inst_clauses)}" if inst_clauses else ""

        cur_inst = await self.conn.execute(
            f"""
            SELECT
                id, host_id, recipe_id, served_model_name, gpu_name, num_gpus, provider, status,
                dph_total, accrued_cost_usd, created_at, stopped_at, destroyed_at, last_billed_at,
                prefix_cache_queries, prefix_cache_hits, prefix_cache_hit_rate_pct,
                spec_decode_accept_rate, kv_cache_usage_pct
            FROM instances
            {inst_where}
            ORDER BY created_at DESC
            """,
            inst_params,
        )
        all_matching_instances = [dict(r) for r in await cur_inst.fetchall()]

        active_statuses = ("launching", "starting", "downloading", "ready")
        window_instances: list[dict[str, Any]] = []
        window_spend_by_id: dict[str, float] = {}
        total_spend = 0.0
        active_dph = 0.0
        engine_queries = 0
        engine_hits = 0
        engine_hit_rates: list[float] = []
        spec_accept_rates: list[float] = []
        active_kv_usages: list[float] = []

        for inst in all_matching_instances:
            w_spend, overlapped = _instance_window_spend(inst, since, now, hours)
            if not overlapped:
                continue
            window_instances.append(inst)
            window_spend_by_id[inst["id"]] = w_spend
            total_spend += w_spend
            if inst["status"] in active_statuses:
                active_dph += float(inst.get("dph_total") or 0.0)
            engine_queries += int(inst.get("prefix_cache_queries") or 0)
            engine_hits += int(inst.get("prefix_cache_hits") or 0)
            if inst.get("prefix_cache_hit_rate_pct") is not None:
                engine_hit_rates.append(float(inst["prefix_cache_hit_rate_pct"]))
            if inst.get("spec_decode_accept_rate") is not None:
                spec_accept_rates.append(float(inst["spec_decode_accept_rate"]))
            if inst["status"] == "ready" and inst.get("kv_cache_usage_pct") is not None:
                active_kv_usages.append(float(inst["kv_cache_usage_pct"]))

        spend_row = {
            "total_spend_usd": total_spend,
            "active_dph": active_dph,
            "engine_cache_queries": engine_queries,
            "engine_cache_hits": engine_hits,
            "avg_engine_cache_hit_rate_pct": (
                sum(engine_hit_rates) / len(engine_hit_rates) if engine_hit_rates else None
            ),
            "avg_spec_decode_accept_rate": (
                sum(spec_accept_rates) / len(spec_accept_rates) if spec_accept_rates else None
            ),
            "active_kv_cache_usage_pct": (
                sum(active_kv_usages) / len(active_kv_usages) if active_kv_usages else None
            ),
        }

        # Adaptive bucket size for timeseries
        if hours == 0 or hours > 72:
            bucket_sec = 86400
        elif hours <= 2:
            bucket_sec = 300
        elif hours <= 6:
            bucket_sec = 900
        else:
            bucket_sec = 3600

        cur_series = await self.conn.execute(
            f"""
            SELECT
                CAST(created_at / ? AS INTEGER) * ? AS bucket_ts,
                COUNT(*) AS requests,
                COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                AVG(tokens_per_sec) AS avg_tok_s,
                AVG(ttft_ms) AS avg_ttft_ms
            FROM request_logs
            WHERE {req_where}
            GROUP BY bucket_ts
            ORDER BY bucket_ts ASC
            """,
            [bucket_sec, bucket_sec, *req_params],
        )
        timeseries = []
        for r in await cur_series.fetchall():
            d = dict(r)
            pt = int(d.get("prompt_tokens") or 0)
            ct = int(d.get("cached_tokens") or 0)
            d["cache_hit_rate_pct"] = round((ct / pt) * 100.0, 1) if pt > 0 else None
            timeseries.append(d)

        # Flexible breakdown: server | model | protocol | recipe
        breakdown: list[dict[str, Any]] = []
        if group_by == "server":
            cur_srv_req = await self.conn.execute(
                f"""
                SELECT
                    r.instance_id AS key,
                    COUNT(*) AS requests,
                    COALESCE(SUM(r.prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(r.completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(r.cached_tokens), 0) AS cached_tokens,
                    AVG(r.tokens_per_sec) AS avg_tok_s,
                    AVG(r.ttft_ms) AS avg_ttft_ms,
                    {_COMPUTE_COST_COLS_SQL}
                FROM request_logs r
                LEFT JOIN instances i ON i.id = r.instance_id
                WHERE {req_where_r} AND r.instance_id IS NOT NULL
                GROUP BY r.instance_id
                """,
                req_params,
            )
            req_by_srv = {r["key"]: dict(r) for r in await cur_srv_req.fetchall()}
            for inst in window_instances:
                key = inst["id"]
                rq = req_by_srv.get(key, {})
                pt = int(rq.get("prompt_tokens") or 0)
                comp_t = int(rq.get("completion_tokens") or 0)
                ct = int(rq.get("cached_tokens") or 0)
                eq = int(inst.get("prefix_cache_queries") or 0)
                eh = int(inst.get("prefix_cache_hits") or 0)
                spend = window_spend_by_id.get(key, 0.0)
                pricing = _compute_token_pricing(
                    spend,
                    pt,
                    comp_t,
                    prefill_ms=float(rq.get("prefill_ms") or 0.0),
                    decode_ms=float(rq.get("decode_ms") or 0.0),
                    prefill_cost_usd=float(rq.get("prefill_cost_usd") or 0.0),
                    decode_cost_usd=float(rq.get("decode_cost_usd") or 0.0),
                    active_compute_cost_usd=float(rq.get("active_compute_cost_usd") or 0.0),
                    valid_prompt_tokens=int(rq.get("valid_prompt_tokens") or 0),
                    valid_completion_tokens=int(rq.get("valid_completion_tokens") or 0),
                )
                if ct > 0 and pt > 0:
                    hit_rate = round((ct / pt) * 100.0, 1)
                elif eq > 0:
                    hit_rate = round((eh / eq) * 100.0, 1)
                elif inst.get("prefix_cache_hit_rate_pct") is not None:
                    hit_rate = round(float(inst["prefix_cache_hit_rate_pct"]), 1)
                else:
                    hit_rate = None
                breakdown.append(
                    {
                        "key": key,
                        "host_id": inst.get("host_id") or "",
                        "model": inst["served_model_name"],
                        "gpu_name": inst["gpu_name"],
                        "num_gpus": inst["num_gpus"],
                        "provider": inst["provider"],
                        "status": inst["status"],
                        "dph_total": inst["dph_total"],
                        "label": f"{inst['num_gpus']}× {inst['gpu_name'] or inst['provider']} ({key})",
                        "sublabel": f"{inst['served_model_name']} · {inst['status']} · ${float(inst['dph_total'] or 0):.2f}/hr",
                        "requests": int(rq.get("requests") or 0),
                        "prompt_tokens": pt,
                        "completion_tokens": comp_t,
                        "cached_tokens": ct,
                        "avg_tok_s": rq.get("avg_tok_s"),
                        "avg_ttft_ms": rq.get("avg_ttft_ms"),
                        "spend_usd": round(spend, 4),
                        "cache_hit_rate_pct": hit_rate,
                        **pricing,
                    }
                )
        elif group_by == "protocol":
            cur_p = await self.conn.execute(
                f"""
                SELECT
                    protocol AS key,
                    COUNT(*) AS requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    AVG(tokens_per_sec) AS avg_tok_s,
                    AVG(ttft_ms) AS avg_ttft_ms
                FROM request_logs
                WHERE {req_where}
                GROUP BY protocol
                ORDER BY requests DESC
                """,
                req_params,
            )
            for row in await cur_p.fetchall():
                d = dict(row)
                d["label"] = d["key"]
                d["sublabel"] = "Proxy protocol"
                d["spend_usd"] = None
                d["usd_per_1m_tokens"] = None
                d["usd_per_1m_input"] = None
                d["usd_per_1m_output"] = None
                d["all_in_usd_per_1m_input"] = None
                d["all_in_usd_per_1m_output"] = None
                d["usd_per_1m_output_all_in"] = None
                d["input_time_pct"] = None
                d["output_time_pct"] = None
                d["active_compute_usd"] = None
                d["gpu_utilization_pct"] = None
                breakdown.append(d)
        elif group_by == "recipe":
            spend_by_recipe: dict[str, dict[str, Any]] = {}
            for inst in window_instances:
                rk = str(inst.get("recipe_id") or "unknown")
                entry = spend_by_recipe.setdefault(rk, {"spend_usd": 0.0, "servers_count": 0})
                entry["spend_usd"] += window_spend_by_id.get(inst["id"], 0.0)
                entry["servers_count"] += 1
            cur_rr = await self.conn.execute(
                f"""
                SELECT
                    COALESCE(r.recipe_id, 'unknown') AS key,
                    COUNT(*) AS requests,
                    COALESCE(SUM(r.prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(r.completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(r.cached_tokens), 0) AS cached_tokens,
                    AVG(r.tokens_per_sec) AS avg_tok_s,
                    AVG(r.ttft_ms) AS avg_ttft_ms,
                    {_COMPUTE_COST_COLS_SQL}
                FROM request_logs r
                LEFT JOIN instances i ON i.id = r.instance_id
                WHERE {req_where_r}
                GROUP BY COALESCE(r.recipe_id, 'unknown')
                """,
                req_params,
            )
            req_by_recipe = {r["key"]: dict(r) for r in await cur_rr.fetchall()}
            for key in sorted(set(spend_by_recipe) | set(req_by_recipe)):
                sp = spend_by_recipe.get(key, {})
                rq = req_by_recipe.get(key, {})
                pt = int(rq.get("prompt_tokens") or 0)
                ct = int(rq.get("completion_tokens") or 0)
                cached = int(rq.get("cached_tokens") or 0)
                spend = float(sp.get("spend_usd") or 0.0)
                pricing = _compute_token_pricing(
                    spend,
                    pt,
                    ct,
                    prefill_ms=float(rq.get("prefill_ms") or 0.0),
                    decode_ms=float(rq.get("decode_ms") or 0.0),
                    prefill_cost_usd=float(rq.get("prefill_cost_usd") or 0.0),
                    decode_cost_usd=float(rq.get("decode_cost_usd") or 0.0),
                    active_compute_cost_usd=float(rq.get("active_compute_cost_usd") or 0.0),
                    valid_prompt_tokens=int(rq.get("valid_prompt_tokens") or 0),
                    valid_completion_tokens=int(rq.get("valid_completion_tokens") or 0),
                )
                breakdown.append(
                    {
                        "key": key,
                        "label": key,
                        "sublabel": f"{sp.get('servers_count', 0)} server(s)",
                        "requests": int(rq.get("requests") or 0),
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "cached_tokens": cached,
                        "avg_tok_s": rq.get("avg_tok_s"),
                        "avg_ttft_ms": rq.get("avg_ttft_ms"),
                        "spend_usd": round(spend, 4),
                        **pricing,
                    }
                )
        else:
            # group_by == "model"
            spend_by_model: dict[str, dict[str, Any]] = {}
            for inst in window_instances:
                mk = str(inst.get("served_model_name") or "unknown")
                entry = spend_by_model.setdefault(mk, {"spend_usd": 0.0, "servers_count": 0})
                entry["spend_usd"] += window_spend_by_id.get(inst["id"], 0.0)
                entry["servers_count"] += 1
            cur_mr = await self.conn.execute(
                f"""
                SELECT
                    CASE WHEN r.resolved_model != '' THEN r.resolved_model ELSE r.requested_model END AS key,
                    COUNT(*) AS requests,
                    COALESCE(SUM(r.prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(r.completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(r.cached_tokens), 0) AS cached_tokens,
                    AVG(r.tokens_per_sec) AS avg_tok_s,
                    AVG(r.ttft_ms) AS avg_ttft_ms,
                    {_COMPUTE_COST_COLS_SQL}
                FROM request_logs r
                LEFT JOIN instances i ON i.id = r.instance_id
                WHERE {req_where_r}
                GROUP BY key
                """,
                req_params,
            )
            req_by_model = {r["key"]: dict(r) for r in await cur_mr.fetchall()}
            for key in sorted(set(spend_by_model) | set(req_by_model)):
                sp = spend_by_model.get(key, {})
                rq = req_by_model.get(key, {})
                pt = int(rq.get("prompt_tokens") or 0)
                ct = int(rq.get("completion_tokens") or 0)
                cached = int(rq.get("cached_tokens") or 0)
                spend = float(sp.get("spend_usd") or 0.0)
                pricing = _compute_token_pricing(
                    spend,
                    pt,
                    ct,
                    prefill_ms=float(rq.get("prefill_ms") or 0.0),
                    decode_ms=float(rq.get("decode_ms") or 0.0),
                    prefill_cost_usd=float(rq.get("prefill_cost_usd") or 0.0),
                    decode_cost_usd=float(rq.get("decode_cost_usd") or 0.0),
                    active_compute_cost_usd=float(rq.get("active_compute_cost_usd") or 0.0),
                    valid_prompt_tokens=int(rq.get("valid_prompt_tokens") or 0),
                    valid_completion_tokens=int(rq.get("valid_completion_tokens") or 0),
                )
                breakdown.append(
                    {
                        "key": key,
                        "label": key,
                        "sublabel": f"{sp.get('servers_count', 0)} server(s)",
                        "requests": int(rq.get("requests") or 0),
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "cached_tokens": cached,
                        "avg_tok_s": rq.get("avg_tok_s"),
                        "avg_ttft_ms": rq.get("avg_ttft_ms"),
                        "spend_usd": round(spend, 4),
                        **pricing,
                    }
                )

        # Available filter options (all known models and instances)
        cur_f_inst = await self.conn.execute(
            """
            SELECT id, served_model_name, gpu_name, num_gpus, provider, status, dph_total, accrued_cost_usd
            FROM instances
            ORDER BY created_at DESC
            """
        )
        filter_instances = [dict(r) for r in await cur_f_inst.fetchall()]
        cur_f_models = await self.conn.execute(
            """
            SELECT DISTINCT model FROM (
                SELECT served_model_name AS model FROM instances WHERE served_model_name != ''
                UNION
                SELECT resolved_model AS model FROM request_logs WHERE resolved_model != ''
            ) ORDER BY model ASC
            """
        )
        filter_models = [r["model"] for r in await cur_f_models.fetchall()]

        total_prompt = int(req_row.get("total_prompt_tokens") or 0)
        total_completion = int(req_row.get("total_completion_tokens") or 0)
        total_cached = int(req_row.get("total_cached_tokens") or 0)
        total_spend = float(spend_row.get("total_spend_usd") or 0.0)
        total_pricing = _compute_token_pricing(
            total_spend,
            total_prompt,
            total_completion,
            prefill_ms=float(req_row.get("prefill_ms") or 0.0),
            decode_ms=float(req_row.get("decode_ms") or 0.0),
            prefill_cost_usd=float(req_row.get("prefill_cost_usd") or 0.0),
            decode_cost_usd=float(req_row.get("decode_cost_usd") or 0.0),
            active_compute_cost_usd=float(req_row.get("active_compute_cost_usd") or 0.0),
            valid_prompt_tokens=int(req_row.get("valid_prompt_tokens") or 0),
            valid_completion_tokens=int(req_row.get("valid_completion_tokens") or 0),
        )

        engine_queries = int(spend_row.get("engine_cache_queries") or 0)
        engine_hits = int(spend_row.get("engine_cache_hits") or 0)
        avg_engine_hit = spend_row.get("avg_engine_cache_hit_rate_pct")
        if engine_queries > 0:
            engine_hit_rate = round((engine_hits / engine_queries) * 100.0, 1)
        elif avg_engine_hit is not None:
            engine_hit_rate = round(float(avg_engine_hit), 1)
        else:
            engine_hit_rate = None
        avg_spec_accept = spend_row.get("avg_spec_decode_accept_rate")
        active_kv_usage = spend_row.get("active_kv_cache_usage_pct")
        request_hit_rate = (
            round((total_cached / total_prompt) * 100.0, 1)
            if total_prompt > 0 and total_cached > 0
            else None
        )
        effective_hit_rate = request_hit_rate if request_hit_rate is not None else engine_hit_rate

        # Populate cache_hit_rate_pct on non-server breakdown rows too
        for row in breakdown:
            if "cache_hit_rate_pct" not in row:
                pt = int(row.get("prompt_tokens") or 0)
                ct = int(row.get("cached_tokens") or 0)
                row["cache_hit_rate_pct"] = (
                    round((ct / pt) * 100.0, 1) if pt > 0 and ct > 0 else None
                )

        return {
            "window_hours": hours,
            "group_by": group_by,
            "applied_filters": {
                "model": model,
                "instance_id": instance_id,
                "protocol": protocol,
            },
            "filters": {
                "models": filter_models,
                "instances": filter_instances,
            },
            "requests": {
                "total": req_row.get("total_requests") or 0,
                "errors": req_row.get("error_count") or 0,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "cached_tokens": total_cached,
                "avg_ttft_ms": req_row.get("avg_ttft_ms"),
                "avg_latency_ms": req_row.get("avg_latency_ms"),
                "avg_tokens_per_sec": req_row.get("avg_tokens_per_sec"),
            },
            "cache": {
                "request_cached_tokens": total_cached,
                "request_prompt_tokens": total_prompt,
                "request_hit_rate_pct": request_hit_rate,
                "engine_queries": engine_queries,
                "engine_hits": engine_hits,
                "engine_hit_rate_pct": engine_hit_rate,
                "effective_hit_rate_pct": effective_hit_rate,
                "tokens_saved": total_cached if total_cached > 0 else engine_hits,
                "avg_spec_decode_accept_rate": (
                    round(float(avg_spec_accept), 2) if avg_spec_accept is not None else None
                ),
                "active_kv_cache_usage_pct": (
                    round(float(active_kv_usage), 1) if active_kv_usage is not None else None
                ),
            },
            "spend": {
                "total_usd": round(total_spend, 4),
                "active_dph": round(float(spend_row.get("active_dph") or 0.0), 4),
                "effective_usd_per_1m_tokens": total_pricing["usd_per_1m_tokens"],
                "effective_usd_per_1m_input": total_pricing["usd_per_1m_input"],
                "effective_usd_per_1m_output": total_pricing["usd_per_1m_output"],
                "effective_all_in_usd_per_1m_input": total_pricing["all_in_usd_per_1m_input"],
                "effective_all_in_usd_per_1m_output": total_pricing["all_in_usd_per_1m_output"],
                "effective_usd_per_1m_output_all_in": total_pricing["usd_per_1m_output_all_in"],
                "input_time_pct": total_pricing["input_time_pct"],
                "output_time_pct": total_pricing["output_time_pct"],
                "active_compute_usd": total_pricing["active_compute_usd"],
                "gpu_utilization_pct": total_pricing["gpu_utilization_pct"],
            },
            "breakdown": breakdown,
            "by_model": breakdown,
            "timeseries": timeseries,
        }

    # ---- App Settings ----

    async def get_setting(self, key: str, default: Any = None) -> Any:
        cur = await self.conn.execute("SELECT value FROM app_settings WHERE key=?", (key,))
        row = await cur.fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    async def set_setting(self, key: str, value: Any) -> None:
        await self.conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )
        await self.conn.commit()

    # ---- Recipe Verifications ----

    async def save_recipe_verification(self, report: dict[str, Any]) -> dict[str, Any]:
        verified_at = float(report.get("verified_at") or time.time())
        rec_id = f"ver-{report['recipe_id']}-{int(verified_at * 1000)}"
        checks_json = json.dumps(report.get("checks") or [])
        await self.conn.execute(
            """
            INSERT INTO recipe_verifications (
                id, recipe_id, instance_id, passed, passed_count, failed_count, warn_count,
                total_count, gpu_name, actual_context_length, tokens_per_sec, ttft_ms,
                spec_decode_accept_rate, checks_json, verified_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id,
                str(report["recipe_id"]),
                str(report.get("instance_id") or ""),
                1 if report.get("passed") else 0,
                int(report.get("passed_count") or 0),
                int(report.get("failed_count") or 0),
                int(report.get("warn_count") or 0),
                int(report.get("total_count") or 0),
                report.get("gpu_name"),
                report.get("actual_context_length"),
                report.get("tokens_per_sec"),
                report.get("ttft_ms"),
                report.get("spec_decode_accept_rate"),
                checks_json,
                verified_at,
            ),
        )
        await self.conn.commit()
        return {**report, "id": rec_id, "verified_at": verified_at}

    @staticmethod
    def _decode_verification_row(row: Any) -> dict[str, Any]:
        d = dict(row)
        d["passed"] = bool(d.get("passed"))
        raw_checks = d.pop("checks_json", "[]")
        try:
            d["checks"] = json.loads(raw_checks) if isinstance(raw_checks, str) else []
        except json.JSONDecodeError:
            d["checks"] = []
        return d

    async def get_latest_recipe_verifications(self) -> dict[str, dict[str, Any]]:
        """Return the most recent verification record keyed by recipe_id."""
        cur = await self.conn.execute(
            """
            SELECT rv.*
            FROM recipe_verifications rv
            INNER JOIN (
                SELECT recipe_id, MAX(verified_at) AS max_ts
                FROM recipe_verifications
                GROUP BY recipe_id
            ) latest
            ON rv.recipe_id = latest.recipe_id AND rv.verified_at = latest.max_ts
            """
        )
        rows = await cur.fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            decoded = self._decode_verification_row(row)
            out[decoded["recipe_id"]] = decoded
        return out

    async def list_recipe_verifications(
        self, recipe_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        if recipe_id:
            cur = await self.conn.execute(
                "SELECT * FROM recipe_verifications WHERE recipe_id=? ORDER BY verified_at DESC LIMIT ?",
                (recipe_id, limit),
            )
        else:
            cur = await self.conn.execute(
                "SELECT * FROM recipe_verifications ORDER BY verified_at DESC LIMIT ?",
                (limit,),
            )
        rows = await cur.fetchall()
        return [self._decode_verification_row(r) for r in rows]
