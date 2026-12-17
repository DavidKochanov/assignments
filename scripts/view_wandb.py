"""Zero-account local browser UI for viewing offline/local `.wandb` runs.

Uses `wandb leet inspect --json` (built into wandb >= 0.31) to parse `.wandb`
transaction logs directly—no W&B account, cloud upload, or Docker required.

Usage:
    uv run python -m scripts.view_wandb
    uv run python -m scripts.view_wandb --dir ./wandb --port 8765
    uv run python -m scripts.view_wandb --pull-colab      # pull offline runs from active Colab session first
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_POINTS_PER_SERIES = 1200


def _wandb_bin() -> str:
    # Prefer the wandb CLI inside the same venv as sys.executable.
    candidate = Path(sys.executable).with_name("wandb")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("wandb")
    if not found:
        raise RuntimeError("`wandb` CLI not found on PATH. Run via `uv run python -m scripts.view_wandb`.")
    return found


def discover_wandb_files(root: Path) -> list[Path]:
    """Find all `.wandb` transaction log files under `root`, newest first."""
    root = Path(root)
    if root.is_file() and root.suffix == ".wandb":
        return [root]
    if not root.exists():
        return []
    files: list[Path] = []
    seen: set[Path] = set()
    for path in root.rglob("*.wandb"):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        files.append(path)
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def _downsample_xy(xs: list[float], ys: list[float], max_points: int = MAX_POINTS_PER_SERIES) -> tuple[list[float], list[float]]:
    """Min-max bucket downsampling that preserves spikes and exact endpoints."""
    n = len(xs)
    if n <= max_points:
        return xs, ys
    buckets = max(1, (max_points - 2) // 2)
    step = (n - 2) / buckets
    out_x = [xs[0]]
    out_y = [ys[0]]
    for b in range(buckets):
        lo = 1 + int(b * step)
        hi = min(n - 1, 1 + int((b + 1) * step))
        if lo >= hi:
            continue
        min_i = lo
        max_i = lo
        min_v = ys[lo]
        max_v = ys[lo]
        for idx in range(lo + 1, hi):
            v = ys[idx]
            if v < min_v:
                min_v, min_i = v, idx
            if v > max_v:
                max_v, max_i = v, idx
        if min_i <= max_i:
            out_x.append(xs[min_i])
            out_y.append(ys[min_i])
            if max_i != min_i:
                out_x.append(xs[max_i])
                out_y.append(ys[max_i])
        else:
            out_x.append(xs[max_i])
            out_y.append(ys[max_i])
            out_x.append(xs[min_i])
            out_y.append(ys[min_i])
    out_x.append(xs[-1])
    out_y.append(ys[-1])
    return out_x, out_y


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def parse_wandb_file(wandb_file: Path) -> dict[str, Any]:
    """Parse a `.wandb` file via `wandb leet inspect --json` into metrics, config, and stats."""
    wandb_file = Path(wandb_file)
    stat = wandb_file.stat()
    proc = subprocess.run(
        [_wandb_bin(), "leet", "inspect", "--json", str(wandb_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"wandb leet inspect failed on {wandb_file}: {proc.stderr.strip() or proc.stdout.strip()}"
        )

    run_id = wandb_file.stem.removeprefix("run-")
    display_name = wandb_file.parent.name
    project = ""
    tags: list[str] = []
    config: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    start_time = ""
    exit_code: int | None = None
    gpu_name = ""

    # metric_key -> (steps, runtimes, values)
    history: dict[str, tuple[list[float], list[float], list[float]]] = {}
    sys_stats: dict[str, tuple[list[float], list[float]]] = {}
    first_stat_ts: float | None = None
    last_step = 0
    last_runtime = 0.0

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        rtype = rec.get("type")
        if rtype == "run":
            r = rec.get("run") or {}
            run_id = r.get("run_id") or run_id
            display_name = r.get("display_name") or display_name
            project = r.get("project") or project
            tags = list(r.get("tags") or tags)
            start_time = r.get("start_time") or start_time
            cfg_upd = (r.get("config") or {}).get("update") or {}
            for k, v in cfg_upd.items():
                if not k.startswith("_"):
                    config[k] = v
        elif rtype == "config":
            cfg_upd = (rec.get("config") or {}).get("update") or {}
            for k, v in cfg_upd.items():
                if not k.startswith("_"):
                    config[k] = v
        elif rtype == "environment":
            env = rec.get("environment") or {}
            if env.get("gpu_type"):
                gpu_name = str(env["gpu_type"])
        elif rtype == "history":
            h = rec.get("history") or {}
            item = h.get("item") or {}
            step = item.get("_step")
            if not _is_finite_number(step):
                step = (h.get("step") or {}).get("num", last_step)
            step_f = float(step)
            last_step = max(last_step, int(step_f))
            rt = item.get("_runtime")
            rt_f = float(rt) if _is_finite_number(rt) else last_runtime
            last_runtime = max(last_runtime, rt_f)
            for k, v in item.items():
                if k.startswith("_") or not _is_finite_number(v):
                    continue
                bucket = history.get(k)
                if bucket is None:
                    bucket = ([], [], [])
                    history[k] = bucket
                bucket[0].append(step_f)
                bucket[1].append(rt_f)
                bucket[2].append(float(v))
        elif rtype == "summary":
            upd = (rec.get("summary") or {}).get("update") or {}
            for k, v in upd.items():
                if not k.startswith("_") and _is_finite_number(v):
                    summary[k] = float(v)
        elif rtype == "stats":
            st = rec.get("stats") or {}
            item = st.get("item") or {}
            # Parse ISO timestamp relative to first stat record (seconds)
            ts_val = last_runtime
            ts_str = st.get("timestamp")
            if isinstance(ts_str, str):
                try:
                    from datetime import datetime

                    parsed_ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                    if first_stat_ts is None:
                        first_stat_ts = parsed_ts
                    ts_val = max(0.0, parsed_ts - first_stat_ts)
                except ValueError:
                    pass
            interesting = {
                "gpu.0.gpu": "system/gpu_util_pct",
                "gpu.0.memory": "system/gpu_mem_bw_pct",
                "gpu.0.memoryAllocated": "system/gpu_vram_pct",
                "gpu.0.powerWatts": "system/gpu_power_watts",
                "gpu.0.temp": "system/gpu_temp_c",
                "gpu.0.smClock": "system/gpu_sm_clock_mhz",
                "memory_percent": "system/ram_pct",
            }
            for raw_k, nice_k in interesting.items():
                val = item.get(raw_k)
                if _is_finite_number(val):
                    b = sys_stats.get(nice_k)
                    if b is None:
                        b = ([], [])
                        sys_stats[nice_k] = b
                    b[0].append(ts_val)
                    b[1].append(float(val))
        elif rtype == "exit":
            ex = rec.get("exit") or {}
            exit_code = int(ex.get("exit_code", 0))

    if exit_code is None:
        state = "running" if (time.time() - stat.st_mtime) < 120 else "interrupted"
    elif exit_code == 0:
        state = "finished"
    else:
        state = f"failed ({exit_code})"

    series: dict[str, dict[str, list[float]]] = {}
    for k, (steps, rts, vals) in history.items():
        ds_steps, ds_vals = _downsample_xy(steps, vals)
        ds_rts, _ = _downsample_xy(rts, vals)
        series[k] = {"step": ds_steps, "runtime": ds_rts, "value": ds_vals}
    for k, (rts, vals) in sys_stats.items():
        ds_rts, ds_vals = _downsample_xy(rts, vals)
        series[k] = {"step": ds_rts, "runtime": ds_rts, "value": ds_vals}

    return {
        "id": f"{wandb_file.parent.name}:{run_id}",
        "run_id": run_id,
        "name": display_name,
        "project": project,
        "tags": tags,
        "state": state,
        "step": last_step,
        "runtime_s": round(last_runtime, 2),
        "start_time": start_time,
        "mtime": stat.st_mtime,
        "size_bytes": stat.st_size,
        "file": str(wandb_file),
        "gpu": gpu_name,
        "config": config,
        "summary": summary,
        "metrics": sorted(series.keys()),
        "series": series,
    }


class RunStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[float, int, dict[str, Any]]] = {}

    def load_all(self) -> list[dict[str, Any]]:
        files = discover_wandb_files(self.root)
        runs: list[dict[str, Any]] = []
        with self._lock:
            live = {f.resolve() for f in files}
            for stale in [p for p in self._cache if p not in live]:
                del self._cache[stale]
            for f in files:
                resolved = f.resolve()
                try:
                    st = resolved.stat()
                except OSError:
                    continue
                cached = self._cache.get(resolved)
                if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
                    runs.append(cached[2])
                    continue
                try:
                    parsed = parse_wandb_file(resolved)
                except Exception as exc:
                    parsed = {
                        "id": resolved.parent.name,
                        "run_id": resolved.stem,
                        "name": f"{resolved.parent.name} (parse error)",
                        "project": "",
                        "tags": [],
                        "state": "error",
                        "step": 0,
                        "runtime_s": 0.0,
                        "start_time": "",
                        "mtime": st.st_mtime,
                        "size_bytes": st.st_size,
                        "file": str(resolved),
                        "gpu": "",
                        "config": {"error": str(exc)},
                        "summary": {},
                        "metrics": [],
                        "series": {},
                    }
                self._cache[resolved] = (st.st_mtime, st.st_size, parsed)
                runs.append(parsed)
        runs.sort(key=lambda r: r["mtime"], reverse=True)
        return runs


def pull_colab_wandb_runs(dest_dir: Path, session: str | None = None) -> str:
    """Download offline `.wandb` runs from an active Colab session into `dest_dir`."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import colab_train
    from utils import colab_session_name

    sess = session or colab_session_name()
    if not colab_train._session_exists(sess):
        raise RuntimeError(
            f"Colab session {sess!r} is not active. Run `uv run python -m colab_train adopt` first."
        )
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    remote_archive = "/content/alchemy_wandb_runs.tar.gz"
    pack_code = f"""
import os, tarfile
from pathlib import Path

candidates = [
    Path("/content/assignments/wandb"),
    Path("/content/drive/MyDrive/dl_alchemy/wandb"),
]
found = []
for root in candidates:
    if root.is_dir():
        for wf in root.rglob("*.wandb"):
            found.append((root, wf.parent))

out = Path({remote_archive!r})
out.unlink(missing_ok=True)
seen = set()
count = 0
with tarfile.open(out, "w:gz") as tar:
    for root, run_dir in found:
        if run_dir.name in seen:
            continue
        seen.add(run_dir.name)
        for item in run_dir.rglob("*"):
            if item.is_file() and (item.suffix == ".wandb" or item.name in {{"config.yaml", "wandb-summary.json", "wandb-metadata.json"}}):
                tar.add(item, arcname=str(Path(run_dir.name) / item.relative_to(run_dir)))
        count += 1
print(f"PACKED_RUNS={{count}}", flush=True)
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        script = tmp_dir / "pack_wandb.py"
        script.write_text(pack_code)
        res = colab_train._run_colab(
            ["exec", "-s", sess, "--timeout", "0", "-f", str(script)],
            capture_output=True,
        )
        local_archive = tmp_dir / "wandb_runs.tar.gz"
        dl = colab_train._run_colab(
            ["download", "-s", sess, remote_archive, str(local_archive)],
            capture_output=True,
            check=False,
        )
        if dl.returncode != 0 or not local_archive.is_file():
            return f"No `.wandb` runs found on Colab session {sess!r}."
        with tarfile.open(local_archive, "r:gz") as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(dest_dir, filter="data")
            else:
                tar.extractall(dest_dir)
        return f"Pulled Colab runs from {sess!r} into {dest_dir} ({res.stdout.strip()})."


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>DL Alchemy — Local W&amp;B Viewer</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #161a23;
    --panel2: #1d2230;
    --border: #2a3142;
    --text: #e6ebf5;
    --muted: #8f9bb3;
    --accent: #f5b700;
    --good: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    height: 100vh;
    overflow: hidden;
  }
  aside {
    width: 310px;
    min-width: 260px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
  }
  .brand {
    padding: 14px 16px 10px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .brand h1 { font-size: 14px; margin: 0; letter-spacing: 0.2px; }
  .brand span { color: var(--accent); font-weight: 700; }
  .side-controls {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  input[type="text"], select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 12px;
    outline: none;
  }
  input[type="text"]:focus, select:focus { border-color: var(--accent); }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: #2d2612; border-color: var(--accent); color: var(--accent); }
  .run-list {
    flex: 1;
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .run-card {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    cursor: pointer;
    transition: border-color .12s;
  }
  .run-card.selected { border-color: var(--accent); }
  .run-head { display: flex; align-items: center; gap: 8px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
  .run-name { font-weight: 600; font-size: 12.5px; word-break: break-all; flex: 1; }
  .run-meta { color: var(--muted); font-size: 11px; margin-top: 4px; display: flex; gap: 8px; flex-wrap: wrap; }
  .pill {
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 99px;
    border: 1px solid var(--border);
  }
  .pill.finished { color: var(--good); border-color: #1f4d3f; }
  .pill.running { color: var(--warn); border-color: #5a4618; }
  .pill.interrupted, .pill.failed, .pill.error { color: var(--bad); border-color: #5b2626; }
  main {
    flex: 1;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .toolbar {
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .toolbar label { color: var(--muted); font-size: 12px; display: flex; align-items: center; gap: 6px; }
  .tabs {
    padding: 8px 16px 0;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .tab {
    padding: 6px 10px;
    font-size: 12px;
    color: var(--muted);
    border-bottom: 2px solid transparent;
    cursor: pointer;
  }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); font-weight: 600; }
  .content {
    flex: 1;
    overflow-y: auto;
    padding: 16px;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(430px, 1fr));
    gap: 14px;
  }
  .chart-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px 8px;
    position: relative;
  }
  .chart-title {
    font-size: 12.5px;
    font-weight: 600;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    color: var(--text);
  }
  .chart-title small { color: var(--muted); font-weight: 400; }
  canvas.plot { width: 100%; height: 220px; display: block; cursor: crosshair; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 17, 23, 0.96);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 9px;
    font-size: 11.5px;
    z-index: 50;
    display: none;
    max-width: 340px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
  .table-wrap {
    margin-top: 20px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow-x: auto;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; background: var(--panel2); }
  .empty {
    padding: 48px 24px;
    text-align: center;
    color: var(--muted);
    max-width: 560px;
    margin: 40px auto;
    background: var(--panel);
    border: 1px dashed var(--border);
    border-radius: 12px;
  }
  code { background: var(--panel2); padding: 2px 5px; border-radius: 4px; color: var(--accent); }
  .status-bar { color: var(--muted); font-size: 11.5px; margin-left: auto; }
</style>
</head>
<body>
  <aside>
    <div class="brand">
      <h1><span>W&amp;B</span> Local Viewer</h1>
      <button id="refreshBtn" title="Refresh runs">↻</button>
    </div>
    <div class="side-controls">
      <input id="runSearch" type="text" placeholder="Filter runs by name or tag..." />
      <div class="btn-row">
        <button id="selectAllBtn">Select all</button>
        <button id="selectNoneBtn">None</button>
        <button id="pullColabBtn" class="primary" title="Download offline .wandb runs from active Colab session">Pull Colab</button>
      </div>
    </div>
    <div id="runList" class="run-list"></div>
  </aside>

  <main>
    <div class="toolbar">
      <input id="metricSearch" type="text" placeholder="Filter metrics (e.g. loss, lr, rms)..." style="width:230px" />
      <label>X-axis
        <select id="xAxis">
          <option value="step">Step</option>
          <option value="runtime">Runtime (min)</option>
        </select>
      </label>
      <label>Smooth <input id="smooth" type="range" min="0" max="0.95" step="0.05" value="0" /> <span id="smoothVal">0.00</span></label>
      <label><input id="logY" type="checkbox" /> Log Y</label>
      <label><input id="autoRefresh" type="checkbox" checked /> Auto-refresh (5s)</label>
      <span id="statusBar" class="status-bar">Loading...</span>
    </div>
    <div id="groupTabs" class="tabs"></div>
    <div class="content">
      <div id="charts" class="grid"></div>
      <div id="summarySection" class="table-wrap" style="display:none"></div>
    </div>
  </main>

  <div id="tooltip" class="tooltip"></div>

<script>
const PALETTE = [
  "#f5b700", "#38bdf8", "#34d399", "#f472b6", "#a78bfa",
  "#fb923c", "#2dd4bf", "#f87171", "#c084fc", "#facc15"
];

let allRuns = [];
let selectedIds = new Set();
let initializedSelection = false;
let activeGroup = "All";
let chartStates = [];

const $ = (id) => document.getElementById(id);

function runColor(idx) { return PALETTE[idx % PALETTE.length]; }

function fmtVal(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1000 || a < 1e-3) return v.toExponential(2);
  return v.toFixed(4).replace(/\.?0+$/, "");
}

function fmtDur(s) {
  if (!s) return "0s";
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60), rem = Math.round(s % 60);
  return `${m}m ${rem}s`;
}

function smoothSeries(ys, alpha) {
  if (!alpha || alpha <= 0 || ys.length < 2) return ys;
  const out = new Array(ys.length);
  let acc = ys[0];
  out[0] = acc;
  for (let i = 1; i < ys.length; i++) {
    acc = alpha * acc + (1 - alpha) * ys[i];
    out[i] = acc;
  }
  return out;
}

function metricGroup(name) {
  const idx = name.indexOf("/");
  return idx > 0 ? name.slice(0, idx) : "general";
}

function renderRunList() {
  const q = $("runSearch").value.trim().toLowerCase();
  const list = $("runList");
  list.innerHTML = "";
  const filtered = allRuns.filter((r) =>
    !q || r.name.toLowerCase().includes(q) || (r.tags || []).some((t) => t.toLowerCase().includes(q))
  );
  if (!filtered.length) {
    list.innerHTML = `<div style="color:var(--muted);padding:12px;font-size:12px">No runs match.</div>`;
    return;
  }
  filtered.forEach((run) => {
    const idx = allRuns.findIndex((x) => x.id === run.id);
    const card = document.createElement("div");
    card.className = "run-card" + (selectedIds.has(run.id) ? " selected" : "");
    const stClass = run.state.split(" ")[0];
    card.innerHTML = `
      <div class="run-head">
        <span class="dot" style="background:${runColor(idx)}"></span>
        <span class="run-name">${run.name}</span>
        <span class="pill ${stClass}">${run.state}</span>
      </div>
      <div class="run-meta">
        <span>step ${run.step}</span>
        <span>${fmtDur(run.runtime_s)}</span>
        ${run.gpu ? `<span>${run.gpu.replace("NVIDIA ", "")}</span>` : ""}
        ${(run.tags || []).map((t) => `<span class="pill">${t}</span>`).join("")}
      </div>
    `;
    card.onclick = () => {
      if (selectedIds.has(run.id)) selectedIds.delete(run.id);
      else selectedIds.add(run.id);
      renderRunList();
      renderCharts();
    };
    list.appendChild(card);
  });
}

function renderTabs(metrics) {
  const groups = ["All", ...Array.from(new Set(metrics.map(metricGroup))).sort()];
  if (!groups.includes(activeGroup)) activeGroup = "All";
  const bar = $("groupTabs");
  bar.innerHTML = "";
  groups.forEach((g) => {
    const el = document.createElement("div");
    el.className = "tab" + (g === activeGroup ? " active" : "");
    el.textContent = g;
    el.onclick = () => { activeGroup = g; renderCharts(); };
    bar.appendChild(el);
  });
}

function drawPlot(canvas, metric, traces, xMode, logY) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 420;
  const H = canvas.clientHeight || 220;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const pad = { l: 54, r: 14, t: 10, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const prepared = traces.map((t) => {
    const pts = [];
    for (let i = 0; i < t.xs.length; i++) {
      const x = xMode === "runtime" ? t.xs[i] / 60.0 : t.xs[i];
      const rawY = t.ys[i];
      const y = logY ? (rawY > 0 ? Math.log10(rawY) : NaN) : rawY;
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      pts.push([x, y, rawY]);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    return { ...t, pts };
  });

  ctx.clearRect(0, 0, W, H);
  if (!Number.isFinite(minX) || !Number.isFinite(minY)) {
    ctx.fillStyle = "#8f9bb3";
    ctx.font = "12px sans-serif";
    ctx.fillText("No valid points", pad.l + 10, pad.t + 30);
    return null;
  }
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { const d = Math.abs(minY) * 0.1 || 1; minY -= d; maxY += d; }
  const yPad = (maxY - minY) * 0.06;
  minY -= yPad; maxY += yPad;

  const toX = (x) => pad.l + ((x - minX) / (maxX - minX)) * pw;
  const toY = (y) => pad.t + ph - ((y - minY) / (maxY - minY)) * ph;

  // Grid lines
  ctx.strokeStyle = "#232a3a";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8f9bb3";
  ctx.font = "10.5px monospace";
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const yv = minY + frac * (maxY - minY);
    const py = toY(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
    const label = logY ? fmtVal(Math.pow(10, yv)) : fmtVal(yv);
    ctx.fillText(label, 4, py + 3);
  }
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const xv = minX + frac * (maxX - minX);
    const px = toX(xv);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
    const label = xMode === "runtime" ? `${xv.toFixed(1)}m` : String(Math.round(xv));
    ctx.fillText(label, Math.max(pad.l, Math.min(W - 40, px - 12)), H - 8);
  }

  // Lines
  prepared.forEach((t) => {
    if (!t.pts.length) return;
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    t.pts.forEach((p, idx) => {
      const px = toX(p[0]), py = toY(p[1]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    if (t.pts.length === 1) {
      ctx.fillStyle = t.color;
      ctx.beginPath(); ctx.arc(toX(t.pts[0][0]), toY(t.pts[0][1]), 3, 0, Math.PI * 2); ctx.fill();
    }
  });

  return { metric, prepared, minX, maxX, pad, pw, ph, xMode };
}

function attachHover(canvas, state) {
  if (!state) return;
  const tip = $("tooltip");
  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < state.pad.l || mx > rect.width - state.pad.r) {
      tip.style.display = "none";
      return;
    }
    const xHover = state.minX + ((mx - state.pad.l) / state.pw) * (state.maxX - state.minX);
    const rows = [];
    state.prepared.forEach((t) => {
      if (!t.pts.length) return;
      let best = t.pts[0], bestD = Math.abs(best[0] - xHover);
      for (let i = 1; i < t.pts.length; i++) {
        const d = Math.abs(t.pts[i][0] - xHover);
        if (d < bestD) { bestD = d; best = t.pts[i]; }
      }
      rows.push(`<div style="display:flex;gap:8px;align-items:center"><span class="dot" style="background:${t.color};width:8px;height:8px"></span><span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${t.name}</span><b>${fmtVal(best[2])}</b></div>`);
    });
    const xLabel = state.xMode === "runtime" ? `${xHover.toFixed(2)} min` : `step ${Math.round(xHover)}`;
    tip.innerHTML = `<div style="color:var(--muted);margin-bottom:4px">${state.metric} @ ${xLabel}</div>` + rows.join("");
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 360, e.clientX + 14) + "px";
    tip.style.top = Math.min(window.innerHeight - 180, e.clientY + 14) + "px";
  };
  canvas.onmouseleave = () => { tip.style.display = "none"; };
}

function renderSummaryTable(selected) {
  const wrap = $("summarySection");
  if (!selected.length) { wrap.style.display = "none"; return; }
  const cfgKeys = Array.from(new Set(selected.flatMap((r) => Object.keys(r.config || {})))).slice(0, 14);
  const sumKeys = Array.from(new Set(selected.flatMap((r) => Object.keys(r.summary || {}))))
    .filter((k) => k.includes("loss") || k === "lr" || k.includes("sharpness"))
    .slice(0, 8);
  const cols = [...sumKeys, ...cfgKeys];
  if (!cols.length) { wrap.style.display = "none"; return; }
  wrap.style.display = "block";
  wrap.innerHTML = `
    <table>
      <thead><tr><th>Run</th><th>State</th><th>Step</th>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>
        ${selected.map((r) => {
          const idx = allRuns.findIndex((x) => x.id === r.id);
          return `<tr>
            <td><span class="dot" style="background:${runColor(idx)};display:inline-block;margin-right:6px"></span>${r.name}</td>
            <td>${r.state}</td>
            <td>${r.step}</td>
            ${cols.map((c) => {
              const v = (c in (r.summary || {})) ? fmtVal(r.summary[c]) : (r.config && c in r.config ? JSON.stringify(r.config[c]) : "—");
              return `<td>${v}</td>`;
            }).join("")}
          </tr>`;
        }).join("")}
      </tbody>
    </table>
  `;
}

function renderCharts() {
  const selected = allRuns.filter((r) => selectedIds.has(r.id));
  const metricSet = new Set();
  selected.forEach((r) => (r.metrics || []).forEach((m) => metricSet.add(m)));
  const allMetrics = Array.from(metricSet).sort((a, b) => {
    const prio = (m) => m.includes("val") && m.includes("loss") ? 0 : m.includes("train") && m.includes("loss") ? 1 : m === "lr" ? 2 : m.startsWith("system/") ? 9 : 5;
    return prio(a) - prio(b) || a.localeCompare(b);
  });
  renderTabs(allMetrics);

  const q = $("metricSearch").value.trim().toLowerCase();
  const visibleMetrics = allMetrics.filter((m) =>
    (activeGroup === "All" || metricGroup(m) === activeGroup) &&
    (!q || m.toLowerCase().includes(q))
  );

  const container = $("charts");
  container.innerHTML = "";
  chartStates = [];

  if (!allRuns.length) {
    container.innerHTML = `
      <div class="empty" style="grid-column:1/-1">
        <h3>No <code>.wandb</code> runs found yet</h3>
        <p>Start a local run (offline W&amp;B logs automatically into <code>./wandb/</code>), or click <b>Pull Colab</b> to fetch offline runs from your active Colab session.</p>
      </div>`;
    renderSummaryTable([]);
    return;
  }
  if (!selected.length) {
    container.innerHTML = `<div class="empty" style="grid-column:1/-1">Select one or more runs in the left sidebar.</div>`;
    renderSummaryTable([]);
    return;
  }

  const xMode = $("xAxis").value;
  const smooth = parseFloat($("smooth").value);
  const logY = $("logY").checked;

  visibleMetrics.forEach((metric) => {
    const traces = [];
    selected.forEach((r) => {
      const s = r.series && r.series[metric];
      if (!s || !s.value.length) return;
      const idx = allRuns.findIndex((x) => x.id === r.id);
      traces.push({
        name: r.name,
        color: runColor(idx),
        xs: xMode === "runtime" ? s.runtime : s.step,
        ys: smoothSeries(s.value, smooth),
      });
    });
    if (!traces.length) return;
    const card = document.createElement("div");
    card.className = "chart-card";
    const lastVals = traces.map((t) => fmtVal(t.ys[t.ys.length - 1])).slice(0, 3).join(" · ");
    card.innerHTML = `<div class="chart-title"><span>${metric}</span><small>${lastVals}</small></div><canvas class="plot"></canvas>`;
    container.appendChild(card);
    const canvas = card.querySelector("canvas");
    const st = drawPlot(canvas, metric, traces, xMode, logY);
    attachHover(canvas, st);
    chartStates.push({ canvas, metric, traces });
  });

  renderSummaryTable(selected);
}

async function fetchRuns() {
  try {
    const res = await fetch("/api/runs");
    const data = await res.json();
    allRuns = data.runs || [];
    if (!initializedSelection && allRuns.length) {
      allRuns.slice(0, 6).forEach((r) => selectedIds.add(r.id));
      initializedSelection = true;
    }
    $("statusBar").textContent = `${allRuns.length} run(s) in ${data.root} · updated ${new Date().toLocaleTimeString()}`;
    renderRunList();
    renderCharts();
  } catch (err) {
    $("statusBar").textContent = `Error: ${err}`;
  }
}

$("refreshBtn").onclick = fetchRuns;
$("selectAllBtn").onclick = () => { allRuns.forEach((r) => selectedIds.add(r.id)); renderRunList(); renderCharts(); };
$("selectNoneBtn").onclick = () => { selectedIds.clear(); renderRunList(); renderCharts(); };
$("runSearch").oninput = renderRunList;
$("metricSearch").oninput = renderCharts;
$("xAxis").onchange = renderCharts;
$("logY").onchange = renderCharts;
$("smooth").oninput = () => { $("smoothVal").textContent = parseFloat($("smooth").value).toFixed(2); renderCharts(); };
$("pullColabBtn").onclick = async () => {
  $("statusBar").textContent = "Pulling offline .wandb runs from Colab...";
  try {
    const res = await fetch("/api/pull-colab", { method: "POST" });
    const data = await res.json();
    $("statusBar").textContent = data.message || data.error;
    if (res.ok) await fetchRuns();
  } catch (err) {
    $("statusBar").textContent = `Pull failed: ${err}`;
  }
};

window.addEventListener("resize", () => renderCharts());
setInterval(() => { if ($("autoRefresh").checked) fetchRuns(); }, 5000);
fetchRuns();
</script>
</body>
</html>
"""


def make_handler(store: RunStore, colab_session: str | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/runs":
                self._send_json({"root": str(store.root), "runs": store.load_all()})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/pull-colab":
                try:
                    msg = pull_colab_wandb_runs(store.root, session=colab_session)
                    self._send_json({"ok": True, "message": msg})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        default="wandb",
        help="Directory (or single .wandb file) to browse (default: ./wandb)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    parser.add_argument(
        "--pull-colab",
        action="store_true",
        help="Pull offline .wandb runs from the active Colab session before starting",
    )
    parser.add_argument(
        "-s",
        "--session",
        default=None,
        help="Colab session name for --pull-colab (default: dl-alchemy)",
    )
    args = parser.parse_args()

    root = Path(args.dir).resolve()
    if args.pull_colab:
        print(pull_colab_wandb_runs(root, session=args.session), flush=True)

    store = RunStore(root)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store, colab_session=args.session))
    url = f"http://{args.host}:{args.port}"
    print(f"Serving local W&B viewer for {root} at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped local W&B viewer.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
