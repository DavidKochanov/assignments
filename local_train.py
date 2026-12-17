from __future__ import annotations

import argparse
import gc
import importlib
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch

from model_config import resolve_model_config
from model_io import is_native_model_dir
from utils import (
    CONFIG_WANDB_ENTITY,
    local_max_micro_batch_size,
    local_max_parallel_runs,
)

if TYPE_CHECKING:
    from train import TrainConfig

_WANDB_OFFLINE_NOTICED = False


def _wandb_is_configured(entity: str | None) -> bool:
    if not entity or entity == "YOUR_WANDB_USERNAME_OR_TEAM":
        return False
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc = Path.home() / ".netrc"
    if netrc.is_file():
        try:
            return "api.wandb.ai" in netrc.read_text()
        except OSError:
            return False
    return False


def ensure_local_wandb_mode(config: "TrainConfig") -> None:
    """Fall back to offline W&B locally when credentials/entity are not configured."""
    global _WANDB_OFFLINE_NOTICED
    if not config.wandb_online:
        return
    if os.environ.get("WANDB_MODE"):
        return
    if _wandb_is_configured(config.wandb_entity):
        return
    os.environ["WANDB_MODE"] = "offline"
    if not _WANDB_OFFLINE_NOTICED:
        _WANDB_OFFLINE_NOTICED = True
        print(
            "Local GPU: W&B is not configured locally "
            f"(wandb_entity={config.wandb_entity!r}, no WANDB_API_KEY or ~/.netrc login). "
            "Setting WANDB_MODE=offline so metrics and loggers still save under ./wandb/. "
            "For online logging, set CONFIG_WANDB_ENTITY in utils.py and run `uv run wandb login`.",
            flush=True,
        )


def _requires_single_micro_batch(config: "TrainConfig") -> bool:
    for logger in config.metric_loggers:
        if getattr(logger.fn, "probe", None) == "batch":
            return True
    return False


def _choose_num_micro_batches(batch_size: int, current: int, max_micro_batch_size: int) -> int:
    if batch_size // current <= max_micro_batch_size:
        return current
    for candidate in range(current, batch_size + 1):
        if batch_size % candidate == 0 and batch_size // candidate <= max_micro_batch_size:
            return candidate
    return batch_size


def prepare_local_config(
    config: "TrainConfig",
    *,
    max_micro_batch_size: int | None = None,
) -> "TrainConfig":
    """Adjust a TrainConfig for a local GPU without changing effective batch size or run name."""
    from train import checked_train_config, training_run_name

    config = checked_train_config(config)
    ensure_local_wandb_mode(config)

    limit = local_max_micro_batch_size() if max_micro_batch_size is None else max_micro_batch_size
    if limit is not None and limit > 0 and not _requires_single_micro_batch(config):
        target_mb = _choose_num_micro_batches(
            config.batch_size,
            config.num_micro_batches,
            limit,
        )
        if target_mb != config.num_micro_batches:
            run_name = training_run_name(config)
            print(
                f"Local GPU: adjusting num_micro_batches {config.num_micro_batches} -> {target_mb} "
                f"(micro_batch_size={config.batch_size // target_mb}, "
                f"effective batch_size={config.batch_size}) for {run_name}",
                flush=True,
            )
            config = replace(config, num_micro_batches=target_mb)
    return config


def _config_model_shape(config: "TrainConfig"):
    return resolve_model_config(
        model_name=config.model_name,
        model_config=config.model_config,
    )


def _config_context_length(config: "TrainConfig") -> int:
    ds_len = getattr(config.train_dataset, "context_length", None)
    if ds_len:
        return int(ds_len)
    return int(_config_model_shape(config).context_length)


def estimate_model_params(config: "TrainConfig") -> int:
    """Fast analytical parameter-count estimate (matches native AutoregressiveLM within ~2%)."""
    mc = _config_model_shape(config)
    h = mc.hidden_size
    inter = mc.intermediate_size
    layers = mc.num_hidden_layers
    vocab = mc.vocab_size
    emb_mult = 1 if config.tie_word_embeddings else 2
    embed_params = emb_mult * vocab * h
    kv_ratio = mc.num_key_value_heads / max(1, mc.num_attention_heads)
    attn_params = int((2 + 2 * kv_ratio) * h * h)
    mlp_params = 3 * h * inter
    return embed_params + layers * (attn_params + mlp_params)


def estimate_run_vram_gib(config: "TrainConfig") -> float:
    """Estimate peak process VRAM (GiB) calibrated on G4 (95 GiB) and RTX 5060 Ti (16 GiB)."""
    mc = _config_model_shape(config)
    params = estimate_model_params(config)
    mbs = max(1, config.batch_size // max(1, config.num_micro_batches))
    seq_len = _config_context_length(config)
    tok_scale = (mbs * seq_len) / 65_536.0

    # CUDA context + PyTorch allocator baseline per process.
    base_gib = 1.5
    # Weights + grads + AdamW moments (~16 bytes/param in mp/fp32, ~12 in bf16).
    bytes_per_param = 12.0 if config.precision == "bf16" else 16.0
    state_gib = (params * bytes_per_param) / (1024**3)
    # Empirically calibrated activations + logits on d4..d10 compiled (bs=64, seq=1024).
    act_gib = tok_scale * (
        0.00316 * mc.num_hidden_layers * mc.hidden_size
        + 1.0 * (mc.vocab_size / 4096.0)
        + 0.4
    )
    if config.precision == "fp32":
        act_gib *= 1.5
    if config.torch_compile_mode is None:
        act_gib *= 1.35
    return base_gib + state_gib + act_gib


def recommend_parallel_workers(
    configs: list["TrainConfig"],
    *,
    device_count: int,
    vram_gib: float,
    requested: int | None = None,
) -> tuple[int, str]:
    """Choose ~optimal worker count for local / Colab GPU sweeps.

    Empirical findings on Colab G4 (RTX PRO 6000 Blackwell, 95 GiB):
      - d6/d8/d10 at bs=64, seq=1024 saturate the GPU to 99.9-100% util at 1x.
      - Even d4 at bs=64, seq=1024 hits 93% util; running 2x or 4x concurrently
        on one GPU drops aggregate throughput by ~8% and delays checkpoint saves.
      - Tiny under-saturated runs (<5M params or <32k tokens/step, e.g. A5 SpamLang
        or small-batch probes) benefit from packing 2-4 workers with NVIDIA MPS on
        high-VRAM (>=32 GiB) GPUs.
    """
    n_jobs = len(configs)
    if n_jobs <= 1:
        return 1, "single job"

    if device_count <= 0:
        if requested is not None and requested > 1:
            workers = min(n_jobs, requested)
            return workers, f"explicit CPU parallel ({workers} workers)"
        return 1, "CPU mode"

    max_vram = max(estimate_run_vram_gib(c) for c in configs)
    vram_cap_per_gpu = max(1, int((0.85 * vram_gib) // max_vram)) if vram_gib > 0 else 1

    if requested is not None:
        max_safe = device_count * vram_cap_per_gpu
        workers = min(n_jobs, max(1, requested), max_safe)
        if workers < min(n_jobs, requested):
            return (
                workers,
                f"requested {requested}, clamped to {workers} for VRAM safety "
                f"(~{max_vram:.1f} GiB/run on {vram_gib:.1f} GiB GPU)",
            )
        return workers, f"explicit ({workers} parallel worker(s), ~{max_vram:.1f} GiB/run)"

    max_params = max(estimate_model_params(c) for c in configs)
    max_tokens = max(c.batch_size * _config_context_length(c) for c in configs)

    if vram_gib >= 32.0 and (max_params < 5_000_000 or max_tokens < 32_768):
        workers_per_gpu = min(4, vram_cap_per_gpu)
        workers = min(n_jobs, device_count * workers_per_gpu)
        if workers > 1:
            return (
                workers,
                f"auto: small under-saturated runs (~{max_params/1e6:.1f}M params, "
                f"{max_tokens:,} tok/step) -> {workers_per_gpu}/GPU (~{max_vram:.1f} GiB/run)",
            )

    workers = min(n_jobs, device_count)
    if device_count > 1:
        return workers, f"auto: 1 run/GPU across {device_count} GPUs"
    return (
        1,
        "auto: 1 run/GPU (compute-saturated; sequential maximizes throughput and "
        "saves checkpoints incrementally; set DL_ALCHEMY_LOCAL_MAX_PARALLEL_RUNS=2 to override)",
    )


def _completed_local_model_exists(config: "TrainConfig") -> tuple[bool, str]:
    from train import checked_train_config, training_run_name

    config = checked_train_config(config)
    run_name = training_run_name(config)
    if config.force_run or not config.save_model:
        return False, run_name
    run_dir = Path(config.model_dir) / run_name
    return is_native_model_dir(run_dir), run_name


def _release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_runner_path(runner: Callable[["TrainConfig"], object]) -> str | None:
    mod = getattr(runner, "__module__", None)
    qualname = getattr(runner, "__qualname__", None)
    if not mod or not qualname or "<locals>" in qualname or "." in qualname:
        return None
    try:
        resolved = getattr(importlib.import_module(mod), qualname)
    except Exception:
        return None
    return f"{mod}:{qualname}" if resolved is runner else None


def _parse_requested_parallel(value: int | str | None) -> int | None:
    if value is None:
        return local_max_parallel_runs()
    if isinstance(value, str):
        if value.strip().lower() in {"auto", "none", ""}:
            return None
        parsed = int(value)
    else:
        parsed = int(value)
    if parsed < 1:
        raise ValueError(f"local_max_parallel_runs must be 'auto' or >= 1, got {value!r}.")
    return parsed


@contextmanager
def _mps_context(enabled: bool):
    """Best-effort NVIDIA MPS daemon for concurrent multi-process sharing of one GPU."""
    if not enabled or os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        yield {}
        return
    mps_bin = shutil.which("nvidia-cuda-mps-control")
    if not mps_bin:
        yield {}
        return

    pipe_dir = f"/tmp/dl_alchemy_mps_{os.getpid()}"
    log_dir = f"/tmp/dl_alchemy_mps_log_{os.getpid()}"
    os.makedirs(pipe_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    mps_env = {
        "CUDA_MPS_PIPE_DIRECTORY": pipe_dir,
        "CUDA_MPS_LOG_DIRECTORY": log_dir,
    }
    env = {**os.environ, **mps_env}
    started = False
    try:
        res = subprocess.run([mps_bin, "-d"], env=env, capture_output=True, text=True)
        if res.returncode == 0:
            started = True
            print(f"Local GPU: started NVIDIA MPS daemon ({pipe_dir}) for shared-GPU concurrency.", flush=True)
            yield mps_env
        else:
            yield {}
    except OSError:
        yield {}
    finally:
        if started:
            subprocess.run([mps_bin], input="quit\n", text=True, env=env, check=False)
            shutil.rmtree(pipe_dir, ignore_errors=True)
            shutil.rmtree(log_dir, ignore_errors=True)


def _gpu_ids_for_slots(device_count: int) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [part.strip() for part in visible.split(",") if part.strip()]
        if ids:
            return ids
    return [str(i) for i in range(device_count)]


def _run_parallel_jobs(
    pending: list[tuple[int, str, "TrainConfig"]],
    *,
    runner_path: str,
    workers: int,
    device_count: int,
    device_label: str,
) -> list[dict]:
    shared_gpu = device_count > 0 and workers > device_count
    gpu_ids = _gpu_ids_for_slots(device_count) if device_count > 0 else []
    repo_root = str(Path(__file__).resolve().parent)

    results: list[dict] = []
    errors: list[str] = []
    queue = list(pending)
    free_slots = list(range(workers))
    active: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="dl_alchemy_parallel_") as tmp, _mps_context(
        shared_gpu
    ) as mps_env:
        tmp_dir = Path(tmp)

        def launch_next(slot: int, item: tuple[int, str, "TrainConfig"]) -> None:
            job_index, run_name, config = item
            # On a shared single GPU, `compile(default)` matches `reduce-overhead`
            # speed (86.66 vs 86.68 ms/step on G4), compiles 2x faster, and avoids
            # CUDA graph private-pool VRAM overhead across processes.
            if shared_gpu and config.torch_compile_mode == "reduce-overhead":
                config = replace(config, torch_compile_mode="default")

            payload_path = tmp_dir / f"job_{job_index}.pkl"
            log_path = tmp_dir / f"job_{job_index}.log"
            with payload_path.open("wb") as f:
                pickle.dump({"runner_path": runner_path, "config": config}, f)

            env = os.environ.copy()
            env.update(mps_env)
            env["PYTHONUNBUFFERED"] = "1"
            if gpu_ids:
                env["CUDA_VISIBLE_DEVICES"] = gpu_ids[slot % len(gpu_ids)]
            if shared_gpu:
                env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/dl_alchemy_inductor_s{slot}"
                env["TRITON_CACHE_DIR"] = f"/tmp/dl_alchemy_triton_s{slot}"
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root

            log_fh = log_path.open("w")
            proc = subprocess.Popen(
                [sys.executable, "-m", "local_train", "--worker", str(payload_path)],
                cwd=repo_root,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            gpu_tag = f"GPU {env['CUDA_VISIBLE_DEVICES']}" if gpu_ids else "CPU"
            print(
                f"[slot {slot}/{workers} | {gpu_tag}] Started {run_name} (pid={proc.pid})",
                flush=True,
            )
            active.append(
                {
                    "slot": slot,
                    "job_index": job_index,
                    "run_name": run_name,
                    "config": config,
                    "proc": proc,
                    "log_fh": log_fh,
                    "log_path": log_path,
                    "t0": time.perf_counter(),
                }
            )

        try:
            while queue or active:
                while queue and free_slots and not errors:
                    slot = free_slots.pop(0)
                    launch_next(slot, queue.pop(0))

                still_active = []
                for entry in active:
                    rc = entry["proc"].poll()
                    if rc is None:
                        still_active.append(entry)
                        continue
                    entry["log_fh"].close()
                    elapsed = time.perf_counter() - entry["t0"]
                    free_slots.append(entry["slot"])
                    free_slots.sort()
                    if rc == 0:
                        print(
                            f"[slot {entry['slot']}/{workers}] Finished {entry['run_name']} "
                            f"in {elapsed / 60:.1f} min",
                            flush=True,
                        )
                        results.append(
                            {
                                "job_index": entry["job_index"],
                                "backend": "local",
                                "run_name": entry["run_name"],
                                "run_name_suffix": entry["config"].run_name_suffix,
                                "gpu": device_label,
                                "skipped": False,
                                "elapsed_seconds": elapsed,
                            }
                        )
                    else:
                        tail = entry["log_path"].read_text(errors="replace")[-1500:]
                        errors.append(
                            f"Worker failed for {entry['run_name']} (exit {rc}):\n{tail}"
                        )
                active = still_active
                if active:
                    time.sleep(0.25)
        except KeyboardInterrupt:
            for entry in active:
                if entry["proc"].poll() is None:
                    entry["proc"].terminate()
            for entry in active:
                entry["proc"].wait(timeout=15)
                entry["log_fh"].close()
            raise

    if errors:
        raise RuntimeError("\n\n".join(errors))
    return results


def _run_worker_payload(payload_path: str) -> None:
    with open(payload_path, "rb") as f:
        payload = pickle.load(f)
    mod_name, _, attr = payload["runner_path"].partition(":")
    runner = getattr(importlib.import_module(mod_name), attr)
    config = payload["config"]
    try:
        runner(config)
    finally:
        _release_cuda_memory()


def launch_training_jobs(
    configs: list["TrainConfig"],
    *,
    runner: Callable[["TrainConfig"], object] | None = None,
    max_micro_batch_size: int | None = None,
    local_max_parallel_runs: int | str | None = None,
    allow_cpu: bool = False,
    **unused_kwargs,
):
    """Run a list of TrainConfigs on local / Colab GPUs with optimal auto-parallelism."""
    assert isinstance(
        configs, list
    ), "launch_training_jobs expects a list[TrainConfig]; use [config] for one job."
    if not configs:
        raise ValueError("launch_training_jobs requires at least one TrainConfig.")

    has_cuda = torch.cuda.is_available()
    if not allow_cpu and not has_cuda:
        raise RuntimeError(
            "No CUDA GPU detected. Local GPU training requires an NVIDIA GPU with "
            "a compatible PyTorch CUDA install (or set DL_ALCHEMY_BACKEND=modal)."
        )

    device_count = torch.cuda.device_count() if has_cuda else 0
    if has_cuda and device_count > 0:
        props = torch.cuda.get_device_properties(0)
        vram_gib = props.total_memory / (1024**3)
        prefix = f"{device_count}x " if device_count > 1 else ""
        device_label = f"{prefix}{props.name} ({vram_gib:.1f} GiB)"
    else:
        vram_gib = 0.0
        device_label = "cpu"

    if runner is None:
        from train import train as runner

    jobs = []
    pending: list[tuple[int, str, "TrainConfig"]] = []
    for job_index, config in enumerate(configs):
        exists, run_name = _completed_local_model_exists(config)
        if exists:
            jobs.append(
                {
                    "job_index": job_index,
                    "backend": "local",
                    "run_name": run_name,
                    "run_name_suffix": config.run_name_suffix,
                    "gpu": device_label,
                    "skipped": True,
                    "elapsed_seconds": 0.0,
                }
            )
        else:
            prepared = prepare_local_config(config, max_micro_batch_size=max_micro_batch_size)
            pending.append((job_index, run_name, prepared))

    if not pending:
        print("No local training jobs to run; all requested models already exist.")
        for job in jobs:
            print(f"  job {job['job_index']}: skipped existing model {job['run_name']!r}")
        return jobs

    requested = _parse_requested_parallel(local_max_parallel_runs)
    workers, reason = recommend_parallel_workers(
        [cfg for _, _, cfg in pending],
        device_count=device_count,
        vram_gib=vram_gib,
        requested=requested,
    )
    runner_path = _resolve_runner_path(runner) if workers > 1 else None
    if workers > 1 and runner_path is None:
        print(
            "Local GPU: custom unpicklable runner passed; falling back to sequential execution.",
            flush=True,
        )
        workers = 1

    sweep_start = time.perf_counter()
    if workers > 1 and runner_path is not None:
        print(
            f"Running {len(pending)} local training job(s) with {workers} parallel worker(s) "
            f"on {device_label} ({len(jobs)} skipped) [{reason}].",
            flush=True,
        )
        jobs.extend(
            _run_parallel_jobs(
                pending,
                runner_path=runner_path,
                workers=workers,
                device_count=device_count,
                device_label=device_label,
            )
        )
    else:
        print(
            f"Running {len(pending)} local training job(s) sequentially on {device_label} "
            f"({len(jobs)} skipped) [{reason}].",
            flush=True,
        )
        for position, (job_index, run_name, prepared) in enumerate(pending, start=1):
            print(f"\n[{position}/{len(pending)}] Starting {run_name}", flush=True)
            t0 = time.perf_counter()
            try:
                runner(prepared)
            finally:
                _release_cuda_memory()
            elapsed = time.perf_counter() - t0
            jobs.append(
                {
                    "job_index": job_index,
                    "backend": "local",
                    "run_name": run_name,
                    "run_name_suffix": prepared.run_name_suffix,
                    "gpu": device_label,
                    "skipped": False,
                    "elapsed_seconds": elapsed,
                }
            )

    jobs.sort(key=lambda job: job["job_index"])
    total_elapsed = time.perf_counter() - sweep_start
    print(
        f"\nCompleted {len(pending)} local training job(s) in {total_elapsed / 60:.1f} min.",
        flush=True,
    )
    return jobs


def _main() -> None:
    parser = argparse.ArgumentParser(description="Internal worker entrypoint for local_train.")
    parser.add_argument("--worker", required=True, help="Path to pickled worker payload.")
    args = parser.parse_args()
    _run_worker_payload(args.worker)


if __name__ == "__main__":
    _main()
