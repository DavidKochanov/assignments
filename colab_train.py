"""Run DL Alchemy training and measurement jobs on Google Colab GPUs via `google-colab-cli`.

Usage:
    # Run any existing experiment launcher on Colab:
    DL_ALCHEMY_BACKEND=colab DL_ALCHEMY_COLAB_GPU=A100 uv run python -m experiments.smoke.modal_smoke_train

    # Or manage a persistent Colab session manually:
    uv run python -m colab_train usage
    uv run python -m colab_train start --gpu A100
    uv run python -m colab_train stop
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from metric_logging import importable_metric_loggers
from model_io import is_native_model_dir
from utils import (
    DATA_DIR,
    MODEL_DIR,
    REPO_ROOT,
    WANDB_ENTITY,
    WANDB_PROJECT,
    colab_drive_root,
    colab_gpu,
    colab_high_mem,
    colab_keep_session,
    colab_session_name,
    local_max_parallel_runs,
)

if TYPE_CHECKING:
    from train import TrainConfig


REMOTE_REPO_DIR = "/content/assignments"
REMOTE_SCRATCH_ROOT = "/content/dl_alchemy"
REMOTE_DATA_DIR = f"{REMOTE_SCRATCH_ROOT}/data"
REMOTE_MODEL_DIR = f"{REMOTE_SCRATCH_ROOT}/ckpts"
REMOTE_SRC_ARCHIVE = "/content/alchemy_src.tar.gz"
REMOTE_PAYLOAD_PATH = "/content/alchemy_job.pkl"
REMOTE_ARTIFACT_ARCHIVE = "/content/alchemy_artifacts.tar.gz"

IGNORED_SOURCE_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "cache",
    "ckpts",
    "data",
    "plots",
    "results",
    "slurmjobs",
    "temp_scripts",
    "wandb",
}
IGNORED_SOURCE_NAMES = {
    ".env",
    ".wandb.secret.env",
}


def _colab_bin() -> str:
    path = shutil.which("colab")
    if not path:
        raise RuntimeError(
            "`colab` CLI not found on PATH. Install it with: "
            "`uv tool install google-colab-cli`"
        )
    return path


def _run_colab(
    args: list[str],
    *,
    capture_output: bool = False,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess:
    cmd = [_colab_bin(), *args]
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=capture_output,
        check=check,
    )


def _ignore_source_path(rel_path: Path) -> bool:
    if rel_path.name in IGNORED_SOURCE_NAMES:
        return True
    if any(part in IGNORED_SOURCE_PARTS for part in rel_path.parts):
        return True
    return rel_path.suffix in {".pyc", ".pyo"}


def build_source_archive(archive_path: Path, repo_root: Path = REPO_ROOT) -> Path:
    repo_root = Path(repo_root)
    with tarfile.open(archive_path, "w:gz") as tar:
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_SOURCE_PARTS)
            for filename in sorted(filenames):
                path = Path(dirpath) / filename
                rel = path.relative_to(repo_root)
                if _ignore_source_path(rel):
                    continue
                if path.is_file():
                    tar.add(path, arcname=str(rel))
    return archive_path


def _local_wandb_api_key() -> str | None:
    env_key = os.environ.get("WANDB_API_KEY")
    if env_key:
        return env_key
    netrc = Path.home() / ".netrc"
    if not netrc.is_file():
        return None
    try:
        text = netrc.read_text()
    except OSError:
        return None
    match = re.search(
        r"machine\s+api\.wandb\.ai\b.*?password\s+(\S+)",
        text,
        flags=re.DOTALL,
    )
    return match.group(1) if match else None


def _colab_python() -> str:
    colab_bin = Path(_colab_bin())
    try:
        first_line = colab_bin.read_text().splitlines()[0]
        if first_line.startswith("#!"):
            interp = first_line[2:].strip().split()[0]
            if Path(interp).is_file():
                return interp
    except OSError:
        pass
    raise RuntimeError(f"Could not locate Python interpreter for colab CLI at {colab_bin}.")


def adopt_browser_session(
    session: str,
    *,
    gpu: str | None = None,
) -> dict | None:
    """Adopt an already-running Colab GPU runtime (e.g. started in the browser) into colab-cli."""
    target_gpu = (gpu or "").strip().upper()
    script = f"""
import json, sys
from colab_cli.common import state
from colab_cli.state import SessionState

session_name = {session!r}
target_gpu = {target_gpu!r}
assignments = state.client.list_assignments()
gpu_assignments = [a for a in assignments if a.variant.name == "GPU"]
chosen = None
if target_gpu == "CPU":
    chosen = next((a for a in assignments if a.variant.name != "GPU"), None) or (assignments[0] if assignments else None)
else:
    if target_gpu:
        chosen = next((a for a in gpu_assignments if a.accelerator.value.upper() == target_gpu), None)
    if chosen is None and gpu_assignments:
        chosen = gpu_assignments[0]
if chosen is None:
    print(json.dumps({{"adopted": False}}))
    sys.exit(0)

s = SessionState(
    name=session_name,
    token=chosen.runtime_proxy_info.token,
    url=chosen.runtime_proxy_info.url,
    endpoint=chosen.endpoint,
    token_expires_at=chosen.runtime_proxy_info.expires_at(),
    variant=chosen.variant.name,
    accelerator=chosen.accelerator.value,
    machine_shape=chosen.machine_shape.name,
)
state.store.add(s)
print(json.dumps({{
    "adopted": True,
    "session": session_name,
    "endpoint": s.endpoint,
    "accelerator": s.accelerator,
    "machine_shape": s.machine_shape,
}}))
"""
    result = subprocess.run(
        [_colab_python(), "-c", script],
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    import json

    info = json.loads(lines[-1])
    if not info.get("adopted"):
        return None
    print(
        f"Colab: adopted active {info['accelerator']} runtime {info['endpoint']!r} "
        f"as session {session!r}.",
        flush=True,
    )
    return info


def _session_exists(session: str) -> bool:
    result = _run_colab(["status", "-s", session], capture_output=True, check=False)
    return result.returncode == 0


def ensure_session(
    session: str,
    *,
    gpu: str,
    high_mem: bool = False,
) -> bool:
    """Ensure a Colab session exists. Returns True if newly created (caller owns teardown)."""
    if _session_exists(session):
        print(f"Colab: reusing active session {session!r}.", flush=True)
        return False
    adopted = adopt_browser_session(session, gpu=gpu)
    if adopted is not None:
        return False
    args = ["new", "-s", session]
    if gpu and gpu.upper() != "CPU":
        args.extend(["--gpu", gpu.upper()])
    if high_mem:
        args.append("--high-mem")
    print(f"Colab: provisioning session {session!r} (gpu={gpu})...", flush=True)
    _run_colab(args)
    return True


def stop_session(session: str) -> None:
    print(f"Colab: stopping session {session!r} to release GPU...", flush=True)
    _run_colab(["stop", "-s", session], check=False)


DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/dl_alchemy"
A6_DATA_REPO_ID = "kothasuhas/dl_alchemy_a6_generalization"
A6_DATA_REVISION = "145bebd16541824ae099735b57a830aeb410c716"


def resolve_colab_drive_root() -> Path | None:
    """Return the persistent Google Drive root when Drive is mounted inside Colab."""
    configured = colab_drive_root()
    if configured is not None:
        if str(configured).strip().lower() in {"none", "off", "false", ""}:
            return None
        root = Path(configured)
        if Path("/content/drive/MyDrive").is_dir() or root.parent.is_dir():
            return root
        print(
            f"Colab: DL_ALCHEMY_COLAB_DRIVE_ROOT={configured!r} is configured, "
            "but Google Drive is not mounted at /content/drive. Mount Drive in your "
            "Colab notebook (`from google.colab import drive; drive.mount('/content/drive')`) "
            "to enable persistent dataset & checkpoint storage.",
            flush=True,
        )
        return None
    if Path("/content/drive/MyDrive").is_dir():
        return Path(DEFAULT_DRIVE_ROOT)
    return None


def _copy_tree_files(src_dir: Path, dst_dir: Path) -> None:
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if target.is_file() and target.stat().st_size == item.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp")
        shutil.copy2(item, tmp)
        os.replace(tmp, target)


def ensure_colab_dclm_data(
    *,
    local_root: Path | None = None,
    persist_to_drive: bool = True,
) -> Path:
    """Stage DCLM on local Colab SSD, reusing or populating permanent Google Drive cache."""
    from data import DEFAULT_DATASET_DIR_NAME, default_dataset_root

    local_root = Path(local_root) if local_root is not None else default_dataset_root(data_seed=None)
    drive_root = resolve_colab_drive_root()
    drive_data = (drive_root / "data" / DEFAULT_DATASET_DIR_NAME) if drive_root is not None else None

    if not (local_root / "train" / "tokens.bin").is_file():
        if drive_data is not None and (drive_data / "train" / "tokens.bin").is_file():
            print(
                f"Colab: staging permanent DCLM cache from Drive ({drive_data}) -> {local_root}...",
                flush=True,
            )
            t0 = time.perf_counter()
            _copy_tree_files(drive_data, local_root)
            print(f"Colab: staged DCLM to local SSD in {time.perf_counter() - t0:.1f}s.", flush=True)
        else:
            print(f"Colab: downloading DCLM dataset into {local_root}...", flush=True)
            from download_data import download_default_data

            download_default_data(output_dir=local_root)

    if persist_to_drive and drive_data is not None and not (drive_data / "train" / "tokens.bin").is_file():
        print(
            f"Colab: saving permanent DCLM copy to Google Drive ({drive_data})...",
            flush=True,
        )
        t0 = time.perf_counter()
        _copy_tree_files(local_root, drive_data)
        print(
            f"Colab: saved DCLM permanently to Drive in {time.perf_counter() - t0:.1f}s.",
            flush=True,
        )
    return local_root


def ensure_colab_a6_data(
    *,
    local_root: Path | None = None,
    persist_to_drive: bool = True,
) -> Path:
    """Stage Assignment 6 DNA dataset on local Colab SSD, reusing/populating Drive cache."""
    local_root = (
        Path(local_root)
        if local_root is not None
        else Path(os.environ.get("DL_ALCHEMY_DATA_DIR", REMOTE_DATA_DIR)) / "a6_generalization" / "v1"
    )
    drive_root = resolve_colab_drive_root()
    drive_data = (drive_root / "data" / "a6_generalization" / "v1") if drive_root is not None else None

    if not (local_root / "splits" / "target_30k.npy").is_file():
        if drive_data is not None and (drive_data / "splits" / "target_30k.npy").is_file():
            print(
                f"Colab: staging permanent A6 cache from Drive ({drive_data}) -> {local_root}...",
                flush=True,
            )
            _copy_tree_files(drive_data, local_root)
        else:
            print(f"Colab: downloading A6 DNA dataset + checkpoints into {local_root}...", flush=True)
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=A6_DATA_REPO_ID,
                repo_type="dataset",
                revision=A6_DATA_REVISION,
                local_dir=str(local_root),
            )

    if persist_to_drive and drive_data is not None and not (drive_data / "splits" / "target_30k.npy").is_file():
        print(f"Colab: saving permanent A6 copy to Google Drive ({drive_data})...", flush=True)
        _copy_tree_files(local_root, drive_data)
    return local_root


def _colab_env_flags(extra_env: dict[str, str] | None = None) -> list[str]:
    drive_root = colab_drive_root()
    model_dir = f"{drive_root.rstrip('/')}/ckpts" if drive_root else REMOTE_MODEL_DIR
    env = {
        "DL_ALCHEMY_ON_COLAB": "1",
        "DL_ALCHEMY_BACKEND": "local",
        "DL_ALCHEMY_SCRATCH_ROOT": REMOTE_SCRATCH_ROOT,
        "DL_ALCHEMY_DATA_DIR": REMOTE_DATA_DIR,
        "DL_ALCHEMY_MODEL_DIR": model_dir,
        "WANDB_ENTITY": WANDB_ENTITY,
        "WANDB_PROJECT": WANDB_PROJECT,
    }
    if drive_root:
        env["DL_ALCHEMY_COLAB_DRIVE_ROOT"] = drive_root
    wandb_key = _local_wandb_api_key()
    if wandb_key:
        env["WANDB_API_KEY"] = wandb_key
    elif os.environ.get("WANDB_MODE"):
        env["WANDB_MODE"] = os.environ["WANDB_MODE"]
    parallel = local_max_parallel_runs()
    if parallel is not None:
        env["DL_ALCHEMY_LOCAL_MAX_PARALLEL_RUNS"] = str(parallel)
    if extra_env:
        env.update(extra_env)
    flags: list[str] = []
    for key, value in env.items():
        if value is not None:
            flags.extend(["--env", f"{key}={value}"])
    return flags


def sync_repo(session: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "alchemy_src.tar.gz"
        build_source_archive(archive)
        print(
            f"Colab: uploading repo source ({archive.stat().st_size / 1024:.0f} KiB) "
            f"to session {session!r}...",
            flush=True,
        )
        _run_colab(["upload", "-s", session, str(archive), REMOTE_SRC_ARCHIVE])

    setup_script = f"""
import importlib.util, os, subprocess, sys, tarfile
from pathlib import Path

repo = Path({REMOTE_REPO_DIR!r})
repo.mkdir(parents=True, exist_ok=True)
with tarfile.open({REMOTE_SRC_ARCHIVE!r}, "r:gz") as tar:
    if sys.version_info >= (3, 12):
        tar.extractall(repo, filter="data")
    else:
        tar.extractall(repo)
os.chdir(repo)
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

# Install only lightweight missing packages; keep Colab's preinstalled PyTorch+CUDA.
missing = [
    pkg for mod, pkg in (("sentencepiece", "sentencepiece"), ("wandb", "wandb"), ("huggingface_hub", "huggingface-hub"))
    if importlib.util.find_spec(mod) is None
]
if missing:
    print("Colab: installing missing packages:", missing, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"Colab GPU ready: {{props.name}} ({{props.total_memory / 1024**3:.1f}} GiB), PyTorch {{torch.__version__}}", flush=True)
else:
    print("WARNING: Colab session has no CUDA GPU attached.", flush=True)
"""
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "setup_colab.py"
        script_path.write_text(setup_script)
        _run_colab(["exec", "-s", session, "--timeout", "0", "-f", str(script_path)])


def _upload_run_dirs(session: str, run_names: list[str]) -> None:
    """Upload existing local run directories needed as fork/checkpoint sources on Colab."""
    local_dirs = []
    for name in dict.fromkeys(run_names):
        path = Path(MODEL_DIR) / name
        if path.is_dir():
            local_dirs.append((name, path))
    if not local_dirs:
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "alchemy_inputs.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, path in local_dirs:
                tar.add(path, arcname=name)
        print(
            f"Colab: uploading {len(local_dirs)} prerequisite run dir(s) "
            f"({archive.stat().st_size / (1024**2):.1f} MiB)...",
            flush=True,
        )
        _run_colab(["upload", "-s", session, str(archive), "/content/alchemy_inputs.tar.gz"])
        extract_script = Path(tmp) / "extract_inputs.py"
        extract_script.write_text(
            "import os, tarfile\n"
            "from pathlib import Path\n"
            "dest = Path(os.environ['DL_ALCHEMY_MODEL_DIR'])\n"
            "dest.mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open('/content/alchemy_inputs.tar.gz', 'r:gz') as tar:\n"
            "    tar.extractall(dest)\n"
        )
        _run_colab(
            [
                "exec",
                "-s",
                session,
                "--timeout",
                "0",
                *_colab_env_flags(),
                "-f",
                str(extract_script),
            ]
        )


def _download_artifacts(session: str, local_dest_dir: Path) -> None:
    local_dest_dir = Path(local_dest_dir)
    local_dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local_archive = Path(tmp) / "alchemy_artifacts.tar.gz"
        result = _run_colab(
            ["download", "-s", session, REMOTE_ARTIFACT_ARCHIVE, str(local_archive)],
            check=False,
        )
        if result.returncode != 0 or not local_archive.is_file():
            print("Colab: no artifact archive produced to download.", flush=True)
            return
        with tarfile.open(local_archive, "r:gz") as tar:
            tar.extractall(local_dest_dir)
        print(
            f"Colab: downloaded artifacts ({local_archive.stat().st_size / (1024**2):.1f} MiB) "
            f"to {local_dest_dir}",
            flush=True,
        )


def _completed_local_model_exists(config: "TrainConfig") -> tuple[bool, str]:
    from train import checked_train_config, training_run_name

    config = checked_train_config(config)
    run_name = training_run_name(config)
    if config.force_run or not config.save_model:
        return False, run_name
    return is_native_model_dir(Path(config.model_dir) / run_name), run_name


_REMOTE_TRAIN_RUNNER = r"""
import importlib, os, pickle, sys, tarfile
from dataclasses import replace
from pathlib import Path

repo = Path(os.environ.get("DL_ALCHEMY_COLAB_REPO_DIR", "/content/assignments"))
os.chdir(repo)
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

import torch
# Auto-tune micro-batch limit to the Colab GPU's VRAM:
# A100 (40/80 GiB) & H100 (80 GiB) run full batch_size=64 natively without splitting.
if "DL_ALCHEMY_LOCAL_MAX_MICRO_BATCH_SIZE" not in os.environ and torch.cuda.is_available():
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gib >= 32:
        os.environ["DL_ALCHEMY_LOCAL_MAX_MICRO_BATCH_SIZE"] = "none"
        os.environ["DL_ALCHEMY_LOCAL_HESSIAN_CHUNK"] = "4"
    elif vram_gib >= 20:
        os.environ["DL_ALCHEMY_LOCAL_MAX_MICRO_BATCH_SIZE"] = "16"
        os.environ["DL_ALCHEMY_LOCAL_HESSIAN_CHUNK"] = "2"
    else:
        os.environ["DL_ALCHEMY_LOCAL_MAX_MICRO_BATCH_SIZE"] = "8"
        os.environ["DL_ALCHEMY_LOCAL_HESSIAN_CHUNK"] = "2"

with open("/content/alchemy_job.pkl", "rb") as f:
    payload = pickle.load(f)

configs = payload["configs"]
runner_path = payload.get("runner_path")
from colab_train import ensure_colab_dclm_data, resolve_colab_drive_root

drive_root = resolve_colab_drive_root()
model_dir = os.environ["DL_ALCHEMY_MODEL_DIR"]
if drive_root is not None and model_dir == "/content/dl_alchemy/ckpts":
    model_dir = str(drive_root / "ckpts")
    os.environ["DL_ALCHEMY_MODEL_DIR"] = model_dir
    print(f"Colab: Google Drive detected -> persisting checkpoints to {model_dir}", flush=True)
if drive_root is not None and not os.environ.get("WANDB_DIR"):
    wandb_dir = drive_root / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(wandb_dir)

# Ensure default DCLM dataset is staged on local SSD (reusing/saving Google Drive cache if mounted).
needs_dclm = any(
    cfg.train_dataset.path is None and cfg.train_dataset.tag == "dclm"
    for cfg in configs
)
if needs_dclm:
    ensure_colab_dclm_data()

# Regenerate SpamLang synthetic datasets on the Colab VM if needed.
prepared = []
for cfg in configs:
    if cfg.train_dataset.tag == "spam":
        from experiments.a5_capacity.p2_readout import training_config
        data = training_config(
            cfg.model_config.vocab_size,
            cfg.model_config.hidden_size,
            root="/tmp/a5_capacity/spam",
        )
        cfg = replace(cfg, train_dataset=data.train_dataset, val_dataset=data.val_dataset)
    prepared.append(replace(cfg, model_dir=model_dir))

runner = None
if runner_path:
    mod_name, _, attr = runner_path.partition(":")
    runner = getattr(importlib.import_module(mod_name), attr)

from local_train import launch_training_jobs
jobs = launch_training_jobs(prepared, runner=runner)

# Archive trained run directories (final model + kept step checkpoints, excluding large latest.pt if final exists)
archive_path = Path("/content/alchemy_artifacts.tar.gz")
archive_path.unlink(missing_ok=True)
run_names = [job["run_name"] for job in jobs if not job.get("skipped")]
if run_names:
    with tarfile.open(archive_path, "w:gz") as tar:
        for run_name in run_names:
            run_dir = Path(model_dir) / run_name
            if not run_dir.is_dir():
                continue
            has_final = (run_dir / "model.pt").is_file()
            for item in sorted(run_dir.rglob("*")):
                if not item.is_file():
                    continue
                if has_final and item.name == "latest.pt":
                    continue
                tar.add(item, arcname=str(Path(run_name) / item.relative_to(run_dir)))
    print(f"Colab: archived {len(run_names)} run(s) to {archive_path}", flush=True)
"""


def launch_training_jobs(
    configs: list["TrainConfig"],
    *,
    gpu: str | None = None,
    session: str | None = None,
    keep_session: bool | None = None,
    high_mem: bool | None = None,
    runner_path: str | None = None,
    download_checkpoints: bool = True,
    local_max_parallel_runs: int | str | None = None,
    **unused_kwargs,
):
    """Run a list of TrainConfigs on a Google Colab GPU via `google-colab-cli`."""
    assert isinstance(
        configs, list
    ), "launch_training_jobs expects a list[TrainConfig]; use [config] for one job."
    if not configs:
        raise ValueError("launch_training_jobs requires at least one TrainConfig.")

    gpu = colab_gpu() if gpu is None else gpu
    session = colab_session_name() if session is None else session
    keep_session = colab_keep_session() if keep_session is None else keep_session
    high_mem = colab_high_mem() if high_mem is None else high_mem

    jobs = []
    pending = []
    for job_index, config in enumerate(configs):
        exists, run_name = _completed_local_model_exists(config)
        if exists:
            jobs.append(
                {
                    "job_index": job_index,
                    "backend": "colab",
                    "session": session,
                    "gpu": gpu,
                    "run_name": run_name,
                    "run_name_suffix": config.run_name_suffix,
                    "skipped": True,
                }
            )
        else:
            pending.append((job_index, run_name, config))

    if not pending:
        print("No Colab training jobs to run; all requested models already exist locally.")
        for job in jobs:
            print(f"  job {job['job_index']}: skipped existing model {job['run_name']!r}")
        return jobs

    created_session = ensure_session(session, gpu=gpu, high_mem=high_mem)
    t0 = time.perf_counter()
    try:
        sync_repo(session)
        prereq_runs = [
            cfg.fork_from_run
            for _, _, cfg in pending
            if cfg.fork_from_run is not None
        ]
        if prereq_runs:
            _upload_run_dirs(session, prereq_runs)

        serializable_configs = [
            replace(cfg, metric_loggers=importable_metric_loggers(cfg.metric_loggers))
            for _, _, cfg in pending
        ]
        with tempfile.TemporaryDirectory() as tmp:
            payload_file = Path(tmp) / "alchemy_job.pkl"
            with payload_file.open("wb") as f:
                pickle.dump(
                    {"configs": serializable_configs, "runner_path": runner_path},
                    f,
                )
            _run_colab(["upload", "-s", session, str(payload_file), REMOTE_PAYLOAD_PATH])

            runner_script = Path(tmp) / "run_colab_train.py"
            runner_script.write_text(_REMOTE_TRAIN_RUNNER)
            print(
                f"Colab: running {len(pending)} job(s) on session {session!r} (gpu={gpu})...",
                flush=True,
            )
            extra_env = (
                {"DL_ALCHEMY_LOCAL_MAX_PARALLEL_RUNS": str(local_max_parallel_runs)}
                if local_max_parallel_runs is not None
                else None
            )
            _run_colab(
                [
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "0",
                    *_colab_env_flags(extra_env),
                    "-f",
                    str(runner_script),
                ]
            )

        if download_checkpoints:
            _download_artifacts(session, Path(MODEL_DIR))

        elapsed = time.perf_counter() - t0
        for job_index, run_name, config in pending:
            jobs.append(
                {
                    "job_index": job_index,
                    "backend": "colab",
                    "session": session,
                    "gpu": gpu,
                    "run_name": run_name,
                    "run_name_suffix": config.run_name_suffix,
                    "skipped": False,
                    "elapsed_seconds": elapsed,
                }
            )
        jobs.sort(key=lambda j: j["job_index"])
        return jobs
    finally:
        if created_session and not keep_session:
            stop_session(session)


_REMOTE_A6_RUNNER = r"""
import os, pickle, sys, tarfile
from pathlib import Path

repo = Path("/content/assignments")
os.chdir(repo)
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

with open("/content/alchemy_job.pkl", "rb") as f:
    config = pickle.load(f)

from colab_train import ensure_colab_a6_data, resolve_colab_drive_root

a6_root = ensure_colab_a6_data()
os.environ["A6_REFERENCE_ROOT"] = str(a6_root)
from experiments.a6_generalization.training import train

drive_root = resolve_colab_drive_root()
base_model_dir = os.environ["DL_ALCHEMY_MODEL_DIR"]
if drive_root is not None and base_model_dir == "/content/dl_alchemy/ckpts":
    base_model_dir = str(drive_root / "ckpts")
    os.environ["DL_ALCHEMY_MODEL_DIR"] = base_model_dir
model_dir = Path(base_model_dir) / "a6" / config.name
train(config, root=a6_root, output=model_dir, device="cuda")

archive_path = Path("/content/alchemy_artifacts.tar.gz")
archive_path.unlink(missing_ok=True)
with tarfile.open(archive_path, "w:gz") as tar:
    for item in sorted(model_dir.rglob("*")):
        if item.is_file():
            tar.add(item, arcname=str(Path(config.name) / item.relative_to(model_dir)))
print(f"Colab: archived A6 run {config.name!r} to {archive_path}", flush=True)
"""


def launch_a6_job(
    config,
    *,
    gpu: str | None = None,
    session: str | None = None,
    keep_session: bool | None = None,
    high_mem: bool | None = None,
):
    """Run an Assignment 6 Config on a Google Colab GPU and download outputs locally."""
    gpu = colab_gpu() if gpu is None else gpu
    session = colab_session_name() if session is None else session
    keep_session = colab_keep_session() if keep_session is None else keep_session
    high_mem = colab_high_mem() if high_mem is None else high_mem

    created_session = ensure_session(session, gpu=gpu, high_mem=high_mem)
    try:
        sync_repo(session)
        with tempfile.TemporaryDirectory() as tmp:
            payload_file = Path(tmp) / "alchemy_job.pkl"
            with payload_file.open("wb") as f:
                pickle.dump(config, f)
            _run_colab(["upload", "-s", session, str(payload_file), REMOTE_PAYLOAD_PATH])
            runner_script = Path(tmp) / "run_colab_a6.py"
            runner_script.write_text(_REMOTE_A6_RUNNER)
            _run_colab(
                [
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "0",
                    *_colab_env_flags(),
                    "-f",
                    str(runner_script),
                ]
            )
        _download_artifacts(session, Path(MODEL_DIR) / "a6")
        return {"backend": "colab", "session": session, "gpu": gpu, "name": config.name}
    finally:
        if created_session and not keep_session:
            stop_session(session)


def launch_a3_hessian_jobs(
    jobs,
    *,
    results_dir: Path,
    gpu: str | None = None,
    session: str | None = None,
    keep_session: bool | None = None,
    high_mem: bool | None = None,
):
    """Run Assignment 3 Problem 4 Hessian jobs on Colab and download results to results_dir."""
    gpu = colab_gpu() if gpu is None else gpu
    session = colab_session_name() if session is None else session
    keep_session = colab_keep_session() if keep_session is None else keep_session
    high_mem = colab_high_mem() if high_mem is None else high_mem

    results_dir = Path(results_dir)
    pending = [
        j for j in jobs
        if not (results_dir / (j["name"] + (".json" if "measure" in j else ".jsonl"))).exists()
    ]
    if not pending:
        print("No Colab Hessian jobs to run; all requested results already exist locally.")
        return []

    created_session = ensure_session(session, gpu=gpu, high_mem=high_mem)
    try:
        sync_repo(session)
        # Upload any local runs referenced by the Hessian jobs.
        referenced_runs = []
        for j in pending:
            spec = j.get("measure") or j.get("continue") or {}
            run = spec.get("run")
            if isinstance(run, str) and (Path(MODEL_DIR) / run).is_dir():
                referenced_runs.append(run)
        if referenced_runs:
            _upload_run_dirs(session, referenced_runs)

        runner_code = r"""
import os, pickle, sys, tarfile
from pathlib import Path

repo = Path("/content/assignments")
os.chdir(repo)
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))

import torch
if torch.cuda.is_available():
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gib >= 32:
        os.environ["DL_ALCHEMY_LOCAL_HESSIAN_CHUNK"] = "4"
        os.environ["DL_ALCHEMY_LOCAL_MAX_MICRO_BATCH_SIZE"] = "none"

from colab_train import ensure_colab_dclm_data
ensure_colab_dclm_data()

with open("/content/alchemy_job.pkl", "rb") as f:
    jobs = pickle.load(f)

from experiments.a3_optimization.hessian_jobs import run_job
out_dir = Path("/content/dl_alchemy/results/a3-inside-the-hessian")
out_dir.mkdir(parents=True, exist_ok=True)
outputs = []
for j in jobs:
    print("run    " + j["name"], flush=True)
    outputs.append(Path(run_job(j, out_dir)))

archive_path = Path("/content/alchemy_artifacts.tar.gz")
archive_path.unlink(missing_ok=True)
with tarfile.open(archive_path, "w:gz") as tar:
    for p in outputs:
        if p.is_file():
            tar.add(p, arcname=p.name)
"""
        with tempfile.TemporaryDirectory() as tmp:
            payload_file = Path(tmp) / "alchemy_job.pkl"
            with payload_file.open("wb") as f:
                pickle.dump(pending, f)
            _run_colab(["upload", "-s", session, str(payload_file), REMOTE_PAYLOAD_PATH])
            script_path = Path(tmp) / "run_colab_hessian.py"
            script_path.write_text(runner_code)
            _run_colab(
                [
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "0",
                    *_colab_env_flags(),
                    "-f",
                    str(script_path),
                ]
            )
        _download_artifacts(session, results_dir)
        return [j["name"] for j in pending]
    finally:
        if created_session and not keep_session:
            stop_session(session)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("usage", help="Show Colab compute-unit balance and active sessions")
    start_p = sub.add_parser("start", help="Start a persistent Colab GPU session and sync code")
    start_p.add_argument("--gpu", default=colab_gpu(), help="T4, L4, G4, A100, or H100")
    start_p.add_argument("-s", "--session", default=colab_session_name())
    start_p.add_argument("--high-mem", action="store_true", default=colab_high_mem())
    adopt_p = sub.add_parser(
        "adopt",
        help="Attach colab-cli to an active browser-started Colab GPU runtime",
    )
    adopt_p.add_argument("--gpu", default=colab_gpu(), help="Preferred GPU (e.g. G4, A100, H100)")
    adopt_p.add_argument("-s", "--session", default=colab_session_name())
    stop_p = sub.add_parser("stop", help="Stop the Colab session to stop burning compute units")
    stop_p.add_argument("-s", "--session", default=colab_session_name())
    prep_p = sub.add_parser(
        "prepare-data",
        help="Download DCLM (and optionally A6) on a Colab session and persist to Google Drive if mounted",
    )
    prep_p.add_argument("-s", "--session", default=colab_session_name())
    prep_p.add_argument("--a6", action="store_true", help="Also download the Assignment 6 DNA dataset (2.25 GiB)")
    prep_p.add_argument("--drive-root", default=colab_drive_root(), help="Google Drive folder (default: auto /content/drive/MyDrive/dl_alchemy)")
    args = parser.parse_args()

    if args.command == "usage":
        _run_colab(["usage"], check=False)
        _run_colab(["sessions"], check=False)
    elif args.command == "adopt":
        info = adopt_browser_session(args.session, gpu=args.gpu)
        if info is None:
            raise SystemExit(
                "No active GPU runtime found on Colab. Connect to a GPU (e.g. G4) in "
                "https://colab.research.google.com/ first, then re-run `adopt`."
            )
        print(
            f"Ready! You can now run:\n"
            f"  DL_ALCHEMY_BACKEND=colab uv run python -m ...\n"
            f"  colab exec -s {args.session} -f script.py\n"
            f"  colab ssh -s {args.session}"
        )
    elif args.command == "start":
        ensure_session(args.session, gpu=args.gpu, high_mem=args.high_mem)
        sync_repo(args.session)
        print(
            f"Session {args.session!r} is ready. Run experiments with:\n"
            f"  DL_ALCHEMY_BACKEND=colab DL_ALCHEMY_COLAB_SESSION={args.session} uv run python -m ...\n"
            f"Stop it when done with:\n"
            f"  uv run python -m colab_train stop -s {args.session}"
        )
    elif args.command == "stop":
        stop_session(args.session)
    elif args.command == "prepare-data":
        if not _session_exists(args.session):
            adopted = adopt_browser_session(args.session, gpu="CPU")
            if adopted is None:
                raise SystemExit(
                    f"No active Colab session {args.session!r}. Connect in Colab (even a free CPU "
                    "runtime works and costs 0 CUs), mount Drive, and run `uv run python -m colab_train adopt`."
                )
        sync_repo(args.session)
        extra_env = {"DL_ALCHEMY_COLAB_DRIVE_ROOT": args.drive_root} if args.drive_root else None
        prep_script = (
            "import os, sys\n"
            "os.chdir('/content/assignments')\n"
            "sys.path.insert(0, '/content/assignments')\n"
            "from colab_train import ensure_colab_dclm_data, ensure_colab_a6_data, resolve_colab_drive_root\n"
            "drive = resolve_colab_drive_root()\n"
            "if drive is None:\n"
            "    print('NOTE: Google Drive is NOT mounted (/content/drive/MyDrive not found). Data will only be saved on ephemeral VM disk.', flush=True)\n"
            "else:\n"
            "    print(f'Google Drive detected: persisting data to {drive}/data', flush=True)\n"
            "ensure_colab_dclm_data(persist_to_drive=True)\n"
            + ("ensure_colab_a6_data(persist_to_drive=True)\n" if args.a6 else "")
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "prepare_colab_data.py"
            p.write_text(prep_script)
            _run_colab(
                [
                    "exec",
                    "-s",
                    args.session,
                    "--timeout",
                    "0",
                    *_colab_env_flags(extra_env),
                    "-f",
                    str(p),
                ]
            )


if __name__ == "__main__":
    main()
