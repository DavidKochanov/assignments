"""Benchmark DL Alchemy models, Hessian HVPs, and concurrent packing on a Colab GPU.

Run locally against your active/adopted Colab session (default: `dl-alchemy`):
    uv run python -m scripts.benchmark_colab_gpu

Or pass a different session name / skip re-syncing the repo:
    uv run python -m scripts.benchmark_colab_gpu -s dl-alchemy
    uv run python -m scripts.benchmark_colab_gpu --skip-sync
"""

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REMOTE_FLAG = "DL_ALCHEMY_BENCH_REMOTE"
REMOTE_REPO_DIR = "/content/assignments"

WORKER_SRC = r"""
import json, os, sys, time
from pathlib import Path

os.chdir("/content/assignments")
if "/content/assignments" not in sys.path:
    sys.path.insert(0, "/content/assignments")

import torch
from model_config import depth_model_config
from optimizers import build_optimizer
from train import CausalLMTrainingLoss, TrainConfig, build_model
from utils import autocast_context

rank = int(sys.argv[1])
n_procs = int(sys.argv[2])
depth = int(sys.argv[3])
n_steps = int(sys.argv[4])
compile_mode = sys.argv[5]
sync_dir = Path(sys.argv[6])

device = "cuda:0"
cfg = TrainConfig(model_config=depth_model_config(depth), batch_size=64, num_micro_batches=1)
model = build_model(cfg, device=device).train()
opt = build_optimizer(
    model, cfg.optimizer_name, cfg.learning_rate, cfg.weight_decay, cfg.beta1, cfg.beta2
)
loss_mod = CausalLMTrainingLoss(model)
if compile_mode != "none":
    loss_mod = torch.compile(loss_mod, mode=compile_mode)
x = torch.randint(0, 4096, (64, 1024), device=device)

for _ in range(5):
    opt.zero_grad(set_to_none=True)
    if compile_mode == "reduce-overhead" and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
        torch.compiler.cudagraph_mark_step_begin()
    with autocast_context("mp", device=device):
        loss = loss_mod(x)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()

(sync_dir / f"ready_{rank}").write_text("1")
while len(list(sync_dir.glob("ready_*"))) < n_procs:
    if (sync_dir / "abort").exists():
        sys.exit(1)
    time.sleep(0.05)

torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
for _ in range(n_steps):
    opt.zero_grad(set_to_none=True)
    if compile_mode == "reduce-overhead" and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
        torch.compiler.cudagraph_mark_step_begin()
    with autocast_context("mp", device=device):
        loss = loss_mod(x)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / n_steps
(sync_dir / f"result_{rank}.json").write_text(
    json.dumps({"dt": dt, "peak_gb": torch.cuda.max_memory_allocated() / 1024**3})
)
"""


class GPUMonitor:
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.samples: list[list[float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,power.limit,clocks.sm,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                self.samples.append(parts)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "GPUMonitor":
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def summary(self) -> str:
        if not self.samples:
            return "no nvidia-smi samples"
        gpu_u = [s[0] for s in self.samples]
        mem_u = [s[1] for s in self.samples]
        vram = [s[2] / 1024.0 for s in self.samples]
        pwr = [s[3] for s in self.samples]
        plim = self.samples[0][4]
        clk = [s[5] for s in self.samples]
        temp = [s[6] for s in self.samples]
        return (
            f"gpu_util={statistics.mean(gpu_u):4.1f}% (max {max(gpu_u):.0f}%), "
            f"mem_bw_util={statistics.mean(mem_u):4.1f}%, "
            f"vram={max(vram):5.2f} GiB, "
            f"power={statistics.mean(pwr):5.1f}/{plim:.0f}W (max {max(pwr):.0f}W), "
            f"sm_clk={statistics.mean(clk):.0f} MHz, temp={max(temp):.0f}C"
        )


def _reset_mem() -> None:
    import torch

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _bench_model(label, cfg, *, compile_mode="reduce-overhead", warmup=5, steps=35):
    import torch
    from optimizers import build_optimizer
    from train import CausalLMTrainingLoss, build_model
    from utils import autocast_context, parameter_count

    _reset_mem()
    device = "cuda:0"
    model = build_model(cfg, device=device).train()
    n_params = parameter_count(model)
    opt = build_optimizer(
        model, cfg.optimizer_name, cfg.learning_rate, cfg.weight_decay, cfg.beta1, cfg.beta2
    )
    loss_mod = CausalLMTrainingLoss(model)
    if compile_mode is not None:
        loss_mod = torch.compile(loss_mod, mode=compile_mode)

    mbs = cfg.batch_size // cfg.num_micro_batches
    batches = [
        torch.randint(0, 4096, (mbs, 1024), device=device)
        for _ in range(cfg.num_micro_batches)
    ]

    def one_step():
        opt.zero_grad(set_to_none=True)
        for mb in batches:
            if compile_mode == "reduce-overhead" and hasattr(
                torch.compiler, "cudagraph_mark_step_begin"
            ):
                torch.compiler.cudagraph_mark_step_begin()
            with autocast_context(cfg.precision, device=device):
                loss = loss_mod(mb) / cfg.num_micro_batches
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    t_compile0 = time.perf_counter()
    one_step()
    torch.cuda.synchronize()
    first_step_s = time.perf_counter() - t_compile0

    for _ in range(warmup - 1):
        one_step()
    torch.cuda.synchronize()

    with GPUMonitor(0.2) as mon:
        t0 = time.perf_counter()
        for _ in range(steps):
            one_step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / steps

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    tok_s = (cfg.batch_size * 1024) / dt
    est_min = (9375 * dt) / 60.0
    print(
        f"TRAIN | {label:<36} | {n_params/1e6:5.1f}M | first={first_step_s:5.1f}s | "
        f"{dt*1000:6.2f} ms/step | {tok_s/1e3:7.1f}k tok/s | 9375st={est_min:5.1f}m | peak={peak_gb:5.2f} GiB\n"
        f"      | {mon.summary()}",
        flush=True,
    )
    del loss_mod, opt, model, batches
    _reset_mem()
    return dt, peak_gb


def _bench_eval_d8():
    import torch
    from train import TrainConfig, build_model, causal_lm_loss
    from utils import autocast_context

    _reset_mem()
    device = "cuda:0"
    model = build_model(TrainConfig(model_name="d8"), device=device).eval()
    n_batches = math.ceil(1000 / 64)
    x = torch.randint(0, 4096, (64, 1024), device=device)
    with torch.no_grad():
        for _ in range(3):
            with autocast_context("mp", device=device):
                causal_lm_loss(model(input_ids=x), x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_batches):
            with autocast_context("mp", device=device):
                _ = causal_lm_loss(model(input_ids=x), x).item()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"EVAL  | d8 val (1000 seqs, bs=64)          | "
        f"{dt*1000:6.1f} ms/eval | 100 evals={dt*100:5.1f}s | peak={peak_gb:5.2f} GiB",
        flush=True,
    )
    del model, x
    _reset_mem()
    return dt


def _bench_hvp_d8():
    import torch
    from experiments.a3_optimization import hessian as hs
    from train import TrainConfig, build_model

    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        for retain, chunk in ((False, 4), (True, 4)):
            _reset_mem()
            device = "cuda:0"
            try:
                hs.exact_numerics()
                model = build_model(
                    TrainConfig(model_name="d8", precision="fp32"), device=device
                ).eval()
                probe = torch.randint(0, 4096, (64, 1024), device=device)
                with hs.ProbeHessian(model, probe, chunk=chunk, retain=retain) as H:
                    v = torch.randn(H.size, device=device)
                    _ = H.hvp(v)
                    torch.cuda.synchronize()
                    with GPUMonitor(0.25) as mon:
                        t0 = time.perf_counter()
                        for _ in range(5):
                            _ = H.hvp(v)
                        torch.cuda.synchronize()
                        dt = (time.perf_counter() - t0) / 5
                peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                print(
                    f"HVP   | d8 64seqs chunk={chunk} retain={str(retain):<5}      | "
                    f"{dt:6.3f} s/HVP | peak={peak_gb:5.2f} GiB\n"
                    f"      | {mon.summary()}",
                    flush=True,
                )
                del model, probe, v
                _reset_mem()
            except Exception as e:
                print(
                    f"HVP   | d8 64seqs chunk={chunk} retain={retain} FAILED: {type(e).__name__}: {e}",
                    flush=True,
                )
                _reset_mem()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


def _bench_concurrent(depth: int, n_procs: int, *, n_steps: int = 35, compile_mode: str = "default"):
    _reset_mem()
    worker_file = Path("/tmp/g4_worker.py")
    worker_file.write_text(WORKER_SRC)
    sync_dir = Path(f"/tmp/g4_sync_d{depth}_n{n_procs}_{compile_mode}")
    if sync_dir.exists():
        for f in sync_dir.iterdir():
            f.unlink()
    sync_dir.mkdir(parents=True, exist_ok=True)

    log_files = []
    procs = []
    for i in range(n_procs):
        log_path = sync_dir / f"worker_{i}.log"
        fh = log_path.open("w")
        log_files.append((fh, log_path))
        env = os.environ.copy()
        env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_bench_r{i}"
        env["TRITON_CACHE_DIR"] = f"/tmp/triton_bench_r{i}"
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(worker_file),
                    str(i),
                    str(n_procs),
                    str(depth),
                    str(n_steps),
                    compile_mode,
                    str(sync_dir),
                ],
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        )

    aborted = False
    while len(list(sync_dir.glob("ready_*"))) < n_procs:
        if any(p.poll() is not None for p in procs):
            aborted = True
            (sync_dir / "abort").write_text("1")
            break
        time.sleep(0.2)

    if aborted:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            p.wait(timeout=15)
    else:
        with GPUMonitor(0.2) as mon:
            for p in procs:
                p.wait()

    for fh, _ in log_files:
        fh.close()

    failed = [(i, p) for i, p in enumerate(procs) if p.returncode != 0]
    if failed:
        idx = failed[0][0]
        err = log_files[idx][1].read_text()[-500:]
        print(f"CONC  | {n_procs}x d{depth} ({compile_mode}) FAILED:\n{err}", flush=True)
        return

    results = [json.loads((sync_dir / f"result_{i}.json").read_text()) for i in range(n_procs)]
    avg_step = statistics.mean(r["dt"] for r in results)
    agg_tok_s = n_procs * (64 * 1024) / avg_step
    wall_min = (9375 * avg_step) / 60.0
    eff_min = wall_min / n_procs
    print(
        f"CONC  | {n_procs}x parallel d{depth} (comp={compile_mode:<7})     | "
        f"{avg_step*1000:6.1f} ms/step/run | agg={agg_tok_s/1e3:7.1f}k tok/s | "
        f"wall={wall_min:5.1f}m for {n_procs} runs ({eff_min:4.1f}m/run)\n"
        f"      | {mon.summary()}",
        flush=True,
    )


def run_remote_benchmark() -> None:
    os.chdir(REMOTE_REPO_DIR)
    if REMOTE_REPO_DIR not in sys.path:
        sys.path.insert(0, REMOTE_REPO_DIR)

    import torch
    from model_config import depth_model_config
    from train import TrainConfig

    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,power.limit,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    print(f"GPU: {info}", flush=True)
    print(
        f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, "
        f"Cap: {torch.cuda.get_device_capability(0)}, CPUs: {os.cpu_count()}",
        flush=True,
    )
    print("-" * 115, flush=True)

    # 1. Default d8 recipe (exact TrainConfig defaults)
    dt_d8_ro, _ = _bench_model(
        "d8 bs64 mb1 compile(reduce-overhead)",
        TrainConfig(model_name="d8"),
        compile_mode="reduce-overhead",
        steps=40,
    )
    dt_d8_def, _ = _bench_model(
        "d8 bs64 mb1 compile(default)",
        TrainConfig(model_name="d8"),
        compile_mode="default",
        steps=40,
    )
    _bench_model("d8 bs64 mb1 eager", TrainConfig(model_name="d8"), compile_mode=None, steps=20)
    dt_eval = _bench_eval_d8()
    total_ro_min = (9375 * dt_d8_ro + 100 * dt_eval) / 60.0
    total_def_min = (9375 * dt_d8_def + 100 * dt_eval) / 60.0
    print(
        f"\n>>> DEFAULT d8 FULL RUN ESTIMATE (9375 steps + 100 evals): "
        f"train={9375*dt_d8_ro/60:.1f}m + eval={100*dt_eval/60:.1f}m = "
        f"{total_ro_min:.1f} min (reduce-overhead) | {total_def_min:.1f} min (default)\n",
        flush=True,
    )

    # 2. Scaling ladder (d4, d6, d10)
    for d in (4, 6, 10):
        _bench_model(
            f"d{d} bs64 mb1 compile(reduce-overhead)",
            TrainConfig(model_config=depth_model_config(d)),
            compile_mode="reduce-overhead",
            steps=25,
        )

    # 3. A3 Hessian HVP (64 seqs FP32)
    _bench_hvp_d8()

    # 4. Concurrent multi-run packing on 1 GPU (2x & 4x d8, plus 4x d4)
    print("\n--- Testing concurrent multi-run packing on 1 GPU ---", flush=True)
    _bench_concurrent(8, 2, n_steps=35, compile_mode="default")
    _bench_concurrent(8, 4, n_steps=35, compile_mode="default")
    _bench_concurrent(4, 4, n_steps=35, compile_mode="default")


def run_local_launcher() -> None:
    import colab_train
    from utils import colab_gpu, colab_session_name

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-s",
        "--session",
        default=colab_session_name(),
        help="Colab session name (default: dl-alchemy)",
    )
    parser.add_argument(
        "--gpu",
        default=colab_gpu(),
        help="Preferred Colab GPU if adopting/starting (default: G4)",
    )
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip uploading /content/assignments before running the benchmark",
    )
    args = parser.parse_args()

    created = colab_train.ensure_session(args.session, gpu=args.gpu)
    try:
        if not args.skip_sync:
            colab_train.sync_repo(args.session)
        colab_train._run_colab(
            [
                "exec",
                "-s",
                args.session,
                "--timeout",
                "0",
                "--env",
                f"{REMOTE_FLAG}=1",
                "-f",
                str(Path(__file__).resolve()),
            ]
        )
    finally:
        # Never auto-stop an adopted browser session; only stop if this call provisioned a new one.
        if created:
            colab_train.stop_session(args.session)


if __name__ == "__main__":
    if os.environ.get(REMOTE_FLAG) == "1":
        run_remote_benchmark()
    else:
        run_local_launcher()
