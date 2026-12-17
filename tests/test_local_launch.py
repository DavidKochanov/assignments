"""Tests for local GPU launch backend, micro-batch adjustment, and launcher routing."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import local_train
import modal_train
import utils
from data import TokenDatasetConfig
from metric_logging import AFTER_BACKWARD, MetricLogger
from model_config import LMConfig
from sharpness_logging import SharpnessLogger
from train import TrainConfig, training_run_name


class LocalLaunchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_backend_selection_and_env_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DL_ALCHEMY_BACKEND", None)
            os.environ.pop("MODAL_IS_REMOTE", None)
            self.assertEqual(utils.execution_backend(), "local")
            self.assertTrue(utils.use_local_backend())

        with patch.dict(os.environ, {"DL_ALCHEMY_BACKEND": "modal"}, clear=False):
            os.environ.pop("MODAL_IS_REMOTE", None)
            self.assertEqual(utils.execution_backend(), "modal")
            self.assertFalse(utils.use_local_backend())

        with patch.dict(
            os.environ,
            {"DL_ALCHEMY_BACKEND": "local", "MODAL_IS_REMOTE": "1"},
            clear=False,
        ):
            self.assertFalse(utils.use_local_backend())

    def test_prepare_local_config_adjusts_micro_batches_without_renaming(self):
        cfg = TrainConfig(batch_size=64, num_micro_batches=1, wandb_online=False)
        prepared = local_train.prepare_local_config(cfg, max_micro_batch_size=8)
        self.assertEqual(prepared.batch_size, 64)
        self.assertEqual(prepared.num_micro_batches, 8)
        self.assertEqual(training_run_name(prepared), training_run_name(cfg))

        # Already small enough: unchanged.
        small = TrainConfig(batch_size=64, num_micro_batches=16, wandb_online=False)
        self.assertEqual(
            local_train.prepare_local_config(small, max_micro_batch_size=8).num_micro_batches,
            16,
        )

    def test_prepare_local_config_respects_batch_sharpness_probe(self):
        batch_probe_cfg = TrainConfig(
            batch_size=32,
            num_micro_batches=1,
            wandb_online=False,
            metric_loggers=(MetricLogger(AFTER_BACKWARD, SharpnessLogger(probe="batch")),),
        )
        prepared = local_train.prepare_local_config(batch_probe_cfg, max_micro_batch_size=8)
        self.assertEqual(prepared.num_micro_batches, 1)

        heldout_probe_cfg = TrainConfig(
            batch_size=64,
            num_micro_batches=1,
            wandb_online=False,
            metric_loggers=(MetricLogger(AFTER_BACKWARD, SharpnessLogger(probe="heldout")),),
        )
        prepared_heldout = local_train.prepare_local_config(
            heldout_probe_cfg,
            max_micro_batch_size=8,
        )
        self.assertEqual(prepared_heldout.num_micro_batches, 8)

    def test_launch_training_jobs_runs_locally_and_skips_completed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(0)
            for split in ("train", "val"):
                path = root / split
                path.mkdir()
                rng.integers(0, 32, size=(16, 8), dtype=np.uint16).tofile(path / "tokens.bin")
                (path / "metadata.json").write_text(
                    json.dumps(dict(dtype="uint16", num_sequences=16, seq_len=8))
                )
            cfg = TrainConfig(
                model_config=LMConfig("tiny", 32, 8, 16, 32, 1, 2, 2, head_dim=8),
                train_dataset=TokenDatasetConfig("train", "test", 8, path=str(root / "train")),
                val_dataset=TokenDatasetConfig("val", "test", 8, path=str(root / "val")),
                num_train_sequences=16,
                batch_size=8,
                num_micro_batches=1,
                precision="fp32",
                num_evals=1,
                data_seed=None,
                warmup_steps=0,
                wandb_online=False,
                metric_loggers=(),
                torch_compile_mode=None,
                model_dir=str(root / "models"),
            )

            with patch("torch.cuda.device_count", return_value=0), patch(
                "torch.cuda.is_available", return_value=False
            ):
                jobs = local_train.launch_training_jobs(
                    [cfg], max_micro_batch_size=4, allow_cpu=True
                )
                self.assertEqual(len(jobs), 1)
                self.assertFalse(jobs[0]["skipped"])
                self.assertEqual(jobs[0]["backend"], "local")

                # Second call skips the already-saved completed model.
                jobs_again = local_train.launch_training_jobs(
                    [cfg], max_micro_batch_size=4, allow_cpu=True
                )
                self.assertTrue(jobs_again[0]["skipped"])

    def test_modal_train_routes_to_local_backend_by_default(self):
        cfg = TrainConfig(wandb_online=False)
        with patch("local_train.launch_training_jobs", return_value=[{"backend": "local"}]) as mock_local:
            result = modal_train.launch_training_jobs([cfg])
        mock_local.assert_called_once_with([cfg])
        self.assertEqual(result, [{"backend": "local"}])

    def test_assignment_launchers_route_locally_by_default(self):
        from experiments.a3_optimization import hessian_jobs
        from experiments.a4_stability import sweeps as a4_sweeps
        from experiments.a5_capacity import sweeps as a5_sweeps
        from experiments.a6_generalization import common as a6_common, training as a6_training

        with patch("local_train.launch_training_jobs", return_value=["a4-ok"]) as mock_local:
            self.assertEqual(a4_sweeps.launch(("d8",), rates=(0.003,)), ["a4-ok"])
            mock_local.assert_called_once()

        with patch("local_train.launch_training_jobs", return_value=["a5-ok"]) as mock_local:
            self.assertEqual(a5_sweeps.launch_one("dense", 0.003), ["a5-ok"])
            mock_local.assert_called_once()
            self.assertIs(mock_local.call_args.kwargs["runner"], a5_sweeps.train)

        with patch.object(a6_training, "train", return_value=["a6-ok"]) as mock_a6:
            self.assertEqual(a6_training.launch(a6_common.Config(name="test")), ["a6-ok"])
            mock_a6.assert_called_once()

        with patch.object(hessian_jobs, "run_job", return_value="ok") as mock_h:
            jobs = [{"name": "test-h", "measure": {"run": "adamw", "step": 0}}]
            self.assertEqual(hessian_jobs.launch(jobs), ["ok"])
            mock_h.assert_called_once()

    def test_colab_backend_routing_and_on_colab_override(self):
        from experiments.a3_optimization import hessian_jobs
        from experiments.a4_stability import sweeps as a4_sweeps
        from experiments.a5_capacity import sweeps as a5_sweeps
        from experiments.a6_generalization import common as a6_common, training as a6_training

        with patch.dict(os.environ, {"DL_ALCHEMY_BACKEND": "colab"}, clear=False):
            os.environ.pop("DL_ALCHEMY_ON_COLAB", None)
            os.environ.pop("MODAL_IS_REMOTE", None)
            self.assertEqual(utils.execution_backend(), "colab")
            self.assertTrue(utils.use_colab_backend())

            cfg = TrainConfig(wandb_online=False)
            with patch("colab_train.launch_training_jobs", return_value=["colab-ok"]) as mock_colab:
                self.assertEqual(modal_train.launch_training_jobs([cfg]), ["colab-ok"])
                mock_colab.assert_called_once_with([cfg], gpu=None)

            with patch("colab_train.launch_training_jobs", return_value=["a4-colab"]) as mock_colab:
                self.assertEqual(a4_sweeps.launch(("d8",), rates=(0.003,)), ["a4-colab"])
                mock_colab.assert_called_once()

            with patch("colab_train.launch_training_jobs", return_value=["a5-colab"]) as mock_colab:
                self.assertEqual(a5_sweeps.launch_one("dense", 0.003), ["a5-colab"])
                mock_colab.assert_called_once()
                self.assertEqual(
                    mock_colab.call_args.kwargs["runner_path"],
                    "experiments.a5_capacity.sweeps:train",
                )

            with patch("colab_train.launch_a6_job", return_value=["a6-colab"]) as mock_a6:
                self.assertEqual(a6_training.launch(a6_common.Config(name="test")), ["a6-colab"])
                mock_a6.assert_called_once()

            with patch("colab_train.launch_a3_hessian_jobs", return_value=["h-colab"]) as mock_h:
                jobs = [{"name": "test-h", "measure": {"run": "adamw", "step": 0}}]
                self.assertEqual(hessian_jobs.launch(jobs), ["h-colab"])
                mock_h.assert_called_once()

        # Inside a Colab VM, DL_ALCHEMY_ON_COLAB=1 forces local execution on the Colab GPU.
        with patch.dict(
            os.environ,
            {"DL_ALCHEMY_BACKEND": "colab", "DL_ALCHEMY_ON_COLAB": "1"},
            clear=False,
        ):
            self.assertEqual(utils.execution_backend(), "local")
            self.assertTrue(utils.use_local_backend())

    def test_colab_source_archive_and_lifecycle(self):
        import subprocess
        import tarfile
        import colab_train

        with tempfile.TemporaryDirectory() as tmp:
            archive = colab_train.build_source_archive(Path(tmp) / "src.tar.gz")
            with tarfile.open(archive, "r:gz") as tar:
                names = set(tar.getnames())
            self.assertIn("train.py", names)
            self.assertIn("colab_train.py", names)
            self.assertFalse(any(Path(n).parts[0] in {".venv", ".git"} for n in names))

        calls = []

        def fake_run_colab(args, **kwargs):
            calls.append(args)
            rc = 1 if args[:2] == ["status", "-s"] else 0
            return subprocess.CompletedProcess(args, rc, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(wandb_online=False, model_dir=tmp)
            with patch.object(colab_train, "_run_colab", side_effect=fake_run_colab), patch.object(
                colab_train, "adopt_browser_session", return_value=None
            ), patch.object(
                colab_train, "_download_artifacts"
            ) as mock_dl:
                jobs = colab_train.launch_training_jobs(
                    [cfg],
                    gpu="A100",
                    session="test-sess",
                    keep_session=False,
                )
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["backend"], "colab")
            mock_dl.assert_called_once()
            # Verify provision, exec with --timeout 0, and auto-stop on exit.
            self.assertIn(["new", "-s", "test-sess", "--gpu", "A100"], calls)
            self.assertTrue(any(c[:2] == ["exec", "-s"] and "--timeout" in c and "0" in c for c in calls))
            self.assertEqual(calls[-1], ["stop", "-s", "test-sess"])

            # When adopting a browser-started GPU session, do NOT call `colab new` or auto-stop.
            calls.clear()
            with patch.object(colab_train, "_run_colab", side_effect=fake_run_colab), patch.object(
                colab_train,
                "adopt_browser_session",
                return_value={"adopted": True, "accelerator": "G4", "endpoint": "gpu-g4-test"},
            ), patch.object(colab_train, "_download_artifacts"):
                colab_train.launch_training_jobs(
                    [cfg],
                    gpu="G4",
                    session="test-sess",
                    keep_session=False,
                )
            self.assertFalse(any(c[:1] == ["new"] for c in calls))
            self.assertFalse(any(c[:1] == ["stop"] for c in calls))

    def test_parallel_estimation_and_auto_recommendation(self):
        from model_config import depth_model_config

        d4 = TrainConfig(model_config=depth_model_config(4), batch_size=64, num_micro_batches=1, wandb_online=False)
        d8 = TrainConfig(model_name="d8", batch_size=64, num_micro_batches=1, wandb_online=False)
        d10 = TrainConfig(model_config=depth_model_config(10), batch_size=64, num_micro_batches=1, wandb_online=False)
        tiny = TrainConfig(
            model_config=LMConfig("spam", 4096, 64, 64, 224, 1, 4, 4, head_dim=16),
            train_dataset=TokenDatasetConfig("train", "spam", 64),
            val_dataset=TokenDatasetConfig("val", "spam", 64),
            batch_size=128,
            num_micro_batches=1,
            wandb_online=False,
        )

        # Analytical param counts match G4 measurements within 5%.
        self.assertAlmostEqual(local_train.estimate_model_params(d4) / 1e6, 5.9, delta=0.3)
        self.assertAlmostEqual(local_train.estimate_model_params(d8) / 1e6, 34.6, delta=0.5)
        self.assertAlmostEqual(local_train.estimate_model_params(d10) / 1e6, 64.6, delta=1.0)

        # VRAM estimates match G4 measurements (5.7, 16.0, 23.7 GiB) with slight safety margin.
        self.assertTrue(5.5 <= local_train.estimate_run_vram_gib(d4) <= 7.0)
        self.assertTrue(15.0 <= local_train.estimate_run_vram_gib(d8) <= 18.0)
        self.assertTrue(22.0 <= local_train.estimate_run_vram_gib(d10) <= 26.0)

        # Auto mode on 1x G4 (95 GiB): compute-saturated d8 & d4 run 1/GPU; tiny SpamLang packs 4/GPU.
        w_d8, _ = local_train.recommend_parallel_workers([d8] * 4, device_count=1, vram_gib=95.0, requested=None)
        self.assertEqual(w_d8, 1)
        w_d4, _ = local_train.recommend_parallel_workers([d4] * 4, device_count=1, vram_gib=95.0, requested=None)
        self.assertEqual(w_d4, 1)
        w_tiny, _ = local_train.recommend_parallel_workers([tiny] * 6, device_count=1, vram_gib=95.0, requested=None)
        self.assertEqual(w_tiny, 4)

        # Auto mode on 2x GPU runs 1 worker per GPU.
        w_2gpu, _ = local_train.recommend_parallel_workers([d8] * 4, device_count=2, vram_gib=95.0, requested=None)
        self.assertEqual(w_2gpu, 2)

        # Explicit overrides work up to safe VRAM cap and clamp safely beyond it.
        w_exp2, _ = local_train.recommend_parallel_workers([d8] * 4, device_count=1, vram_gib=95.0, requested=2)
        self.assertEqual(w_exp2, 2)
        w_exp4, _ = local_train.recommend_parallel_workers([d8] * 4, device_count=1, vram_gib=95.0, requested=4)
        self.assertEqual(w_exp4, 4)
        w_clamp, reason = local_train.recommend_parallel_workers([d8] * 10, device_count=1, vram_gib=95.0, requested=10)
        self.assertLessEqual(w_clamp, 5)
        self.assertIn("clamped", reason)

        # Env parsing and Colab forwarding.
        import colab_train

        with patch.dict(os.environ, {"DL_ALCHEMY_LOCAL_MAX_PARALLEL_RUNS": "auto"}, clear=False):
            self.assertIsNone(utils.local_max_parallel_runs())
        with patch.dict(os.environ, {"DL_ALCHEMY_LOCAL_MAX_PARALLEL_RUNS": "2"}, clear=False):
            self.assertEqual(utils.local_max_parallel_runs(), 2)
            flags = colab_train._colab_env_flags()
            self.assertIn("DL_ALCHEMY_LOCAL_MAX_PARALLEL_RUNS=2", flags)

    def test_parallel_subprocess_execution_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(1)
            for split in ("train", "val"):
                path = root / split
                path.mkdir()
                rng.integers(0, 32, size=(16, 8), dtype=np.uint16).tofile(path / "tokens.bin")
                (path / "metadata.json").write_text(
                    json.dumps(dict(dtype="uint16", num_sequences=16, seq_len=8))
                )
            base = TrainConfig(
                model_config=LMConfig("tiny", 32, 8, 16, 32, 1, 2, 2, head_dim=8),
                train_dataset=TokenDatasetConfig("train", "test", 8, path=str(root / "train")),
                val_dataset=TokenDatasetConfig("val", "test", 8, path=str(root / "val")),
                num_train_sequences=16,
                batch_size=8,
                num_micro_batches=1,
                precision="fp32",
                num_evals=1,
                data_seed=None,
                warmup_steps=0,
                wandb_online=False,
                metric_loggers=(),
                torch_compile_mode=None,
                model_dir=str(root / "models"),
            )
            cfgs = [
                replace(base, model_seed=1, run_name_suffix="p1"),
                replace(base, model_seed=2, run_name_suffix="p2"),
            ]
            with patch("torch.cuda.device_count", return_value=0), patch(
                "torch.cuda.is_available", return_value=False
            ):
                jobs = local_train.launch_training_jobs(
                    cfgs,
                    max_micro_batch_size=8,
                    local_max_parallel_runs=2,
                    allow_cpu=True,
                )
            self.assertEqual(len(jobs), 2)
            self.assertEqual([j["job_index"] for j in jobs], [0, 1])
            for cfg in cfgs:
                self.assertTrue((Path(cfg.model_dir) / training_run_name(cfg) / "model.pt").is_file())

    def test_colab_drive_persistent_data_staging_and_caching(self):
        import colab_train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_data = root / "local_dclm"
            drive_root = root / "drive_dl_alchemy"
            drive_root.mkdir()

            def fake_download(output_dir):
                out = Path(output_dir)
                (out / "train").mkdir(parents=True, exist_ok=True)
                (out / "train" / "tokens.bin").write_bytes(b"12345678")
                (out / "train" / "metadata.json").write_text("{}")

            # 1) First run: downloads locally AND persists permanently to Drive.
            with patch.object(colab_train, "resolve_colab_drive_root", return_value=drive_root), patch(
                "download_data.download_default_data", side_effect=fake_download
            ) as mock_dl:
                colab_train.ensure_colab_dclm_data(local_root=local_data, persist_to_drive=True)
            mock_dl.assert_called_once()
            drive_tokens = drive_root / "data" / "dclm_9p6m_ctx1024" / "train" / "tokens.bin"
            self.assertTrue(drive_tokens.is_file())
            self.assertEqual(drive_tokens.read_bytes(), b"12345678")

            # 2) New VM with wiped local disk: stages from Drive without re-downloading!
            local_data2 = root / "fresh_vm_dclm"
            with patch.object(colab_train, "resolve_colab_drive_root", return_value=drive_root), patch(
                "download_data.download_default_data"
            ) as mock_dl2:
                colab_train.ensure_colab_dclm_data(local_root=local_data2, persist_to_drive=True)
            mock_dl2.assert_not_called()
            self.assertEqual((local_data2 / "train" / "tokens.bin").read_bytes(), b"12345678")

    def test_local_wandb_browser_viewer_parses_offline_run(self):
        import urllib.request
        from http.server import ThreadingHTTPServer
        import threading
        import wandb
        from scripts.view_wandb import RunStore, make_handler

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"WANDB_MODE": "offline"}, clear=False):
                run = wandb.init(
                    project="assignments",
                    name="viewer-unit-test",
                    dir=tmp,
                    config={"lr": 0.003, "model_name": "d8"},
                    tags=["unit"],
                )
                wandb.log({"train/loss": 3.5, "val/loss": 3.6}, step=0)
                wandb.log({"train/loss": 3.1, "val/loss": 3.2}, step=1)
                run.finish()

            store = RunStore(Path(tmp) / "wandb")
            runs = store.load_all()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["name"], "viewer-unit-test")
            self.assertEqual(runs[0]["state"], "finished")
            self.assertEqual(runs[0]["series"]["train/loss"]["value"], [3.5, 3.1])

            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                html = opener.open(f"http://127.0.0.1:{port}/").read().decode()
                self.assertIn("Local Viewer", html)
                payload = json.loads(
                    opener.open(f"http://127.0.0.1:{port}/api/runs").read().decode()
                )
                self.assertEqual(len(payload["runs"]), 1)
                self.assertEqual(payload["runs"][0]["config"]["lr"], 0.003)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
