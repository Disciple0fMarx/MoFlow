import types

import torch

from trainer.denoising_model_trainers import Trainer


class _DummyLogger:
    def info(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None


class _DummyLoader:
    dataset = []

    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0


def test_eval_dataloader_cpu_does_not_initialize_cuda(monkeypatch):
    """Regression: CPU eval must not create CUDA events or touch CUDA runtime."""

    def _boom(*args, **kwargs):
        raise RuntimeError("Found no NVIDIA driver on your system.")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Event", _boom)
    monkeypatch.setattr(torch.cuda, "synchronize", _boom)
    monkeypatch.setattr(torch.cuda, "empty_cache", _boom)

    dummy = types.SimpleNamespace()
    dummy.denoiser = types.SimpleNamespace(eval=lambda: None)
    dummy.ema = types.SimpleNamespace(
        ema_model=types.SimpleNamespace(eval=lambda: None)
    )
    dummy.logger = _DummyLogger()
    dummy.test_loader = _DummyLoader()
    dummy.train_loader = _DummyLoader()
    dummy.val_loader = _DummyLoader()
    dummy.cfg = types.SimpleNamespace(
        future_frames=12,
        denoising_head_preds=20,
        dataset="eth_ucy",
        get=lambda key, default=None: default,
        OPTIMIZATION=types.SimpleNamespace(NUM_EPOCHS=1),
    )
    dummy.step = 0
    dummy.train_num_steps = 1
    dummy.tb_log = None
    dummy.save_samples = False
    dummy._flush_eval_csv = lambda *args, **kwargs: None

    fut_traj_gt, performance, num_trajs = Trainer.eval_dataloader(
        dummy, testing_mode=True
    )

    assert fut_traj_gt is None
    assert num_trajs == 0
    assert performance["ADE_min"] == [0, 0, 0, 0]
