import pytest
import torch

from mace_ictc.training.train_loop import ForceTrainer


def _make_trainer() -> ForceTrainer:
    model = torch.nn.Linear(1, 1, dtype=torch.float64)
    return ForceTrainer(
        model,
        train_loader=[None] * 10,
        device="cpu",
        dtype=torch.float64,
        learning_rate=1.0e-3,
        min_learning_rate=1.0e-6,
        lr_scheduler="cosine",
        epochs=5,
    )


def _advance_scheduler(trainer: ForceTrainer, steps: int) -> None:
    for _ in range(steps):
        trainer.global_step += 1
        trainer._step_scheduler_after_batch()


@pytest.mark.parametrize("legacy", [False, True])
def test_cosine_scheduler_progress_survives_training_resume(tmp_path, legacy):
    uninterrupted = _make_trainer()
    _advance_scheduler(uninterrupted, 17)
    checkpoint = tmp_path / "checkpoint.pth"
    uninterrupted.save_checkpoint(checkpoint, epoch=1)

    if legacy:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        payload.pop("scheduler_progress_state")
        torch.save(payload, checkpoint)

    resumed = _make_trainer()
    start_epoch = resumed.load_checkpoint(checkpoint, training_state=True)

    assert start_epoch == 2
    assert resumed.global_step == uninterrupted.global_step == 17
    assert resumed._post_warmup_step == uninterrupted._post_warmup_step == 17
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(
        uninterrupted.optimizer.param_groups[0]["lr"]
    )

    _advance_scheduler(uninterrupted, 1)
    _advance_scheduler(resumed, 1)
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(
        uninterrupted.optimizer.param_groups[0]["lr"]
    )
