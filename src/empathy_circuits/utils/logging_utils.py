"""Optional Weights & Biases logging; every call is a no-op when W&B is disabled/unavailable."""
from __future__ import annotations


class RunLogger:
    def __init__(self, enabled: bool = False, project: str = "empathy_circuits", name: str | None = None, config=None):
        self.run = None
        if enabled:
            try:
                import wandb  # type: ignore
                self.run = wandb.init(project=project, name=name, config=config)
            except Exception as e:  # pragma: no cover
                print(f"[RunLogger] wandb disabled: {e}")

    def log(self, data: dict, step: int | None = None):
        if self.run is not None:
            self.run.log(data, step=step)

    def finish(self):
        if self.run is not None:
            self.run.finish()
