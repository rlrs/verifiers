"""Per-task early compaction trigger shared by the harnesses that compact context."""

import random

from pydantic import Field, PositiveInt, model_validator
from pydantic_config import BaseConfig


class EarlyCompaction(BaseConfig):
    """Compact a share of tasks early, at a context size drawn per task.

    The draw is seeded by the task key, so every rollout of a task (one GRPO group)
    compacts at the same size. Reward differences inside the group then reflect the
    summary and the work after it, not the trigger."""

    fraction: float = Field(0.0, ge=0.0, le=1.0)
    """Share of tasks that compact early; the rest keep the harness's normal trigger."""
    min_tokens: PositiveInt = 24576
    """Smallest early trigger, in context tokens."""
    max_tokens: PositiveInt = 49152
    """Largest early trigger, in context tokens."""

    @model_validator(mode="after")
    def _ordered(self) -> "EarlyCompaction":
        if self.min_tokens > self.max_tokens:
            raise ValueError("early compaction min_tokens exceeds max_tokens")
        return self

    def threshold(self, task_key: str | None) -> int | None:
        """The early trigger for this task, or None to keep the normal trigger."""
        if self.fraction == 0.0 or task_key is None:
            return None
        rng = random.Random(f"early-compaction:{task_key}")
        if rng.random() >= self.fraction:
            return None
        return rng.randint(self.min_tokens, self.max_tokens)
