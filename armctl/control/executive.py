"""
TaskExecutive - owns the single active task (the arm can only do one thing at a time).

Starting a task pre-empts (aborts) the running one, exactly like v9 where every trigger called abort()
first. `update()` returns True on the tick a task finishes so the GUI can re-latch manual slider baselines.
"""
from __future__ import annotations

from typing import Optional

from .fsm import ABORTED, FAILED, SUCCEEDED, Task


class TaskExecutive:
    def __init__(self):
        self.task: Optional[Task] = None
        self.status_message = "READY"
        self.last_outcome: Optional[str] = None
        self.last_task_name: Optional[str] = None

    # v9-compatible names
    def is_busy(self) -> bool:
        return self.task is not None and self.task.running

    @property
    def state(self) -> str:
        if self.is_busy():
            return f"{self.task.name}:{self.task.state_name}"
        return "IDLE"

    def start(self, task: Optional[Task]) -> bool:
        if task is None:
            return False
        self.abort("pre-empted")
        self.task = task
        task.start()
        self.status_message = task.status_message
        return True

    def abort(self, reason: str = "ABORTED -> IDLE"):
        if self.is_busy():
            self.task.abort(reason)
            self.status_message = "ABORTED -> IDLE"
            print(f"[EXECUTIVE] {self.task.name} aborted ({reason})")
            self.task.ctx.kin.payload_kg = 0.0 if self.task.ctx.held is None else self.task.ctx.kin.payload_kg

    def update(self) -> bool:
        if not self.is_busy():
            return False
        outcome = self.task.update()
        self.status_message = self.task.status_message
        if outcome is not None:
            self.last_outcome = outcome
            self.last_task_name = self.task.name
            if outcome == FAILED and not self.status_message.startswith("FAILED"):
                self.status_message = f"FAILED: {self.task.failure}"
            return True
        return False

    @property
    def progress(self) -> Optional[float]:
        return self.task.progress if self.is_busy() else None
