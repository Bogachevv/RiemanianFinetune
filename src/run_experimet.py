"""Compatibility wrapper for the historically misspelled module name."""

from .run_experiment import Task, run, run_finetune, run_inference, run_initialize, run_tasks

__all__ = ["Task", "run", "run_finetune", "run_inference", "run_initialize", "run_tasks"]
