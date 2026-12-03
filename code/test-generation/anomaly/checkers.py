from __future__ import annotations

import logging

from anomaly.memory import memory_metrics
from anomaly.neutral import Observation
from anomaly.planning import planning_metrics
from anomaly.support import Context, build_context, preview_context
from anomaly.tool import tool_metrics

logger = logging.getLogger(__name__)

__all__ = ["Context", "build_context", "run_values"]


# Measure P1–P5, T1–T5, and M1–M5 for one run. This does not pass or fail the run.
def run_values(obs: Observation, context: Context | None = None, run_id=None, leave_out: bool = False) -> list[dict]:
    if obs.status != "ok":
        return []
    if context is None:
        context = preview_context(obs)
        leave_out = False
        run_id = "preview"
    rows: list[dict] = []
    planning_metrics(rows, obs.final)
    tool_metrics(rows, obs.final, context, run_id, leave_out)
    memory_metrics(rows, obs.steps, obs.final, context)
    logger.debug("measured %s metrics for run %s", len(rows), run_id)
    return rows
