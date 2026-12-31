"""rudder.learners.base — the learner plugin contract.

A Learner is ONE methodology for producing insights. The core does not rank
methodologies beyond the outcomes their artifacts measure; any system -
gradient-free search, contrastive refinement, analytical directions, distillation,
imported artifacts from another lab - plugs in here.

A learner receives a backend + tasks (+ any oracle it needs) and returns
Insight artifacts. Promotion (status -> active) is never the learner's
business: it happens in the store, only on heldout gain.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..backends.base import SteeringBackend
from ..core.insight import Insight


class Learner(ABC):
    name: str = "base"

    @abstractmethod
    def train(
        self,
        *,
        backend: SteeringBackend,
        tasks: list[Any],
        task_ids: list[str],
        out_dir: Any,
        **kw: Any,
    ) -> list[Insight]:
        """Produce insight artifacts for the given tasks through the backend.

        Contract: may steer/clear the backend freely in try/finally style;
        must not assume exclusivity of the backend beyond a single call.
        """
