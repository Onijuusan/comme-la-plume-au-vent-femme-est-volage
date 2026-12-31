from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .kim_jong_un import BudgetConfig

logger = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised when projected or actual cost would exceed the hard cap."""


@dataclass
class CostEntry:
    relative_path: str
    stage: str
    model: str
    service_tier: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float


@dataclass
class BudgetGuard:
    """Enforces USD budget limits ($5 target/warning, $5 reserve, $10 hard cap)."""

    config: BudgetConfig
    pricing: dict[str, dict[str, dict[str, float]]]
    spent_usd: float = 0.0
    warnings: list[str] = field(default_factory=list)
    entries: list[CostEntry] = field(default_factory=list)
    per_image_cost: dict[str, float] = field(default_factory=dict)
    ledger_path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @staticmethod
    def read_ledger_total(ledger_path: Path | None) -> float:
        """Return cumulative spent USD from the append-only JSONL spend ledger."""
        if ledger_path is None or not ledger_path.is_file():
            return 0.0
        total = 0.0
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cost = float(rec.get("cost_usd", 0.0))
                if math.isfinite(cost) and cost > 0:
                    total += cost
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return round(total, 6)

    @classmethod
    def from_checkpoint_total(
        cls,
        config: BudgetConfig,
        pricing: dict[str, dict[str, dict[str, float]]],
        prior_spent_usd: float,
        ledger_path: Path | None = None,
    ) -> "BudgetGuard":
        """Restore spent USD across restarts using max(checkpoint, spend_ledger) so
        resumed runs NEVER undercount spend or bypass the $10 hard cap.
        """
        if not math.isfinite(prior_spent_usd) or prior_spent_usd < 0:
            raise ValueError(f"Invalid prior_spent_usd={prior_spent_usd!r}.")
        ledger_total = cls.read_ledger_total(ledger_path)
        effective_prior = round(max(float(prior_spent_usd), ledger_total), 6)
        guard = cls(
            config=config,
            pricing=pricing,
            spent_usd=effective_prior,
            ledger_path=ledger_path,
        )
        if ledger_total > float(prior_spent_usd):
            guard.warnings.append(
                f"Budget reconciliation: spend_ledger total ${ledger_total:.4f} exceeded "
                f"checkpoint total ${float(prior_spent_usd):.4f}; using higher value."
            )
        if guard.spent_usd >= config.warning_at:
            guard.warnings.append(
                f"Budget warning: resumed run already spent ${guard.spent_usd:.4f} "
                f"(warning_at=${config.warning_at:.2f}, hard_cap=${config.hard_cap:.2f})."
            )
        return guard

    def _rates(self, model: str, service_tier: str) -> dict[str, float]:
        model_rates = self.pricing.get(model)
        if not model_rates:
            raise KeyError(f"No pricing defined for model '{model}'.")
        tier = service_tier if service_tier in model_rates else "standard"
        if tier != service_tier:
            raise KeyError(
                f"No pricing defined for model '{model}' with service_tier '{service_tier}'. "
                "Refusing silent tier substitution."
            )
        return model_rates[tier]

    def estimate_call_cost(
        self,
        model: str,
        service_tier: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        include_fee: bool = True,
    ) -> float:
        if prompt_tokens < 0 or completion_tokens < 0 or cached_tokens < 0:
            raise ValueError(
                f"Token counts must be non-negative (prompt={prompt_tokens}, "
                f"completion={completion_tokens}, cached={cached_tokens})."
            )
        r = self._rates(model, service_tier)
        uncached_prompt = max(0, prompt_tokens - cached_tokens)
        base = (
            (uncached_prompt / 1_000_000.0) * r["input"]
            + (cached_tokens / 1_000_000.0) * r.get("cached_input", r["input"])
            + (completion_tokens / 1_000_000.0) * r["output"]
        )
        if include_fee:
            base *= 1.0 + self.config.openrouter_fee_rate
        return round(base, 6)

    def _append_ledger(self, entry: CostEntry) -> None:
        if self.ledger_path is None:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "relative_path": entry.relative_path,
            "stage": entry.stage,
            "model": entry.model,
            "service_tier": entry.service_tier,
            "prompt_tokens": entry.prompt_tokens,
            "completion_tokens": entry.completion_tokens,
            "cached_tokens": entry.cached_tokens,
            "cost_usd": entry.cost_usd,
            "cumulative_spent_usd": self.spent_usd,
        }
        with self.ledger_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def check_projected(self, additional_usd: float, label: str = "") -> None:
        if not math.isfinite(additional_usd) or additional_usd < 0:
            raise ValueError(f"Invalid projected additional_usd={additional_usd!r}.")
        with self._lock:
            projected = self.spent_usd + additional_usd
            if projected > self.config.hard_cap and self.config.stop_if_projected_cost_exceeds_hard_cap:
                raise BudgetExceededError(
                    f"Projected cost ${projected:.4f} exceeds hard cap ${self.config.hard_cap:.2f} "
                    f"(current=${self.spent_usd:.4f}, next={label} ${additional_usd:.4f}). Stopping."
                )
            if projected >= self.config.warning_at and self.spent_usd < self.config.warning_at:
                msg = (
                    f"Budget warning: projected spend ${projected:.4f} reached warning threshold "
                    f"${self.config.warning_at:.2f} (reserve=${self.config.reserve_budget:.2f}, "
                    f"hard_cap=${self.config.hard_cap:.2f})."
                )
                self.warnings.append(msg)
                logger.warning(msg)

    def record(
        self,
        relative_path: str,
        stage: str,
        model: str,
        service_tier: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        cost_usd: float | None = None,
    ) -> float:
        if cost_usd is not None and (not math.isfinite(cost_usd) or cost_usd < 0):
            raise ValueError(f"Invalid reported cost_usd={cost_usd!r}.")
        actual = (
            round(cost_usd, 6)
            if cost_usd is not None
            else self.estimate_call_cost(
                model=model,
                service_tier=service_tier,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )
        )
        with self._lock:
            self.spent_usd = round(self.spent_usd + actual, 6)
            self.per_image_cost[relative_path] = round(self.per_image_cost.get(relative_path, 0.0) + actual, 6)
            entry = CostEntry(
                relative_path=relative_path,
                stage=stage,
                model=model,
                service_tier=service_tier,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=actual,
            )
            self.entries.append(entry)
            self._append_ledger(entry)
            if self.spent_usd >= self.config.warning_at and not any("reached warning" in w for w in self.warnings):
                msg = f"Budget warning: total spend ${self.spent_usd:.4f} reached ${self.config.warning_at:.2f}."
                self.warnings.append(msg)
                logger.warning(msg)
            if self.spent_usd > self.config.hard_cap:
                raise BudgetExceededError(
                    f"Actual spend ${self.spent_usd:.4f} exceeded hard cap ${self.config.hard_cap:.2f}."
                )
        return actual

    def summary(self) -> dict[str, Any]:
        return {
            "currency": self.config.currency,
            "target_budget": self.config.target_budget,
            "reserve_budget": self.config.reserve_budget,
            "hard_cap": self.config.hard_cap,
            "warning_at": self.config.warning_at,
            "spent_usd": self.spent_usd,
            "remaining_usd": round(self.config.hard_cap - self.spent_usd, 6),
            "per_image_cost_usd": dict(self.per_image_cost),
            "warnings": list(self.warnings),
            "call_count": len(self.entries),
        }
