from dataclasses import dataclass
from enum import StrEnum

from scipy.stats import binomtest


class Verdict(StrEnum):
    YES = "failure_retained"
    NO = "failure_not_retained"
    MAYBE = "inconclusive"
    INVALID = "invalid_scenario"


def interval(k, n, confidence=0.95):
    if not n:
        return [0.0, 1.0]
    return list(map(float, binomtest(k, n).proportion_ci(confidence, method="exact")))


@dataclass(frozen=True)
class Oracle:
    low: int = 5
    high: int = 20
    confidence: float = 0.95
    threshold: float = 0.7

    def __post_init__(self):
        if not (
            1 <= self.low <= self.high
            and 0 < self.confidence < 1
            and 0 < self.threshold < 1
        ):
            raise ValueError("invalid oracle")

    def decide(self, k, n, sequential=False):
        if not 0 <= k <= n <= self.high:
            raise ValueError("invalid counts")
        confidence = (
            1 - (1 - self.confidence) / (self.high - self.low + 1)
            if sequential
            else self.confidence
        )
        ci = interval(k, n, confidence)
        if n < (self.low if sequential else self.high):
            return Verdict.MAYBE, ci
        return (
            Verdict.YES
            if ci[0] >= self.threshold
            else Verdict.NO
            if ci[1] < self.threshold
            else Verdict.MAYBE
        ), ci
