from dataclasses import dataclass


@dataclass
class ModelMetrics:
    f1_score: float
    latency_ms: float


def should_promote_model(
    candidate: ModelMetrics,
    production: ModelMetrics,
    max_latency_ms: float = 50.0,
) -> bool:
    """Level 1/2 automated gate: Accuracy + latency dono check karo."""
    is_more_accurate = candidate.f1_score > production.f1_score
    is_within_sla = candidate.latency_ms <= max_latency_ms
    return is_more_accurate and is_within_sla


# production mein automated check

prod_model = ModelMetrics(f1_score=0.86, latency_ms=32.0)
new_model = ModelMetrics(f1_score=0.89, latency_ms=41.0)


if should_promote_model(new_model, prod_model):
    print("GATE PASSED: promoting model to production Registry. ")
else:
    print("GATE FAILED: blocking deployment, alerting team..")
