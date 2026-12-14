"""Seven ICLR dimensions and an independent fit of Stanford's published split design."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from ...models import Record
from ...store import canonical, digest

Rating = Annotated[float, Field(strict=True, ge=1, le=10)]
SHA = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Dimensions(Record):
    originality: Rating
    importance_of_question: Rating
    claims_supported: Rating
    experimental_soundness: Rating
    clarity: Rating
    community_value: Rating
    prior_work_context: Rating


class Example(Record):
    submission_id: str = Field(min_length=1, max_length=256, pattern=r"^\S+$")
    withdrawn: bool = Field(strict=True)
    human_score: Rating | None
    dimensions: Dimensions | None


class Fit(Record):
    method: Literal["independent-iclr-2025-ols"]
    seed: int
    dataset_sha256: SHA
    train_sha256: SHA
    test_sha256: SHA
    train_count: Literal[150]
    test_count: Literal[147]
    test_mae: float = Field(ge=0)
    test_spearman: float | None = Field(ge=-1, le=1)
    intercept: float
    coefficients: list[float] = Field(min_length=7, max_length=7)
    order: list[str]

    def predict(self, dimensions):
        if self.order != list(Dimensions.model_fields):
            raise ValueError("Unexpected regression feature order")
        return self.intercept + sum(
            weight * getattr(dimensions, field)
            for field, weight in zip(self.order, self.coefficients, strict=True)
        )


def fit(data, seed=2025):
    """Use 150 training rows. Test labels never enter the regression."""
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.linear_model import LinearRegression

    rows = TypeAdapter(list[Example]).validate_python(data)
    if len(rows) != 300 or len({r.submission_id for r in rows}) != 300:
        raise ValueError("Supply 300 distinct ICLR 2025 submissions")
    rows.sort(key=lambda r: r.submission_id)
    eligible = [r for r in rows if not (r.withdrawn and r.human_score is None)]
    if len(eligible) != 297 or any(r.human_score is None or r.dimensions is None for r in eligible):
        raise ValueError("Expected 297 scored papers and three unscored withdrawals")
    order = list(Dimensions.model_fields)
    train, test = np.split(np.random.default_rng(seed).permutation(297), [150])
    x = np.array([[getattr(r.dimensions, k) for k in order] for r in eligible])
    y = np.array([r.human_score for r in eligible])
    regression = LinearRegression().fit(x[train], y[train])
    predictions = regression.predict(x[test]).clip(1, 10)
    correlation = None
    if np.ptp(predictions) and np.ptp(y[test]):
        correlation = float(spearmanr(predictions, y[test]).statistic)
    return Fit(
        method="independent-iclr-2025-ols",
        seed=seed,
        order=order,
        dataset_sha256=digest(canonical([r.model_dump() for r in rows])),
        train_sha256=digest(canonical([eligible[i].submission_id for i in train])),
        test_sha256=digest(canonical([eligible[i].submission_id for i in test])),
        train_count=len(train),
        test_count=len(test),
        test_mae=float(np.mean(abs(predictions - y[test]))),
        test_spearman=correlation,
        intercept=float(regression.intercept_),
        coefficients=regression.coef_.tolist(),
    )


def score(dimensions: Dimensions, calibration: Fit | None):
    # The authors do not publish the seven weights. Do not infer an accept decision.
    raw = (
        calibration.predict(dimensions)
        if calibration
        else sum(dimensions.model_dump().values()) / 7
    )
    return {
        "estimated_score": round(max(1.0, min(10.0, raw)), 4),
        "scoring": calibration.method if calibration else "uncalibrated-equal-weights",
        "fit_sha256": digest(canonical(calibration)) if calibration else None,
    }
