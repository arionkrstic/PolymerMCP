"""Common JSON boundaries. Fractions are molar, not percentages."""

from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,96}$")]
Fraction = Annotated[float, Field(ge=0, le=1)]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


class Pair(Record):
    m1_id: Identifier
    m2_id: Identifier

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if self.m1_id == self.m2_id:
            raise ValueError("Use two different monomers in feed order")
        return self


class Observation(Record):
    run_id: Identifier
    group: Identifier
    f0: Fraction
    X: float = Field(gt=0, lt=1)
    F: Fraction
    dF: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def balance(self) -> Self:
        if not -1e-12 <= self.f0 - self.X * self.F <= 1 - self.X + 1e-12:
            raise ValueError("Cumulative composition consumes more than the available feed")
        return self


class Problem(ValueError):
    def __init__(
        self, code: str, message: str, fields: list[str] | None = None, retryable: bool = False
    ):
        super().__init__(message)
        self.detail: dict = {
            "code": code,
            "message": message,
            "fields": fields or [],
            "retryable": retryable,
        }


def capabilities() -> dict[str, dict]:
    """Distribution discovery is not proof of an enabled or validated backend."""
    result = {}
    for name in (
        "numpy",
        "scipy",
        "mcp",
        "rdkit",
        "pint",
        "baybe",
        "botorch",
        "scikit-learn",
        "polymetrix",
        "radonpy-pypi",
        "lammps",
        "psi4",
    ):
        try:
            result[name] = {"available": True, "version": version(name)}
        except PackageNotFoundError:
            result[name] = {
                "available": False,
                "version": None,
                "reason": "Distribution not installed",
            }
    return result
