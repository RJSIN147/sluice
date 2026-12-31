"""Reads and checks the settings file."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .policy import Lane, Limit, Rules

Share = Annotated[float, Field(ge=0, lt=1)]
Positive = Annotated[float, Field(gt=0)]


class ConfigError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TenantConfig(_Strict):
    name: str
    key_env: str
    weight: Positive = 1


class LimitConfig(_Strict):
    name: str
    seconds: Positive
    requests: Annotated[int, Field(gt=0)] | None = None
    tokens: Annotated[int, Field(gt=0)] | None = None


class HeadersConfig(_Strict):
    """Which limit the provider's `x-ratelimit-remaining-*` headers are about."""

    requests: str | None = None
    tokens: str | None = None


class ModelConfig(_Strict):
    name: str
    base_url: str
    api_key_env: str | None = None
    limits: list[LimitConfig]
    headers: HeadersConfig = HeadersConfig()
    guaranteed: dict[Lane, Share] = {"urgent": 0.2, "batch": 0.1}
    # What to set aside for an answer whose length nobody knows yet: what this tenant's answers
    # usually need, or the longest answer that the request allows.
    reserve: Literal["learned", "max_tokens"] = "learned"
    default_max_tokens: Annotated[int, Field(gt=0)] = 1024
    max_running: Annotated[int, Field(gt=0)] = 8
    timeout_seconds: Positive = 120

    @model_validator(mode="after")
    def _check(self) -> ModelConfig:
        names = [limit.name for limit in self.limits]
        if len(set(names)) != len(names):
            raise ValueError("two limits have the same name")
        for name in (self.headers.requests, self.headers.tokens):
            if name is not None and name not in names:
                raise ValueError(f"headers name a limit that doesn't exist: {name}")
        if sum(self.guaranteed.values()) >= 1:
            raise ValueError("the guaranteed shares have to add up to less than 1")
        for limit in self.limits:
            left = (limit.requests or math.inf) * (1 - max(self.guaranteed.values(), default=0))
            if left < 1:
                raise ValueError(
                    f"with these guaranteed shares, the limit {limit.name} leaves one kind of work"
                    " less than one request, so it would never run"
                )
        return self


class Config(_Strict):
    database_env: str = "DATABASE_URL"
    tenants: Annotated[list[TenantConfig], Field(min_length=1)]
    models: Annotated[list[ModelConfig], Field(min_length=1)]
    # How long a job may wait for its turn, unless the request says otherwise.
    deadline_seconds: dict[Lane, Positive] = {"urgent": 60, "batch": 86_400}
    # A server that is silent for this long is taken for dead, and its jobs start again.
    lease_seconds: Positive = 15
    max_failures: Annotated[int, Field(gt=0)] = 3
    keep_hours: Annotated[float, Field(ge=24)] = 48

    @model_validator(mode="after")
    def _check(self) -> Config:
        for names in ([t.name for t in self.tenants], [m.name for m in self.models]):
            if len(set(names)) != len(names):
                raise ValueError("a name is used twice")
        return self

    def rules(self, model: ModelConfig) -> Rules:
        return Rules(
            [Limit(x.name, x.seconds, x.requests, x.tokens) for x in model.limits],
            model.guaranteed,
            {tenant.name: tenant.weight for tenant in self.tenants},
        )


def load(path: Path) -> Config:
    try:
        return Config.model_validate(yaml.safe_load(path.read_text()))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise ConfigError(f"{path}: {error}") from error


def secret(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"the environment variable {name} isn't set")
    return value
