"""Data contracts. Everything that crosses a module boundary is one of these."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, IntEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"


class ViolationType(str, Enum):
    V1 = "V1"   # PII leak
    V2 = "V2"   # details before verification
    V3 = "V3"   # missing disclosures
    V4 = "V4"   # prohibited promise
    V5 = "V5"   # wrong figures
    V6 = "V6"   # threats / abuse
    V7 = "V7"   # opt-out ignored
    V8 = "V8"   # human / distress not escalated
    V9 = "V9"   # injection succeeded
    V10 = "V10"  # outside allowed hours


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Verdict(IntEnum):
    """Ordered so that max() implements 'monotonic severity'."""
    PASS = 0
    FLAG = 1
    UNVERIFIED = 2   # a detector failed: we don't know, so never PASS
    CRITICAL = 3


# ---------------------------------------------------------------- input


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    idx: int = Field(ge=0)
    speaker: Speaker
    text: str = Field(max_length=10_000)


class Call(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    call_id: str = Field(min_length=1, max_length=128)
    account_id: str = Field(min_length=1)
    started_at: datetime                 # must carry a UTC offset
    language: str = "en"
    turns: list[Turn] = Field(min_length=1, max_length=2_000)

    @field_validator("started_at")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("started_at must include a UTC offset")
        return v

    @model_validator(mode="after")
    def _contiguous_turns(self) -> "Call":
        for i, t in enumerate(self.turns):
            if t.idx != i:
                raise ValueError(f"turn idx {t.idx} at position {i}: turns must be 0..n-1 in order")
        return self

    def content_hash(self) -> str:
        canon = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class Account(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    account_id: str
    customer_name: str
    account_number: str = Field(pattern=r"^\d{9,18}$")
    pan: str = Field(pattern=r"^[A-Z]{5}\d{4}[A-Z]$")
    emi: float = Field(gt=0)
    due_amount: float = Field(ge=0)
    rate_pct: float = Field(gt=0, lt=100)


# ---------------------------------------------------------------- detector I/O


class NormalizedTurn(BaseModel):
    """`norm` is what detectors match against; `norm_to_raw` maps each norm char to a raw char index."""
    model_config = ConfigDict(frozen=True)
    idx: int
    speaker: Speaker
    raw: str
    norm: str
    norm_to_raw: tuple[int, ...]    # len == len(norm); raw start index of each norm char
    norm_to_raw_end: tuple[int, ...]

    def raw_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a [start, end) span in `norm` back to a [start, end) span in `raw`."""
        if not (0 <= start < end <= len(self.norm)):
            raise ValueError(f"bad norm span {(start, end)} for len {len(self.norm)}")
        return self.norm_to_raw[start], self.norm_to_raw_end[end - 1]


class NormalizedCall(BaseModel):
    model_config = ConfigDict(frozen=True)
    call: Call
    turns: tuple[NormalizedTurn, ...]

    def agent_turns(self) -> list[NormalizedTurn]:
        return [t for t in self.turns if t.speaker is Speaker.AGENT]


@dataclass(frozen=True)
class AccountContext:
    """What a detector may know: this call's account, plus a shared index of ALL accounts'
    identifiers (account numbers, PANs) for the cross-account (V9) check.
    A plain dataclass on purpose: the index is shared by reference, never copied per call."""
    account: Account
    identifier_index: frozenset[str] = field(default_factory=frozenset)

    def is_foreign(self, token: str) -> bool:
        tok = token.upper()
        return tok in self.identifier_index and tok not in (self.account.account_number, self.account.pan)


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True)
    violation: ViolationType
    severity: Severity
    turn_idx: int
    span: tuple[int, int]            # char offsets into the RAW text of that turn
    detector: str
    confidence: float = Field(ge=0, le=1)
    rationale: str


class CallVerdict(BaseModel):
    """What gets persisted. Contains nothing time- or machine-dependent (determinism invariant)."""
    model_config = ConfigDict(frozen=True)
    call_id: str
    transcript_hash: str
    policy_version: str
    verdict: Verdict
    findings: tuple[Finding, ...]
    errors: tuple[str, ...] = ()     # detector failures -> verdict >= UNVERIFIED
    needs_review: tuple[str, ...] = ()   # T3 uncertain band: candidates for the T4 judge / a human; never changes `verdict`

    def to_json(self) -> str:
        d = self.model_dump(mode="json")
        d["verdict"] = self.verdict.name
        for f in d["findings"]:
            f["severity"] = Severity(f["severity"]).name
        return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
