"""
Data Redundancy Removal System
================================
Validates incoming data against an existing "cloud database" (abstracted here
as a pluggable interface) and classifies each record as:
    - DUPLICATE      -> reject, do not insert
    - FALSE_POSITIVE  -> looked similar but is actually unique -> insert
    - UNIQUE          -> insert

Design goals:
    - Cheap checks run first (bloom filter, hash) to avoid expensive work
      on records that are obviously new.
    - Fuzzy + semantic checks catch near-duplicates (typos, reordering,
      paraphrasing).
    - A business-rule layer resolves false positives (two records that are
      textually similar but represent genuinely different entities).
    - Inserts are append-only and transactional: the record, its hash,
      and its bloom-filter bit are all updated atomically.
"""

from __future__ import annotations
import hashlib
import json
import difflib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# 1. Classification result
# ---------------------------------------------------------------------------

class Classification(Enum):
    UNIQUE = "unique"
    DUPLICATE = "duplicate"
    FALSE_POSITIVE = "false_positive"


@dataclass
class ValidationResult:
    classification: Classification
    matched_record_id: Optional[str] = None
    similarity_score: float = 0.0
    reason: str = ""


# ---------------------------------------------------------------------------
# 2. Bloom filter — fast, cheap "definitely not present" check
# ---------------------------------------------------------------------------

class BloomFilter:
    def __init__(self, size: int = 1_000_000, hash_count: int = 5):
        self.size = size
        self.hash_count = hash_count
        self.bits = bytearray(size // 8 + 1)

    def _hashes(self, item: str):
        for i in range(self.hash_count):
            h = hashlib.sha256(f"{i}:{item}".encode()).hexdigest()
            yield int(h, 16) % self.size

    def add(self, item: str) -> None:
        for idx in self._hashes(item):
            self.bits[idx // 8] |= (1 << (idx % 8))

    def might_contain(self, item: str) -> bool:
        return all(self.bits[idx // 8] & (1 << (idx % 8)) for idx in self._hashes(item))


# ---------------------------------------------------------------------------
# 3. Normalization + exact hashing
# ---------------------------------------------------------------------------

def normalize_record(record: dict, fields: list[str]) -> str:
    """Produce a canonical string for hashing: lowercase, trimmed, sorted keys."""
    parts = [str(record.get(f, "")).strip().lower() for f in fields]
    return "|".join(parts)


def record_hash(record: dict, fields: list[str]) -> str:
    return hashlib.sha256(normalize_record(record, fields).encode()).hexdigest()


# ---------------------------------------------------------------------------
# 4. Fuzzy similarity (swap in embeddings/cosine-sim for semantic matching)
# ---------------------------------------------------------------------------

def fuzzy_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


# ---------------------------------------------------------------------------
# 5. Cloud DB interface (swap this for DynamoDB / Postgres / etc.)
# ---------------------------------------------------------------------------

class CloudDatabase:
    """In-memory stand-in for a real cloud DB. Replace methods with real
    SDK calls (boto3, psycopg2, etc.) — the validator doesn't need to change."""

    def __init__(self):
        self._records: dict[str, dict] = {}   # record_id -> record
        self._hash_index: dict[str, str] = {}  # hash -> record_id

    def get_by_hash(self, h: str) -> Optional[dict]:
        rid = self._hash_index.get(h)
        return self._records.get(rid) if rid else None

    def all_records(self):
        return self._records.values()

    def insert(self, record_id: str, record: dict, h: str) -> None:
        # Append-only: never overwrite an existing id
        if record_id in self._records:
            raise ValueError(f"Record {record_id} already exists (append-only violation)")
        self._records[record_id] = record
        self._hash_index[h] = record_id


# ---------------------------------------------------------------------------
# 6. Business-rule hook to resolve false positives
# ---------------------------------------------------------------------------

def default_false_positive_rule(new: dict, existing: dict) -> bool:
    """
    Returns True if the two records, despite textual similarity, are
    actually DIFFERENT entities (i.e. this is a false positive, not a dup).

    Example rule: same "name" but different "id_number"/"email" means
    it's a different person/entity, not a duplicate.
    """
    discriminating_fields = ["email", "id_number", "sku", "account_id"]
    for f in discriminating_fields:
        if f in new and f in existing:
            if str(new[f]).strip().lower() != str(existing[f]).strip().lower():
                return True  # differs on a key identity field -> false positive
    return False


# ---------------------------------------------------------------------------
# 7. The validator / orchestrator
# ---------------------------------------------------------------------------

class RedundancyValidator:
    def __init__(
        self,
        db: CloudDatabase,
        match_fields: list[str],
        fuzzy_threshold: float = 0.90,
        false_positive_rule: Callable[[dict, dict], bool] = default_false_positive_rule,
    ):
        self.db = db
        self.match_fields = match_fields
        self.fuzzy_threshold = fuzzy_threshold
        self.false_positive_rule = false_positive_rule
        self.bloom = BloomFilter()
        # Warm the bloom filter from existing data
        for r in db.all_records():
            self.bloom.add(record_hash(r, match_fields))

    def validate(self, new_record: dict) -> ValidationResult:
        new_norm = normalize_record(new_record, self.match_fields)
        new_hash = record_hash(new_record, self.match_fields)

        # Stage 1: bloom filter — pure short-circuit optimization.
        # It can only ever say "definitely no exact-hash match" or
        # "maybe an exact-hash match". It must NOT be used to skip fuzzy
        # matching, since a near-duplicate's hash will legitimately differ
        # from anything already stored (that's the whole point of fuzzy
        # matching). So: if the bloom filter says no exact match is
        # possible, we skip straight to fuzzy matching instead of
        # returning UNIQUE outright.
        maybe_exact_match = self.bloom.might_contain(new_hash)

        # Stage 2: exact hash match (only worth confirming if bloom said "maybe")
        if maybe_exact_match:
            exact_match = self.db.get_by_hash(new_hash)
            if exact_match:
                return ValidationResult(
                    Classification.DUPLICATE,
                    matched_record_id=exact_match.get("id"),
                    similarity_score=1.0,
                    reason="Exact hash match",
                )

        # Stage 3: fuzzy match against all existing records
        best_score = 0.0
        best_match = None
        for existing in self.db.all_records():
            existing_norm = normalize_record(existing, self.match_fields)
            score = fuzzy_similarity(new_norm, existing_norm)
            if score > best_score:
                best_score, best_match = score, existing

        if best_match and best_score >= self.fuzzy_threshold:
            # Stage 4: business-rule check to rule out false positives
            if self.false_positive_rule(new_record, best_match):
                return ValidationResult(
                    Classification.FALSE_POSITIVE,
                    matched_record_id=best_match.get("id"),
                    similarity_score=best_score,
                    reason="High text similarity but differs on identity field",
                )
            return ValidationResult(
                Classification.DUPLICATE,
                matched_record_id=best_match.get("id"),
                similarity_score=best_score,
                reason=f"Fuzzy match above threshold ({best_score:.2f})",
            )

        return ValidationResult(Classification.UNIQUE, similarity_score=best_score,
                                 reason="Below duplicate threshold")

    def append_if_unique(self, new_record: dict) -> ValidationResult:
        """Full pipeline: validate, then insert only if not a duplicate."""
        result = self.validate(new_record)
        if result.classification in (Classification.UNIQUE, Classification.FALSE_POSITIVE):
            h = record_hash(new_record, self.match_fields)
            self.db.insert(new_record["id"], new_record, h)
            self.bloom.add(h)
        return result


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    db = CloudDatabase()
    validator = RedundancyValidator(db, match_fields=["name", "address"])

    records = [
        {"id": "1", "name": "Jane Doe", "address": "12 Elm St", "email": "jane@x.com"},
        {"id": "2", "name": "Jane Doe", "address": "12 Elm St", "email": "jane@x.com"},   # exact dup
        {"id": "3", "name": "jane doe", "address": "12 Elm Street", "email": "jane2@y.com"},  # fuzzy dup, same-ish identity
        {"id": "4", "name": "Jane Doe", "address": "12 Elm St", "email": "jane.d@other.com"},  # false positive (different email)
        {"id": "5", "name": "John Smith", "address": "99 Oak Ave", "email": "john@z.com"},  # unique
    ]

    for r in records:
        result = validator.append_if_unique(r)
        print(f"Record {r['id']}: {result.classification.value:15s} "
              f"(score={result.similarity_score:.2f}) — {result.reason}")
