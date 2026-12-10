"""IPS-007: receiver-owned persistent effects with atomic Ground publication fencing.

The native recovery quorum decides *which* generated Ground is current. This
module makes a concrete receiver-owned resource reject delayed writes from
obsolete publications. It verifies IPS-005's original majority-supported
Ground checkpoint BEFORE installing its root and performs every actual value
write in the SAME SQLite BEGIN IMMEDIATE transaction as its local fence check.

The claim is a typed request, not a bearer capability or an independently
trusted credential. This class is an embedded/local resource adapter; a
network-exposed service must separately authenticate and authorize its caller.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping

from .fenced_generated_ground import FencedGroundHead, FencedGroundLineage
from .semantic_translation import canonical_value_digest

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_RESOURCE = re.compile(r"/[A-Za-z0-9][A-Za-z0-9._:/-]{0,126}\Z")
_SCHEMA = "mailcpu.ips007.fenced-receiver.v1"


class EffectFencingRefused(ValueError):
    """A caller's staged side effect lacks the receiver's installed authority."""


@dataclass(frozen=True)
class FencedEffectExecutionReceipt:
    """Structural receipt compatible with the Virtual Layer durable-effect protocol."""

    operation_id: str
    intent_digest: str
    effect_receipt_digest: str
    result: dict[str, Any]
    executed_now: bool


def _hex(value: Any, label: str) -> str:
    """Validate a canonical content digest before it participates in authority."""
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise EffectFencingRefused(f"{label} must be an exact SHA-256 digest")
    return value


def _resource(value: Any) -> str:
    """Require a bounded, path-safe receiver-owned logical effect resource."""
    if type(value) is not str or _RESOURCE.fullmatch(value) is None:
        raise EffectFencingRefused("effect resource must be a bounded safe path")
    return value


def _index(value: Any, label: str, *, zero: bool = True) -> int:
    """Validate a positive coordinate or a nonnegative stage index."""
    if type(value) is not int or value < (0 if zero else 1):
        raise EffectFencingRefused(f"{label} must be an integer coordinate")
    return value


@dataclass(frozen=True)
class PublishedGroundEffect:
    """One exact stage result and receipt proposed to a local effect receiver.

    This is not an authorization in itself. The receiver requires the same
    currently installed quorum head and local resource policy for a write.
    """

    resource: str
    generation: int
    manifest_digest: str
    plan_digest: str
    checkpoint_digest: str
    epoch: int
    stage_index: int
    host_id: str
    receipt_digest: str
    value: int

    def __post_init__(self) -> None:
        """Refuse malformed names, epochs, digests and negative register data."""
        _resource(self.resource)
        _index(self.generation, "manifest generation", zero=False)
        _hex(self.manifest_digest, "manifest")
        _hex(self.plan_digest, "plan")
        _hex(self.checkpoint_digest, "checkpoint")
        _index(self.epoch, "assignment epoch", zero=False)
        _index(self.stage_index, "stage index")
        _hex(self.receipt_digest, "Ground receipt")
        if (type(self.host_id) is not str or not 1 <= len(self.host_id) <= 128
                or "\x00" in self.host_id or type(self.value) is not int
                or not 0 <= self.value <= 2**63 - 1):
            raise EffectFencingRefused("invalid host identity or bounded receiver value")

    @property
    def operation_id(self) -> str:
        """Identify one semantic stage effect independent of retransmissions."""
        return canonical_value_digest({
            "kind": _SCHEMA, "resource": self.resource,
            "plan_digest": self.plan_digest, "stage_index": self.stage_index,
        })

    def to_dict(self) -> dict[str, Any]:
        """Return the exact JSON request for another process or socket adapter."""
        return {
            "resource": self.resource, "generation": self.generation,
            "manifest_digest": self.manifest_digest,
            "plan_digest": self.plan_digest,
            "checkpoint_digest": self.checkpoint_digest,
            "epoch": self.epoch, "stage_index": self.stage_index,
            "host_id": self.host_id, "receipt_digest": self.receipt_digest,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PublishedGroundEffect":
        """Rebuild a typed request from an untrusted external JSON envelope."""
        fields = {
            "resource", "generation", "manifest_digest", "plan_digest",
            "checkpoint_digest", "epoch", "stage_index", "host_id",
            "receipt_digest", "value",
        }
        if not isinstance(value, Mapping) or set(value) != fields:
            raise EffectFencingRefused("effect request schema is not exact")
        try:
            return cls(**dict(value))
        except (TypeError, ValueError) as exc:
            if isinstance(exc, EffectFencingRefused):
                raise
            raise EffectFencingRefused("invalid typed effect request") from exc


def published_effect(
    head: FencedGroundHead, resource: str,
) -> PublishedGroundEffect:
    """Project already checked Ground history into an inert, bound request.

    The receiver's install() performs its own independent replay and quorum
    check; merely constructing this description grants nothing.
    """
    _resource(resource)
    if not isinstance(head, FencedGroundHead):
        raise EffectFencingRefused("published effect needs a typed quorum head")
    state = head.state
    if state.get("event") != "publish" or state.get("assignment") is not None:
        raise EffectFencingRefused("only a published Ground stage can request a side effect")
    records = head.checkpoint["payload"]["stages"]
    if not isinstance(records, list) or not records:
        raise EffectFencingRefused("published Ground has no completed stage")
    record = records[-1]
    observation = record["stage_receipt"]
    return PublishedGroundEffect(
        resource=resource, generation=head.manifest.generation,
        manifest_digest=head.manifest.digest,
        plan_digest=state["plan_digest"],
        checkpoint_digest=head.checkpoint["digest"],
        epoch=state["epoch"],
        stage_index=len(records)-1,
        host_id=record["host"],
        receipt_digest=observation["receipt_digest"],
        value=observation["output"]["value"],
    )


class FencedGroundEffectReceiver:
    """One local durable register resource with atomic epoch and effect writes.

    The installed head is a *local* receiver admission barrier. It may lag a
    newly committed remote majority until that new head is installed. There
    is no cross-network atomic transaction between remote quorum and SQLite.
    """

    def __init__(
        self, database: str | Path, *, resource: str, plan_digest: str
    ) -> None:
        """Bind an immutable receiver resource policy to one generated Ground."""
        self.path = Path(database)
        self.resource = _resource(resource)
        self.plan_digest = _hex(plan_digest, "authorized Ground plan")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS receiver_policy (
                    resource TEXT PRIMARY KEY,
                    plan_digest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS installed_authority (
                    resource TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL,
                    root TEXT NOT NULL,
                    plan_digest TEXT NOT NULL,
                    checkpoint_digest TEXT NOT NULL,
                    epoch INTEGER NOT NULL,
                    stage INTEGER,
                    host TEXT,
                    receipt_digest TEXT,
                    expected_value INTEGER,
                    event TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS effect_handoffs (
                    resource TEXT PRIMARY KEY,
                    source_generation INTEGER NOT NULL,
                    source_root TEXT NOT NULL,
                    target_epoch INTEGER NOT NULL,
                    target_host TEXT NOT NULL,
                    barrier_digest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS effect_log (
                    operation_id TEXT PRIMARY KEY,
                    resource TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    root TEXT NOT NULL,
                    stage INTEGER NOT NULL,
                    value INTEGER NOT NULL,
                    receipt_digest TEXT NOT NULL,
                    receipt_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS registers (
                    resource TEXT PRIMARY KEY,
                    value INTEGER NOT NULL,
                    operation_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS effect_executor_intents (
                    operation_id TEXT PRIMARY KEY,
                    intent_digest TEXT NOT NULL,
                    intent_payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS effect_executor_receipts (
                    operation_id TEXT PRIMARY KEY,
                    intent_digest TEXT NOT NULL,
                    effect_receipt_digest TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );
            """)
            # Migrate the first draft adapter's persisted claim-only column
            # to the generalized full intent-payload binding. This preserves
            # prior claim-only entries as {"claim": old_claim}.
            intent_columns = {
                row[1] for row in db.execute("PRAGMA table_info(effect_executor_intents)").fetchall()
            }
            if "claim_json" in intent_columns and "intent_payload_json" not in intent_columns:
                db.execute("BEGIN IMMEDIATE")
                try:
                    db.execute(
                        "ALTER TABLE effect_executor_intents RENAME COLUMN claim_json TO intent_payload_json"
                    )
                    legacy_rows = db.execute(
                        "SELECT operation_id,intent_payload_json FROM effect_executor_intents"
                    ).fetchall()
                    for operation_id, raw_payload in legacy_rows:
                        try:
                            prior_payload = json.loads(raw_payload)
                            if isinstance(prior_payload, Mapping) and "claim" in prior_payload:
                                normalized_payload = dict(prior_payload)
                            else:
                                normalized_payload = {"claim": prior_payload}
                            encoded_payload = json.dumps(
                                normalized_payload, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False,
                            )
                        except (TypeError, ValueError) as exc:
                            raise EffectFencingRefused(
                                "legacy durable effect intent cannot be migrated safely"
                            ) from exc
                        db.execute(
                            "UPDATE effect_executor_intents SET intent_payload_json=? WHERE operation_id=?",
                            (encoded_payload, operation_id),
                        )
                    db.execute("COMMIT")
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
            db.execute(
                "INSERT OR IGNORE INTO receiver_policy(resource,plan_digest) VALUES (?,?)",
                (self.resource, self.plan_digest),
            )
            accepted = db.execute(
                "SELECT plan_digest FROM receiver_policy WHERE resource=?",
                (self.resource,),
            ).fetchone()
            if accepted != (self.plan_digest,):
                raise EffectFencingRefused("receiver resource is pinned to another Ground plan")

    @contextmanager
    def _connect(self):
        """Use one transaction-scoped connection, closing it on every exit.

        sqlite3.Connection.__exit__ commits or rolls back, but does NOT close
        its file handle. E-CPU receiver operations must close the connection
        explicitly so a restarted Windows receiver can reopen and delete
        its durable database without relying on delayed garbage collection.
        """
        conn = sqlite3.connect(
            str(self.path), timeout=8, isolation_level=None,
        )
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA busy_timeout=8000")
            with conn:
                yield conn
        finally:
            conn.close()

    def _validated_binding(
        self, publisher: FencedGroundLineage, head: FencedGroundHead
    ) -> dict[str, Any]:
        """Recheck original quorum high-water and every IPS-004 native stage."""
        if not isinstance(publisher, FencedGroundLineage):
            raise EffectFencingRefused("native quorum-fenced Ground verifier required")
        if not isinstance(head, FencedGroundHead):
            raise EffectFencingRefused("a quorum-sealed Ground head is required")
        publisher.restore(head)
        state = head.state
        if (state["plan_digest"] != self.plan_digest
                or publisher.plan.digest != self.plan_digest):
            raise EffectFencingRefused("receiver policy rejects a different Ground plan")
        record: PublishedGroundEffect | None = None
        if state["event"] == "publish":
            record = published_effect(head, self.resource)
            # Check the exact native DAG result as well as the original SAB-008
            # observation. This independent replay is required by restore().
            stage = f"ips003.stage.{record.stage_index:03d}"
            computed = publisher._session(head.checkpoint).dag.result(stage)
            if (computed["value"] != record.value
                    or computed["stage_receipt_digest"] != record.receipt_digest):
                raise EffectFencingRefused("published receiver observation disagrees with DAG")
        return {
            "resource": self.resource,
            "generation": head.manifest.generation,
            "root": head.manifest.digest,
            "plan_digest": state["plan_digest"],
            "checkpoint_digest": head.checkpoint["digest"],
            "epoch": state["epoch"],
            "stage": record.stage_index if record else None,
            "host": record.host_id if record else None,
            "receipt_digest": record.receipt_digest if record else None,
            "expected_value": record.value if record else None,
            "event": state["event"],
            "assignment_host": head.assignment["host_id"] if head.assignment else None,
            "predecessor_root": head.manifest.predecessor_digest,
        }

    def prepare_handoff(
        self, publisher: FencedGroundLineage, head: FencedGroundHead,
        *, next_host: str,
    ) -> dict[str, Any]:
        """Fsync a fail-closed receiver barrier BEFORE issuing a new quorum assignment.

        The barrier and every future effect are serialized by one SQLite
        writer lock. An acknowledged barrier cannot be removed by retrying
        the old head; a matching successor assignment must be quorum-sealed
        and verified before the new root can be installed.
        """
        if (type(next_host) is not str or not 1 <= len(next_host) <= 128
                or "\x00" in next_host):
            raise EffectFencingRefused("handoff target host identity is invalid")
        binding = self._validated_binding(publisher, head)
        if next_host == binding["assignment_host"]:
            raise EffectFencingRefused("handoff requires a distinct next host")
        proposed = {
            "resource": self.resource,
            "source_generation": binding["generation"],
            "source_root": binding["root"],
            "target_epoch": binding["epoch"] + 1,
            "target_host": next_host,
        }
        from .semantic_translation import canonical_value_digest
        proposed["barrier_digest"] = canonical_value_digest({
            "schema": "mailcpu.ips008.effect-handoff.v1", **proposed,
        })
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                installed = db.execute(
                    "SELECT generation,root FROM installed_authority WHERE resource=?",
                    (self.resource,),
                ).fetchone()
                if installed != (binding["generation"], binding["root"]):
                    raise EffectFencingRefused("handoff source is not the installed receiver head")
                old = db.execute(
                    """SELECT source_generation,source_root,target_epoch,target_host,
                              barrier_digest FROM effect_handoffs WHERE resource=?""",
                    (self.resource,),
                ).fetchone()
                expected = tuple(proposed[k] for k in (
                    "source_generation","source_root","target_epoch",
                    "target_host","barrier_digest",
                ))
                if old is not None and old != expected:
                    raise EffectFencingRefused("another durable receiver handoff is pending")
                if old is None:
                    db.execute(
                        """INSERT INTO effect_handoffs
                           (resource,source_generation,source_root,target_epoch,
                            target_host,barrier_digest) VALUES (?,?,?,?,?,?)""",
                        (self.resource, *expected),
                    )
                db.execute("COMMIT")
                return proposed
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def install(
        self, publisher: FencedGroundLineage, head: FencedGroundHead,
        *, require_handoff: bool = False,
    ) -> dict[str, Any]:
        """Monotonically install a quorum-verified root at the effect receiver.

        All new writes and installations serialize through the SAME local DB
        writer lock. An older verified proof cannot roll back a newer installed
        generation, even if the caller changes during its quorum preflight.
        """
        binding = self._validated_binding(publisher, head)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                current = db.execute(
                    """SELECT generation, root FROM installed_authority
                       WHERE resource=?""", (self.resource,),
                ).fetchone()
                if current:
                    generation, root = current
                    pending = db.execute(
                        """SELECT source_generation,source_root,target_epoch,target_host
                           FROM effect_handoffs WHERE resource=?""", (self.resource,),
                    ).fetchone()
                    if (require_handoff and binding["generation"] > generation
                            and binding["event"] in ("assign","reassign")
                            and pending is None):
                        raise EffectFencingRefused("remote receiver assignment requires prepared handoff")
                    if pending is not None and binding["generation"] > generation:
                        source_generation,source_root,target_epoch,target_host = pending
                        if (current != (source_generation,source_root)
                                or binding["generation"] != source_generation + 1
                                or binding["predecessor_root"] != source_root
                                or binding["epoch"] != target_epoch
                                or binding["assignment_host"] != target_host
                                or binding["event"] not in ("assign","reassign")):
                            raise EffectFencingRefused("new quorum head does not satisfy prepared receiver handoff")
                    if binding["generation"] < generation:
                        raise EffectFencingRefused("receiver rejects stale installed generation")
                    if binding["generation"] == generation:
                        if root != binding["root"]:
                            raise EffectFencingRefused("conflicting installed quorum root")
                        db.execute("COMMIT")
                        return dict(binding)
                db.execute(
                    """INSERT INTO installed_authority
                       (resource,generation,root,plan_digest,checkpoint_digest,
                        epoch,stage,host,receipt_digest,expected_value,event)
                       VALUES (:resource,:generation,:root,:plan_digest,
                               :checkpoint_digest,:epoch,:stage,:host,
                               :receipt_digest,:expected_value,:event)
                       ON CONFLICT(resource) DO UPDATE SET
                           generation=excluded.generation,root=excluded.root,
                           plan_digest=excluded.plan_digest,
                           checkpoint_digest=excluded.checkpoint_digest,
                           epoch=excluded.epoch,stage=excluded.stage,
                           host=excluded.host,receipt_digest=excluded.receipt_digest,
                           expected_value=excluded.expected_value,event=excluded.event
                    """, binding,
                )
                db.execute(
                    "DELETE FROM effect_handoffs WHERE resource=?",
                    (self.resource,),
                )
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return dict(binding)

    @staticmethod
    def _validate_effect_receipt(
        receipt: Mapping[str, Any], claim: PublishedGroundEffect
    ) -> None:
        """Require an effect-log receipt to bind every coordinate of the typed claim."""
        expected = {
            "schema": _SCHEMA,
            "operation_id": claim.operation_id,
            "resource": claim.resource,
            "generation": claim.generation,
            "root": claim.manifest_digest,
            "checkpoint_digest": claim.checkpoint_digest,
            "epoch": claim.epoch,
            "stage": claim.stage_index,
            "host": claim.host_id,
            "receipt_digest": claim.receipt_digest,
            "value": claim.value,
            "committed": True,
            "physical_host_attested": False,
            "quorum_snapshot_is_bearer_authority": False,
        }
        if set(receipt) != set(expected) | {"digest"}:
            raise EffectFencingRefused("stored effect receipt schema conflicts with operation identity")
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise EffectFencingRefused("operation identity was reused for a conflicting effect claim")
        stored_digest = receipt.get("digest")
        body = dict(receipt)
        body.pop("digest", None)
        if type(stored_digest) is not str or canonical_value_digest(body) != stored_digest:
            raise EffectFencingRefused("stored effect receipt digest is invalid")

    def _apply_in_transaction(
        self, db: sqlite3.Connection, claim: PublishedGroundEffect
    ) -> tuple[dict[str, Any], bool]:
        """Apply one claim inside the caller's SQLite transaction."""
        if db.execute(
            "SELECT 1 FROM effect_handoffs WHERE resource=?",
            (self.resource,),
        ).fetchone() is not None:
            raise EffectFencingRefused("receiver handoff barrier blocks old effects")
        row = db.execute(
            """SELECT generation,root,plan_digest,checkpoint_digest,
                      epoch,stage,host,receipt_digest,expected_value,event
               FROM installed_authority WHERE resource=?""",
            (self.resource,),
        ).fetchone()
        expected = (
            claim.generation, claim.manifest_digest,
            claim.plan_digest, claim.checkpoint_digest,
            claim.epoch, claim.stage_index,
            claim.host_id, claim.receipt_digest,
            claim.value, "publish",
        )
        if row != expected:
            raise EffectFencingRefused(
                "stale, unpublished or mismatched receiver-side fencing token"
            )
        earlier = db.execute(
            "SELECT receipt_json FROM effect_log WHERE operation_id=?",
            (claim.operation_id,),
        ).fetchone()
        if earlier:
            receipt = json.loads(earlier[0])
            self._validate_effect_receipt(receipt, claim)
            return receipt, False
        receipt: dict[str, Any] = {
            "schema": _SCHEMA, "operation_id": claim.operation_id,
            "resource": claim.resource, "generation": claim.generation,
            "root": claim.manifest_digest,
            "checkpoint_digest": claim.checkpoint_digest,
            "epoch": claim.epoch, "stage": claim.stage_index,
            "host": claim.host_id, "receipt_digest": claim.receipt_digest,
            "value": claim.value, "committed": True,
            "physical_host_attested": False,
            "quorum_snapshot_is_bearer_authority": False,
        }
        receipt["digest"] = canonical_value_digest(receipt)
        db.execute(
            """INSERT INTO effect_log
               (operation_id,resource,generation,root,stage,value,
                receipt_digest,receipt_json) VALUES (?,?,?,?,?,?,?,?)""",
            (claim.operation_id,claim.resource,claim.generation,
             claim.manifest_digest,claim.stage_index,claim.value,
             claim.receipt_digest,
             json.dumps(receipt,sort_keys=True,separators=(",", ":"))),
        )
        db.execute(
            """INSERT INTO registers(resource,value,operation_id)
               VALUES (?,?,?)
               ON CONFLICT(resource) DO UPDATE SET
                   value=excluded.value,operation_id=excluded.operation_id""",
            (self.resource,claim.value,claim.operation_id),
        )
        return receipt, True

    def apply(self, claim: PublishedGroundEffect) -> dict[str, Any]:
        """Atomically reject stale publishers and apply one authorized value."""
        if not isinstance(claim, PublishedGroundEffect) or claim.resource != self.resource:
            raise EffectFencingRefused("receiver policy rejects effect resource")
        if claim.plan_digest != self.plan_digest:
            raise EffectFencingRefused("receiver policy rejects a different Ground plan")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                receipt, _executed_now = self._apply_in_transaction(db, claim)
                db.execute("COMMIT")
                return dict(receipt)
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    @staticmethod
    def _canonical_intent_value(value: Any, depth: int = 0) -> Any:
        """Mirror VL canonical JSON's accepted value domain and normalization."""
        if depth > 32:
            raise EffectFencingRefused("effect intent exceeds canonical JSON nesting depth")
        if value is None or type(value) in (bool, int):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise EffectFencingRefused("effect intent contains a non-finite float")
            return 0.0 if value == 0.0 else value
        if type(value) is str:
            value.encode("utf-8", errors="strict")
            return value
        if isinstance(value, (list, tuple)):
            return [
                FencedGroundEffectReceiver._canonical_intent_value(item, depth + 1)
                for item in value
            ]
        if isinstance(value, Mapping):
            normalized: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise EffectFencingRefused("effect intent object keys must be exact strings")
                key.encode("utf-8", errors="strict")
                normalized[key] = FencedGroundEffectReceiver._canonical_intent_value(item, depth + 1)
            return normalized
        raise EffectFencingRefused(
            f"effect intent contains unsupported canonical type: {type(value).__name__}"
        )

    @staticmethod
    def _canonical_intent_json(intent_payload: Mapping[str, Any]) -> str:
        normalized = FencedGroundEffectReceiver._canonical_intent_value(intent_payload)
        return json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def _expected_intent_digest(operation_id: str, intent_payload: Mapping[str, Any]) -> str:
        """Reproduce VL's domain-separated WAL intent digest without importing its package."""
        canonical = FencedGroundEffectReceiver._canonical_intent_json(
            {"intent": intent_payload, "op_id": operation_id}
        ).encode("utf-8", errors="strict")
        return hashlib.sha256(b"vl.wal-intent.v1\x00" + canonical).hexdigest()

    def execute_or_replay(
        self, *, operation_id: str, intent_digest: str, intent_payload: Any
    ) -> FencedEffectExecutionReceipt:
        """Implement a durable effect-owner protocol in the same SQLite transaction as the register write.

        The intent digest and exact typed claim are bound before the effect.
        Register mutation, effect log, and the protocol receipt are committed
        together, so restart can return the original result without reapplying
        the register update.
        """
        if (
            type(operation_id) is not str or not operation_id
            or len(operation_id) > 1024 or "\x00" in operation_id
        ):
            raise EffectFencingRefused("effect operation identity is invalid")
        _hex(intent_digest, "effect intent")
        if not isinstance(intent_payload, Mapping) or "claim" not in intent_payload:
            raise EffectFencingRefused("durable effect intent must contain a typed claim")
        raw_claim = intent_payload["claim"]
        if not isinstance(raw_claim, Mapping):
            raise EffectFencingRefused("durable effect claim must be an object")
        claim = PublishedGroundEffect.from_dict(raw_claim)
        try:
            expected_intent_digest = self._expected_intent_digest(operation_id, intent_payload)
        except (TypeError, ValueError, UnicodeError) as exc:
            if isinstance(exc, EffectFencingRefused):
                raise
            raise EffectFencingRefused("effect intent is not canonical JSON") from exc
        if intent_digest != expected_intent_digest:
            raise EffectFencingRefused(
                "effect intent digest does not bind the supplied operation identity and payload"
            )
        if claim.resource != self.resource or claim.plan_digest != self.plan_digest:
            raise EffectFencingRefused("receiver policy rejects effect resource or Ground plan")
        try:
            intent_payload_json = self._canonical_intent_json(intent_payload)
        except (TypeError, ValueError, UnicodeError) as exc:
            if isinstance(exc, EffectFencingRefused):
                raise
            raise EffectFencingRefused("durable effect intent is not canonical JSON") from exc
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                prior_intent = db.execute(
                    "SELECT intent_digest,intent_payload_json FROM effect_executor_intents WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                if prior_intent is not None:
                    if prior_intent != (intent_digest, intent_payload_json):
                        raise EffectFencingRefused("effect operation identity was reused with a different intent")
                else:
                    db.execute(
                        "INSERT INTO effect_executor_intents(operation_id,intent_digest,intent_payload_json) VALUES (?,?,?)",
                        (operation_id,intent_digest,intent_payload_json),
                    )

                prior_receipt = db.execute(
                    """SELECT intent_digest,effect_receipt_digest,result_json
                       FROM effect_executor_receipts WHERE operation_id=?""",
                    (operation_id,),
                ).fetchone()
                if prior_receipt is not None:
                    stored_intent, receipt_digest, result_json = prior_receipt
                    if stored_intent != intent_digest:
                        raise EffectFencingRefused("effect receipt conflicts with the durable intent")
                    result = json.loads(result_json)
                    self._validate_effect_receipt(result, claim)
                    effect_log = db.execute(
                        "SELECT receipt_json FROM effect_log WHERE operation_id=?",
                        (claim.operation_id,),
                    ).fetchone()
                    if effect_log is None or json.loads(effect_log[0]) != result:
                        raise EffectFencingRefused("effect receipt has no matching atomic effect-log record")
                    if receipt_digest != result.get("digest"):
                        raise EffectFencingRefused("durable effect receipt digest mismatch")
                    db.execute("COMMIT")
                    return FencedEffectExecutionReceipt(
                        operation_id,intent_digest,receipt_digest,result,False
                    )

                result, executed_now = self._apply_in_transaction(db, claim)
                result_json = json.dumps(result,sort_keys=True,separators=(",", ":"))
                receipt_digest = result["digest"]
                db.execute(
                    """INSERT INTO effect_executor_receipts
                       (operation_id,intent_digest,effect_receipt_digest,result_json)
                       VALUES (?,?,?,?)""",
                    (operation_id,intent_digest,receipt_digest,result_json),
                )
                db.execute("COMMIT")
                return FencedEffectExecutionReceipt(
                    operation_id,intent_digest,receipt_digest,result,executed_now
                )
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    def verify_receipt(self, receipt: Any) -> bool:
        """Verify a protocol receipt against the intent, executor receipt, and atomic effect log."""
        try:
            operation_id = receipt.operation_id
            intent_digest = receipt.intent_digest
            effect_receipt_digest = receipt.effect_receipt_digest
            result = receipt.result
            if (
                type(operation_id) is not str or not operation_id
                or type(intent_digest) is not str or _HEX.fullmatch(intent_digest) is None
                or type(effect_receipt_digest) is not str or _HEX.fullmatch(effect_receipt_digest) is None
                or type(receipt.executed_now) is not bool
                or not isinstance(result, Mapping)
            ):
                return False
            with self._connect() as db:
                intent = db.execute(
                    "SELECT intent_digest,intent_payload_json FROM effect_executor_intents WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                stored = db.execute(
                    """SELECT intent_digest,effect_receipt_digest,result_json
                       FROM effect_executor_receipts WHERE operation_id=?""",
                    (operation_id,),
                ).fetchone()
                if intent is None or stored is None:
                    return False
                payload = json.loads(intent[1])
                if not isinstance(payload, Mapping) or not isinstance(payload.get("claim"), Mapping):
                    return False
                claim = PublishedGroundEffect.from_dict(payload["claim"])
                effect = db.execute(
                    "SELECT receipt_json FROM effect_log WHERE operation_id=?",
                    (claim.operation_id,),
                ).fetchone()
            if effect is None:
                return False
            stored_intent, intent_payload_json = intent
            receipt_intent, stored_digest, result_json = stored
            stored_result = json.loads(result_json)
            effect_result = json.loads(effect[0])
            self._validate_effect_receipt(stored_result, claim)
            return (
                stored_intent == intent_digest
                and receipt_intent == intent_digest
                and stored_digest == effect_receipt_digest == stored_result.get("digest")
                and stored_result == dict(result)
                and effect_result == stored_result
                and self._expected_intent_digest(operation_id, payload) == intent_digest
            )
        except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
            return False

    def snapshot(self) -> dict[str, Any]:
        """Observe current local fencing state and stored register, not regrant rights."""
        with self._connect() as db:
            installed = db.execute(
                """SELECT generation,root,epoch,event,stage FROM
                   installed_authority WHERE resource=?""",
                (self.resource,),
            ).fetchone()
            register = db.execute(
                "SELECT value,operation_id FROM registers WHERE resource=?",
                (self.resource,),
            ).fetchone()
            barrier = db.execute(
                "SELECT barrier_digest FROM effect_handoffs WHERE resource=?",
                (self.resource,),
            ).fetchone()
            count = db.execute(
                "SELECT COUNT(*) FROM effect_log WHERE resource=?",
                (self.resource,),
            ).fetchone()[0]
        return {
            "resource": self.resource, "authorized_plan_digest": self.plan_digest,
            "installed_generation": installed[0] if installed else None,
            "installed_root": installed[1] if installed else None,
            "installed_epoch": installed[2] if installed else None,
            "installed_event": installed[3] if installed else None,
            "installed_stage": installed[4] if installed else None,
            "register_value": register[0] if register else None,
            "register_operation_id": register[1] if register else None,
            "accepted_effects": count,
            "pending_handoff_digest": barrier[0] if barrier else None,
        }
