"""Canonical saved snapshot identity resolution (corrective assignment D16).

One saved forecast revision is identified by ``(league, roster, canonical UTC
issued instant)``.  Legacy databases can contain rows whose stored ``issued``
key and payload ``issuedAt`` use different but equivalent timestamp spellings,
different rows at the same canonical instant, or a row key and payload
timestamp that disagree.  This module resolves those rows consistently for
roster/player views, Lock-In record/finalize, scorecard/replay and retention
without rewriting any stored row, key or body.

Rules (contract ``d16-snapshot-identity-1``):

* Malformed stored ``issued`` keys and undecodable bodies are ineligible with
  an explicit ``SNAPSHOT_*`` status; they are never ordered lexically.
* Equivalent stored timestamp spellings whose bodies are semantically equal
  resolve as one immutable identity (all stored keys are reported and kept).
* Distinct bodies at one canonical instant, a row/payload timestamp
  disagreement, or a malformed payload ``issuedAt`` are conflict/ineligible
  unless durable ``publication_identity`` evidence (status ``published``,
  matching stored key/canonical instant, semantic body digest and payload
  ``issuedAt``) resolves the identity to exactly one published body.
* Readers may select an older valid identity when a newer candidate is
  conflicted/ineligible only when the caller allows fallback; the selection is
  then explicitly labelled (``fallback=True``, ``fallbackReason``, skipped
  candidate summaries, resolution metadata).
* Explicit selection of one revision applies the same identity eligibility
  rules and never falls back to a different instant.

Read-only callers never write audit rows; retention/refresh writers keep using
``publication_conflicts``/``source_revision_conflicts`` as before.
"""
from __future__ import annotations

import hashlib
import sqlite3
from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from datetime import datetime, timezone

from . import revision_store
from . import utc_order

CONTRACT_VERSION = "d16-snapshot-identity-1"

# Public lookups reuse verified summaries, never decoded forecast bodies.
_LOOKUP_CACHE_LIMIT = 512
_lookup_cache = OrderedDict()
_lookup_cache_lock = Lock()

# Specific status/reason codes shared by all consumers.
SNAPSHOT_ISSUED_TIMESTAMP_INVALID = "SNAPSHOT_ISSUED_TIMESTAMP_INVALID"
SNAPSHOT_BODY_INVALID = "SNAPSHOT_BODY_INVALID"
SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID = (
    "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID")
SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT = (
    "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
SNAPSHOT_IDENTITY_CONFLICT = "SNAPSHOT_IDENTITY_CONFLICT"
SNAPSHOT_REVISION_NOT_FOUND = "SNAPSHOT_REVISION_NOT_FOUND"

IDENTITY_REASON_CODES = frozenset({
    SNAPSHOT_ISSUED_TIMESTAMP_INVALID,
    SNAPSHOT_BODY_INVALID,
    SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID,
    SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT,
    SNAPSHOT_IDENTITY_CONFLICT,
})

_LABEL_EQUIVALENT = "EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY"
_LABEL_ROW_PAYLOAD_RESOLVED = (
    "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY")
_LABEL_IDENTITY_RESOLVED = (
    "SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY")
_LABEL_FALLBACK = "OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST"
_LABEL_SAME_INSTANT_SKIPPED = (
    "CONFLICTING_SNAPSHOT_CANDIDATE_AT_SAME_INSTANT_SKIPPED")
_LABEL_INVALID_ROWS_SKIPPED = "MALFORMED_SNAPSHOT_ROWS_SKIPPED"


class SnapshotIdentityError(ValueError):
    """Typed conflict/ineligible error raised by strict snapshot lookups."""

    def __init__(self, message, *, code=SNAPSHOT_IDENTITY_CONFLICT,
                 status="ineligible", details=None, issued_at=None,
                 league=None, roster=None):
        self.code = str(code)
        self.status = str(status)
        self.reason = self.code
        self.details = dict(details or {})
        self.issuedAt = issued_at
        self.issued_at = issued_at
        self.leagueId = league
        self.rosterId = roster
        # The CLI includes typed details/code when present.
        self.cli_details = True
        super().__init__(f"{self.code}: {message}")


def normalize_instant(value, label="timestamp"):
    """Return an aware UTC datetime; reject naive or malformed values."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{label} needs an explicit timezone")
        return parsed.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(
                f"{label} needs a timezone-qualified ISO 8601 timestamp")
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as error:
            raise ValueError(
                f"{label} needs a timezone-qualified ISO 8601 timestamp"
            ) from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{label} needs an explicit timezone")
        return parsed.astimezone(timezone.utc)
    parsed = utc_order.parse_instant(value)
    if parsed is None:
        raise ValueError(
            f"{label} needs a timezone-qualified ISO 8601 timestamp")
    return parsed


def _text(value):
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _published_status(identity):
    return _text(identity.get("status")).strip().lower() == "published"


def _issued_raw_equivalent(left, right):
    left_present = left not in (None, "")
    right_present = right not in (None, "")
    if not left_present and not right_present:
        return True
    if left_present != right_present:
        return False
    if _text(left).strip() == _text(right).strip():
        return True
    left_instant = utc_order.parse_instant(left)
    right_instant = utc_order.parse_instant(right)
    return (left_instant is not None and right_instant is not None
            and left_instant == right_instant)


def _stored_key_rank(row):
    """Deterministic representative-key preference independent of insert order."""
    canonical = row.get("rowIssuedCanonical") or ""
    stored = row.get("storedIssued") or ""
    return (0 if stored == canonical else 1, stored)


def _row_summary(row, *, reason=None, status=None):
    return {
        "league": row["league"],
        "roster": row["roster"],
        "storedIssued": row["storedIssued"],
        "rowIssuedCanonical": row["rowIssuedCanonical"],
        "payloadIssuedAt": row["payloadIssuedRaw"],
        "payloadIssuedCanonical": row["payloadIssuedCanonical"],
        "bodySha256": row["bodySha256"],
        "rawBodySha256": row["rawBodySha256"],
        "status": status or row.get("status") or "ineligible",
        "reason": reason if reason is not None else row.get("reason"),
        "rowPayloadTimestampConflict": bool(row["rowPayloadTimestampConflict"]),
        "durablePublicationIdentityPresent": bool(
            row.get("durablePublicationIdentity")),
    }


def _publication_conflicts_for(db, *, league=None, roster=None):
    """Read existing conflict audit evidence without writing anything."""
    items = []
    try:
        for row in revision_store.publication_conflicts(db):
            if league is not None and str(row.get("league")) != str(league):
                continue
            if roster is not None and str(row.get("roster")) != str(roster):
                continue
            items.append({
                "table": "publication_conflicts",
                "league": row.get("league"),
                "roster": row.get("roster"),
                "candidateIssued": row.get("candidateIssued"),
                "existingIssued": row.get("existingIssued"),
                "existingSha256": row.get("existingSha256"),
                "incomingSha256": row.get("incomingSha256"),
                "resolution": row.get("resolution"),
                "allocatedIssued": row.get("allocatedIssued"),
                "recordedAt": row.get("recordedAt"),
                "detail": row.get("detail"),
            })
    except Exception:
        pass
    try:
        rows = db.execute(
            """SELECT game,subject,known_from,resolution,detail
               FROM source_revision_conflicts WHERE kind='publication'""")
        for game, subject, known_from, resolution, detail in rows:
            if league is not None and str(game) != str(league):
                continue
            if roster is not None and str(subject) != str(roster):
                continue
            items.append({
                "table": "source_revision_conflicts",
                "league": str(game),
                "roster": str(subject),
                "candidateIssued": None,
                "existingIssued": known_from,
                "existingSha256": None,
                "incomingSha256": None,
                "resolution": resolution,
                "allocatedIssued": None,
                "recordedAt": None,
                "detail": detail,
            })
    except sqlite3.Error:
        pass
    return items


def _identity_match(identity_rows, row):
    """Match durable publication identity evidence against one stored row."""
    matched = None
    mismatches = []
    if row["bodySha256"] is None or row["rowInstant"] is None:
        return None, mismatches
    for identity in identity_rows:
        if not _published_status(identity):
            continue
        identity_issued = _text(identity.get("issued"))
        identity_canonical = _text(identity.get("issuedAtCanonical"))
        key_match = (identity_issued == row["storedIssued"]
                     or (identity_canonical
                         and identity_canonical == row["rowIssuedCanonical"]))
        if not key_match:
            continue
        id_instant = utc_order.parse_instant(
            identity.get("issuedAtCanonical") or identity.get("issued"))
        if id_instant is None or id_instant != row["rowInstant"]:
            mismatches.append({"reason": "issued_at_mismatch",
                               "identityIssued": identity_issued})
            continue
        digest = identity.get("bodySha256")
        if digest != row["bodySha256"]:
            # Pre-publication-metadata snapshots used the full body digest.
            # Require an exact match of that legacy body and keep the same
            # scope and timestamp checks for both formats.
            payload = row.get("payload")
            legacy_match = (
                isinstance(payload, dict) and "publication" not in payload
                and digest == revision_store.body_digest(payload))
            if not legacy_match:
                mismatches.append({"reason": "body_digest_mismatch",
                                   "identityIssued": identity_issued})
                continue
        if not _issued_raw_equivalent(identity.get("payloadIssuedAt"),
                                      row["payloadIssuedRaw"]):
            mismatches.append({"reason": "payload_issued_at_mismatch",
                               "identityIssued": identity_issued})
            continue
        matched = identity
        break
    return matched, mismatches


def _build_row(league, roster, stored_issued, body, identity_rows, *, raw_digest=None):
    stored_text = _text(stored_issued)
    row_instant = utc_order.parse_instant(stored_issued)
    raw_body = (bytes(body)
                if isinstance(body, (bytes, bytearray, memoryview)) else b"")
    payload = None
    payload_error = None
    try:
        decoded = revision_store.unpack(raw_body)
        if isinstance(decoded, dict):
            payload = decoded
        else:
            payload_error = "snapshot payload is not a JSON object"
    except Exception as error:  # corrupt/legacy non-gzip body
        payload_error = f"snapshot body cannot be decoded: {type(error).__name__}"
    payload_issued_raw = (payload.get("issuedAt")
                          if isinstance(payload, dict) else None)
    payload_issued_present = (payload is not None
                              and payload_issued_raw not in (None, ""))
    payload_instant = (utc_order.parse_instant(payload_issued_raw)
                       if payload_issued_present else None)
    payload_malformed = bool(payload_issued_present
                             and payload_instant is None)
    body_sha = None
    if payload is not None:
        try:
            body_sha = revision_store.publication_digest(payload)
        except Exception:
            payload = None
            payload_error = "snapshot payload cannot be canonicalized"
    row = {
        "league": str(league),
        "roster": str(roster),
        "storedIssued": stored_text,
        "rowInstant": row_instant,
        "rowIssuedCanonical": (row_instant.isoformat()
                               if row_instant is not None else None),
        "payload": payload,
        "payloadError": payload_error,
        "bodyBytes": raw_body,
        "bodySha256": body_sha,
        "rawBodySha256": raw_digest or hashlib.sha256(raw_body).hexdigest(),
        "payloadIssuedRaw": payload_issued_raw,
        "payloadIssuedPresent": payload_issued_present,
        "payloadInstant": payload_instant,
        "payloadIssuedCanonical": (payload_instant.isoformat()
                                   if payload_instant is not None else None),
        "payloadIssuedMalformed": payload_malformed,
        "durablePublicationIdentity": None,
        "publicationIdentityMismatches": [],
        "eligible": False,
        "status": "ineligible",
        "reason": None,
        "labels": [],
        "rowPayloadTimestampConflict": False,
        "resolvedByPublicationIdentity": False,
    }
    if row_instant is None:
        row["reason"] = SNAPSHOT_ISSUED_TIMESTAMP_INVALID
        return row
    if payload is None:
        row["reason"] = SNAPSHOT_BODY_INVALID
        return row
    matched, mismatches = _identity_match(identity_rows, row)
    row["durablePublicationIdentity"] = matched
    row["publicationIdentityMismatches"] = mismatches
    if payload_malformed or (payload_issued_present
                             and payload_instant != row_instant):
        row["rowPayloadTimestampConflict"] = True
        if matched is not None:
            row["eligible"] = True
            row["status"] = "eligible"
            row["reason"] = None
            row["resolvedByPublicationIdentity"] = True
            row["labels"].append(_LABEL_ROW_PAYLOAD_RESOLVED)
        else:
            row["reason"] = (SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID
                             if payload_malformed
                             else SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT)
            row["status"] = "conflict"
        return row
    if mismatches and matched is None:
        row["reason"] = SNAPSHOT_IDENTITY_CONFLICT
        row["status"] = "conflict"
        return row
    row["eligible"] = True
    row["status"] = "eligible"
    row["reason"] = None
    return row


def _group_record(league, roster, instant, rows, *, status, reason=None,
                  chosen_rows=(), skipped_rows=(), labels=(),
                  resolved_by_publication_identity=False,
                  equivalent_stored_keys=(), detail=None,
                  availability=None):
    rows = sorted(rows, key=_stored_key_rank)
    chosen_rows = list(chosen_rows)
    if status == "eligible" and not chosen_rows:
        chosen_rows = rows
    representative = (min(chosen_rows, key=_stored_key_rank)
                      if chosen_rows else (rows[0] if rows else None))
    group_labels = list(dict.fromkeys(labels))
    if len(chosen_rows) > 1 and _LABEL_EQUIVALENT not in group_labels:
        group_labels.append(_LABEL_EQUIVALENT)
    selected_keys = sorted(row["storedIssued"] for row in chosen_rows)
    equivalent_keys = (sorted(row["storedIssued"] for row in chosen_rows)
                       if len(chosen_rows) > 1 else [])
    payload = None
    body_sha = None
    body_bytes = None
    if status == "eligible" and representative is not None:
        payload = representative["payload"]
        body_sha = representative["bodySha256"]
        body_bytes = representative["bodyBytes"]
    row_summaries = [
        _row_summary(row) for row in rows
    ]
    skipped = []
    if status == "eligible":
        skipped = [item for item in skipped_rows]
    else:
        for row in rows:
            override = None
            if row["eligible"]:
                override = reason or SNAPSHOT_IDENTITY_CONFLICT
            skipped.append(_row_summary(
                row, reason=override,
                status=("conflict" if status == "conflict"
                        else row.get("status") or "ineligible")))
    labels_from_chosen = []
    if status == "eligible":
        for row in chosen_rows:
            for label in row.get("labels") or ():
                if label not in labels_from_chosen:
                    labels_from_chosen.append(label)
        for label in labels_from_chosen:
            if label not in group_labels:
                group_labels.append(label)
    return {
        "league": str(league),
        "roster": str(roster),
        "instant": instant,
        "issuedAt": instant.isoformat() if instant is not None else None,
        "status": status,
        "reason": reason,
        "detail": detail,
        "payload": payload,
        "bodySha256": body_sha,
        "rawBodySha256": (representative["rawBodySha256"]
                          if status == "eligible"
                          and representative is not None else None),
        "bodyBytes": body_bytes,
        "storedIssued": (representative["storedIssued"]
                         if representative is not None else None),
        "representativeStoredIssued": (
            representative["storedIssued"]
            if representative is not None else None),
        "storedKeys": (selected_keys if status == "eligible"
                       else sorted(row["storedIssued"] for row in rows)),
        "equivalentStoredKeys": equivalent_keys,
        "rowPayloadTimestampConflictResolved": bool(
            status == "eligible"
            and any(row["rowPayloadTimestampConflict"]
                    for row in chosen_rows)),
        "durablePublicationIdentityResolved": bool(
            resolved_by_publication_identity),
        "resolvedByPublicationIdentity": bool(
            resolved_by_publication_identity),
        "labels": group_labels,
        "availability": dict(availability) if isinstance(availability, dict) else None,
        "availableAt": (availability.get("availableAt")
                        if isinstance(availability, dict) else None),
        "rows": row_summaries,
        "rowRecords": rows,
        "skippedRows": skipped,
        "warnings": [],
    }


def _lookup_row(league, roster, issued, body, identity_rows, availability_index):
    raw = (bytes(body) if isinstance(body, (bytes, bytearray, memoryview))
           else b"")
    digest = hashlib.sha256(raw).hexdigest()
    instant = utc_order.parse_instant(issued)
    canonical = instant.isoformat() if instant is not None else None
    matching_rows = [
        row for row in identity_rows
        if _text(row.get("issued")) == _text(issued)
        or (canonical and _text(row.get("issuedAtCanonical")) == canonical)
    ]
    availability_row = availability_index.identity_row(league, roster, issued)
    # Use the actual rows consulted by matching and availability resolution.
    # A corrected sidecar must invalidate cached results even with the same body.
    evidence_digest = hashlib.sha256(
        repr((matching_rows, availability_row)).encode()).hexdigest()
    key = (str(league), str(roster), _text(issued), digest, evidence_digest)
    with _lookup_cache_lock:
        summary = _lookup_cache.get(key)
        if summary is not None:
            _lookup_cache.move_to_end(key)
    if summary is None:
        row = _build_row(league, roster, issued, raw, matching_rows,
                         raw_digest=digest)
        _resolve_row_availability(row, availability_index)
        summary = {name: value for name, value in row.items()
                   if name not in ("payload", "bodyBytes")}
        with _lookup_cache_lock:
            _lookup_cache[key] = summary
            _lookup_cache.move_to_end(key)
            if len(_lookup_cache) > _LOOKUP_CACHE_LIMIT:
                _lookup_cache.popitem(last=False)
    return {**deepcopy(summary), "payload": None, "bodyBytes": raw}


def _resolve_row_availability(row, index):
    if index is not None:
        try:
            row["availability"] = index.resolve(
                row["league"], row["roster"], str(row["storedIssued"]),
                payload=row.get("payload"))
        except Exception:
            row["availability"] = None


def resolve_snapshot_rows(db, *, league=None, roster=None, _compact_lookup=False):
    """Resolve every retained snapshot row for a league/roster scope.

    Returns a dict with eligible canonical ``identities``, all parseable
    ``groups`` (including conflict/ineligible groups), ``invalidRows`` (rows
    with unparseable stored ``issued`` keys) and existing conflict audit
    evidence.  No database writes occur.
    """
    result = {
        "contractVersion": CONTRACT_VERSION,
        "league": str(league) if league is not None else None,
        "roster": str(roster) if roster is not None else None,
        "identities": [],
        "groups": [],
        "conflicts": [],
        "ineligible": [],
        "invalidRows": [],
        "invalidRowRecords": [],
        "skippedRows": [],
        "warnings": [],
        "publicationConflictEvidence": [],
    }
    if league is None and roster is not None:
        # Roster-only scope is not used by consumers; be explicit instead of
        # accidentally returning every league's matching roster rows.
        pass
    query = "SELECT league,roster,issued,body FROM snapshots"
    clauses = []
    args = []
    if league is not None:
        clauses.append("league=?")
        args.append(str(league))
    if roster is not None:
        clauses.append("roster=?")
        args.append(str(roster))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    try:
        raw_rows = db.execute(query, args).fetchall()
    except sqlite3.Error:
        raw_rows = []
    identity_rows = revision_store.publication_identity_rows(
        db, league=league, roster=roster)
    identities_by_scope = {}
    for identity in identity_rows:
        identities_by_scope.setdefault(
            (str(identity.get("league")), str(identity.get("roster"))),
            []).append(identity)
    availability_index = revision_store.SnapshotAvailabilityIndex(identity_rows)
    rows = []
    invalid_rows = []
    for row_league, row_roster, stored_issued, body in raw_rows:
        scope_identities = identities_by_scope.get(
            (str(row_league), str(row_roster)), ())
        if _compact_lookup:
            row = _lookup_row(row_league, row_roster, stored_issued, body,
                              scope_identities, availability_index)
        else:
            row = _build_row(row_league, row_roster, stored_issued, body,
                             scope_identities)
            _resolve_row_availability(row, availability_index)
        if row["rowInstant"] is None:
            invalid_rows.append(row)
        else:
            rows.append(row)
    groups = {}
    for row in rows:
        key = (row["league"], row["roster"], row["rowInstant"])
        groups.setdefault(key, []).append(row)
    resolved_groups = []
    for key in sorted(groups, key=lambda item: (item[2], item[0], item[1])):
        group_rows = sorted(groups[key], key=_stored_key_rank)
        valid_rows = [row for row in group_rows if row["eligible"]]
        bad_rows = [row for row in group_rows if not row["eligible"]]
        digests = {row["bodySha256"] for row in valid_rows}
        durable_digests = {
            row["bodySha256"] for row in group_rows
            if row.get("durablePublicationIdentity") is not None
            and row["bodySha256"] is not None}
        chosen_rows = []
        resolved_by_identity = False
        status = "eligible"
        reason = None
        detail = None
        labels = []
        skipped = []
        if not bad_rows and len(digests) == 1:
            chosen_rows = valid_rows
            resolved_by_identity = any(
                row.get("resolvedByPublicationIdentity")
                for row in chosen_rows)
            if resolved_by_identity:
                labels.append(_LABEL_ROW_PAYLOAD_RESOLVED)
        else:
            durable_resolvable = (
                len(durable_digests) == 1 and bool(valid_rows)
                and next(iter(durable_digests)) in digests)
            if durable_resolvable:
                winning_digest = next(iter(durable_digests))
                chosen_rows = [row for row in valid_rows
                               if row["bodySha256"] == winning_digest]
                resolved_by_identity = True
                if len(digests) > 1 or bad_rows:
                    labels.append(_LABEL_IDENTITY_RESOLVED)
                skipped = [
                    _row_summary(row, reason=(
                        row.get("reason") or SNAPSHOT_IDENTITY_CONFLICT))
                    for row in group_rows if row not in chosen_rows]
            else:
                chosen_rows = []
                if len(digests) > 1:
                    status = "conflict"
                    reason = SNAPSHOT_IDENTITY_CONFLICT
                    detail = (
                        "distinct snapshot bodies share canonical instant "
                        f"{key[2].isoformat()} without durable publication "
                        "identity resolution")
                elif valid_rows and bad_rows:
                    status = "conflict"
                    reason = SNAPSHOT_IDENTITY_CONFLICT
                    detail = (
                        "snapshot identity has an ineligible sibling row at "
                        f"{key[2].isoformat()}")
                else:
                    row_reasons = [
                        row.get("reason") for row in bad_rows
                        if row.get("reason")]
                    has_conflict = any(
                        row.get("status") == "conflict" for row in bad_rows)
                    status = "conflict" if has_conflict else "ineligible"
                    priority = (
                        SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT,
                        SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID,
                        SNAPSHOT_BODY_INVALID,
                        SNAPSHOT_ISSUED_TIMESTAMP_INVALID,
                        SNAPSHOT_IDENTITY_CONFLICT,
                    )
                    reason = next(
                        (code for code in priority if code in row_reasons),
                        SNAPSHOT_IDENTITY_CONFLICT)
                    detail = (
                        "snapshot row at "
                        f"{key[2].isoformat()} is ineligible: {reason}")
                skipped = [
                    _row_summary(
                        row,
                        reason=(row.get("reason") if not row["eligible"]
                                else reason or SNAPSHOT_IDENTITY_CONFLICT),
                        status=("conflict" if status == "conflict"
                                else row.get("status") or "ineligible"))
                    for row in group_rows]
        _avail_row = min(chosen_rows or group_rows, key=_stored_key_rank)
        group = _group_record(
            key[0], key[1], key[2], group_rows,
            status=status, reason=reason,
            chosen_rows=chosen_rows, skipped_rows=skipped, labels=labels,
            resolved_by_publication_identity=resolved_by_identity,
            detail=detail,
            availability=(_avail_row.get("availability")
                          if _avail_row is not None else None))
        resolved_groups.append(group)
        if status == "eligible":
            result["identities"].append(group)
        else:
            result["skippedRows"].extend(group["skippedRows"])
            result["warnings"].append(
                f"snapshot {group['league']}/{group['roster']} at "
                f"{group['issuedAt']} is {status}: {reason}")
            if status == "conflict":
                result["conflicts"].append(group)
            else:
                result["ineligible"].append(group)
    result["groups"] = resolved_groups
    for row in sorted(invalid_rows, key=lambda item: item["storedIssued"]):
        summary = _row_summary(row)
        result["invalidRows"].append(summary)
        result["skippedRows"].append(summary)
        result["warnings"].append(
            f"snapshot {row['league']}/{row['roster']} has unparseable "
            f"issued timestamp {row['storedIssued']!r}; row is ineligible")
    result["invalidRowRecords"] = invalid_rows
    result["publicationConflictEvidence"] = _publication_conflicts_for(
        db, league=league, roster=roster)
    return result


def _empty_selection(*, as_of=None, requested=None, purpose="lookup"):
    return {
        "contractVersion": CONTRACT_VERSION,
        "available": False,
        "snapshot": None,
        "identity": None,
        "issuedAt": None,
        "requestedIssuedAt": (requested.isoformat()
                              if requested is not None else None),
        "cutoff": as_of.isoformat() if as_of is not None else None,
        "selectionBasis": None,
        "status": "unavailable_missing",
        "reason": SNAPSHOT_REVISION_NOT_FOUND,
        "code": SNAPSHOT_REVISION_NOT_FOUND,
        "detail": None,
        "fallback": False,
        "fallbackReason": None,
        "degraded": False,
        "skipped": [],
        "purpose": purpose,
        "resolution": None,
    }


def _resolution_metadata(identity, *, purpose, basis, status, requested,
                         cutoff, fallback, fallback_reason, skipped, labels):
    return {
        "contractVersion": CONTRACT_VERSION,
        "purpose": str(purpose),
        "selectionBasis": basis,
        "status": status,
        "requestedIssuedAt": requested.isoformat() if requested else None,
        "cutoff": cutoff.isoformat() if cutoff else None,
        "selectedIssuedAt": identity["issuedAt"],
        "selectedStoredIssued": identity["representativeStoredIssued"],
        "selectedStoredKeys": list(identity["storedKeys"]),
        "selectedBodySha256": identity["bodySha256"],
        "equivalentStoredKeys": list(identity.get("equivalentStoredKeys") or []),
        "fallback": bool(fallback),
        "fallbackReason": fallback_reason,
        "labels": list(dict.fromkeys(labels)),
        "resolvedByPublicationIdentity": bool(
            identity.get("resolvedByPublicationIdentity")),
        "rowPayloadTimestampConflictResolved": bool(
            identity.get("rowPayloadTimestampConflictResolved")),
        "durablePublicationIdentityResolved": bool(
            identity.get("durablePublicationIdentityResolved")),
        "skippedCandidates": [dict(item) for item in skipped],
        "neverSelectsLaterRevision": True,
    }


def _available_selection(identity, *, purpose, basis, requested, cutoff,
                         fallback=False, fallback_reason=None, skipped=(),
                         labels=()):
    labels = list(dict.fromkeys(
        list(identity.get("labels") or []) + list(labels)))
    skipped = [dict(item) for item in
               (list(identity.get("skippedRows") or ()) + list(skipped))]
    degraded = bool(
        fallback or skipped or len(identity.get("equivalentStoredKeys") or []) > 1
        or identity.get("resolvedByPublicationIdentity")
        or identity.get("rowPayloadTimestampConflictResolved")
        or identity.get("durablePublicationIdentityResolved"))
    if fallback:
        status = "fallback_older_valid"
    elif degraded:
        status = "available_degraded"
    else:
        status = "available"
    resolution = _resolution_metadata(
        identity, purpose=purpose, basis=basis, status=status,
        requested=requested, cutoff=cutoff, fallback=fallback,
        fallback_reason=fallback_reason, skipped=skipped, labels=labels)
    return {
        "contractVersion": CONTRACT_VERSION,
        "available": True,
        "snapshot": identity["payload"],
        "identity": identity,
        "issuedAt": identity["issuedAt"],
        "requestedIssuedAt": (requested.isoformat()
                              if requested is not None else None),
        "cutoff": cutoff.isoformat() if cutoff is not None else None,
        "selectionBasis": basis,
        "status": status,
        "reason": None,
        "code": None,
        "detail": None,
        "fallback": bool(fallback),
        "fallbackReason": fallback_reason,
        "degraded": degraded,
        "skipped": skipped,
        "labels": labels,
        "purpose": purpose,
        "resolution": resolution,
    }


def _unavailable_selection(*, kind, code, detail, requested, cutoff, purpose,
                           skipped=(), identity_status=None, later_exists=False):
    status = f"unavailable_{kind}"
    skipped = [dict(item) for item in skipped]
    resolution = {
        "contractVersion": CONTRACT_VERSION,
        "purpose": str(purpose),
        "selectionBasis": None,
        "status": status,
        "requestedIssuedAt": requested.isoformat() if requested else None,
        "cutoff": cutoff.isoformat() if cutoff else None,
        "selectedIssuedAt": None,
        "selectedStoredKeys": [],
        "selectedBodySha256": None,
        "fallback": False,
        "fallbackReason": None,
        "labels": [],
        "reason": code,
        "detail": detail,
        "skippedCandidates": skipped,
        "laterRevisionExists": bool(later_exists),
        "neverSelectsLaterRevision": True,
    }
    result = _empty_selection(as_of=cutoff, requested=requested, purpose=purpose)
    result.update({
        "status": status,
        "reason": code,
        "code": code,
        "detail": detail,
        "identityStatus": identity_status or kind,
        "skipped": skipped,
        "laterRevisionExists": bool(later_exists),
        "resolution": resolution,
    })
    return result


def _row_matches_request(row_summary, requested_iso):
    return (row_summary.get("rowIssuedCanonical") == requested_iso
            or row_summary.get("payloadIssuedCanonical") == requested_iso)


def select_snapshot(resolution, *, as_of=None, requested_issued_at=None,
                    allow_fallback=True, purpose="lookup"):
    """Select one canonical snapshot identity from a resolved row set.

    ``as_of`` (implicit latest/as-of selection) and ``requested_issued_at``
    (explicit exact-revision selection) are mutually exclusive.  Both use the
    same identity eligibility rules.  Explicit selection never falls back.
    """
    cutoff = normalize_instant(as_of, "asOf") if as_of is not None else None
    requested = (normalize_instant(requested_issued_at, "issuedAt")
                 if requested_issued_at is not None else None)
    if cutoff is not None and requested is not None:
        raise ValueError("select_snapshot cannot combine as_of and explicit request")
    identities = resolution.get("identities") or []
    groups = resolution.get("groups") or []
    invalid_rows = resolution.get("invalidRows") or []

    def visible(group):
        if cutoff is None:
            return True
        if group.get("instant") is None or group["instant"] > cutoff:
            return False
        # D12: availability is the first durable publication instant (or the
        # labelled legacy issued-time fallback), separately from issuedAt.
        availability = group.get("availability")
        if isinstance(availability, dict):
            try:
                ok, _reason = revision_store.snapshot_available_at(
                    availability, cutoff)
            except Exception:
                ok = True
            if not ok:
                return False
        return True

    def instant_visible(group):
        return cutoff is None or (
            group.get("instant") is not None and group["instant"] <= cutoff)

    if requested is not None:
        requested_iso = requested.isoformat()
        for identity in identities:
            if identity["instant"] == requested:
                return _available_selection(
                    identity, purpose=purpose, basis="explicit_request",
                    requested=requested, cutoff=None, skipped=())
        matching_groups = []
        for group in groups:
            if group["status"] == "eligible":
                continue
            row_match = any(_row_matches_request(row, requested_iso)
                            for row in group.get("rows") or ())
            if group["instant"] == requested or row_match:
                matching_groups.append(group)
        if matching_groups:
            group = sorted(
                matching_groups,
                key=lambda item: (0 if item["status"] == "conflict" else 1,
                                  item["instant"]))[0]
            kind = "conflict" if group["status"] == "conflict" else "ineligible"
            return _unavailable_selection(
                kind=kind, code=group["reason"] or SNAPSHOT_IDENTITY_CONFLICT,
                detail=(group.get("detail")
                        or f"snapshot identity at {group['issuedAt']} is "
                           f"{group['status']}"),
                requested=requested, cutoff=None, purpose=purpose,
                skipped=group.get("skippedRows") or (),
                identity_status=group["status"])
        invalid_matches = [
            row for row in invalid_rows
            if row.get("payloadIssuedCanonical") == requested_iso]
        if invalid_matches:
            return _unavailable_selection(
                kind="ineligible", code=SNAPSHOT_ISSUED_TIMESTAMP_INVALID,
                detail=(
                    "snapshot payload is issued at the requested instant but "
                    "its stored issued key is unparseable; the row is "
                    "ineligible rather than a different revision"),
                requested=requested, cutoff=None, purpose=purpose,
                skipped=invalid_matches, identity_status="ineligible")
        later = any(identity["instant"] > requested for identity in identities)
        later_bad = any(group["instant"] > requested for group in groups)
        return _unavailable_selection(
            kind="missing", code=SNAPSHOT_REVISION_NOT_FOUND,
            detail=(f"Requested forecast revision issued at {requested_iso} "
                    "is not saved; a later forecast is never substituted"),
            requested=requested, cutoff=None, purpose=purpose,
            skipped=(), identity_status="missing",
            later_exists=bool(later or later_bad))

    eligible = [identity for identity in identities if visible(identity)]
    bad_groups = [group for group in groups
                  if group["status"] != "eligible" and instant_visible(group)]
    if not eligible:
        unpublished = [
            identity for identity in identities
            if instant_visible(identity) and not visible(identity)]
        if unpublished and not bad_groups:
            newest_unpublished = max(
                unpublished,
                key=lambda item: (item["instant"], item["league"],
                                  item["roster"]))
            return _unavailable_selection(
                kind="not_published",
                code="SNAPSHOT_NOT_YET_PUBLISHED_AT_ORIGIN",
                detail=(
                    "No saved forecast for this league, roster and time that "
                    "was published by the requested asOf instant. Request a "
                    "refresh first."),
                requested=None, cutoff=cutoff, purpose=purpose,
                skipped=newest_unpublished.get("rows") or (),
                identity_status="not_published")
        if bad_groups:
            newest = max(
                bad_groups,
                key=lambda item: (item["instant"], item["league"],
                                  item["roster"]))
            kind = "conflict" if newest["status"] == "conflict" else "ineligible"
            return _unavailable_selection(
                kind=kind, code=newest["reason"] or SNAPSHOT_IDENTITY_CONFLICT,
                detail=(newest.get("detail")
                        or f"newest snapshot identity at {newest['issuedAt']} "
                           f"is {newest['status']}"),
                requested=None, cutoff=cutoff, purpose=purpose,
                skipped=newest.get("skippedRows") or (),
                identity_status=newest["status"])
        if invalid_rows:
            selection = _unavailable_selection(
                kind="ineligible", code=SNAPSHOT_ISSUED_TIMESTAMP_INVALID,
                detail=("retained snapshots have unparseable issued "
                        "timestamps and no eligible revision exists"),
                requested=None, cutoff=cutoff, purpose=purpose,
                skipped=invalid_rows, identity_status="ineligible")
            selection["resolution"]["labels"] = [_LABEL_INVALID_ROWS_SKIPPED]
            return selection
        return _unavailable_selection(
            kind="missing", code=SNAPSHOT_REVISION_NOT_FOUND,
            detail=("No saved forecast for this league, roster and time. "
                    "Request a refresh first."),
            requested=None, cutoff=cutoff, purpose=purpose,
            skipped=(), identity_status="missing")
    chosen = max(
        eligible,
        key=lambda identity: (
            identity["instant"], str(identity["roster"]),
            str(identity["league"]), identity["bodySha256"],
            identity["representativeStoredIssued"]))
    newer_bad = sorted(
        (group for group in bad_groups
         if group["instant"] > chosen["instant"]),
        key=lambda item: (item["instant"], item["league"], item["roster"]),
        reverse=True)
    same_instant_bad = [
        group for group in bad_groups
        if group["instant"] == chosen["instant"]]
    if newer_bad and not allow_fallback:
        newest = newer_bad[0]
        kind = "conflict" if newest["status"] == "conflict" else "ineligible"
        return _unavailable_selection(
            kind=kind, code=newest["reason"] or SNAPSHOT_IDENTITY_CONFLICT,
            detail=(newest.get("detail")
                    or f"newer snapshot identity at {newest['issuedAt']} "
                       f"is {newest['status']}"),
            requested=None, cutoff=cutoff, purpose=purpose,
            skipped=newest.get("skippedRows") or (),
            identity_status=newest["status"])
    fallback = bool(newer_bad)
    fallback_reason = None
    labels = []
    skipped = []
    if fallback:
        newest = newer_bad[0]
        fallback_reason = newest["reason"] or (
            SNAPSHOT_IDENTITY_CONFLICT if newest["status"] == "conflict"
            else SNAPSHOT_ISSUED_TIMESTAMP_INVALID)
        labels.append(_LABEL_FALLBACK)
    if same_instant_bad:
        labels.append(_LABEL_SAME_INSTANT_SKIPPED)
    for group in list(newer_bad) + list(same_instant_bad):
        skipped.extend(group.get("skippedRows") or ())
    older_bad = [group for group in bad_groups
                 if group["instant"] < chosen["instant"]]
    for group in older_bad:
        skipped.extend(group.get("skippedRows") or ())
    if invalid_rows:
        labels.append(_LABEL_INVALID_ROWS_SKIPPED)
    skipped.extend(invalid_rows)
    if cutoff is None:
        basis = "fallback_older_valid" if fallback else "implicit_latest"
    else:
        basis = "fallback_older_valid" if fallback else "implicit_as_of"
    return _available_selection(
        chosen, purpose=purpose, basis=basis, requested=None, cutoff=cutoff,
        fallback=fallback, fallback_reason=fallback_reason, skipped=skipped,
        labels=labels)


def lookup_snapshot(db, *, league=None, roster=None, as_of=None,
                    requested_issued_at=None, allow_fallback=True,
                    purpose="lookup"):
    """Convenience wrapper: resolve rows and select one identity."""
    resolution = resolve_snapshot_rows(
        db, league=league, roster=roster, _compact_lookup=True)
    selection = select_snapshot(
        resolution, as_of=as_of, requested_issued_at=requested_issued_at,
        allow_fallback=allow_fallback, purpose=purpose)
    if selection["available"]:
        identity = selection["identity"]
        for row in identity["rowRecords"]:
            if row["bodySha256"] is not None:
                row["payload"] = revision_store.unpack(row["bodyBytes"])
            if row["storedIssued"] == identity["representativeStoredIssued"]:
                identity["payload"] = row["payload"]
        selection["snapshot"] = identity["payload"]
    return selection


def selection_error(selection, *, league=None, roster=None, message=None):
    """Build a typed SnapshotIdentityError from an unavailable selection."""
    code = selection.get("code") or selection.get("reason") or (
        SNAPSHOT_IDENTITY_CONFLICT)
    kind = ("conflict" if selection.get("status") == "unavailable_conflict"
            else "ineligible")
    detail = selection.get("detail") or f"snapshot identity is {kind}"
    if message:
        detail = f"{message}; {detail}"
    return SnapshotIdentityError(
        detail, code=code, status=kind,
        details=selection.get("resolution") or {},
        issued_at=(selection.get("requestedIssuedAt")
                   or selection.get("issuedAt")),
        league=league, roster=roster)


def is_identity_reason(code):
    return code in IDENTITY_REASON_CODES
