"""Explicit SHA-256 checksum semantics for raw files and canonical JSON.

Two different digests are used across this repository and must never be
compared to each other:

``raw-file-sha256``
    SHA-256 over the exact bytes stored in a file.  This is the semantics of
    ``sha256sum``, ``SHA256SUMS`` lists and payload/export files such as
    ``.json``, ``.npz``, ``.pkl`` or ``.jsonl.gz``.  Whitespace, indentation and
    key order all change the digest.

``canonical-json-sha256``
    SHA-256 over the UTF-8 bytes of
    ``json.dumps(value, ensure_ascii=False, sort_keys=True,
    separators=(",", ":"))`` (the same rule as
    :func:`fantasy_projections.replay_origin.canonical_sha256`).  It is
    invariant to pretty-printing and key order and is used for frozen
    predeclaration/contract JSON sidecars (for example the Part I task 5
    predeclaration sidecar) and for self-hashing artifact manifests whose
    ``manifestSha256`` field is the canonical digest of the manifest excluding
    top-level ``manifestSha256``.

The module is a small standalone helper and CLI; it never writes to the files
or databases it inspects:

    python3 -m fantasy_projections.checksums raw FILE
    python3 -m fantasy_projections.checksums canonical FILE
    python3 -m fantasy_projections.checksums inspect FILE
    python3 -m fantasy_projections.checksums verify FILE --mode raw|canonical \
        --sidecar FILE.sha256
    python3 -m fantasy_projections.checksums verify FILE --mode canonical \
        --expected HEX

``verify`` exits 0 on a match, 1 on a mismatch (including a digest that only
matches the other semantics), and 2 on invalid input such as a missing file or
malformed sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from . import replay_origin

RAW_FILE_SEMANTICS = "raw-file-sha256"
CANONICAL_JSON_SEMANTICS = "canonical-json-sha256"
CANONICALIZATION_RULE = (
    "json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))"
    " encoded as UTF-8"
)
HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_HEX64_ANY_CASE = re.compile(r"^[0-9a-fA-F]{64}$")
_STREAM_CHUNK = 1024 * 1024


class ChecksumMismatchError(ValueError):
    """Raised when a computed digest does not match the pinned checksum."""

    def __init__(self, message, *, result=None):
        super().__init__(message)
        self.result = result


def _reject_json_constant(token):
    raise ValueError(f"non-standard JSON constant not allowed: {token}")


def strict_json_loads(text):
    """Parse JSON while rejecting NaN/Infinity constants."""
    return json.loads(text, parse_constant=_reject_json_constant)


def raw_file_sha256(path):
    """Return the SHA-256 over the exact bytes of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_STREAM_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value):
    """Return the canonical UTF-8 JSON encoding of a parsed JSON value."""
    # Reuse replay_origin.canonical_json so predeclaration/contract artifacts
    # and this helper can never drift to different canonicalization rules.
    return replay_origin.canonical_json(value).encode("utf-8")


def canonical_json_sha256(value):
    """Return the canonical-JSON SHA-256 of a parsed JSON value."""
    return replay_origin.canonical_sha256(value)


def _normalize_exclude_keys(exclude_top_level_keys):
    if exclude_top_level_keys is None:
        return ()
    if isinstance(exclude_top_level_keys, str):
        keys = (exclude_top_level_keys,)
    else:
        keys = tuple(exclude_top_level_keys)
    normalized = []
    for key in keys:
        text = str(key)
        if text and text not in normalized:
            normalized.append(text)
    return tuple(normalized)


def load_json_file(path, *, exclude_top_level_keys=()):
    """Load strict JSON from a file, optionally dropping top-level keys."""
    exclude = _normalize_exclude_keys(exclude_top_level_keys)
    with open(path, encoding="utf-8") as handle:
        value = strict_json_loads(handle.read())
    if exclude:
        if not isinstance(value, dict):
            raise ValueError(
                "exclude_top_level_keys requires a top-level JSON object")
        value = {key: item for key, item in value.items() if key not in exclude}
    return value


def canonical_file_sha256(path, *, exclude_top_level_keys=()):
    """Return the canonical-JSON SHA-256 of the parsed JSON file ``path``."""
    value = load_json_file(path, exclude_top_level_keys=exclude_top_level_keys)
    return canonical_json_sha256(value)


def inspect_file(path, *, exclude_top_level_keys=()):
    """Report both raw-byte and canonical-JSON digests for ``path``."""
    path = Path(path)
    exclude = _normalize_exclude_keys(exclude_top_level_keys)
    raw = raw_file_sha256(path)
    result = {
        "ok": True,
        "path": str(path),
        "bytes": path.stat().st_size,
        "rawFileSha256": raw,
        "semantics": {
            RAW_FILE_SEMANTICS: raw,
        },
        "excludeTopLevelKeys": list(exclude),
        "canonicalizationRule": CANONICALIZATION_RULE,
    }
    try:
        canonical = canonical_file_sha256(
            path, exclude_top_level_keys=exclude)
    except (ValueError, UnicodeDecodeError) as error:
        result["canonicalJsonSha256"] = None
        result["canonicalError"] = str(error)
        result["semantics"][CANONICAL_JSON_SEMANTICS] = None
    else:
        result["canonicalJsonSha256"] = canonical
        result["semantics"][CANONICAL_JSON_SEMANTICS] = canonical
    result["semanticsDiffer"] = bool(
        result.get("canonicalJsonSha256") is not None
        and result["canonicalJsonSha256"] != raw)
    return result


def _normalize_expected(expected):
    if not isinstance(expected, str):
        raise ValueError("expected checksum must be a hex string")
    text = expected.strip().lower()
    if not _HEX64_ANY_CASE.match(text):
        raise ValueError("expected checksum must be exactly 64 hex characters")
    return text


def parse_sidecar_text(text, *, source=None):
    """Parse a plain, sha256sum-line or JSON checksum sidecar.

    Supported forms:

    * ``<64 hex>`` (optionally followed by a newline) - frozen predeclaration
      sidecars such as Part I task 5 and Part II task 1/5;
    * ``<64 hex>  <filename>`` (sha256sum format, optional ``*`` binary marker);
    * a JSON object with a string ``sha256`` field (optional ``filename``).
    """
    if not isinstance(text, str):
        raise ValueError("sidecar text must be a string")
    stripped = text.strip()
    label = f" in {source}" if source else ""
    if not stripped:
        raise ValueError(f"empty checksum sidecar{label}")
    if stripped.startswith("{"):
        try:
            payload = strict_json_loads(stripped)
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"invalid JSON checksum sidecar{label}: {error}") from error
        if not isinstance(payload, dict) or not isinstance(
                payload.get("sha256"), str):
            raise ValueError(
                f"JSON checksum sidecar{label} must contain a string sha256 field")
        digest = _normalize_expected(payload["sha256"])
        filename = payload.get("filename") or payload.get("path")
        filename = str(filename) if filename else None
        return {"digest": digest, "format": "json", "filename": filename}
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(
            f"checksum sidecar{label} must contain exactly one digest line")
    line = lines[0]
    parts = line.split(None, 1)
    digest = _normalize_expected(parts[0])
    filename = None
    if len(parts) == 2:
        filename = parts[1].strip()
        if filename.startswith("*"):
            filename = filename[1:]
        filename = filename.strip() or None
    return {"digest": digest, "format": "sha256sum" if filename else "plain",
            "filename": filename}


def parse_sidecar_file(path):
    """Read and parse a checksum sidecar file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    parsed = parse_sidecar_text(text, source=str(path))
    parsed["sidecar"] = str(path)
    return parsed


def compute_digest(path, *, mode, exclude_top_level_keys=()):
    """Compute one named digest for ``path``."""
    if mode == "raw":
        return raw_file_sha256(path)
    if mode == "canonical":
        return canonical_file_sha256(
            path, exclude_top_level_keys=exclude_top_level_keys)
    raise ValueError("mode must be 'raw' or 'canonical'")


def verify_file_checksum(path, *, mode, expected=None, sidecar=None,
                         exclude_top_level_keys=()):
    """Compare a pinned checksum against ``path`` under explicit semantics.

    Exactly one of ``expected`` (a hex digest) or ``sidecar`` (a path) must be
    supplied.  The returned dictionary always reports both the requested
    digest and, when the file is valid JSON, the other semantics' digest so a
    raw-vs-canonical mix-up is diagnosed instead of silently accepted.
    """
    if mode not in {"raw", "canonical"}:
        raise ValueError("mode must be 'raw' or 'canonical'")
    if (expected is None) == (sidecar is None):
        raise ValueError("provide exactly one of expected or sidecar")
    path = Path(path)
    exclude = _normalize_exclude_keys(exclude_top_level_keys)
    sidecar_meta = None
    if sidecar is not None:
        sidecar_meta = parse_sidecar_file(sidecar)
        expected_digest = sidecar_meta["digest"]
    else:
        expected_digest = _normalize_expected(expected)
    semantics = (RAW_FILE_SEMANTICS if mode == "raw"
                 else CANONICAL_JSON_SEMANTICS)
    computed = compute_digest(
        path, mode=mode, exclude_top_level_keys=exclude)

    # Compute the other semantics when possible to flag wrong-semantics use.
    other_mode = "canonical" if mode == "raw" else "raw"
    other_digest = None
    other_error = None
    try:
        other_digest = compute_digest(
            path, mode=other_mode, exclude_top_level_keys=exclude)
    except (ValueError, UnicodeDecodeError) as error:
        other_error = str(error)

    ok = computed == expected_digest
    wrong_semantics_match = bool(
        not ok and other_digest is not None and other_digest == expected_digest)
    if ok:
        reason = "MATCH"
    elif wrong_semantics_match:
        reason = "MISMATCH_WRONG_SEMANTICS"
    else:
        reason = "MISMATCH"
    result = {
        "ok": ok,
        "mode": mode,
        "semantics": semantics,
        "canonicalizationRule": (
            CANONICALIZATION_RULE if mode == "canonical" else None),
        "path": str(path),
        "bytes": path.stat().st_size,
        "expected": expected_digest,
        "computed": computed,
        "reason": reason,
        "otherSemantics": {
            "mode": other_mode,
            "digest": other_digest,
            "error": other_error,
        },
        "wrongSemanticsMatch": wrong_semantics_match,
        "excludeTopLevelKeys": list(exclude),
    }
    if sidecar_meta is not None:
        sidecar_filename = sidecar_meta.get("filename")
        result["sidecar"] = str(sidecar)
        result["sidecarFormat"] = sidecar_meta["format"]
        result["sidecarFilename"] = sidecar_filename
        if sidecar_filename is not None:
            result["sidecarFilenameMatches"] = (
                Path(sidecar_filename).name == path.name)
    return result


def require_valid_checksum(path, *, mode, expected=None, sidecar=None,
                           exclude_top_level_keys=()):
    """Return the verification result or raise ``ChecksumMismatchError``."""
    result = verify_file_checksum(
        path, mode=mode, expected=expected, sidecar=sidecar,
        exclude_top_level_keys=exclude_top_level_keys)
    if result["ok"]:
        return result
    message = (
        f"{result['semantics']} mismatch for {result['path']}: "
        f"expected {result['expected']}, computed {result['computed']}")
    if result["wrongSemanticsMatch"]:
        suggestion = "canonical" if mode == "raw" else "raw"
        message += (
            f"; the expected digest matches the {result['otherSemantics']['mode']}"
            f" digest instead - verify with --mode {suggestion}")
    raise ChecksumMismatchError(message, result=result)


def _print_error(command, error):
    payload = {
        "ok": False,
        "command": command,
        "errorType": type(error).__name__,
        "error": str(error),
    }
    print(json.dumps(payload, indent=2, sort_keys=True), file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m fantasy_projections.checksums",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    raw_parser = sub.add_parser(
        "raw", help="Print the raw-file-bytes SHA-256 of a file")
    raw_parser.add_argument("path", type=Path)

    canonical_parser = sub.add_parser(
        "canonical", help="Print the canonical-JSON SHA-256 of a JSON file")
    canonical_parser.add_argument("path", type=Path)
    canonical_parser.add_argument(
        "--exclude-top-level-key", action="append", default=[],
        help="Top-level JSON key to omit before canonical hashing")

    inspect_parser = sub.add_parser(
        "inspect", help="Show raw-file and canonical-JSON SHA-256 together")
    inspect_parser.add_argument("path", type=Path)
    inspect_parser.add_argument(
        "--exclude-top-level-key", action="append", default=[],
        help="Top-level JSON key to omit before canonical hashing")

    verify_parser = sub.add_parser(
        "verify", help="Verify a raw or canonical checksum sidecar/digest")
    verify_parser.add_argument("path", type=Path)
    verify_parser.add_argument(
        "--mode", choices=("raw", "canonical"), required=True,
        help="Checksum semantics; required explicitly to prevent mix-ups")
    target = verify_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--expected", help="Expected 64-hex SHA-256 digest")
    target.add_argument("--sidecar", type=Path, help="Checksum sidecar file")
    verify_parser.add_argument(
        "--exclude-top-level-key", action="append", default=[],
        help="Top-level JSON key to omit before canonical hashing")

    args = parser.parse_args(argv)
    try:
        if args.command == "raw":
            path = args.path
            payload = {
                "ok": True,
                "command": "raw",
                "mode": "raw",
                "semantics": RAW_FILE_SEMANTICS,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": raw_file_sha256(path),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.command == "canonical":
            path = args.path
            exclude = _normalize_exclude_keys(args.exclude_top_level_key)
            value = load_json_file(path, exclude_top_level_keys=exclude)
            digest = canonical_json_sha256(value)
            payload = {
                "ok": True,
                "command": "canonical",
                "mode": "canonical",
                "semantics": CANONICAL_JSON_SEMANTICS,
                "canonicalizationRule": CANONICALIZATION_RULE,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "canonicalBytes": len(canonical_json_bytes(value)),
                "excludeTopLevelKeys": list(exclude),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.command == "inspect":
            payload = inspect_file(
                args.path,
                exclude_top_level_keys=args.exclude_top_level_key)
            payload["command"] = "inspect"
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.command == "verify":
            result = verify_file_checksum(
                args.path, mode=args.mode, expected=args.expected,
                sidecar=args.sidecar,
                exclude_top_level_keys=args.exclude_top_level_key)
            result["command"] = "verify"
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["ok"] else 1
        raise ValueError(f"unknown command: {args.command}")
    except Exception as error:  # CLI input/usage failure
        _print_error(args.command, error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
