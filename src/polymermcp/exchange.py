"""Offline UTF-8 JSON exchange for externally supplied simulated density traces.

Content IDs are SHA-256 hex digests of compact, key-sorted JSON: the request
before adding request_id, and the complete result message. They bind content,
not the identity of the producer or the validity of the simulation.
"""

import hashlib
import json
from math import isfinite

from .domain import Problem
from .jobs import density_bundle, validate_density_protocol

_REQUEST_BYTES = 4096
_RESULT_BYTES = 4 * 1024 * 1024


def _encode(message: dict) -> bytes:
    return json.dumps(message, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _finite(token: str) -> float:
    value = float(token)
    if not isfinite(value):
        raise ValueError
    return value


def _decode(data: bytes, limit: int) -> dict:
    if type(data) is not bytes or len(data) > limit:
        raise Problem("invalid_exchange", f"Expected at most {limit} bytes of UTF-8 JSON")
    try:
        obj = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_finite,
            parse_float=_finite,
        )
        if type(obj) is dict:
            return obj
    except (ValueError, RecursionError):
        pass
    raise Problem("invalid_json", "Expected a finite JSON object with unique keys")


def _request(protocol: object) -> dict:
    # Bound the Python input too, before validating the seven-field density_v1 record.
    if type(protocol) is not dict or len(protocol) > 7:
        raise Problem("invalid_protocol", "Expected a bounded density_v1 protocol")
    body = {"format": "density_request_v1", "protocol": validate_density_protocol(protocol)}
    return body | {"request_id": hashlib.sha256(_encode(body)).hexdigest()}


def request_bundle(protocol: dict) -> bytes:
    """Encode a validated density_v1 protocol and its deterministic request ID."""
    return _encode(_request(protocol))


def read_result(request: bytes, response: bytes) -> dict:
    """Read a density_result_v1 echoing request_id and protocol (including seed).

    The only other field is density_g_cm3, an evenly spaced production trace.
    Recompute the stationarity screen locally; it never establishes convergence.
    """
    message = _decode(request, _REQUEST_BYTES)
    if message != _request(message.get("protocol")):
        raise Problem("invalid_request", "Request does not match its density protocol")

    result = _decode(response, _RESULT_BYTES)
    if (
        result.keys() != {"format", "request_id", "protocol", "density_g_cm3"}
        or result["format"] != "density_result_v1"
        or result["request_id"] != message["request_id"]
        or result["protocol"] != message["protocol"]
    ):
        raise Problem("invalid_result", "Expected a matching density_result_v1 trace")

    # Validate the echo itself: JSON true and 1.0 compare equal to Python 1.
    bundle = density_bundle(result["protocol"], result["density_g_cm3"])
    return bundle | {
        "request_id": message["request_id"],
        "result_id": hashlib.sha256(_encode(result)).hexdigest(),
        "evidence": "simulated",
        "provenance": "externally_supplied_trace",
    }
