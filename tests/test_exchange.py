"""Synthetic, offline density exchange examples and boundary checks."""

import hashlib
import json

import pytest

from polymermcp.domain import Problem
from polymermcp.exchange import read_result, request_bundle
from polymermcp.jobs import density_bundle

PROTOCOL = {
    "preset": "density_v1",
    "material_id": "synthetic",
    "protocol_id": "example",
    "seed": 5,
    "cores": 1,
    "ram_mib": 512,
    "wall_minutes": 10,
}


def test_offline_example():
    request = request_bundle(PROTOCOL)
    assert type(request) is bytes
    message = json.loads(request)
    assert message["format"] == "density_request_v1"
    assert message["protocol"] == PROTOCOL

    # The external producer echoes the full protocol (including seed) and request ID.
    samples = [1.0, 1.001] * 20
    response = json.dumps(
        {
            "format": "density_result_v1",
            "request_id": message["request_id"],
            "protocol": message["protocol"],
            "density_g_cm3": samples,
        }
    ).encode()
    result = read_result(request, response)
    assert result == density_bundle(PROTOCOL, samples) | {
        "request_id": message["request_id"],
        "result_id": result["result_id"],
        "evidence": "simulated",
        "provenance": "externally_supplied_trace",
    }
    assert result["stationarity"]["passed"] and "converged" not in result
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def _response(request):
    return json.loads(request) | {"format": "density_result_v1", "density_g_cm3": [1] * 20}


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def test_content_identity_and_failed_screen():
    request = request_bundle(PROTOCOL)
    assert request == request_bundle(dict(reversed(PROTOCOL.items())))
    body = {"format": "density_request_v1", "protocol": PROTOCOL}
    request_id = hashlib.sha256(_encode(body)).hexdigest()
    assert request == _encode(body | {"request_id": request_id})
    assert json.loads(request_bundle(PROTOCOL | {"seed": 6}))["request_id"] != request_id

    response = _response(request)
    result = read_result(request, _encode(response))
    assert result["result_id"] == hashlib.sha256(_encode(response)).hexdigest()
    assert read_result(b" " + request, json.dumps(response, indent=2).encode()) == result
    response["density_g_cm3"][-1] = 2
    changed = read_result(request, _encode(response))
    assert changed["result_id"] != result["result_id"]
    assert not changed["stationarity"]["passed"] and "converged" not in changed


@pytest.mark.parametrize(
    "change",
    [
        {"format": "other"},
        {"request_id": "0" * 64},
        {"protocol": PROTOCOL | {"seed": 6}},
        {"protocol": PROTOCOL | {"seed": 5.0}},
        {"protocol": PROTOCOL | {"cores": True}},
        {"protocol": PROTOCOL | {"ram_mib": 1024}},
        {"protocol": PROTOCOL | {"material_id": "other"}},
        {"protocol": PROTOCOL | {"protocol_id": "other"}},
        {"converged": True},
        {"stationarity": {"passed": True}},
    ],
)
def test_reject_mismatches_and_untrusted_claims(change):
    request = request_bundle(PROTOCOL)
    response = _response(request)
    with pytest.raises(Problem):
        read_result(request, _encode(response | change))
    with pytest.raises(Problem):
        read_result(_encode(json.loads(request) | change), _encode(response | change))


@pytest.mark.parametrize("protocol", [None, [], PROTOCOL | {"seed": 0}, PROTOCOL | {"extra": 1}])
def test_invalid_protocol(protocol):
    with pytest.raises(Problem) as error:
        request_bundle(protocol)
    assert error.value.detail["code"] == "invalid_protocol"


@pytest.mark.parametrize("sample", [b"NaN", b"Infinity", b"-Infinity", b"1e999", b"true", b"0"])
def test_invalid_samples(sample):
    request = request_bundle(PROTOCOL)
    response = _encode(_response(request)).replace(b"[1,", b"[" + sample + b",", 1)
    with pytest.raises(Problem):
        read_result(request, response)


def test_sample_limits():
    request = request_bundle(PROTOCOL)
    response = _response(request)
    for count in (19, 100_001):
        with pytest.raises(Problem) as error:
            read_result(request, _encode(response | {"density_g_cm3": [1] * count}))
        assert error.value.detail["code"] == "invalid_trace"
    maximum = response | {"density_g_cm3": [1e-6, 100] * 50_000}
    assert read_result(request, _encode(maximum))["density_g_cm3"] == maximum["density_g_cm3"]


def test_wire_boundaries():
    request = request_bundle(PROTOCOL)
    response = _encode(_response(request))
    for data, limit in [(request, 4096), (response, 4 * 1024 * 1024)]:
        for invalid in (
            data.decode(),
            bytearray(data),
            data.decode().encode("utf-16"),
            b"\xff",
            b"null",
            b"{}",
            b"[]",
            data + b"{}",
            b"[" * 2000 + b"]" * 2000,
            data.replace(b'"seed":5', b'"seed":6,"seed":5'),
            data.ljust(limit + 1),
        ):
            with pytest.raises(Problem):
                if data is request:
                    read_result(invalid, response)
                else:
                    read_result(request, invalid)
