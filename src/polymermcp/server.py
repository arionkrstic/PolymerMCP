"""Project-scoped MCP tools and artifact reads over stdio only."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import anyio
from jsonschema import Draft202012Validator
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl, TypeAdapter, ValidationError

from . import __version__
from .domain import Identifier, Pair, Problem
from .ingestion import MAX_BYTES

_ARTIFACT_PREFIX = "polymer://artifacts/"
_ID = TypeAdapter(Identifier).json_schema()
_ID_PATTERN = re.compile(_ID["pattern"])


def _object(**fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def _array(item: dict, maximum: int, minimum: int = 1) -> dict:
    return {"type": "array", "items": item, "minItems": minimum, "maxItems": maximum}


def _choice(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


def _integer(maximum: int) -> dict:
    return {"type": "integer", "minimum": 1, "maximum": maximum}


def _iupac_schemas() -> tuple[dict, dict]:
    ratio = {"type": "number", "minimum": 0.01, "maximum": 100}
    weighting = _choice("uniform", "inverse_variance")
    fraction = {"type": "number", "minimum": 0, "maximum": 1}
    positive = {"type": "number", "exclusiveMinimum": 0}
    observation: dict[str, dict] = {
        "f0": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        # Float multipleOf rejects some exact decimal grid points. The adapter checks the grid.
        "X": {
            "type": "number",
            "minimum": 0.001,
            "maximum": 0.95,
            "description": "Total molar conversion, in exact increments of 0.001.",
        },
        "F": fraction,
        "dF": {"type": ["number", "null"], "exclusiveMinimum": 0},
    }
    row = _object(**observation) | {"required": ["f0", "X", "F"]}
    # Reject oversized batches before walking every item in the validator.
    rows = {"type": "array", "minItems": 1, "maxItems": 40, "items": row}
    payload = _object(r1=ratio, r2=ratio, weighting=weighting, rows=rows)
    weighted_row = {"required": ["dF"], "properties": {"dF": positive}}
    payload["if"] = {"properties": {"weighting": {"const": "inverse_variance"}}}
    payload["then"] = {"properties": {"rows": {"items": weighted_row}}}

    text = {"type": "string", "minLength": 1, "maxLength": 1024}
    number = {"type": "number"}
    nonnegative = {"type": "number", "minimum": 0}
    flag = {"type": "boolean"}
    prediction = {**observation, "native_F": fraction}
    difference = _object(
        **prediction,
        index={"type": "integer", "minimum": 0, "maximum": 39},
        reference_F=fraction,
        fraction_diff=number,
        abs_fraction_diff=fraction,
        agrees_fraction=flag,
    )
    comparison = _object(
        step=positive,
        reference_sse=nonnegative,
        native_sse=nonnegative,
        sse_diff=number,
        sse_abs_diff=nonnegative,
        sse_rel_diff={"type": ["number", "null"], "minimum": 0},
        sse_tolerance=positive,
        max_abs_fraction_diff=fraction,
        agrees_fraction=flag,
        agrees_sse=flag,
        rows=_array(difference, 40),
    )
    result = _object(
        reference=_object(
            name=text, license=text, url=text, sha256=text, lines=text, changes=_array(text, 50)
        ),
        evidence=_choice("numerical_comparison"),
        note=text,
        native_solver=_object(
            method=text, rtol=positive, max_iter=_integer(1_000_000), balance_tol=positive
        ),
        r1=ratio,
        r2=ratio,
        weighting=weighting,
        tolerances=_object(fraction_abs=positive, sse_abs_floor=positive, sse_rel=positive),
        rows=_array(_object(**prediction), 40),
        native_sse=nonnegative,
        comparisons=_object(**{"0.001": comparison, "0.00001": comparison}),
    )
    return _object(name=_choice("iupac"), payload=payload), result


def schemas() -> list[dict]:
    """Build the starter-format registry without reading a checkout or importing the service."""
    identifier = _ID.copy()
    text = {"type": "string", "minLength": 1, "maxLength": 1024}
    fraction = {"type": "number", "minimum": 0, "maximum": 1}
    conversion = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
    positive = {"type": "number", "exclusiveMinimum": 0}
    ratio = {"type": "number", "minimum": 0}
    pair = _object(m1_id=identifier, m2_id=identifier)
    job = _object(job_id=identifier)
    state = _choice("queued", "running", "succeeded", "failed", "cancelled")
    status = _object(job_id=identifier, state=state)
    artifacts = _array(identifier, 200, 0)
    read_only = {"annotations": {"readOnlyHint": True, "openWorldHint": False}}
    engine_input, engine_result = _iupac_schemas()
    builtin = _object(
        name=_choice("iupac"),
        task=text,
        scope=text,
        builtin={"type": "boolean", "const": True},
        available={"type": "boolean"},
        status=_choice("ready", "adapter_missing"),
        status_note=text,
        verified={"type": "boolean", "const": False},
    )

    def tool(name: str, description: str, inputs: dict, result: dict | None = None) -> dict:
        return {
            "name": "poly_" + name,
            "description": description,
            "inputSchema": inputs,
            "outputSchema": _object(
                run_id=identifier, warnings=_array(text, 50, 0), result=result or {"type": "object"}
            ),
        }

    return [
        tool(
            "register",
            "Register ordered linear repeat units. Fractions describe incorporated units.",
            _object(
                request_id=identifier,
                architecture=_choice("linear_homo", "linear_statistical"),
                units=_array(_object(psmiles=text, mole_fraction=fraction), 2),
                stereo=_choice("specified", "unknown", "atactic"),
            ),
            _object(material_id=identifier, normalized_units=_array(text, 2)),
        ),
        tool(
            "ingest",
            "Validate a staged CSV and register a new immutable table revision.",
            _object(
                request_id=identifier,
                artifact_id=identifier,
                format=_choice("iupac_v1", "sec_v1", "dsc_v1", "campaign_v1"),
                manifest_id=identifier,
            ),
            _object(table_id=identifier, accepted=_integer(1_000_000)),
        ),
        tool(
            "instant",
            "Compute terminal model instantaneous M1 mole fraction.",
            _object(f1=fraction, r1=ratio, r2=ratio),
            _object(F1=fraction),
        ),
        tool(
            "balance",
            "Check M1 mole balance using cumulative F and an absolute half-width per input.",
            _object(f0=fraction, X=conversion, f1=fraction, F=fraction, tolerance=fraction),
            _object(
                residual={"type": "number"},
                minimum_gap=fraction,
                compatible={"type": "boolean"},
                tolerance=fraction,
            ),
        ),
        tool(
            "target",
            "Find the initial feed for a target cumulative M1 fraction in a closed binary batch.",
            _object(target=conversion, X=conversion, r1=positive, r2=positive),
            _object(
                f0=fraction,
                X=conversion,
                f1=fraction,
                F1=fraction,
                F1_cumulative=fraction,
                target=conversion,
            ),
        ),
        tool(
            "sequences",
            "Estimate ordered dyads, triads and mean run lengths at a fixed current feed.",
            _object(f1=conversion, r1=ratio, r2=ratio),
            _object(
                F1=fraction,
                transition=_array(_array(fraction, 2, 2), 2, 2),
                dyads=_object(**{k: fraction for k in ("11", "12", "21", "22")}),
                triads=_object(**{a + b + c: fraction for a in "12" for b in "12" for c in "12"}),
                mean_run=_array(positive, 2, 2),
            ),
        ),
        tool(
            "moments",
            "Calculate molar mass averages (g/mol) from integrated relative mass per bin, not heights.",
            _object(molar_mass=_array(positive, 10000), mass=_array(ratio, 10000)),
            _object(Mn=positive, Mw=positive, Mz=positive, dispersity=positive),
        ),
        tool(
            "timecourse",
            "Interpolate time in minutes within strictly increasing conversion measurements.",
            _object(
                minutes=_array(ratio, 10000, 2),
                conversion=_array(fraction, 10000, 2),
                target=fraction,
            ),
            _object(
                minutes=ratio, lower_minutes=ratio, upper_minutes=ratio, exact={"type": "boolean"}
            ),
        ),
        tool(
            "drift",
            "Integrate a closed binary batch versus total molar conversion.",
            _object(pair=pair, f10=fraction, r1=ratio, r2=ratio, X=_array(conversion, 200)),
            _object(
                points=_array(
                    _object(X=fraction, f1=fraction, F1=fraction, F1_cumulative=fraction), 200
                )
            ),
        ),
        tool(
            "fit",
            "Fit cumulative composition with grouped uncertainty analysis.",
            _object(
                request_id=identifier,
                pair=pair,
                table_id=identifier,
                weighting=_choice("uniform", "inverse_variance"),
                bootstrap=_integer(5000),
                seed=_integer(2147483647),
            ),
            status,
        ),
        tool(
            "job",
            "Inspect durable job state and available artifacts.",
            job,
            _object(
                job_id=identifier, state=state, artifacts=artifacts, messages=_array(text, 200, 0)
            ),
        ),
        tool(
            "cancel",
            "Request cooperative cancellation. Poll for terminal state.",
            _object(request_id=identifier, job_id=identifier),
            status,
        ),
        tool(
            "provenance",
            "Resolve the manifest and upstream evidence for one run.",
            _object(run_id=identifier),
            _object(manifest_id=identifier, parents=artifacts, artifacts=artifacts),
        ),
        tool(
            "history",
            "Find recent table and fit identifiers. Job state describes execution, not fit quality.",
            {
                **_object(
                    limit=_integer(100),
                    offset={"type": "integer", "minimum": 0, "maximum": 2147483647},
                ),
                "required": [],
            },
        ),
        tool(
            "describe",
            "Inspect table coverage, evidence and uncertainty declaration.",
            _object(table_id=identifier),
        ),
        tool("capabilities", "Inspect capabilities of the current environment.", _object()),
        tool(
            "stage",
            "Stage inline CSV (up to 4 MiB UTF-8) with evidence and standard-uncertainty metadata.",
            _object(
                request_id=identifier,
                csv={"type": "string", "minLength": 1, "maxLength": MAX_BYTES},
                evidence=_choice("measured", "synthetic", "simulated"),
                standard={"type": "boolean"},
            ),
            _object(artifact_id=identifier, manifest_id=identifier)
            | {"additionalProperties": True},
        ),
        tool("result", "Read a job result.", job),
        tool(
            "predict",
            "Predict a held-out feed and both polymer compositions.",
            _object(job_id=identifier, f0=fraction, X=conversion),
        ),
        tool(
            "lookup",
            "List matching observation tables. The material filter uses sample IDs.",
            {
                **_object(
                    evidence=_choice("measured", "simulated", "synthetic"),
                    limit=_integer(100),
                    material_id=identifier,
                    endpoint=identifier,
                    conditions=text,
                    offset={"type": "integer", "minimum": 0},
                ),
                "required": ["evidence", "limit"],
            },
        ),
        tool(
            "append",
            "Import a complete extended CSV and preserve the previous table.",
            _object(
                request_id=identifier,
                previous=identifier,
                manifest_id=identifier,
                artifact_id=identifier,
                format=_choice("iupac_v1", "sec_v1", "dsc_v1", "campaign_v1"),
            ),
        ),
        tool(
            "information",
            "Rank approved points using all accepted draws. Limit: 1,000,000 row and candidate evaluations.",
            _object(
                job_id=identifier,
                grid=_array(
                    _object(
                        f0=fraction, X=conversion, dF={"type": "number", "exclusiveMinimum": 0}
                    ),
                    200,
                ),
            ),
        ),
        tool(
            "export",
            "Export a job to the project.",
            _object(request_id=identifier, job_id=identifier),
        ),
        tool("replay", "Replay a job from its recorded inputs.", job),
        tool("artifact", "Read a bounded project artifact by ID.", _object(artifact_id=identifier)),
        tool(
            "engines",
            "List built-in MCP engines without running them. Availability is not verification.",
            _object(),
            _object(
                engines=_object(iupac=builtin),
                verification_note=text,
                project_required={"type": "boolean", "const": False},
            ),
        )
        | read_only,
        tool(
            "engine",
            "Compare cumulative M1 mole fractions against IUPAC V15 at fixed ratios, not a fit. "
            "Supply initial feed f0, conversion X, cumulative F and positive standard uncertainty "
            "dF for inverse_variance. No project records are created.",
            engine_input,
            engine_result,
        )
        | read_only,
    ]


def _engine_catalog() -> dict:
    from . import engines

    # Inspect only the built-in spec, not optional distributions or other registry entries.
    entry = engines._inspect_spec(engines._spec("iupac"))
    fields = ("name", "task", "scope", "builtin", "available", "status", "status_note", "verified")
    return {
        "engines": {"iupac": {key: entry[key] for key in fields}},
        "verification_note": "Adapter discovery does not verify a calculation.",
        "project_required": False,
    }


def _bounded(text: str, message: str = "Content exceeds 4 MiB") -> str:
    if len(text) > MAX_BYTES or len(text.encode("utf-8")) > MAX_BYTES:
        raise Problem("too_large", message)
    return text


def _error(problem: Problem) -> types.CallToolResult:
    text = json.dumps({"error": problem.detail}, allow_nan=False)
    return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=text)])


async def _run_sync[T](func: Callable[..., T], *args: object) -> T:
    try:
        return await anyio.to_thread.run_sync(func, *args)
    finally:
        # The worker is shielded. If MCP already acknowledged cancellation, don't
        # send a second reply when the worker returns or raises a service error.
        await anyio.lowlevel.checkpoint_if_cancelled()


def _server(project: Path) -> Server:
    app = Server("polymermcp", version=__version__)
    registry = {spec["name"]: types.Tool(**spec) for spec in schemas()}

    @app.list_tools()
    async def list_tools() -> list[types.Tool]:
        return list(registry.values())

    def validate_arguments(schema: dict, arguments: dict) -> None:
        error = next(Draft202012Validator(schema).iter_errors(arguments), None)
        if error is None:
            return

        # Validator messages can include raw CSV and unknown keys. Only follow declared fields.
        path = ""
        for part in error.path:
            if isinstance(part, int) and "items" in schema:
                schema = schema["items"]
                path += f"[{part}]"
            elif part in schema.get("properties", {}):
                schema = schema["properties"][part]
                path = f"{path}.{part}" if path else part
            else:
                raise Problem("validation", "Arguments do not match the tool schema")

        if error.validator == "required":
            # A conditional schema can require additional fields (e.g. weighted rows).
            missing = next(key for key in error.validator_value if key not in error.instance)
            path = f"{path}.{missing}" if path else missing
            message = "This field is required"
        elif error.validator == "additionalProperties":
            message = "Remove unrecognized fields"
        elif "enum" in schema:
            message = "Choose one of: " + ", ".join(schema["enum"])
        elif schema["type"] == ["number", "null"]:
            message = "Use a positive number; only uniform weighting permits null"
        elif schema["type"] in ("integer", "number"):
            message = "Use an integer" if schema["type"] == "integer" else "Use a number"
            if "maximum" in schema:
                message += f" from {schema['minimum']} to {schema['maximum']} (inclusive)"
            elif "minimum" in schema:
                message += f" greater than or equal to {schema['minimum']}"
            elif "exclusiveMinimum" in schema:
                message += f" greater than {schema['exclusiveMinimum']}"
                if "exclusiveMaximum" in schema:
                    message += f" and less than {schema['exclusiveMaximum']}"
        elif error.validator in ("minItems", "maxItems"):
            message = f"Provide {schema['minItems']} to {schema['maxItems']} items"
        elif error.validator in ("minLength", "maxLength"):
            message = f"Use {schema['minLength']} to {schema['maxLength']} characters"
        elif error.validator == "pattern":
            message = "Invalid identifier"
        else:
            message = f"Use a value of type {schema['type']}"
        raise Problem("validation", message, [path] if path else [])

    @app.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        try:
            tool = registry.get(name)
            if tool is None:
                raise Problem("unknown_tool", "Tool is not available")
            validate_arguments(tool.inputSchema, arguments)
            for field, value in arguments.items():
                spec = tool.inputSchema["properties"][field]
                # Python's `$` also matches before a trailing newline.
                if spec == _ID and not _ID_PATTERN.fullmatch(value):
                    raise Problem("validation", "Invalid identifier", [field])
                # JSON Schema accepts 1.0 as an integer; the store and fit require int.
                if spec["type"] == "integer":
                    arguments[field] = int(value)
            if "pair" in arguments:
                try:
                    Pair.model_validate(arguments["pair"])
                except ValidationError:
                    raise Problem("validation", "Use two distinct monomer IDs", ["pair"]) from None
            if name == "poly_stage":
                _bounded(arguments["csv"])
            if name in ("poly_engines", "poly_engine"):
                if name == "poly_engines":
                    result = await _run_sync(_engine_catalog)
                else:
                    from . import engines

                    # Never dispatch a client-supplied module or a newly registered adapter.
                    result = await _run_sync(engines.run, "iupac", arguments["payload"])
                envelope = {"run_id": uuid4().hex, "warnings": [], "result": result}
            else:
                from .service import call

                envelope = await _run_sync(call, project, name, arguments)
            if not Draft202012Validator(tool.outputSchema).is_valid(envelope):
                raise Problem("internal", "Service response does not match the tool schema")
            text = json.dumps(envelope, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if name == "poly_artifact":
                _bounded(text)
            elif name == "poly_result":
                _bounded(text, "Result exceeds 4 MiB; use the local polymermcp result command")
            return types.CallToolResult(
                structuredContent=envelope, content=[types.TextContent(type="text", text=text)]
            )
        except Problem as exc:
            return _error(exc)
        except Exception:  # noqa: BLE001 - never expose service exceptions over MCP
            return _error(Problem("internal", "Tool failed"))

    @app.list_resources()
    async def list_resources() -> list[types.Resource]:
        return []

    @app.list_resource_templates()
    async def list_templates() -> list[types.ResourceTemplate]:
        return [
            types.ResourceTemplate(
                name="artifact",
                uriTemplate=_ARTIFACT_PREFIX + "{artifact_id}",
                mimeType="text/plain",
            )
        ]

    @app.read_resource()
    async def read_resource(uri: AnyUrl) -> list[ReadResourceContents]:
        url = str(uri)
        artifact_id = url.removeprefix(_ARTIFACT_PREFIX)
        if not url.startswith(_ARTIFACT_PREFIX) or not _ID_PATTERN.fullmatch(artifact_id):
            raise McpError(
                types.ErrorData(code=types.INVALID_PARAMS, message="Invalid artifact URI")
            )
        try:
            from .service import resource

            text = await _run_sync(resource, project, artifact_id)
            return [ReadResourceContents(content=_bounded(text), mime_type="text/plain")]
        except Problem as exc:
            code = -32002 if exc.detail["code"] == "not_found" else types.INVALID_PARAMS
            raise McpError(types.ErrorData(code=code, message=str(exc), data=exc.detail)) from None
        except Exception:  # noqa: BLE001 - suppress potentially sensitive details
            raise McpError(
                types.ErrorData(code=types.INTERNAL_ERROR, message="Artifact read failed")
            ) from None

    return app


async def _run(project: Path) -> None:
    app = _server(project)
    async with stdio_server() as (reader, writer):
        await app.run(reader, writer, app.create_initialization_options())


def serve(project: Path) -> None:
    """Serve the operator-selected project until the stdio client disconnects."""
    anyio.run(_run, project)
