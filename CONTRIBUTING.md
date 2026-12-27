# Contributing

Use Git, uv and native Python 3.12. From a separate checkout:

```sh
uv sync --locked --python 3.12
uv run --locked ruff check
uv run --locked mypy src
uv run --locked pytest -q -ra
uv build --no-build-isolation
uv run --locked twine check --strict dist/*
```

Start with a failing regression test. Verify the failure, make the smallest fix, then rerun the checks above. For numerical changes, cite an independent oracle, report tolerances and test degenerate inputs. Distinguish synthetic, numerical, experimental and prospective evidence. Never submit lab data, credentials, personal paths or proprietary structures. Describe data rights and license changes explicitly. Do not change generated schemas without updating the source registry, migration notes and snapshot tests. See [distribution checks](docs/distribution.md).
