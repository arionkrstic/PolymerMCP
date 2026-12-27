"""Sample combined resident memory during an isolated offline demonstration."""

import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import psutil


def measure():
    arch = platform.machine()
    chip = platform.processor()
    if sys.platform == "darwin":
        if os.environ.get("GITHUB_ACTIONS") and arch != "arm64":
            raise RuntimeError("The macOS gate requires a native arm64 interpreter")
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    peak = 0
    with tempfile.TemporaryDirectory(prefix="polymer μ ") as cwd, tempfile.TemporaryFile() as log:
        start = time.monotonic()
        with subprocess.Popen(
            [sys.executable, "-I", "-m", "polymermcp", "demo", "--offline", "--json"],
            cwd=cwd,
            stdout=log,
            stdin=subprocess.DEVNULL,
        ) as demo:
            parent = psutil.Process(demo.pid)
            try:
                while demo.poll() is None:
                    try:
                        rss = sum(
                            p.memory_info().rss for p in [parent, *parent.children(recursive=True)]
                        )
                        peak = max(peak, rss)
                    except psutil.NoSuchProcess:
                        pass
                    if time.monotonic() - start > 180:
                        raise TimeoutError("The offline workflow timed out")
                    time.sleep(0.02)
            finally:
                if demo.poll() is None:
                    demo.kill()
            if demo.wait():
                raise RuntimeError("The demo failed")
        log.seek(0)
        data = json.load(log)
        if data["matched"] is not True or data["evidence"] != "synthetic" or not peak:
            raise RuntimeError("Missing replay evidence or memory sample")
        print(
            json.dumps(
                {
                    "os": platform.system(),
                    "arch": arch,
                    "chip": chip,
                    "memory_bytes": psutil.virtual_memory().total,
                    "sampled_peak_rss_bytes": peak,
                    "seconds": time.monotonic() - start,
                }
            )
        )
        if peak > 8 * 1024**3:
            raise RuntimeError("The demo exceeded 8 GiB sampled RSS")


if __name__ == "__main__":
    measure()
