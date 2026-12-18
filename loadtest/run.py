"""Async load test for the gateway against the deterministic fake provider.

Starts the gateway with uvicorn in a subprocess (a real HTTP server, one worker),
then drives it with httpx + asyncio at a fixed concurrency and reports throughput,
latency percentiles and *gateway overhead* (client-observed latency minus the time
the gateway spent waiting on the provider, reported in the
``x-gateway-provider-latency-ms`` response header).

Scenarios
  miss      unique prompts, cache cannot help: raw pipeline throughput/overhead
  hit       a small set of repeated prompts: exact-cache effect
  stream    SSE streaming: time-to-first-token and total time
  failover  healthy -> primary provider fails 100% -> healed: breaker + failover

Usage
  python -m loadtest.run                         # full benchmark (all scenarios)
  python -m loadtest.run --smoke --min-rps 50    # CI gate: short run, asserts
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

API_KEY = "dev-key-acme"  # dev key from config/api_keys.dev.json (admin, high rpm)
HEADERS = {"x-api-key": API_KEY}


@dataclass
class Sample:
    ok: bool
    status: int
    latency_ms: float
    provider_ms: float = 0.0
    server_ms: float = 0.0  # gateway-measured pipeline time (from the response body)
    provider: str = ""
    cache: str = ""
    ttft_ms: float = 0.0


@dataclass
class Result:
    name: str
    samples: list[Sample] = field(default_factory=list)
    wall_s: float = 0.0

    def pct(self, values: list[float], p: float) -> float:
        if not values:
            return 0.0
        values = sorted(values)
        k = min(len(values) - 1, max(0, round(p / 100 * (len(values) - 1))))
        return values[k]

    def summary(self) -> dict[str, Any]:
        ok = [s for s in self.samples if s.ok]
        lat = [s.latency_ms for s in ok]
        upstream = [s for s in ok if s.provider_ms > 0]  # non-streamed provider calls
        overhead = [max(0.0, s.latency_ms - s.provider_ms) for s in upstream]
        pipeline = [max(0.0, s.server_ms - s.provider_ms) for s in upstream]
        out: dict[str, Any] = {
            "scenario": self.name,
            "requests": len(self.samples),
            "errors": len(self.samples) - len(ok),
            "error_rate": round((len(self.samples) - len(ok)) / max(1, len(self.samples)), 4),
            "throughput_rps": round(len(self.samples) / self.wall_s, 1) if self.wall_s else 0.0,
            "p50_ms": round(self.pct(lat, 50), 2),
            "p95_ms": round(self.pct(lat, 95), 2),
            "p99_ms": round(self.pct(lat, 99), 2),
            "mean_ms": round(statistics.fmean(lat), 2) if lat else 0.0,
            "cache": dict(Counter(s.cache for s in ok)),
            "providers": dict(Counter(s.provider for s in ok)),
            "statuses": dict(Counter(s.status for s in self.samples)),
        }
        if overhead:
            out["overhead_p50_ms"] = round(self.pct(overhead, 50), 2)
            out["overhead_p95_ms"] = round(self.pct(overhead, 95), 2)
            out["overhead_p99_ms"] = round(self.pct(overhead, 99), 2)
            out["pipeline_overhead_p50_ms"] = round(self.pct(pipeline, 50), 3)
            out["pipeline_overhead_p95_ms"] = round(self.pct(pipeline, 95), 3)
        ttft = [s.ttft_ms for s in ok if s.ttft_ms]
        if ttft:
            out["ttft_p50_ms"] = round(self.pct(ttft, 50), 2)
            out["ttft_p95_ms"] = round(self.pct(ttft, 95), 2)
        return out


def payload(text: str, stream: bool = False, model: str = "fast") -> dict[str, Any]:
    return {"model": model, "max_tokens": 64, "stream": stream,
            "messages": [{"role": "user", "content": text}]}


async def one(client: httpx.AsyncClient, body: dict[str, Any], headers: dict[str, str]) -> Sample:
    t0 = time.perf_counter()
    try:
        if body.get("stream"):
            ttft = 0.0
            async with client.stream("POST", "/v1/messages", json=body, headers=headers) as resp:
                provider, cache = "", ""
                async for line in resp.aiter_lines():
                    if not ttft and line.startswith("event: content_block_delta"):
                        ttft = (time.perf_counter() - t0) * 1000
                    if line.startswith("data: ") and '"message_delta"' in line:
                        gw = json.loads(line[6:])["gateway"]
                        provider, cache = gw["provider"], gw["cache"]
                latency = (time.perf_counter() - t0) * 1000
                return Sample(resp.status_code == 200 and bool(provider), resp.status_code, latency,
                              provider=provider, cache=cache, ttft_ms=ttft)
        resp = await client.post("/v1/messages", json=body, headers=headers)
        latency = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            return Sample(False, resp.status_code, latency)
        return Sample(True, 200, latency,
                      provider_ms=float(resp.headers.get("x-gateway-provider-latency-ms", 0)),
                      server_ms=float(resp.json()["gateway"]["latency_ms"]),
                      provider=resp.headers.get("x-gateway-provider", ""),
                      cache=resp.headers.get("x-gateway-cache", ""))
    except httpx.HTTPError:
        return Sample(False, 0, (time.perf_counter() - t0) * 1000)


async def run_load(
    clients: list[httpx.AsyncClient], name: str, bodies: list[dict[str, Any]],
    headers: dict[str, str] | None = None,
) -> Result:
    result = Result(name)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for b in bodies:
        queue.put_nowait(b)
    hdrs = headers or HEADERS

    async def worker(client: httpx.AsyncClient) -> None:
        while True:
            try:
                b = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            result.samples.append(await one(client, b, hdrs))

    t0 = time.perf_counter()
    await asyncio.gather(*[worker(c) for c in clients])
    result.wall_s = time.perf_counter() - t0
    return result


async def run_for(
    clients: list[httpx.AsyncClient], name: str, seconds: float, headers: dict[str, str]
) -> Result:
    result = Result(name)
    deadline = time.perf_counter() + seconds

    async def worker(client: httpx.AsyncClient) -> None:
        while time.perf_counter() < deadline:
            result.samples.append(await one(client, payload(f"failover {uuid.uuid4().hex}"), headers))

    t0 = time.perf_counter()
    await asyncio.gather(*[worker(c) for c in clients])
    result.wall_s = time.perf_counter() - t0
    return result


def start_server(port: int, env_overrides: dict[str, str]) -> subprocess.Popen[bytes]:
    env = {
        **os.environ,
        "GW_ENV": "dev",
        "GW_PROVIDER_MODE": "fake",
        "GW_FAKE_LATENCY_MS": "50",
        "GW_FAKE_JITTER_MS": "10",
        "GW_FAKE_STREAM_CHUNK_MS": "0",
        "GW_BREAKER_COOLDOWN_S": "2",
        "GW_DEFAULT_DAILY_TOKEN_BUDGET": "0",
        "GW_DEFAULT_MONTHLY_USD_BUDGET": "0",
        **env_overrides,
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port),
         "--log-level", "warning", "--no-access-log"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("gateway did not start")


async def breaker_state(client: httpx.AsyncClient) -> dict[str, Any]:
    return (await client.get("/v1/admin/providers", headers=HEADERS)).json()


async def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    # One single-connection client per virtual user. A single shared httpx pool with
    # dozens of connections became the bottleneck (throughput *fell* as concurrency
    # rose, even for /healthz), which would have been measuring the load generator.
    clients = [
        httpx.AsyncClient(base_url=args.url, limits=httpx.Limits(max_connections=1), timeout=30)
        for _ in range(args.concurrency)
    ]
    admin = httpx.AsyncClient(base_url=args.url, timeout=30)
    results: dict[str, Any] = {}
    try:
        nocache = {**HEADERS, "Cache-Control": "no-store"}
        await run_load(clients, "warmup", [payload(f"w{i}") for i in range(500)], nocache)

        n = args.requests
        miss = await run_load(clients, "miss", [payload(f"unique {uuid.uuid4().hex}") for _ in range(n)],
                              nocache)
        results["miss"] = miss.summary()
        if args.smoke:
            return results

        prompts = [f"faq question number {i}" for i in range(20)]
        await run_load(clients[:10], "prime", [payload(p) for p in prompts])  # populate the cache
        hit = await run_load(clients, "hit", [payload(prompts[i % 20]) for i in range(n)])
        results["hit"] = hit.summary()

        stream = await run_load(clients, "stream",
                                [payload(f"stream {uuid.uuid4().hex}", stream=True) for _ in range(n // 2)],
                                nocache)
        results["stream"] = stream.summary()

        # Failover: healthy -> primary 100% failing -> healed
        phases: dict[str, Any] = {}
        phases["1_healthy"] = (await run_for(clients, "healthy", 3, nocache)).summary()
        await admin.post("/v1/admin/fake-providers/fake-primary", headers=HEADERS, json={"error_rate": 1.0})
        phases["2_primary_down"] = (await run_for(clients, "outage", 5, nocache)).summary()
        phases["2_primary_down"]["breaker_after"] = await breaker_state(admin)
        await admin.post("/v1/admin/fake-providers/fake-primary", headers=HEADERS, json={"error_rate": 0.0})
        await asyncio.sleep(2.5)  # breaker cooldown elapses -> half-open probe
        phases["3_recovered"] = (await run_for(clients, "recovered", 3, nocache)).summary()
        phases["3_recovered"]["breaker_after"] = await breaker_state(admin)
        results["failover"] = phases
        metrics = (await admin.get("/metrics")).text
        results["failover_metrics"] = [
            line for line in metrics.splitlines()
            if line.startswith(("gateway_circuit_transitions_total", "gateway_failovers_total",
                                "gateway_retries_total"))
        ]
    finally:
        for c in [*clients, admin]:
            await c.aclose()
    return results


def print_table(results: dict[str, Any]) -> None:
    rows = [(k, v) for k, v in results.items() if isinstance(v, dict) and "throughput_rps" in v]
    for name, phase in results.get("failover", {}).items():
        rows.append((f"failover/{name}", phase))
    print("\n| scenario | req | err | rps | p50 ms | p95 ms | p99 ms | overhead p50/p95 ms "
          "| pipeline p50/p95 ms | providers |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows:
        overhead = (f"{r['overhead_p50_ms']} / {r['overhead_p95_ms']}" if "overhead_p50_ms" in r else "-")
        pipeline = (f"{r['pipeline_overhead_p50_ms']} / {r['pipeline_overhead_p95_ms']}"
                    if "pipeline_overhead_p50_ms" in r else "-")
        print(f"| {name} | {r['requests']} | {r['errors']} | {r['throughput_rps']} | {r['p50_ms']} | "
              f"{r['p95_ms']} | {r['p99_ms']} | {overhead} | {pipeline} | {r['providers']} |")
    if "stream" in results:
        print(f"\nstream TTFT p50/p95: {results['stream'].get('ttft_p50_ms')} / "
              f"{results['stream'].get('ttft_p95_ms')} ms")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=3000)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--url", default=None, help="target an already-running gateway instead")
    parser.add_argument("--smoke", action="store_true", help="short run for CI")
    parser.add_argument("--min-rps", type=float, default=0.0)
    parser.add_argument("--max-error-rate", type=float, default=0.0)
    parser.add_argument("--out", default=None, help="write JSON results here")
    parser.add_argument("--provider-latency-ms", type=float, default=50.0)
    args = parser.parse_args()

    proc = None
    if args.url is None:
        proc = start_server(args.port, {"GW_FAKE_LATENCY_MS": str(args.provider_latency_ms),
                                        "GW_FAKE_JITTER_MS": str(args.provider_latency_ms / 5)})
        args.url = f"http://127.0.0.1:{args.port}"
    try:
        results = asyncio.run(benchmark(args))
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=10)

    results["environment"] = {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "processor": platform.processor(),
        "concurrency": args.concurrency, "requests_per_scenario": args.requests,
        "fake_provider_latency_ms": f"{args.provider_latency_ms} +/- {args.provider_latency_ms / 5}",
        "gateway_workers": 1,
    }
    print_table(results)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nresults written to {args.out}")

    miss = results["miss"]
    failures = []
    if miss["throughput_rps"] < args.min_rps:
        failures.append(f"throughput {miss['throughput_rps']} < {args.min_rps} rps")
    if miss["error_rate"] > args.max_error_rate:
        failures.append(f"error rate {miss['error_rate']} > {args.max_error_rate}")
    if failures:
        print("LOAD TEST FAILED: " + "; ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
