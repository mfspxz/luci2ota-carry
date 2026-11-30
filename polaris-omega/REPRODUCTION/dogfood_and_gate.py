#!/usr/bin/env python3
"""Operation Polaris Ω — Automated Dogfooding Loop & Performance Regression Gate (§8 & §10).

Executes automatically without discretionary LLM intervention:
1. Boots a fresh `luci2ota` node using the release binary (`target/release/luci2ota`).
2. Ingests canonical engineering records (`AUDIT-RECONCILIATION.jsonl`,
   `PRIOR-ART-REGISTER.jsonl`, `REQUIREMENTS.jsonl`) into E2EE CAS + blind-indexed SQLite.
3. Queries the blind index (`luci2ota search`), executes `AdaptiveGraphRuntime` over the
   resulting entity co-occurrence graph (`luci2ota graph --seal`), and runs `luci2ota babel-audit`.
4. Cross-checks `luci2ota verify` against INDEPENDENT external oracles:
   - External line count of `receipts.jsonl`
   - External raw disk scan proving 0 bytes of plaintext canary leakage
   - External Git `HEAD` commit & object `git fsck` check.
5. Enforces the Automated Performance Regression Gate against `spec0005-bench` and
   `graphbolt-head-to-head.json`. Any regression exits non-zero.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OMEGA = ROOT / "polaris-omega"
BIN = ROOT / "target/release/luci2ota"


def run(cmd, cwd=ROOT):
    return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT)


def enforce_perf_gate(live_bench: bool = True):
    if live_bench:
        bench_bin = ROOT / "target/release/spec0005-bench"
        if not bench_bin.exists():
            run(["cargo", "build", "--release", "-p", "graphapp", "--bin", "spec0005-bench"])
        bench_log = run([str(bench_bin)])
    else:
        bench_log = (OMEGA / "RAW/spec0005-bench-multitrial-round3.log").read_text()
    gb_json = json.loads((OMEGA / "RAW/graphbolt-head-to-head.json").read_text())

    gates = []
    m_warm = re.search(r"warm switch \(handle\):\s+p50=\s*([0-9.]+)\s*ns", bench_log)
    warm_ns = float(m_warm.group(1))
    gates.append(("focal_warm_switch_p50_ns <= 250", warm_ns, 250.0, warm_ns <= 250.0))

    m_pcg = re.search(r"alpha=0\.15.*?ActiveSet-PCG:\s*p50=\s*([0-9.]+)\s*us", bench_log)
    pcg_us = float(m_pcg.group(1))
    gates.append(("activeset_pcg_p50_us <= 1500 (no REG-PCG-253X)", pcg_us, 1500.0, pcg_us <= 1500.0))

    m_acl = re.search(r"alpha=0\.15\s+eps=1e-4\s*\|\s*ACL:\s*p50=\s*([0-9.]+)\s*us", bench_log)
    acl_us = float(m_acl.group(1))
    gates.append(("acl_ppr_p50_us <= 500", acl_us, 500.0, acl_us <= 500.0))

    m_dp100k = re.search(
        r"100k-uniform.*?scalar\(p50=\s*([0-9.]+)M.*?\)\s*\|\s*simd-2w\(p50=\s*([0-9.]+)M",
        bench_log,
    )
    sc_100k, p2_100k = float(m_dp100k.group(1)), float(m_dp100k.group(2))
    gates.append(("dense_100k_2w_beats_scalar", p2_100k, sc_100k, p2_100k > sc_100k and p2_100k >= 300.0))

    m_b3 = re.search(r"dirty=1\s+.*?BLAKE3 p50=\s*([0-9.]+)us", bench_log)
    b3_us = float(m_b3.group(1))
    gates.append(("blake3_dirty1_p50_us <= 50", b3_us, 50.0, b3_us <= 50.0))

    for row in gb_json["results"]:
        b = row["batch_size"]
        diff = row["n_scaled_rank_max_abs_diff"]
        gates.append((f"graphbolt_vs_graphapp_batch{b}_max_diff <= 0.002", diff, 0.002, diff <= 0.002))

    failed = [g for g in gates if not g[3]]
    if failed:
        raise RuntimeError(f"PERFORMANCE REGRESSION GATE FAILED: {failed}")
    return [{"gate": g[0], "measured": g[1], "threshold": g[2], "passed": g[3]} for g in gates], bench_log


def run_dogfood(write_receipt: bool = False):
    run(["cargo", "build", "--release", "-p", "luci2ota-bin", "-p", "graphapp", "--bin", "luci2ota", "--bin", "spec0005-bench"])

    work = Path(tempfile.mkdtemp(prefix="polaris-dogfood-"))
    try:
        run([str(BIN), "init", "--data-dir", str(work), "--device-id", "polaris-dogfood"])

        ingested = 0
        canary = "DOGFOOD_ENCRYPTED_CANARY_TOKEN_5519"
        records = []
        for fn in ["AUDIT-RECONCILIATION.jsonl", "PRIOR-ART-REGISTER.jsonl", "REQUIREMENTS.jsonl"]:
            p = OMEGA / fn
            if p.exists():
                for line in p.read_text().splitlines()[:12]:
                    if line.strip():
                        records.append(f"[{fn}] {line} audit@polaris.local spec@polaris.local")
        records.append(f"{canary} security@polaris.local audit@polaris.local https://arxiv.org/abs/2608.16339")

        for rec in records:
            run([str(BIN), "ingest", "--data-dir", str(work), rec])
            ingested += 1

        # Search via blind token index
        hits = json.loads(run([str(BIN), "search", "--data-dir", str(work), "2608"]))["hits"]
        assert len(hits) >= 1, "dogfood blind-index search missed arXiv record"

        # GraphApp entity co-occurrence analytics + seal
        g_rep = json.loads(run([str(BIN), "graph", "--data-dir", str(work), "--seal"]))
        assert g_rep["verdict"] == "proven" and g_rep["nodes"] >= 3
        ingested += 1  # --seal appended 1 DelegatedAgent EvidenceBox

        # BABEL metamorphic self-audit
        b_rep = json.loads(run([str(BIN), "babel-audit", "--seeds", "6"]))
        assert b_rep["status"] == "proven" and b_rep["mutants_killed"] == 4

        # Internal verify vs independent external receipt count + zero-plaintext disk scan
        v_rep = json.loads(run([str(BIN), "verify", "--data-dir", str(work)]))
        ext_lines = len((work / "receipts.jsonl").read_bytes().splitlines())
        assert v_rep["verdict"] == "proven"
        assert v_rep["verified_boxes"] == ingested == ext_lines, (
            v_rep["verified_boxes"], ingested, ext_lines
        )

        for f in work.rglob("*"):
            if f.is_file():
                raw = f.read_bytes()
                assert canary.encode() not in raw, f"plaintext canary leaked in {f}"

        run(["git", "fsck", "--no-progress"])
        head = run(["git", "rev-parse", "HEAD"]).strip()
        gates, bench_log = enforce_perf_gate(live_bench=True)
        receipt = {
            "status": "PROVEN",
            "git_head": head,
            "git_fsck": "PASS",
            "dogfood_ingested_and_verified_boxes": ingested,
            "dogfood_entity_graph_nodes": g_rep["nodes"],
            "dogfood_entity_graph_edges": g_rep["edges"],
            "babel_metamorphic_checks": b_rep["total_metamorphic_checks"],
            "babel_mutant_kill_rate": b_rep["mutant_kill_rate"],
            "zero_plaintext_disk_scan": "PASS",
            "perf_regression_gates": gates,
        }
        if write_receipt:
            (OMEGA / "RAW/spec0005-bench-multitrial-round4.log").write_text(bench_log)
            (OMEGA / "RAW/dogfood-and-perf-gate-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    run_dogfood(write_receipt="--write-receipt" in sys.argv)
