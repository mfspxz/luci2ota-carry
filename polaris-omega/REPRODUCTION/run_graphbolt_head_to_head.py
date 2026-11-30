#!/usr/bin/env python3
"""Reproducible Head-to-Head Benchmark: Upstream C++ GraphBolt (EuroSys'19 / DZiG base)
vs Rust GraphApp (ChangeAwareDeltaPageRank + DensePullPageRank) on identical Ligra
AdjacencyGraph and mutation streams, including vertex-by-vertex numerical verification.
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GB_BIN = Path("/tmp/polaris-omega/graphbolt_pr")
ARCHIVE = Path("/home/antigravity/graph-prior-art/upstream-source-archives.zip")
GA_BIN = ROOT / "target/release/research-bench"


def ensure_graphbolt_binary(work: Path) -> tuple[Path, str]:
    gb_bin = work / "graphbolt_pr"
    assert ARCHIVE.exists(), f"missing {ARCHIVE}"
    with zipfile.ZipFile(ARCHIVE) as zf:
        names = [n for n in zf.namelist() if "graphbolt" in n.lower() and n.endswith(".zip")]
        inner = work / "gb_src.zip"
        inner.write_bytes(zf.read(names[0]))
    src_dir = work / "graphbolt"
    with zipfile.ZipFile(inner) as iz:
        iz.extractall(src_dir)
    pr_c = next(src_dir.rglob("apps/PageRank.C"))
    subprocess.check_call([
        "g++", "-std=c++14", "-O3", "-fopenmp", "-DOPENMP", "-DEDGELONG",
        "-include", "cstdint", "-include", "cassert", str(pr_c), "-o", str(gb_bin),
    ])
    if not GA_BIN.exists():
        subprocess.check_call(["cargo", "build", "--release", "-p", "graphapp", "--bin", "research-bench"], cwd=ROOT)
    return gb_bin, hashlib.sha256(gb_bin.read_bytes()).hexdigest()


def gen_dataset(work: Path, n: int = 25_000, deg: int = 10):
    x = 0x2026_1129_CAFE_BABE
    def nxt():
        nonlocal x
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return x

    adj = [[] for _ in range(n)]
    for u in range(n):
        seen = {u}
        while len(adj[u]) < deg:
            v = (nxt() >> 33) % n
            if v not in seen:
                seen.add(v)
                adj[u].append(v)
        adj[u].sort()

    offsets = []
    targets = []
    for u in range(n):
        offsets.append(len(targets))
        targets.extend(adj[u])
    m = len(targets)

    adj_path = work / "graph.adj"
    with adj_path.open("w") as f:
        f.write(f"AdjacencyGraph\n{n}\n{m}\n")
        for o in offsets:
            f.write(f"{o}\n")
        for t in targets:
            f.write(f"{t}\n")

    # Generate 1050 valid disjoint-pair edge additions/deletions (avoids GraphBolt's
    # split-phase delete-before-add ambiguity when both a(u,v) and d(u,v) appear in one batch).
    ops = []
    touched_pairs = set()
    for k in range(1050):
        u = (nxt() >> 33) % n
        if k % 3 == 0 and adj[u]:
            cand = [w for w in adj[u] if (u, w) not in touched_pairs]
            if cand:
                v = cand[-1]
                adj[u].remove(v)
                touched_pairs.add((u, v))
                ops.append(("d", u, v))
                continue
        v = (nxt() >> 33) % n
        while v == u or v in adj[u] or (u, v) in touched_pairs:
            v = (nxt() >> 33) % n
        adj[u].append(v)
        touched_pairs.add((u, v))
        ops.append(("a", u, v))

    stream_path = work / "stream.txt"
    with stream_path.open("w") as f:
        for op, u, v in ops:
            f.write(f"{op}\t{u}\t{v}\n")
    return adj_path, stream_path, n, m


def qstats(vals):
    s = sorted(vals)
    return {
        "p50_ms": round(s[len(s) // 2] * 1e3, 3),
        "p95_ms": round(s[min(len(s) - 1, int(round((len(s) - 1) * 0.95)))] * 1e3, 3),
        "mean_ms": round(statistics.mean(s) * 1e3, 3),
    }


def main():
    import shutil
    work = Path(tempfile.mkdtemp(prefix="polaris-gb-"))
    try:
        gb_bin, gb_sha = ensure_graphbolt_binary(work)
        adj_path, stream_path, n, m = gen_dataset(work)
        max_iters = 30
        gb_eps = 1e-4  # N-scaled vertex tolerance -> ~4e-9 normalized
        ga_tight_eps = 1e-10
        ga_fast_eps = 1e-7
        trials = 7

        rows = []
        for batch in [1, 10, 100, 1000]:
            gb_1w_init, gb_1w_batch = [], []
            gb_2w_init, gb_2w_batch = [], []
            ga_tight_init, ga_tight_batch, ga_dp2w = [], [], []
            ga_fast_batch = []

            out_prefix = work / f"gb_out_{batch}_"
            for t in range(trials):
                for w, i_arr, b_arr in [(1, gb_1w_init, gb_1w_batch), (2, gb_2w_init, gb_2w_batch)]:
                    cmd = [
                        str(gb_bin),
                        "-nWorkers", str(w),
                        "-maxIters", str(max_iters),
                        "-epsilon", str(gb_eps),
                        "-streamPath", str(stream_path),
                        "-fixedBatchSize",
                        "-nEdges", str(batch),
                        "-numberOfUpdateBatches", "1",
                    ]
                    if t == 0 and w == 1:
                        cmd += ["-outputFile", str(out_prefix)]
                    cmd.append(str(adj_path))
                    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
                    m_init = re.search(r"Initial graph processing\s*:\s*([0-9.]+)", out)
                    m_bat = re.search(r"Finished batch\s*:\s*([0-9.]+)", out)
                    i_arr.append(float(m_init.group(1)))
                    b_arr.append(float(m_bat.group(1)))

                ga_out_file = work / f"ga_out_{batch}.txt"
                cmd_tight = [
                    str(GA_BIN), "--graphbolt-adj", str(adj_path), str(stream_path),
                    str(batch), str(max_iters), str(ga_tight_eps),
                ] + ([str(ga_out_file)] if t == 0 else [])
                j_t = json.loads(subprocess.check_output(cmd_tight, text=True).strip())
                ga_tight_init.append(j_t["init_s"])
                ga_tight_batch.append(j_t["inc_batch_s"])
                ga_dp2w.append(j_t["dense_2w_s"])

                cmd_fast = [
                    str(GA_BIN), "--graphbolt-adj", str(adj_path), str(stream_path),
                    str(batch), str(max_iters), str(ga_fast_eps),
                ]
                j_f = json.loads(subprocess.check_output(cmd_fast, text=True).strip())
                ga_fast_batch.append(j_f["inc_batch_s"])

            # Compare vertex-by-vertex N-scaled ranks between GraphBolt C++ and GraphApp Rust!
            gb_ranks = {}
            with Path(f"{out_prefix}1").open() as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4:
                        gb_ranks[int(parts[0])] = float(parts[-1])
            ga_ranks = {}
            with (work / f"ga_out_{batch}.txt").open() as f:
                for line in f:
                    parts = line.split()
                    ga_ranks[int(parts[0])] = float(parts[1])
            diffs = [abs(gb_ranks[i] - ga_ranks[i]) for i in range(n)]
            max_diff = max(diffs)
            mean_diff = sum(diffs) / n

            row = {
                "batch_size": batch,
                "graphbolt_cpp_1w_init": qstats(gb_1w_init),
                "graphbolt_cpp_1w_batch": qstats(gb_1w_batch),
                "graphbolt_cpp_2w_init": qstats(gb_2w_init),
                "graphbolt_cpp_2w_batch": qstats(gb_2w_batch),
                "graphapp_rust_init": qstats(ga_tight_init),
                "graphapp_dzig_tight_batch": qstats(ga_tight_batch),
                "graphapp_dzig_1e7_batch": qstats(ga_fast_batch),
                "graphapp_dense_pull_2w_full": qstats(ga_dp2w),
                "n_scaled_rank_max_abs_diff": round(max_diff, 6),
                "n_scaled_rank_mean_abs_diff": round(mean_diff, 7),
            }
            rows.append(row)
            print(json.dumps(row))

        report = {
            "upstream_repo": "pdclab/graphbolt",
            "upstream_commit": "7c2792cc77d59b9722288ded8c3c62f6a9a87fc7",
            "graphbolt_binary_sha256": gb_sha,
            "graph_nodes": n,
            "graph_edges": m,
            "max_iters": max_iters,
            "trials_per_point": trials,
            "results": rows,
        }
        out_json = ROOT / "polaris-omega/RAW/graphbolt-head-to-head.json"
        out_json.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
