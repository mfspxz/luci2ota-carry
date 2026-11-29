# Operation Polaris Ω — Human Contribution Register & Unassisted Defense Protocol

> **Epistemic Mandate (§13 & §17):** AI-generated code, benchmarks, and proofs do **not** establish unassisted human implementation fluency or independent research authorship. Human-competency criteria remain explicitly **`UNKNOWN`** until demonstrated directly by the candidate without AI assistance.

---

## 1. Auditable Attribution Ledger

| Artifact / Decision Layer | Observed Provenance | Evidence State for Human Execution |
| :--- | :--- | :--- |
| **System Vision, Naming, Ternary Epistemics (`PROVEN`/`DISPROVEN`/`UNKNOWN`), Dual-Recall & 95/5 Doctrine, Prior-Art Curation (`graph-prior-art-retrieval-kit`), Multi-Auditor Evaluation Loop** | Directed, prompted, cross-audited, and governed by the human candidate (`mfspxz`) across historical repositories and Polaris reassessment rounds | **`PROVEN` (Architectural Direction & Adversarial AI Governance)** |
| **Operation Polaris Ω Corrective Code, Mathematical Fixes, Encrypted SQLite Blind Index, `AdaptiveGraphRuntime`, BABEL Bridge, and Head-to-Head GraphBolt Harness (`59d2dcb..HEAD`)** | Implemented, executed, falsified, and verified by AI coding agent (`Antigravity`) under candidate directive | **`DISPROVEN` as unassisted human code; `PROVEN` as AI-delegated execution** |
| **Candidate's Unassisted Rust Systems Fluency, Live Mathematical Derivation & Novel Algorithm Invention** | Not observable from AI-authored commits alone | **`UNKNOWN` (Requires Live Unassisted Defense Below)** |

---

## 2. Mandatory Unassisted Candidate Defense Exercises (For Live Polaris Interview)

To convert the remaining **`UNKNOWN`** human-competency dimensions (*Independent Research Potential*, *Polaris Suitability*, and unassisted *Mathematical/Implementation Rigor*) into **`PROVEN`** during a live technical interview, the candidate should complete the following exercises **offline, with zero LLM/agent access**:

### Exercise 1 — Live Code Reading & Fault Injection (30 min, No AI)
1. Open [`crates/graphapp/src/dzig.rs`](../crates/graphapp/src/dzig.rs) and explain line-by-line why deleting a vertex's last outgoing edge while `|diff| <= delta_eps` caused permanent `L1 = 1.204167` rank corruption at `59d2dcb` (`ADV-01`), and write from scratch a 5-node directed graph where **in-place** `accum[v] += diff` diverges from bulk-synchronous `delta_in` staging (`ADV-02`).
2. Open [`crates/luci2ota-bin/src/store.rs`](../crates/luci2ota-bin/src/store.rs) and state the exact information leakage remaining in a deterministic keyed BLAKE3 token blind index (`token_mac`) under an offline snapshot attacker (`A-DISK-READ`): specifically, document frequency / co-occurrence frequency leakage, and implement frequency-padded bucketed postings or per-epoch salt rotation by hand.

### Exercise 2 — Whiteboard Mathematical Derivation (30 min, No AI)
1. Starting from $x^* = \alpha s + (1 - \alpha) D^{-1} W x^*$ on a symmetric positive-weighted graph $W = W^T$ with isolated vertices ($d_w(u) = 0$), derive:
   - The exact SPD operator $M_{SS}$ under the substitution $p = \alpha \tilde{D} x$;
   - Why clamping $x_S \leftarrow \max(x_S, 0)$ inside Preconditioned Conjugate Gradient invalidates $r_{\text{cg}} \leftarrow r_{\text{cg}} - \alpha_{\text{step}} M_{SS} p_{\text{cg}}$;
   - The exact conservation identity $\sum_{u \in S} p_u + \sum_{v \in \partial S} r_v + \sum_{u \in S} r_{\text{cg}, u} = 1$.
2. Prove why `ChangeAwareDeltaPageRank` loses to sequential CSR `DensePullPageRank` when $|\Delta E| / |E| > 0.1\%$ on a $d$-regular expander graph (cache-line sequential read bandwidth vs random frontier scatter + $O(\log_{1/d}(1/\varepsilon))$ diameter fill-in).

### Exercise 3 — Unassisted Rust Implementation Task (45 min, `rustc`/`cargo` Only)
Without AI assistance, implement a zero-dependency module `crates/lowland/src/merkle_proof.rs` (~120 LOC) providing:
- Inclusion proof generation and `O(log N)` verification against [`graphapp::BlockCommitment::root()`](../crates/graphapp/src/commitment.rs);
- A property/mutation test proving tampering with any single bit of leaf index, sibling hash, or `n_items` causes verification to fail closed.
