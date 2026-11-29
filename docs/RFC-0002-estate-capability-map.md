# RFC-0002: Full 74-Repo Estate Capability Map & Target 3-Plane Architecture

- **Status:** Master Capability Map & Architectural Boundary Proposal
- **Scope:** 100% of the accessible GitHub estate (**74/74 repositories** across `mfspxz`, `mFSpx`, and `tissuethotkaliyuga`), mapped against your stated goals (coding + any-domain personal assistance leveraging machine speed & asymmetric leverage) and cleanly organized into **3 Core Kernel Planes + Pluggable Capabilities**.

---

## 1. Answering Your Big Question: Is There a "System 2," or Just Capabilities?

**Your instinct is ~85% right.** Most of what you listed — document creation, pattern analysis, MCP tools, coding assistants, legal research, festival GIS, daily audio briefings, persona styles — **are pluggable Capabilities (Organelles / Skills / Workflows), NOT separate core systems.**

**However, there are exactly TWO thin kernel planes needed above System 1** so every capability automatically inherits shared meaning, memory, honesty, and credential safety (instead of each tool reinventing them and drifting into 74 incompatible repos):

```text
╔══════════════════════════════════════════════════════════════════════════════╗
║  LAYER 4: PLUGGABLE CAPABILITIES & DOMAIN PACKS (Hot-Swappable Organelles)   ║
║  Coding/PRs · Legal Authority · Festival GIS · Manual/Doc Forge · Briefings  ║
║  Pattern/Graph Analysis · Deterministic Algorithms · MCP Tools · Tool Maker  ║
╚══════════════════════════════════════▲═══════════════════════════════════════╝
                                       │ ONE narrow capability contract
┌──────────────────────────────────────┴───────────────────────────────────────┐
│  PLANE 3 (SYSTEM 3): TRUST, AUTH & "NOT-LYING" GATE                          │
│  • Scoped Capability Auth Vault (tools get narrow leases, NEVER raw creds)   │
│  • Trinary Epistemic Verdicts (PROVEN / DISPROVEN / UNKNOWN) + Receipts      │
│  • Change-Governance Gate (no merge / send / write without executable proof) │
│  • Continuous Red-Team & Falsification Harness (attack your own outputs)     │
└──────────────────────────────────────▲───────────────────────────────────────┘
                                       │
┌──────────────────────────────────────┴───────────────────────────────────────┐
│  PLANE 2 (SYSTEM 2): ONTOLOGY, MEMORY, WORKFLOWS & BEHAVIOR POLICY           │
│  • Canonical Ontology & Typed Knowledge Graph (Entities, Claims, Disputed    │
│    Facts/SITG, Decisions/CANON — one shared language across all domains)     │
│  • Consolidated Memory System (episodic -> semantic -> active working set)   │
│  • Deterministic Workflow Engine & Sandboxed Tool/Skill Registry (MCP/WASM)  │
│  • Persona & Assistant Behavior Profiles (versioned data, NOT hidden prompts)│
└──────────────────────────────────────▲───────────────────────────────────────┘
                                       │
┌──────────────────────────────────────┴───────────────────────────────────────┐
│  PLANE 1 (SYSTEM 1 — BUILT IN `luci2ota`):                                   │
│  EVIDENCE INTAKE, COLD CAS, EVENT LOG, HOT INDEX, READY QUEUE & I/O BUS      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Why 3 Thin Planes + Capabilities Beats Both Extremes
- **Why NOT 10+ separate systems:** You end up gluing incompatible schemas, duplicating hash chains, and drowning in maintenance (what happened across the 74 repos).
- **Why NOT just "System 1 + flat pile of capabilities":** Without **Plane 2**, your coding tools, legal research, and daily assistant can't share memory, ontology, or workflows. Without **Plane 3**, any new tool/LLM you plug in can lie, leak your API keys, or mutate files unchecked.

---

## 2. Your 15 Top-of-Head Capabilities + 7 Hidden Estate Capabilities You Already Invented

### A. Mapping Your 15 Stated Capabilities

| # | Your Stated Capability | Belongs In | Existing Estate Repos (Realized / Idea) | Current Maturity | Target `luci2ota` Design |
|---|---|---|---|---|---|
| 1 | **Ontology ("very important")** | **Plane 2 (Core)** | `lucidota-system-ontology`, `open-ontology`, `lucidota-canon`, `lucidota-ledger-graph` | Partial prototypes (spec + parser; `REP-20` trust bug in `open-ontology`) | **Typed Domain Schema + Claim/Entity/Decision Graph** (`Entity`, `Claim`, `Source`, `Decision`, `Matter`, `Verdict`). Keep it **small and practical** (6–10 core primitives, extensible via domain packs — no 15-layer academic bloat). |
| 2 | **Memory System** | **Plane 1 + Plane 2** | `diogenes`, `mneme` (×2), `lucidota-diogenes`, `dream-eval`, `lucidota-noter`, `lucidota-ingest-etl`, `gemini-shares`, `lucidota-gemini-shares` | Raw capture + ETL working; consolidation (`dream-eval`) **disproven (`0.129` vs `0.903`)** | 3-tier memory: **L0 Raw Evidence (Cold CAS)** → **L1 Hot Entities + Vectors + Working-Set Cache** → **L2 Consolidated Graph/Facts** where every distilled memory MUST link back to its raw `EvidenceId`s so you can audit/rebuild it anytime. |
| 3 | **Analysis (Patterns & Contradictions)** | **Capability (on Plane 2)** | `lucidota-sitg` (Snakes in the Grass — disputed claims), `lucidota-ledger-graph`, `lucidota-organeyes`, `lucidota-organeyes-oneshot`, `organeyes-machine`, `lucidota-ingest-etl` | `organeyes` (164/164 Rust tests) & `ingest-etl` work; `sitg` prototype | Deterministic graph traversals, timeline correlation, contradiction detection (Claim A vs Claim B with source provenance), and statistical/anomaly detectors running over `HotIndex` — **zero LLM hallucination in the pattern math**. |
| 4 | **Algorithms as Tools for the System** | **Capability Library** | `lucidota-organeyes`, `lucidota-gis`, `lucidota-compute`, `lucidota-ledger-graph`, `lucidota-ingest-etl` | Real Rust algorithms exist (`organeyes`, `ingest-etl`) | **Deterministic Algorithm Registry** (Rust native functions / WASM): regex, fuzzy matching, graph shortest-path, diffing, scheduling, spatial/GIS math, linear optimization, stats, deduplication. Rule: *Never ask an LLM to do math, sorting, counting, or graph traversal that a 20-line Rust algorithm does in microseconds.* |
| 5 | **Tools for LLM Agents (Skills, MCP to Serve & Consume)** | **Plane 2 Registry + Capabilities** | `lucidota-mcp-experiment-desk`, `lucidota-organelles`, `lucidota-litebox-organelle-host`, `organelle-factory`, `cloudflare-os`, `capnweb`, `litebox` | `mcp-experiment-desk` (20/20 with PYTHONPATH); `organelles` & `litebox` scaffolds | **Dual-mode MCP + Organelle Contract:** `luci2ota` can both **consume** external MCP servers (read-only observations vs approval-gated writes!) AND **expose** its own verified deterministic tools/queries as an MCP server for Claude Code / Cursor / any external coding agent. |
| 6 | **Tool Creation / Seeking ("Build or Find Missing Tools")** | **Capability (Sandboxed!)** | `organelle-factory`, `lucidota-organelles`, `lucidota-batch-compile`, `lucidota-litebox-organelle-host`, `litebox` | Prototype scaffolds | **Tool Seeker → Sandbox Builder → Red-Team Gate:** Before inventing a tool, search existing verified registry + standard crates/CLIs; if new code is synthesized, compile & test it inside an isolated sandbox (`WASM/Wasmtime`, `bubblewrap`/`Firecracker`/`litebox`) with **zero credentials** until Plane 3 passes it. |
| 7 | **Workflows (Execution)** | **Plane 2 Engine** | `lucidota-flows`, `lucidota-dispatch-fabric`, `lucidota-park-send-wreck`, `clarify-gate`, `lucidota-bin` | Partial prototypes (`flows` 19/21 tests; `clarify-gate` 20/20 w/ boundary bug) | Deterministic DAG / state-machine executor consuming `EvidenceBox` events. Every step records a receipt; crashes resume idempotently from the Event Log. |
| 8 | **Workflow Creation (Turning Novel Tasks into Repeatable Workflows)** | **Plane 2 + Capability** | `lucidota-flows`, `clarify-gate`, `track-d`, `lucidota-dogfood` | Concept + partial YAML compiler | Directly powers your System 1 `LifecycleState::WorkflowBuilding`: when a new pattern arrives with no matching watcher/workflow, draft a deterministic workflow spec, test it against historical Evidence Boxes in replay mode, and promote it only after passing! |
| 9 | **Document Creation (Reports, Briefings, Manuals, Filings)** | **Capability** | `lucidota-manualforge`, `briefing-gen`, `deepmind-dossier`, `lucidota-indy-reads` | `briefing-gen` (12/12 tests); `manualforge` Rust crate; `indy-reads` voice demo | **Provenance-Backed Doc Forge:** Every factual paragraph/citation in a generated PDF/Markdown/Audio briefing binds to real `EvidenceId`s. Deterministic compiler refuses to emit uncited factual assertions in strict mode. |
| 10 | **Auths Storage (Credentials, Keys, Scoped Leases)** | **Plane 3 (Core)** | `lucidota-adhkey`, `lucidota-security-vault`, `lucidota-security-backup-crypto`, `lucidota-security-cute-e2ee`, `lucidota-security-airgap-toolkit` | Prototypes (good standard crypto picks; fragmented across 5 repos) | **Single Capability Broker / Surrogate Vault:** Master keys live in OS Keychain / hardware key / encrypted vault. Agents and tools NEVER receive raw API keys or passwords — they call a local broker holding short-lived, domain-scoped capability tokens (exact pattern you already started in `lucidota-ingest-etl`'s dynamic-credential surrogate!). |
| 11 | **Assistant Behavior (Interruptions, Triage, Proactive Desk)** | **Plane 1 + Plane 2 Policy** | `clarify-gate`, `briefing-gen`, `lucidota-noter` | **Core already built in `luci2ota` (`ChattinessDial`, `ReadyQueue`, `WorkingSetCache`)** | Deterministic policy table + user-tunable rules (`Mute..Chatty`, quiet hours, matter priorities, escalation triggers, `Structured ↔ Conversational` toggle). |
| 12 | **Not-Lying Suite (Receipts, Grounding, Anti-Fabrication)** | **Plane 3 (Core)** | `lucidota-proof-ledger-rs`, `lucidota-proof-ledger`, `receipt-standard`, `lucidota-security-provenance`, `lucidota-security-failclosed`, `lucidota-verifier-mission`, `lucidota-security-auditor` | Rich prototypes (`proof-ledger-rs` 60/61 tests; `REP-20`–`REP-24` defects found & now fixed in `luci2ota-core`) | **Independent Verification Oracle:** Never grade an agent using the agent's own self-report or self-signed key. Require executable receipts (hash-verified outputs, pinned verifier keys, trinary `PROVEN / DISPROVEN / UNKNOWN`, non-gameable graders). |
| 13 | **Red Team Everything (Adversarial Self-Attack)** | **Plane 3 (Core)** | `lucidota-security-redteam`, `lucidota-security-threatmodel`, `lucidota-security-ir-runner`, `lucidota-security-sec-organelles`, `lucidota-security-ipc`, `rust-audit`, `lucidota-dogfood` | **`security-redteam` 50/50 tests** (real Wave-2 catches!); `dogfood` 408 honest defect logs | **Built-in Adversarial Suite per Capability:** Every new tool, workflow, grader, or parser ships with mandatory `proptest!` fuzzers + negative/forgery tests (like `tests.rs` in `luci2ota-runtime` today) BEFORE promotion. |
| 14 | **Asymmetric Punching-Up Abilities (Force Multiplication)** | **Cross-Cutting Strategy** | `lucidota-free-stack`, `lanectl`, `lucidota-compute`, `lucidota-exchange`, `council`, `lucidota-wreck`, `lucidota-sitg`, `legal_authority_system` | `council` (32/32 tests); `compute` & `free-stack` routing prototypes; `lanectl` empty gitlinks | **Three concrete force-multipliers for a solo operator:** (1) **Compute Arbitrage** (local cheap/free models + parallel lanes + `council` multi-model cross-exam instead of single expensive API), (2) **Machine-Speed Evidence Processing** (ingest 1,000 pages/videos/statutes while you sleep), (3) **Automated Contradiction & Verification** (catching lies/bugs an adversary or vendor hopes you're too tired to check). |
| 15 | **Persona System** | **Plane 2 Policy Data** | `lucidota-percyphonai` ("Ghost Swarm"), `lucidota-percyphon`, `council` | Prototype (`percyphonai` deterministic persona engine) | **Versioned Persona & Role Profiles (Pure Data):** Each persona defines `{ lens, tone, allowed_tools, skepticism_level, target_model_tier }` — e.g. *Skeptical Auditor*, *Litigation Clerk*, *Rust Systems Reviewer*, *Field Ops Dispatcher*. Strictly read-only over Plane 1 truth; personas NEVER alter facts or bypass Plane 3 gates! |

---

### B. 5 Hidden Capabilities Found in Your Estate (Not on Your Top-of-Head List, Worth Keeping!)

1. **Deterministic Code Change-Governance (`lucidota-wreck`, `lucidota-park-send-wreck`, `mfspxz-github-app`)** — *"Don't merge agents; merge proven state transitions."* Essential for the **coding** half of your goal: every AI-authored code diff must pass isolated build/test/invariant gates before touching `main`.
2. **Multi-Model Council / Cross-Examination (`council`)** — Querying 2–3 independent models on high-stakes calls and forcing disagreement visibility instead of trusting one model's consensus hallucination.
3. **Offline / Air-Gapped / Encrypted Mesh Sync (`lucidota-noter`, `lucidota-security-airgap-toolkit`, `lucidota-security-cute-e2ee`, `tissuethotkaliyuga/Peer2Peer`)** — Syncing Evidence Boxes across phone/laptop/VM without needing a trusted cloud (`Tailscale` or pure-Rust `iroh` QUIC + BLAKE3).
4. **Honest Longitudinal Self-Testing (`lucidota-dogfood`, `dream-eval`, `track-d`, `deepmind-dossier`)** — Keeping a permanent regression scoreboard so you actually *measure* whether a new model, prompt, or memory loop helps or hurts (instead of vibes!).
5. **Real Domain Verticals Already Proving Value (`legal_authority_system` ×2, `lucidota-gis`, `lucidota-shambhala`, `lucidota-cutecity`, `lucidota-indy-reads`, `lucidota-krampus-express`)** — Concrete proof-of-life applications that should become **Domain Capability Packs** sitting cleanly on top of `luci2ota`!

---

## 3. Complete 74/74 Repository Accounting (Zero Repos Missed)

Every accessible repository from the Operation Polaris audit is accounted for below:

| Plane / Bucket | Count | Exact Repositories |
|---|---|---|
| **Plane 1 — System 1 Intake, CAS, ETL & Local Capture** | **7** | `mfspxz/lucidota-ingest-etl`, `mfspxz/lucidota-noter`, `mfspxz/lucidota-dispatch-fabric`, `mfspxz/clarify-gate`, `mfspxz/lucidota-lucidota-core`, `mfspxz/gemini-shares`, `mfspxz/lucidota-gemini-shares` |
| **Plane 2 — Ontology, Memory, Workflows, Personas & Tool Bus** | **14** | `mfspxz/lucidota-system-ontology`, `mfspxz/open-ontology`, `mfspxz/lucidota-canon`, `mfspxz/lucidota-ledger-graph`, `mfspxz/lucidota-flows`, `mfspxz/lucidota-percyphonai`, `mfspxz/lucidota-percyphon`, `mfspxz/lucidota-mcp-experiment-desk`, `mfspxz/lucidota-organelles`, `mfspxz/lucidota-litebox-organelle-host`, `mfspxz/organelle-factory`, `mfspxz/dream-eval`, `mfspxz/lucidota-bin`, `mfspxz/council` |
| **Plane 3 — Trust, Not-Lying Suite, Auth Vault, Change Gate & Red-Team** | **21** | `mfspxz/lucidota-proof-ledger-rs`, `mfspxz/lucidota-proof-ledger`, `mfspxz/receipt-standard`, `mfspxz/lucidota-adhkey`, `mfspxz/lucidota-wreck`, `mfspxz/lucidota-park-send-wreck`, `mfspxz/mfspxz-github-app`, `mfspxz/lucidota-verifier-mission`, `mfspxz/rust-audit`, `mfspxz/lucidota-security-airgap-toolkit`, `mfspxz/lucidota-security-auditor`, `mfspxz/lucidota-security-backup-crypto`, `mfspxz/lucidota-security-cute-e2ee`, `mfspxz/lucidota-security-failclosed`, `mfspxz/lucidota-security-ipc`, `mfspxz/lucidota-security-ir-runner`, `mfspxz/lucidota-security-provenance`, `mfspxz/lucidota-security-redteam`, `mfspxz/lucidota-security-sec-organelles`, `mfspxz/lucidota-security-threatmodel`, `mfspxz/lucidota-security-vault` |
| **Capabilities — Analysis, Doc/Audio Forge & Compute Arbitrage** | **11** | `mfspxz/lucidota-sitg`, `mfspxz/lucidota-organeyes`, `mfspxz/lucidota-organeyes-oneshot`, `mfspxz/organeyes-machine`, `mfspxz/lucidota-manualforge`, `mfspxz/briefing-gen`, `mfspxz/lucidota-free-stack`, `mfspxz/lanectl`, `mfspxz/lucidota-compute`, `mfspxz/lucidota-exchange`, `mfspxz/lucidota-batch-compile` |
| **Domain Verticals (Concrete Apps Sitting on Top)** | **7** | `mFSpx/legal_authority_system`, `mfspxz/legal_authority_system`, `mfspxz/lucidota-gis`, `mfspxz/lucidota-shambhala`, `mfspxz/lucidota-cutecity`, `mfspxz/lucidota-indy-reads`, `mfspxz/lucidota-krampus-express` |
| **Eval / Dogfood / Dossier & Historical Lineage Archive** | **11** | `mfspxz/lucidota-dogfood`, `mfspxz/track-d`, `mfspxz/deepmind-dossier`, `mfspxz/lucidota-workspace-mirror`, `mFSpx/diogenes`, `mfspxz/diogenes`, `mfspxz/lucidota-diogenes`, `mFSpx/mneme`, `mfspxz/mneme`, `tissuethotkaliyuga/Ix`, `tissuethotkaliyuga/Peer2Peer` |
| **Upstream Forks / External Reference Substrates** | **3** | `mfspxz/capnweb`, `mfspxz/cloudflare-os`, `mfspxz/litebox` |
| **TOTAL** | **74** | **74 / 74 (100% Estate Coverage)** |

---

## 4. What Does `luci2ota-core` Need Before We Write Adapters? (Keep It Razor-Thin!)

Good news: **almost nothing changes in System 1 (`luci2ota-core`)**! To cleanly support Planes 2 & 3 and ALL capabilities above without ever bloating System 1, we only need **3 tiny clean extension points** later when we open Plane 2 & Plane 3 crates:

1. **`luci2ota-ontology` (Plane 2 crate):** Small typed graph (`Node { Entity | Claim | Decision | Matter | Artifact }`, `Edge { Supports | Contradicts | DerivedFrom | Supersedes | OwnedBy }`) where every node/edge carries `source_evidence_ids: Vec<EvidenceId>` back to System 1.
2. **`luci2ota-gate` (Plane 3 crate):**
   - `Verdict` (`Proven | Disproven | Unknown`) + `VerificationReceipt`
   - `CapabilityLease` (scoped, expiring, least-privilege token broker — tools never see raw credentials)
   - `ChangeProposal` gate for coding/external side-effects (dry-run / test / red-team pass before commit/send).
3. **`luci2ota-capability` (Plugin/MCP/Organelle trait):** ONE unified contract for every algorithm, workflow, MCP tool, doc generator, or domain pack:
   - `manifest()` (declared read/write permissions + deterministic vs probabilistic flag)
   - `invoke(input, lease, read_only_context) -> CapabilityOutput + receipts`
   - Runs identically whether compiled into Rust, run in WASM/sandbox, or bridged over MCP!

---

## 5. Recommended Build Order (Anti-Sprawl Discipline)

1. **Lock System 1 Milestone 1 first** (persistent Cold CAS + SQLite EventLog/HotIndex + Device Keys + CLI + crash/rebuild proof) — gives you a **working daily tool immediately** that captures everything forever.
2. **Add Plane 2a (Tiny Practical Ontology + Workflows + Deterministic Algorithm Tools)** — turn your captured evidence into structured cases/matters/contradictions and automated watchers.
3. **Add Plane 3a (Scoped Auth Broker + Verification Gate + Red-Team Harness)** — before giving *any* agent write access to code, email, or external APIs.
4. **Add Capabilities one by one only when you actually feel pain** — Coding Gate (`wreck`-style), MCP bridge, Doc Forge, Council, Persona profiles, Festival GIS / Legal packs!
