//! The backend seam — the heart of the reference-implementation
//! doctrine.
//!
//! Observable semantics (hook order per actor, mailbox claim order,
//! HLC updates, header accounting) live in exactly one function,
//! [`process_range`]. A backend's ONLY freedom is how it partitions
//! the actor range and schedules those calls. Delivery, the journal,
//! and every ordering decision stay in [`crate::engine::Engine`],
//! shared by all backends. A future CUDA backend therefore cannot
//! re-implement semantics: it must produce the same per-actor effects
//! as `process_range`, and the differential tests in `tests/` are the
//! harness that proves it — two backends, identical inputs, identical
//! journal hash sequences.
//!
//! Backends shipped here:
//! * [`SequentialBackend`] — backend #0, the single-threaded executor.
//!   It is the differential reference for everything else.
//! * [`ParallelBackend`] — backend #1, the CPU reference: scoped
//!   threads over contiguous actor partitions (the CPU analogue of the
//!   spec's grid-stride mapping, §3.3).

use crate::engine::{ActorClass, Env, Mailbox, MailboxHeader, Outbox};
use crate::hlc::Hlc;

/// Everything one phase execution needs, as disjoint mutable slices.
/// Backends may split these slices but must keep the six slices for a
/// given actor together.
pub struct PhaseWork<'a, A: ActorClass, const C: usize> {
    pub class: &'a A,
    pub tick: u64,
    pub states: &'a mut [A::State],
    pub mailboxes: &'a mut [Mailbox<A::Msg, C>],
    pub headers: &'a mut [MailboxHeader],
    pub outboxes: &'a mut [Outbox<A::Msg>],
    pub hlcs: &'a mut [Hlc],
    /// Per-actor messages dropped from that actor's emissions in the
    /// previous flush, handed back via `on_dropped` before Drain.
    pub drop_returns: &'a mut [Vec<A::Msg>],
}

/// Reusable scratch buffers for multi-shard parallel delivery, owned by
/// [`crate::engine::Engine`] so steady-state ticks allocate nothing.
pub struct DeliveryScratch<M> {
    /// `buckets[worker * num_shards + dst_shard]` holds `(sender, emit_idx, dst, msg)`.
    pub(crate) buckets: Vec<Vec<(u32, u32, u32, M)>>,
    /// Per-destination-shard overflow records `(sender, emit_idx, msg)`.
    pub(crate) shard_drops: Vec<Vec<(u32, u32, M)>>,
    /// Cold merge buffer used only when at least one message overflows.
    pub(crate) merged_drops: Vec<(u32, u32, M)>,
}

impl<M> DeliveryScratch<M> {
    pub(crate) fn new() -> Self {
        DeliveryScratch {
            buckets: Vec::new(),
            shard_drops: Vec::new(),
            merged_drops: Vec::new(),
        }
    }
}

/// Everything the Emit delivery flush needs. Backends that override
/// [`Backend::deliver_all`] MUST preserve exact canonical delivery order
/// (ascending sender index, then emission order within each sender) and
/// exact `drop_returns[sender]` overflow order.
pub struct DeliverWork<'a, M: Copy + Send, const C: usize> {
    pub outboxes: &'a mut [Outbox<M>],
    pub mailboxes: &'a mut [Mailbox<M, C>],
    pub headers: &'a mut [MailboxHeader],
    pub drop_returns: &'a mut [Vec<M>],
    pub scratch: &'a mut DeliveryScratch<M>,
}

/// An execution backend. Implementations partition and schedule;
/// they do not interpret.
pub trait Backend {
    fn name(&self) -> &'static str;
    /// Execute Drain → Process → Commit for every actor exactly once.
    /// Returns the total number of messages drained.
    fn run_phase<A: ActorClass, const C: usize>(&self, work: PhaseWork<'_, A, C>) -> u64;

    /// Flush every actor's outbox into destination mailboxes in exact
    /// canonical `(sender_index, emit_order)` order. Returns the number
    /// of messages dropped on mailbox overflow during this flush.
    fn deliver_all<M: Copy + Send, const C: usize>(&self, work: DeliverWork<'_, M, C>) -> u64 {
        deliver_sequential(work)
    }
}

/// Canonical zero-copy sequential delivery: drains each outbox directly
/// into destination mailboxes in ascending sender-index and emission
/// order, recording overflows against the sender.
pub fn deliver_sequential<M: Copy + Send, const C: usize>(work: DeliverWork<'_, M, C>) -> u64 {
    let mut dropped = 0u64;
    let outboxes = work.outboxes;
    let mailboxes = work.mailboxes;
    let headers = work.headers;
    let drop_returns = work.drop_returns;
    for (s, outbox) in outboxes.iter_mut().enumerate() {
        if outbox.msgs.is_empty() {
            continue;
        }
        for (dst, msg) in outbox.msgs.drain(..) {
            let d = dst as usize;
            let header = &mut headers[d];
            if header.pending() >= C as u64 {
                header.dropped_overflow += 1;
                dropped += 1;
                drop_returns[s].push(msg);
            } else {
                let slot = (header.head & header.mask as u64) as usize;
                header.head += 1;
                mailboxes[d].put(slot, msg);
            }
        }
    }
    dropped
}

/// THE per-actor phase semantics — the single definition every backend
/// executes. For each actor, in index order within the range:
///
/// 0. **Drop returns**: messages this actor emitted that were dropped
///    in the previous flush are handed back via `on_dropped`, in drop
///    order, before anything else — a value-bearing class refunds
///    in-flight value here, so the refund is visible to the same
///    tick's Drain/Process/Commit.
/// 1. **Drain**: snapshot the mailbox head; exactly the messages
///    claimed before the snapshot are processed this tick (snapshot
///    isolation, §4.2). Messages delivered later wait for tick t+1.
/// 2. **Process**: `on_message` per drained message, FIFO by claim
///    order. Each receipt applies the HLC receive rule: with the
///    sender's real stamp when the class supplies one via
///    [`ActorClass::stamp_of`], otherwise with the collapsed stamp
///    `(tick-1, ·, ·)` — under the global barrier a message processed
///    in tick t was necessarily emitted in tick t-1 or earlier (§8).
/// 3. **Commit**: `on_commit`, then the actor's HLC ticks to the
///    current physical (the tick index) and header counters publish.
///
/// Emissions go only to the actor's own outbox; nothing here touches
/// another actor's state, mailbox, or header — which is precisely why
/// any partition of the range is observably equivalent.
#[allow(clippy::too_many_arguments)]
pub fn process_range<A: ActorClass, const C: usize>(
    class: &A,
    tick: u64,
    start_id: u32,
    states: &mut [A::State],
    mailboxes: &mut [Mailbox<A::Msg, C>],
    headers: &mut [MailboxHeader],
    outboxes: &mut [Outbox<A::Msg>],
    hlcs: &mut [Hlc],
    drop_returns: &mut [Vec<A::Msg>],
) -> u64 {
    let env = Env::new(tick);
    let mut processed = 0u64;
    for i in 0..states.len() {
        let id = start_id + i as u32;
        // Drop returns from the previous flush, in drop order. The
        // vec is taken and restored so its capacity survives.
        if !drop_returns[i].is_empty() {
            let mut returned = std::mem::take(&mut drop_returns[i]);
            for msg in returned.drain(..) {
                class.on_dropped(id, &mut states[i], msg, &env);
            }
            drop_returns[i] = returned;
        }
        let header = &mut headers[i];
        let snap_head = header.head;
        let mut tail = header.tail;
        let mask = header.mask as u64;
        let n = snap_head - tail;
        while tail < snap_head {
            let slot = (tail & mask) as usize;
            let msg = mailboxes[i].take_claimed(slot);
            let stamp = class.stamp_of(&msg).unwrap_or(Hlc {
                physical: tick.saturating_sub(1),
                logical: 0,
                node: 0,
            });
            hlcs[i].update(stamp, tick);
            class.on_message(id, &mut states[i], msg, &env, &mut outboxes[i]);
            tail += 1;
        }
        header.tail = tail;
        class.on_commit(id, &mut states[i], &env, &mut outboxes[i]);
        hlcs[i].tick(tick);
        header.processed += n;
        header.hlc_logical = hlcs[i].logical;
        processed += n;
    }
    processed
}

/// Backend #0: single-threaded executor. The differential reference.
pub struct SequentialBackend;

impl Backend for SequentialBackend {
    fn name(&self) -> &'static str {
        "sequential"
    }
    fn run_phase<A: ActorClass, const C: usize>(&self, work: PhaseWork<'_, A, C>) -> u64 {
        process_range(
            work.class,
            work.tick,
            0,
            work.states,
            work.mailboxes,
            work.headers,
            work.outboxes,
            work.hlcs,
            work.drop_returns,
        )
    }
}

/// Backend #1: the parallel CPU reference backend. Partitions the
/// actor range into `workers` contiguous chunks (the last chunks may
/// be one larger) and runs one scoped thread per chunk. Static
/// assignment, no work stealing — matching the original's variance
/// profile (§11) and keeping scheduling out of the semantics.
///
/// Delivery runs as a deterministic two-phase sharded flush (parallel
/// sender scatter → parallel disjoint destination-shard deliver),
/// reproducing exact canonical `(sender_index, emit_order)` delivery
/// and overflow `drop_returns` order bit-for-bit.
pub struct ParallelBackend {
    pub workers: usize,
}

impl ParallelBackend {
    pub fn new(workers: usize) -> Self {
        ParallelBackend {
            workers: workers.max(1),
        }
    }
}

impl Backend for ParallelBackend {
    fn name(&self) -> &'static str {
        "parallel-cpu"
    }
    fn run_phase<A: ActorClass, const C: usize>(&self, work: PhaseWork<'_, A, C>) -> u64 {
        let n = work.states.len();
        if self.workers <= 1 || n == 0 {
            return process_range(
                work.class,
                work.tick,
                0,
                work.states,
                work.mailboxes,
                work.headers,
                work.outboxes,
                work.hlcs,
                work.drop_returns,
            );
        }
        let w = self.workers.min(n);
        let chunk = n.div_ceil(w);
        let class = work.class;
        let tick = work.tick;
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let zipped = work
                .states
                .chunks_mut(chunk)
                .zip(work.mailboxes.chunks_mut(chunk))
                .zip(work.headers.chunks_mut(chunk))
                .zip(work.outboxes.chunks_mut(chunk))
                .zip(work.hlcs.chunks_mut(chunk))
                .zip(work.drop_returns.chunks_mut(chunk));
            for (idx, (((((st, mb), hd), ob), hl), dr)) in zipped.enumerate() {
                let start = (idx * chunk) as u32;
                handles.push(s.spawn(move || {
                    process_range(class, tick, start, st, mb, hd, ob, hl, dr)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        })
    }

    fn deliver_all<M: Copy + Send, const C: usize>(&self, work: DeliverWork<'_, M, C>) -> u64 {
        let n = work.headers.len();
        if self.workers <= 1 || n < 2 {
            return deliver_sequential(work);
        }
        let w = self.workers.min(n);
        let s_chunk = n.div_ceil(w);
        let d_chunk = n.div_ceil(w);
        let actual_w = n.div_ceil(s_chunk);
        let actual_d = n.div_ceil(d_chunk);
        if actual_w <= 1 || actual_d <= 1 {
            return deliver_sequential(work);
        }

        let scratch = work.scratch;
        let needed_buckets = actual_w * actual_d;
        if scratch.buckets.len() != needed_buckets {
            scratch.buckets.resize_with(needed_buckets, Vec::new);
        }
        if scratch.shard_drops.len() != actual_d {
            scratch.shard_drops.resize_with(actual_d, Vec::new);
        }

        // Phase A: parallel sender scatter into worker-private destination buckets.
        // Preserves strictly ascending (sender_id, emit_idx) within every bucket.
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(actual_w);
            for (w_idx, (out_chunk, row)) in work
                .outboxes
                .chunks_mut(s_chunk)
                .zip(scratch.buckets.chunks_mut(actual_d))
                .enumerate()
            {
                let start_s = (w_idx * s_chunk) as u32;
                handles.push(scope.spawn(move || {
                    for b in row.iter_mut() {
                        b.clear();
                    }
                    for (local_s, outbox) in out_chunk.iter_mut().enumerate() {
                        if outbox.msgs.is_empty() {
                            continue;
                        }
                        let sender = start_s + local_s as u32;
                        for (emit_idx, (dst, msg)) in outbox.msgs.drain(..).enumerate() {
                            let d_shard = if actual_d == 2 {
                                usize::from((dst as usize) >= d_chunk)
                            } else {
                                (dst as usize) / d_chunk
                            };
                            row[d_shard].push((sender, emit_idx as u32, dst, msg));
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });

        // Transpose Vec headers (zero element copy) from row-major [w][d] to
        // column-major [d][w] so each destination shard exclusively owns its
        // input buckets (requiring only `M: Send`, never `M: Sync`).
        type BucketCol<Msg> = Vec<Vec<(u32, u32, u32, Msg)>>;
        let mut cols: Vec<BucketCol<M>> = (0..actual_d)
            .map(|d_idx| {
                (0..actual_w)
                    .map(|w_idx| std::mem::take(&mut scratch.buckets[w_idx * actual_d + d_idx]))
                    .collect()
            })
            .collect();

        // Phase B: parallel sharded delivery into disjoint destination slices.
        // Each destination shard drains workers 0..actual_w in ascending order,
        // reproducing canonical (sender_id, emit_idx) order at every mailbox.
        let dropped_this_tick: u64 = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(actual_d);
            for (d_idx, (((my_headers, my_mailboxes), my_drops), my_col)) in work
                .headers
                .chunks_mut(d_chunk)
                .zip(work.mailboxes.chunks_mut(d_chunk))
                .zip(scratch.shard_drops.iter_mut())
                .zip(cols.iter_mut())
                .enumerate()
            {
                let d_start = d_idx * d_chunk;
                handles.push(scope.spawn(move || {
                    my_drops.clear();
                    let mut shard_dropped = 0u64;
                    for bucket in my_col.iter() {
                        for &(sender, emit_idx, dst, msg) in bucket {
                            let local = (dst as usize) - d_start;
                            let header = &mut my_headers[local];
                            if header.pending() >= C as u64 {
                                header.dropped_overflow += 1;
                                shard_dropped += 1;
                                my_drops.push((sender, emit_idx, msg));
                            } else {
                                let slot = (header.head & header.mask as u64) as usize;
                                header.head += 1;
                                my_mailboxes[local].put(slot, msg);
                            }
                        }
                    }
                    shard_dropped
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });

        // Restore Vec headers into scratch so heap capacities are reused next tick.
        for (d_idx, mut col) in cols.into_iter().enumerate() {
            for (w_idx, bucket) in col.drain(..).enumerate() {
                scratch.buckets[w_idx * actual_d + d_idx] = bucket;
            }
        }

        // Phase C (cold path): restore exact canonical drop_returns[sender] order
        // if any message overflowed across any shard.
        if dropped_this_tick > 0 {
            scratch.merged_drops.clear();
            for sd in &mut scratch.shard_drops {
                scratch.merged_drops.append(sd);
            }
            scratch
                .merged_drops
                .sort_unstable_by_key(|&(sender, emit_idx, _)| (sender, emit_idx));
            for (sender, _, msg) in scratch.merged_drops.drain(..) {
                work.drop_returns[sender as usize].push(msg);
            }
        }

        dropped_this_tick
    }
}
