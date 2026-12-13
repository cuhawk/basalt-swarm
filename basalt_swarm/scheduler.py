"""Context-tiered priority scheduler, atomic token reservations, and prefix affinity."""
from __future__ import annotations

import asyncio
import itertools
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from basalt_swarm.adapter import BackendMode, BackendSnapshot, SlotSnapshot
from basalt_swarm.config import RouterSettings
from basalt_swarm.tiers import ContextTier
from basalt_swarm.tokenizer import PrefixSignature, longest_shared_prefix_tokens


class BackendUnavailableError(RuntimeError):
    """Raised when the upstream Basalt server is unreachable or not yet loaded."""


@dataclass(frozen=True, slots=True)
class AdmissionRequest:
    """Scheduling metadata for one incoming request."""

    tier: ContextTier
    prompt_tokens: int
    required_tokens: int
    session_id: str | None
    prefix: PrefixSignature


@dataclass(frozen=True, slots=True)
class SlotLease:
    """Granted admission lease held until the upstream request finishes or cancels."""

    lease_id: int
    tier: ContextTier
    lane_id: str
    reserved_tokens: int
    pin_session: bool
    target_slot_id: int | None
    matched_prefix_tokens: int
    wait_s: float
    client_session_id: str | None


@dataclass(slots=True)
class _Waiter:
    seq: int
    request: AdmissionRequest
    enqueued_at: float
    future: asyncio.Future[SlotLease]


@dataclass(slots=True)
class _SessionRecord:
    tier: ContextTier
    last_lane: str | None
    last_seen: float


@dataclass(slots=True)
class _ActiveLease:
    lease: SlotLease
    prefix: PrefixSignature
    started_at: float
    prefilling: bool = False


class SwarmScheduler:
    """Priority + Shortest-Prefill-First admission controller with anti-starvation aging."""

    def __init__(
        self,
        settings: RouterSettings,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._snapshot: BackendSnapshot | None = None
        self._seq = itertools.count(1)
        self._lease_seq = itertools.count(1)
        self._lock = asyncio.Lock()
        self._waiters: list[_Waiter] = []
        self._active: dict[int, _ActiveLease] = {}
        self._active_lanes: dict[str, int] = {}
        self._active_slots: dict[int, int] = {}
        self._lane_prefixes: dict[str, PrefixSignature] = {}
        self._slot_prefixes: dict[int, PrefixSignature] = {}
        self._sessions: OrderedDict[str, _SessionRecord] = OrderedDict()

    @property
    def snapshot(self) -> BackendSnapshot | None:
        return self._snapshot

    def update_snapshot(self, snap: BackendSnapshot) -> None:
        self._snapshot = snap
        # Wake waiting tasks opportunistically if capacity changed
        if self._waiters:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            loop.call_soon(self._schedule_pump)

    def _schedule_pump(self) -> None:
        asyncio.create_task(self._pump_locked(), name="scheduler-pump")

    async def _pump_locked(self) -> None:
        async with self._lock:
            self._dispatch_ready_locked()

    def get_session_tier(self, session_id: str | None) -> ContextTier | None:
        if not session_id:
            return None
        rec = self._sessions.get(session_id)
        if rec is None:
            return None
        if self._clock() - rec.last_seen > self._settings.session_ttl_s:
            self._sessions.pop(session_id, None)
            return None
        self._sessions.move_to_end(session_id)
        return rec.tier

    def record_session_tier(
        self,
        session_id: str | None,
        tier: ContextTier,
        lane_id: str | None = None,
    ) -> None:
        if not session_id:
            return
        now = self._clock()
        prev = self._sessions.get(session_id)
        self._sessions[session_id] = _SessionRecord(
            tier=tier,
            last_lane=lane_id if lane_id is not None else (prev.last_lane if prev else None),
            last_seen=now,
        )
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > 4096:
            self._sessions.popitem(last=False)

    def queue_depth(self, tier: ContextTier | None = None) -> int:
        if tier is None:
            return len(self._waiters)
        return sum(1 for w in self._waiters if w.request.tier is tier)

    def active_count(self) -> int:
        return len(self._active)

    def _active_large_prefill_count(self) -> int:
        return sum(1 for entry in self._active.values() if entry.prefilling)

    def _active_non_256k_count(self) -> int:
        return sum(1 for entry in self._active.values() if entry.lease.tier is not ContextTier.T256K)

    def _large_prefill_blocked(
        self,
        req: AdmissionRequest,
        hit: int,
        limit: int,
        wait_s: float,
    ) -> bool:
        if req.tier is ContextTier.T256K:
            return False
        uncached = max(0, req.prompt_tokens - hit)
        if uncached <= self._settings.large_prefill_tokens:
            return False
        if limit > 0 and self._active_large_prefill_count() >= limit:
            return True
        tier_aging = self._settings.aging_512k_s if req.tier is ContextTier.T512K else self._settings.aging_1m_s
        yield_cap = (
            min(self._settings.large_prefill_yield_wait_s, tier_aging)
            if self._settings.large_prefill_yield_wait_s > 0.0
            else 0.0
        )
        return yield_cap > 0.0 and wait_s < yield_cap and self.queue_depth(ContextTier.T256K) > 0

    def reserved_tokens(self) -> int:
        return sum(entry.lease.reserved_tokens for entry in self._active.values())

    def stats_snapshot(self) -> dict[str, object]:
        return {
            "active_leases": len(self._active),
            "active_large_prefills": self._active_large_prefill_count(),
            "reserved_tokens": self.reserved_tokens(),
            "queue_total": len(self._waiters),
            "queue_by_tier": {
                tier.value: self.queue_depth(tier)
                for tier in (ContextTier.T256K, ContextTier.T512K, ContextTier.T1M)
            },
            "tracked_sessions": len(self._sessions),
            "active_lanes": sorted(self._active_lanes),
            "active_slots": sorted(self._active_slots),
        }

    def _stock_lane_names(self, snap: BackendSnapshot) -> tuple[list[str], list[str]]:
        total = max(1, snap.serving_slots)
        if total == 1:
            return ["swarm-lane-shared-0"], ["swarm-lane-shared-0"]
        g_count = min(max(1, self._settings.guaranteed_1m_slots), total - 1)
        f_count = total - g_count
        lanes_1m = [f"swarm-lane-1m-{i}" for i in range(g_count)]
        lanes_fast = [f"swarm-lane-fast-{i}" for i in range(f_count)]
        return lanes_1m, lanes_fast

    def _prefix_hit_for_lane(self, lane_id: str, prefix: PrefixSignature) -> int:
        prev = self._lane_prefixes.get(lane_id)
        if prev is None:
            return 0
        return longest_shared_prefix_tokens(prefix, prev)

    def _prefix_hit_for_slot(self, slot_id: int, prefix: PrefixSignature) -> int:
        prev = self._slot_prefixes.get(slot_id)
        if prev is None:
            return 0
        return longest_shared_prefix_tokens(prefix, prev)

    def _can_admit(
        self,
        req: AdmissionRequest,
        snap: BackendSnapshot,
        *,
        wait_s: float = 0.0,
    ) -> tuple[bool, str, bool, int | None, int]:
        """Return `(ok, lane_id, pin_session, target_slot_id, matched_prefix_tokens)`."""
        if snap.mode is BackendMode.STOCK_STREAMED:
            lanes_1m, lanes_fast = self._stock_lane_names(snap)
            candidates = lanes_1m if req.tier is ContextTier.T1M else lanes_fast
            idle = [lane for lane in candidates if lane not in self._active_lanes]
            if not idle:
                return False, "", False, None, 0
            rec = self._sessions.get(req.session_id) if req.session_id else None
            sticky_lane = rec.last_lane if rec and rec.last_lane in idle else None
            best_lane = max(
                idle,
                key=lambda lid: (
                    1 if lid == sticky_lane else 0,
                    self._prefix_hit_for_lane(lid, req.prefix),
                    -candidates.index(lid),
                ),
            )
            hit = self._prefix_hit_for_lane(best_lane, req.prefix)
            if self._large_prefill_blocked(req, hit, self._settings.max_concurrent_large_prefills, wait_s):
                return False, "", False, None, 0
            return True, best_lane, self._settings.stock_pin_lanes, None, hit

        if snap.mode is BackendMode.STOCK_ELASTIC:
            total_slots = max(1, snap.serving_slots)
            if len(self._active) >= total_slots:
                return False, "", False, None, 0
            reserve = min(self._settings.elastic_fast_reserve_slots, max(0, total_slots - 2)) if total_slots >= 4 else 0
            if (
                req.tier is not ContextTier.T256K
                and reserve > 0
                and self._active_non_256k_count() >= max(1, total_slots - reserve)
            ):
                return False, "", False, None, 0
            raw_ceiling = snap.elastic_kv_ceiling or snap.max_context
            safe_ceiling = int(raw_ceiling * self._settings.elastic_headroom_ratio)
            used_tokens = self.reserved_tokens()
            fits = (used_tokens + req.required_tokens <= safe_ceiling) or (
                not self._active and req.required_tokens <= raw_ceiling
            )
            if not fits:
                return False, "", False, None, 0
            lane_id = req.session_id or f"elastic-{len(self._active)}"
            best_hit = max(
                (self._prefix_hit_for_lane(lid, req.prefix) for lid in self._lane_prefixes),
                default=0,
            )
            if self._large_prefill_blocked(req, best_hit, self._settings.elastic_max_large_prefills, wait_s):
                return False, "", False, None, 0
            return True, lane_id, False, None, best_hit

        # BackendMode.TIERED_FORK
        eligible: list[tuple[int, SlotSnapshot]] = []
        for s in snap.slots:
            if s.id in self._active_slots:
                continue
            if s.tier is req.tier:
                eligible.append((0, s))
            elif (
                self._settings.allow_spill_up
                and s.tier.capacity > req.tier.capacity
                and s.reservation_class != "guaranteed"
            ):
                dist = 1 if s.tier is ContextTier.T512K else 2
                eligible.append((dist, s))
        if not eligible:
            return False, "", False, None, 0
        _, best_slot = min(
            eligible,
            key=lambda item: (
                item[0],
                -self._prefix_hit_for_slot(item[1].id, req.prefix),
                item[1].id,
            ),
        )
        hit = self._prefix_hit_for_slot(best_slot.id, req.prefix)
        if self._large_prefill_blocked(req, hit, self._settings.max_concurrent_large_prefills, wait_s):
            return False, "", False, None, 0
        lane_id = req.session_id or f"slot-{best_slot.id}"
        return True, lane_id, False, best_slot.id, hit

    def _effective_priority(self, waiter: _Waiter, now: float, matched_prefix: int) -> tuple[float, int, int]:
        wait_s = max(0.0, now - waiter.enqueued_at)
        tier = waiter.request.tier
        score = float(tier.priority)
        if tier is ContextTier.T512K and wait_s >= self._settings.aging_512k_s:
            score += 150.0 + (wait_s - self._settings.aging_512k_s)
        elif tier is ContextTier.T1M and wait_s >= self._settings.aging_1m_s:
            score += 250.0 + (wait_s - self._settings.aging_1m_s)
        uncached = max(0, waiter.request.prompt_tokens - matched_prefix)
        # Higher priority score first; on tie, shortest uncached prefill first; then FIFO seq.
        return (score, -uncached, -waiter.seq)

    def _issue_lease_locked(
        self,
        req: AdmissionRequest,
        lane_id: str,
        pin_session: bool,
        target_slot_id: int | None,
        matched_prefix: int,
        wait_s: float,
    ) -> SlotLease:
        lease_id = next(self._lease_seq)
        lease = SlotLease(
            lease_id=lease_id,
            tier=req.tier,
            lane_id=lane_id,
            reserved_tokens=req.required_tokens,
            pin_session=pin_session,
            target_slot_id=target_slot_id,
            matched_prefix_tokens=matched_prefix,
            wait_s=wait_s,
            client_session_id=req.session_id,
        )
        uncached = max(0, req.prompt_tokens - matched_prefix)
        self._active[lease_id] = _ActiveLease(
            lease=lease,
            prefix=req.prefix,
            started_at=self._clock(),
            prefilling=uncached > self._settings.large_prefill_tokens,
        )
        if pin_session or (self._snapshot and self._snapshot.mode is BackendMode.STOCK_STREAMED):
            self._active_lanes[lane_id] = lease_id
        if target_slot_id is not None:
            self._active_slots[target_slot_id] = lease_id
            self._slot_prefixes[target_slot_id] = req.prefix
        self._lane_prefixes[lane_id] = req.prefix
        if req.session_id:
            self.record_session_tier(req.session_id, req.tier, lane_id)
        return lease

    def _dispatch_ready_locked(self) -> None:
        snap = self._snapshot
        if snap is None or not snap.healthy or not snap.loaded:
            return
        now = self._clock()
        while self._waiters:
            best_idx: int | None = None
            best_key: tuple[float, int, int] | None = None
            best_admit: tuple[str, bool, int | None, int] | None = None

            for idx, w in enumerate(self._waiters):
                if w.future.done():
                    continue
                ok, lane_id, pin_session, slot_id, hit = self._can_admit(
                    w.request,
                    snap,
                    wait_s=max(0.0, now - w.enqueued_at),
                )
                if not ok:
                    continue
                prio = self._effective_priority(w, now, hit)
                if best_key is None or prio > best_key:
                    best_key = prio
                    best_idx = idx
                    best_admit = (lane_id, pin_session, slot_id, hit)

            if best_idx is None or best_admit is None:
                break

            waiter = self._waiters.pop(best_idx)
            lane_id, pin_session, slot_id, hit = best_admit
            wait_s = max(0.0, now - waiter.enqueued_at)
            lease = self._issue_lease_locked(
                waiter.request,
                lane_id,
                pin_session,
                slot_id,
                hit,
                wait_s,
            )
            waiter.future.set_result(lease)

    async def acquire(self, request: AdmissionRequest) -> SlotLease:
        """Reserve an execution lane/slot and token budget, queueing if saturated."""
        loop = asyncio.get_running_loop()
        waiter: _Waiter | None = None
        fut: asyncio.Future[SlotLease] | None = None
        try:
            async with self._lock:
                snap = self._snapshot
                if snap is None or not snap.healthy or not snap.loaded:
                    raise BackendUnavailableError("upstream Basalt backend is not ready")
                if not self._waiters:
                    ok, lane_id, pin_session, slot_id, hit = self._can_admit(request, snap)
                    if ok:
                        return self._issue_lease_locked(request, lane_id, pin_session, slot_id, hit, 0.0)
                fut = loop.create_future()
                waiter = _Waiter(
                    seq=next(self._seq),
                    request=request,
                    enqueued_at=self._clock(),
                    future=fut,
                )
                self._waiters.append(waiter)
                self._dispatch_ready_locked()
                if fut.done():
                    return fut.result()

            return await fut
        except asyncio.CancelledError:
            async with self._lock:
                if waiter is not None and waiter in self._waiters:
                    self._waiters.remove(waiter)
                if fut is not None and fut.done() and not fut.cancelled():
                    # Lease raced with cancellation: release it immediately.
                    self._release_locked(fut.result())
                self._dispatch_ready_locked()
            raise

    def _release_locked(self, lease: SlotLease) -> None:
        entry = self._active.pop(lease.lease_id, None)
        if entry is None:
            return
        if self._active_lanes.get(lease.lane_id) == lease.lease_id:
            self._active_lanes.pop(lease.lane_id, None)
        if lease.target_slot_id is not None and self._active_slots.get(lease.target_slot_id) == lease.lease_id:
            self._active_slots.pop(lease.target_slot_id, None)

    async def mark_decoding(self, lease_id: int) -> None:
        """Transition a lease out of large prefill once first output token arrives."""
        async with self._lock:
            entry = self._active.get(lease_id)
            if entry is not None and entry.prefilling:
                entry.prefilling = False
                self._dispatch_ready_locked()

    async def release(self, lease: SlotLease) -> None:
        """Release a held lease and admit the highest-priority eligible waiter."""
        async with self._lock:
            self._release_locked(lease)
            self._dispatch_ready_locked()
