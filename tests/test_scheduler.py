from __future__ import annotations

import asyncio

import pytest

from basalt_swarm.adapter import BackendMode, BackendSnapshot, SlotSnapshot
from basalt_swarm.config import RouterSettings
from basalt_swarm.scheduler import AdmissionRequest, SwarmScheduler
from basalt_swarm.tiers import ContextTier
from basalt_swarm.tokenizer import PrefixSignature


def _sig(tag: str, tokens: int) -> PrefixSignature:
    h = tag.encode("utf-8").ljust(16, b"\x00")[:16]
    return PrefixSignature(turn_hashes=(h,), cumulative_tokens=(tokens,))


def _stock_streamed_snap(n_slots: int = 5) -> BackendSnapshot:
    return BackendSnapshot(
        healthy=True,
        loaded=True,
        mode=BackendMode.STOCK_STREAMED,
        model_id="qwen4",
        max_context=1_048_576,
        elastic_kv_ceiling=None,
        serving_slots=n_slots,
        running_slots=0,
        queued_slots=0,
        slots=tuple(
            SlotSnapshot(id=i, n_ctx=1_048_576, tier=ContextTier.T1M, state="idle", is_processing=False, ctx_used=0)
            for i in range(n_slots)
        ),
    )


def _stock_elastic_snap(n_slots: int = 12, ceiling: int = 1_490_944) -> BackendSnapshot:
    return BackendSnapshot(
        healthy=True,
        loaded=True,
        mode=BackendMode.STOCK_ELASTIC,
        model_id="qwen4",
        max_context=1_048_576,
        elastic_kv_ceiling=ceiling,
        serving_slots=n_slots,
        running_slots=0,
        queued_slots=0,
        slots=tuple(
            SlotSnapshot(id=i, n_ctx=1_048_576, tier=ContextTier.T1M, state="idle", is_processing=False, ctx_used=0)
            for i in range(n_slots)
        ),
    )


def _tiered_fork_snap() -> BackendSnapshot:
    slots = (
        *(
            SlotSnapshot(
                id=i,
                n_ctx=1_048_576,
                tier=ContextTier.T1M,
                state="idle",
                is_processing=False,
                ctx_used=0,
                reservation_class="guaranteed",
            )
            for i in range(4)
        ),
        *(
            SlotSnapshot(
                id=i,
                n_ctx=524_288,
                tier=ContextTier.T512K,
                state="idle",
                is_processing=False,
                ctx_used=0,
                reservation_class="best_effort",
            )
            for i in range(4, 6)
        ),
        *(
            SlotSnapshot(
                id=i,
                n_ctx=262_144,
                tier=ContextTier.T256K,
                state="idle",
                is_processing=False,
                ctx_used=0,
                reservation_class="best_effort",
            )
            for i in range(6, 10)
        ),
    )
    return BackendSnapshot(
        healthy=True,
        loaded=True,
        mode=BackendMode.TIERED_FORK,
        model_id="qwen4",
        max_context=1_048_576,
        elastic_kv_ceiling=None,
        serving_slots=10,
        running_slots=0,
        queued_slots=0,
        slots=slots,
    )


async def test_stock_streamed_isolates_4_1m_lanes_and_fast_bypasses_1m_queue() -> None:
    sched = SwarmScheduler(RouterSettings(guaranteed_1m_slots=4, stock_pin_lanes=True))
    sched.update_snapshot(_stock_streamed_snap(5))

    # Occupy all 4 guaranteed 1m lanes (once each finishes prefill / starts decoding)
    leases_1m = []
    for i in range(4):
        lease = await sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=900_000,
                required_tokens=904_096,
                session_id=f"arch-{i}",
                prefix=_sig(f"a{i}", 900_000),
            )
        )
        assert lease.lane_id.startswith("swarm-lane-1m-")
        assert lease.pin_session is True
        await sched.mark_decoding(lease.lease_id)
        leases_1m.append(lease)

    # A 5th 1m request must queue (cannot steal the 5th fast lane!)
    queued_1m = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=800_000,
                required_tokens=804_096,
                session_id="arch-overflow",
                prefix=_sig("ovf", 800_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not queued_1m.done()
    assert sched.queue_depth(ContextTier.T1M) == 1

    # Meanwhile a 256k tool call MUST bypass the queued 1m request and get the fast lane immediately!
    fast_lease = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=4_000,
                required_tokens=8_096,
                session_id="tool-1",
                prefix=_sig("t1", 4_000),
            )
        ),
        timeout=0.5,
    )
    assert fast_lease.lane_id == "swarm-lane-fast-0"
    assert fast_lease.pin_session is True
    assert not queued_1m.done()

    # Release fast lease, then release one 1m lease -> queued 1m wakes up
    await sched.release(fast_lease)
    await sched.release(leases_1m[0])
    fifth_lease = await asyncio.wait_for(queued_1m, timeout=0.5)
    assert fifth_lease.lane_id == leases_1m[0].lane_id

    for lease in (*leases_1m[1:], fifth_lease):
        await sched.release(lease)


async def test_shortest_prefill_first_and_aging_prevent_starvation() -> None:
    now = [100.0]
    sched = SwarmScheduler(
        RouterSettings(guaranteed_1m_slots=1, aging_512k_s=5.0, aging_1m_s=10.0),
        clock=lambda: now[0],
    )
    # 2 slots total -> 1 lane for 1m, 1 fast lane shared by 512k/256k
    sched.update_snapshot(_stock_streamed_snap(2))

    # Saturate fast lane first
    blocker = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T256K,
            prompt_tokens=10_000,
            required_tokens=14_096,
            session_id="s0",
            prefix=_sig("s0", 10_000),
        )
    )

    order: list[str] = []

    async def waiter(name: str, tier: ContextTier, prompt_toks: int) -> None:
        lease = await sched.acquire(
            AdmissionRequest(
                tier=tier,
                prompt_tokens=prompt_toks,
                required_tokens=prompt_toks + 1024,
                session_id=name,
                prefix=_sig(name, prompt_toks),
            )
        )
        order.append(name)
        await sched.release(lease)

    # Enqueue in reverse priority order: 512k first, long 256k second, short 256k third
    t_512 = asyncio.create_task(waiter("mid-512k", ContextTier.T512K, 300_000))
    await asyncio.sleep(0.005)
    t_256_long = asyncio.create_task(waiter("long-256k", ContextTier.T256K, 120_000))
    await asyncio.sleep(0.005)
    t_256_short = asyncio.create_task(waiter("short-256k", ContextTier.T256K, 2_000))
    await asyncio.sleep(0.005)

    # Advance clock past aging_512k_s? No, at +1s short-256k must go first, then long-256k;
    # EXCEPT if clock jumps +6s before release, aged 512k beats long-256k? Let's test both!
    await sched.release(blocker)
    await asyncio.gather(t_512, t_256_long, t_256_short)
    assert order == ["short-256k", "long-256k", "mid-512k"]

    # Now test aging: 512k aged past aging_512k_s beats newly arrived 256k
    order.clear()
    blocker2 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T256K,
            prompt_tokens=1_000,
            required_tokens=2_000,
            session_id="b2",
            prefix=_sig("b2", 1_000),
        )
    )
    t_old_512 = asyncio.create_task(waiter("aged-512k", ContextTier.T512K, 300_000))
    await asyncio.sleep(0.005)
    now[0] += 8.0  # > aging_512k_s (5.0)
    t_new_256 = asyncio.create_task(waiter("fresh-256k", ContextTier.T256K, 2_000))
    await asyncio.sleep(0.005)
    await sched.release(blocker2)
    await asyncio.gather(t_old_512, t_new_256)
    assert order == ["aged-512k", "fresh-256k"]


async def test_stock_elastic_mode_enforces_token_ceiling_without_blocking_small_fitters() -> None:
    # Ceiling 1,490,944 * 0.88 = 1,312,030
    sched = SwarmScheduler(RouterSettings(elastic_headroom_ratio=0.88))
    sched.update_snapshot(_stock_elastic_snap(12, 1_490_944))

    lease_1 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=900_000,
            required_tokens=904_096,
            session_id="big-1",
            prefix=_sig("big1", 900_000),
        )
    )

    # A second 900K request (904,096 + 904,096 > 1,312,030) MUST wait in queue
    big2_task = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=900_000,
                required_tokens=904_096,
                session_id="big-2",
                prefix=_sig("big2", 900_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not big2_task.done()

    # A 100K tool request fits comfortably under 1,312,030 (904,096 + 104,096 = 1,008,192) -> admits immediately!
    small_lease = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=100_000,
                required_tokens=104_096,
                session_id="small-1",
                prefix=_sig("sm1", 100_000),
            )
        ),
        timeout=0.5,
    )
    assert small_lease.pin_session is False  # Elastic mode forwards real client session affinity!
    assert small_lease.lane_id == "small-1"

    await sched.release(small_lease)
    await sched.release(lease_1)
    lease_2 = await asyncio.wait_for(big2_task, timeout=0.5)
    await sched.release(lease_2)


async def test_tiered_fork_mode_routes_smallest_tier_and_protects_guaranteed_1m_slots() -> None:
    sched = SwarmScheduler(RouterSettings(allow_spill_up=True, large_prefill_yield_wait_s=0.0))
    sched.update_snapshot(_tiered_fork_snap())

    # 4 x 256k requests fill slots 6..9; 5th 256k spills up to best_effort 512k slot 4 or 5, NEVER guaranteed 1m!
    leases = []
    for i in range(6):
        lease = await sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=50_000,
                required_tokens=54_096,
                session_id=f"fast-{i}",
                prefix=_sig(f"f{i}", 50_000),
            )
        )
        await sched.mark_decoding(lease.lease_id)
        leases.append(lease)
        assert lease.target_slot_id in {4, 5, 6, 7, 8, 9}

    # 7th 256k request must queue rather than touching guaranteed 1m slots 0..3!
    queued_256 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=10_000,
                required_tokens=14_096,
                session_id="fast-6",
                prefix=_sig("f6", 10_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not queued_256.done()

    # Guaranteed 1m slot 0..3 is still immediately available for a 1m request!
    g_lease = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=900_000,
                required_tokens=904_096,
                session_id="arch-0",
                prefix=_sig("a0", 900_000),
            )
        ),
        timeout=0.5,
    )
    assert g_lease.target_slot_id in {0, 1, 2, 3}

    await sched.release(g_lease)
    await sched.release(leases[0])
    l7 = await asyncio.wait_for(queued_256, timeout=0.5)
    for lease in (*leases[1:], l7):
        await sched.release(lease)


async def test_prefix_affinity_selects_warm_lane_and_cancelled_waiter_releases_cleanly() -> None:
    sched = SwarmScheduler(RouterSettings(guaranteed_1m_slots=2))
    sched.update_snapshot(_stock_streamed_snap(4))  # 2 x 1m, 2 x fast

    shared_p = PrefixSignature(
        turn_hashes=(b"sys".ljust(16, b"0"), b"turn1".ljust(16, b"0")),
        cumulative_tokens=(5000, 15000),
    )
    l1 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T256K,
            prompt_tokens=15_500,
            required_tokens=17_000,
            session_id="sA",
            prefix=shared_p,
        )
    )
    warm_lane = l1.lane_id
    await sched.release(l1)

    # New session sharing the exact prefix should pick warm_lane over the cold fast lane
    l2 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T256K,
            prompt_tokens=16_000,
            required_tokens=18_000,
            session_id="sB",
            prefix=PrefixSignature(
                turn_hashes=(b"sys".ljust(16, b"0"), b"turn1".ljust(16, b"0"), b"turn2b".ljust(16, b"0")),
                cumulative_tokens=(5000, 15000, 16000),
            ),
        )
    )
    assert l2.lane_id == warm_lane

    # Saturate second fast lane, queue a 3rd, and cancel it cleanly
    l3 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T256K,
            prompt_tokens=1_000,
            required_tokens=2_000,
            session_id="sC",
            prefix=_sig("sc", 1_000),
        )
    )
    wait_task = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=1_000,
                required_tokens=2_000,
                session_id="sD",
                prefix=_sig("sd", 1_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert sched.queue_depth(ContextTier.T256K) == 1
    wait_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wait_task
    assert sched.queue_depth(ContextTier.T256K) == 0

    await sched.release(l2)
    await sched.release(l3)


async def test_stock_elastic_large_prefill_cap_and_fast_reserve_protect_256k() -> None:
    sched = SwarmScheduler(
        RouterSettings(
            elastic_fast_reserve_slots=2,
            elastic_max_large_prefills=2,
            large_prefill_tokens=4096,
        )
    )
    sched.update_snapshot(_stock_elastic_snap(6, 1_490_944))

    # First 2 large 1M prefills enter immediately; 3rd queues until one finishes prefill (mark_decoding)
    l1 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=40_000,
            required_tokens=44_096,
            session_id="e1",
            prefix=_sig("e1", 40_000),
        )
    )
    l2 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=40_000,
            required_tokens=44_096,
            session_id="e2",
            prefix=_sig("e2", 40_000),
        )
    )
    t3 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=40_000,
                required_tokens=44_096,
                session_id="e3",
                prefix=_sig("e3", 40_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not t3.done()

    # Meanwhile 256k tool runners enter immediately using the unreserved slots
    fast = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=400,
                required_tokens=1_024,
                session_id="tool-e1",
                prefix=_sig("te1", 400),
            )
        ),
        timeout=0.5,
    )
    assert not t3.done()

    # Once l1 starts decoding, t3 admits immediately even though l1 stays active
    await sched.mark_decoding(l1.lease_id)
    l3 = await asyncio.wait_for(t3, timeout=0.5)
    await sched.mark_decoding(l2.lease_id)
    await sched.mark_decoding(l3.lease_id)

    # Release fast -> total=3 (all 1M). Adding l4 reaches (6 - 2) = 4 non-256k, so 5th 1M must queue for fast reserve!
    await sched.release(fast)
    l4 = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=40_000,
                required_tokens=44_096,
                session_id="e4",
                prefix=_sig("e4", 40_000),
            )
        ),
        timeout=0.5,
    )
    await sched.mark_decoding(l4.lease_id)

    t5 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=40_000,
                required_tokens=44_096,
                session_id="e5",
                prefix=_sig("e5", 40_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not t5.done()

    # Two 256k tool calls still immediately consume the 2 reserved fast slots!
    f1 = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=400,
                required_tokens=1_024,
                session_id="tf1",
                prefix=_sig("tf1", 400),
            )
        ),
        timeout=0.5,
    )
    f2 = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=400,
                required_tokens=1_024,
                session_id="tf2",
                prefix=_sig("tf2", 400),
            )
        ),
        timeout=0.5,
    )
    assert not t5.done()

    await sched.release(l1)
    l5 = await asyncio.wait_for(t5, timeout=0.5)
    for x in (l2, l3, l4, l5, f1, f2):
        await sched.release(x)


async def test_stock_streamed_defers_large_512k_prefill_while_1m_lanes_prefill() -> None:
    sched = SwarmScheduler(
        RouterSettings(guaranteed_1m_slots=4, max_concurrent_large_prefills=2, large_prefill_tokens=4096)
    )
    sched.update_snapshot(_stock_streamed_snap(5))

    # Occupy 2 1M lanes in active prefill
    m1 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=40_000,
            required_tokens=44_096,
            session_id="m1",
            prefix=_sig("m1", 40_000),
        )
    )
    m2 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=40_000,
            required_tokens=44_096,
            session_id="m2",
            prefix=_sig("m2", 40_000),
        )
    )

    # Large 512k prefill defers on fast-0 while 2 x 1M are actively prefilling
    t_512 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T512K,
                prompt_tokens=20_000,
                required_tokens=24_096,
                session_id="r512",
                prefix=_sig("r512", 20_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not t_512.done()

    # Short 256k tool runner immediately runs on fast-0 without waiting behind 20k prefill!
    tool = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=400,
                required_tokens=1_024,
                session_id="tool-fast",
                prefix=_sig("tfast", 400),
            )
        ),
        timeout=0.5,
    )
    await sched.release(tool)
    assert not t_512.done()

    await sched.mark_decoding(m1.lease_id)
    r512 = await asyncio.wait_for(t_512, timeout=0.5)
    for x in (m1, m2, r512):
        await sched.release(x)


async def test_large_prefill_yields_to_queued_256k_up_to_fair_wait_cap() -> None:
    now = [0.0]
    sched = SwarmScheduler(
        RouterSettings(
            guaranteed_1m_slots=4,
            max_concurrent_large_prefills=1,
            large_prefill_tokens=4096,
            large_prefill_yield_wait_s=20.0,
        ),
        clock=lambda: now[0],
    )
    sched.update_snapshot(_stock_streamed_snap(5))

    m0 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=40_000,
            required_tokens=44_096,
            session_id="m0",
            prefix=_sig("m0", 40_000),
        )
    )
    f0 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T256K,
            prompt_tokens=300,
            required_tokens=1_024,
            session_id="f0",
            prefix=_sig("f0", 300),
        )
    )

    # Queue second 1M (arrived at t=0.0) and queued 256k burst (waiting on fast-0)
    t_m1 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=40_000,
                required_tokens=44_096,
                session_id="m1",
                prefix=_sig("m1", 40_000),
            )
        )
    )
    t_f1 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=300,
                required_tokens=1_024,
                session_id="f1",
                prefix=_sig("f1", 300),
            )
        )
    )
    await asyncio.sleep(0.01)

    # Even after m0 finishes prefill at t=8s, m1 MUST yield while 256k is queued (wait 8s < 20s)!
    now[0] = 8.0
    await sched.mark_decoding(m0.lease_id)
    await asyncio.sleep(0.01)
    assert not t_m1.done()

    # Release f0 -> f1 runs immediately; once 256k queue empties, m1 launches immediately!
    await sched.release(f0)
    f1 = await asyncio.wait_for(t_f1, timeout=0.5)
    m1 = await asyncio.wait_for(t_m1, timeout=0.5)

    # Also verify anti-starvation cap: after wait >= 20s, m2 MUST NOT yield even if 256k stays queued
    await sched.mark_decoding(m1.lease_id)
    m_block = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=40_000,
            required_tokens=44_096,
            session_id="mb",
            prefix=_sig("mb", 40_000),
        )
    )
    t_m2 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=40_000,
                required_tokens=44_096,
                session_id="m2",
                prefix=_sig("m2", 40_000),
            )
        )
    )
    t_f2 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=300,
                required_tokens=1_024,
                session_id="f2",
                prefix=_sig("f2", 300),
            )
        )
    )
    await asyncio.sleep(0.01)
    now[0] = 30.0  # waited 22s >= 20s yield cap
    await sched.mark_decoding(m_block.lease_id)
    m2 = await asyncio.wait_for(t_m2, timeout=0.5)

    await sched.release(f1)
    f2 = await asyncio.wait_for(t_f2, timeout=0.5)
    for x in (m0, m1, m_block, m2, f2):
        await sched.release(x)


async def test_tiered_fork_mode_caps_concurrent_large_prefills_for_256k_headroom() -> None:
    sched = SwarmScheduler(RouterSettings(large_prefill_tokens=4096, max_concurrent_large_prefills=1))
    sched.update_snapshot(_tiered_fork_snap())

    # First large 1m prefill enters immediately on slot 0.
    m0 = await sched.acquire(
        AdmissionRequest(
            tier=ContextTier.T1M,
            prompt_tokens=20_000,
            required_tokens=24_096,
            session_id="tf-m0",
            prefix=_sig("tf-m0", 20_000),
        )
    )
    assert m0.target_slot_id == 0

    # Second large 1m prefill MUST wait while m0 is still prefilling (preventing prefill-queue flooding).
    t_m1 = asyncio.create_task(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T1M,
                prompt_tokens=20_000,
                required_tokens=24_096,
                session_id="tf-m1",
                prefix=_sig("tf-m1", 20_000),
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not t_m1.done()

    # Meanwhile a short 256k tool call MUST bypass the queued 1m prefill immediately on a 256k slot!
    fast = await asyncio.wait_for(
        sched.acquire(
            AdmissionRequest(
                tier=ContextTier.T256K,
                prompt_tokens=512,
                required_tokens=1_024,
                session_id="tf-tool",
                prefix=_sig("tf-tool", 512),
            )
        ),
        timeout=0.5,
    )
    assert fast.target_slot_id == 6
    assert not t_m1.done()

    # Once m0 starts decoding, t_m1 is admitted cleanly.
    await sched.mark_decoding(m0.lease_id)
    m1 = await asyncio.wait_for(t_m1, timeout=0.5)
    assert m1.target_slot_id == 1

    for x in (m0, m1, fast):
        await sched.release(x)
