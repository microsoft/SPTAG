"""Compound cut oracle. Inputs are observations, never commands to repair TiKV.

A native binding must decode the production intent/references from independent
store reads, not from caller IPC. There is no such format in the current build.
"""
from dataclasses import dataclass


class CoverageError(ValueError):
    """Unverified boundary: do not kill, and do not issue a behavior verdict."""


class SafetyError(ValueError):
    """Observed state contradicts the job's independently decoded plan."""


def need(condition, reason):
    if not condition:
        raise CoverageError(reason)


def safe(condition, reason):
    if not condition:
        raise SafetyError(reason)


@dataclass(frozen=True)
class Plan:
    job: str
    operation: str
    # Sets of (head, immutable posting generation) for the affected heads.
    old: frozenset
    new: frozenset
    events: frozenset  # stable per-shard event identities and contents
    prior: frozenset   # exact live VID/version/payload records


@dataclass(frozen=True)
class View:
    plan: Plan
    phase: str                 # prepared, committed or aborted
    refs: frozenset            # authoritative references, not mere key presence
    physical: dict             # affected generation -> digest of independently read bytes
    published: tuple           # decoded durable entries for this job on all shards
    reachable: frozenset       # exact records through authoritative refs
    other_bytes: dict          # unaffected generation -> bytes (quiescent fixture)
    pending: frozenset         # durable work still outstanding for this job


@dataclass(frozen=True)
class Pause:
    actor: str                 # immutable container ID
    job: str
    boundary: str              # from a held native job scope, not a filename
    generation: tuple = ()     # decoded conditional cleanup target


def check_view(v, plan):
    need(v.plan == plan, "different structural job/plan")
    need(v.phase in ("prepared", "committed", "aborted"), "unreadable decision")
    refs = plan.new if v.phase == "committed" else plan.old
    safe(v.refs == refs and refs <= v.physical.keys(), "mixed or unreadable live references")
    safe(plan.prior == v.reachable, "live VID/version/payload projection changed")
    published = set(v.published)
    safe(len(v.published) == len(published) and published <= plan.events,
         "duplicate or unexpected topology publication")
    safe(not published or v.phase == "committed", "undecided job published")


def decision_boundary(side, point):
    need(side in ("pre", "post"), "unknown cut")
    expected = "before-decision" if side == "pre" else "after-decision-before-publication"
    need(point == expected, f"observed {point}, required {expected}")


def first_cut(op, side, owner, pause, view):
    decision_boundary(side, pause.boundary)
    p = view.plan
    need(op in ("split", "merge") and side in ("pre", "post"), "unknown cut")
    need(p.operation == op and p.job and p.prior and p.events and p.old and p.new
         and p.new - p.old and p.old - p.new, "incomplete durable generation plan")
    need(pause.actor == owner and pause.job == p.job, "not this owner's job")
    need(view.phase == ("prepared" if side == "pre" else "committed")
         and not view.published, "wrong durable decision/publication cut")
    need(p.old | p.new <= view.physical.keys(), "generations not independently observed")
    check_view(view, p)


def second_cut(owner, replacement, pause, first, before, now):
    need(owner != replacement and pause.actor == replacement
         and pause.boundary == "native-reclaim-succeeded-before-progress",
         "not held after this job's native replacement reclaim")
    p = first.plan
    need(pause.job == p.job, "not reclaiming this job")
    check_view(before, p)
    need(now.phase in ("committed", "aborted"), "cleanup outcome not established")
    check_view(now, p)
    safe(now.phase == before.phase and (first.phase != "committed" or now.phase == "committed"),
         "decision reversed")
    discard = p.old - p.new if now.phase == "committed" else p.new - p.old
    need(pause.generation in discard & before.physical.keys() and pause.generation in now.pending,
         "no attributable in-flight reclaim")
    safe(now.physical == {g: digest for g, digest in before.physical.items() if g != pause.generation},
         "wrong reclaim effect")
    safe(all(first.physical.get(g) == digest for g, digest in before.physical.items()),
         "generation contents changed on first takeover")
    safe(now.other_bytes == before.other_bytes == first.other_bytes, "unrelated generation changed")


def completion(cleanup, final, peer_refs_and_records):
    p = cleanup.plan
    check_view(final, p)
    safe(final.phase == cleanup.phase, "second recovery changed decision")
    safe(final.physical == {g: cleanup.physical[g] for g in final.refs},
         "orphan or changed live generation after second takeover")
    safe(not final.pending, "unfinished recovery work remains")
    expected_events = p.events if final.phase == "committed" else frozenset()
    safe(set(final.published) == expected_events, "publication incomplete")
    safe(final.other_bytes == cleanup.other_bytes, "cleanup altered unrelated bytes")
    need(len(peer_refs_and_records) >= 2, "replacement and peer readbacks required")
    for refs, rows in peer_refs_and_records.values():
        safe(refs == final.refs and p.prior == rows, "serving projection did not converge")


def exercise(hosts, op, side):
    """Ordering contract for a native binding (see README); fail closed at each cut."""
    need(hosts.private_internal_network_and_disjoint_disks(), "not a private fixture")
    owner, held, first = hosts.pause_at_decision(op, side)
    first_cut(op, side, owner, held, first)
    hosts.kill_and_verify_exit137(owner)
    replacement = hosts.start_from_seed()
    held, before, now = hosts.pause_in_native_reclaim(replacement, first.plan.job)
    second_cut(owner, replacement, held, first, before, now)
    hosts.kill_and_verify_exit137(replacement)
    last = hosts.start_from_seed()
    need(last not in (owner, replacement), "no second replacement")
    final, peers = hosts.observe_native_completion(last, first.plan.job)
    need(last in peers and owner not in peers and replacement not in peers,
         "wrong serving actors")
    completion(now, final, peers)
