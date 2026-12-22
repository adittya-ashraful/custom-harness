"""DAG validation (cycle detection) and dependency unlocking for durable sub-agent tasks."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence

from harness.agent_server.subtasks.models import (
    DAGCycleError,
    SubtaskRecord,
    SubtaskSpecInput,
)


def validate_subtask_dag(
    specs: Sequence[SubtaskSpecInput],
    *,
    existing_ids: Iterable[str] = (),
) -> list[str]:
    """Validate that a batch of `SubtaskSpecInput` forms an acyclic DAG.

    Dependencies in `spec.depends_on` may refer to:
    - A sibling's `idempotency_key` (or `task_id`) within the same batch.
    - A pre-existing `task_id` in `existing_ids`.

    Returns topological execution order of batch idempotency keys, or raises
    `DAGCycleError` if any self-loop, missing reference, or cycle is detected.
    """
    if not specs:
        return []

    existing_set = {str(x).strip() for x in existing_ids if str(x).strip()}
    node_keys: list[str] = []
    key_set: set[str] = set()
    alias_to_key: dict[str, str] = {}

    for spec in specs:
        ikey = spec.resolved_idempotency_key()
        if ikey in key_set:
            raise DAGCycleError(
                f"Duplicate idempotency_key {ikey!r} within the same subtask batch."
            )
        key_set.add(ikey)
        node_keys.append(ikey)
        alias_to_key[ikey] = ikey
        if spec.task_id is not None:
            alias_to_key[str(spec.task_id)] = ikey

    in_degree: dict[str, int] = {k: 0 for k in node_keys}
    dependents: dict[str, list[str]] = {k: [] for k in node_keys}

    for spec, ikey in zip(specs, node_keys, strict=True):
        seen_deps: set[str] = set()
        for raw_dep in spec.depends_on:
            dep = str(raw_dep).strip()
            if not dep:
                continue
            if dep in alias_to_key:
                target_key = alias_to_key[dep]
                if target_key == ikey:
                    raise DAGCycleError(f"Subtask {ikey!r} cannot depend on itself.")
                if target_key not in seen_deps:
                    seen_deps.add(target_key)
                    dependents[target_key].append(ikey)
                    in_degree[ikey] += 1
            elif dep in existing_set:
                # Valid dependency on an already persisted subtask outside this batch
                continue
            else:
                raise DAGCycleError(
                    f"Subtask {ikey!r} depends on unknown task/idempotency_key {dep!r}."
                )

    # Kahn's topological sort detects any cycle in O(V + E)
    queue: deque[str] = deque(k for k in node_keys if in_degree[k] == 0)
    topo_order: list[str] = []

    while queue:
        cur = queue.popleft()
        topo_order.append(cur)
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(node_keys):
        cycle_nodes = sorted(k for k, deg in in_degree.items() if deg > 0)
        raise DAGCycleError(
            f"Cycle detected in subtask dependency DAG involving: {cycle_nodes}"
        )

    return topo_order


def evaluate_blocked_subtasks(
    subtasks: Sequence[SubtaskRecord],
) -> tuple[list[str], dict[str, str]]:
    """Inspect all `blocked` subtasks for a parent run and decide transitions.

    Returns `(ready_task_ids, failed_upstream_reasons)`:
    - `ready_task_ids`: `blocked` tasks whose `depends_on` are all `success` -> unlock to `pending`.
    - `failed_upstream_reasons`: `blocked` tasks with at least one `error`, `cancelled`,
      or missing dependency -> mark `cancelled` so the parent run never deadlocks.
    """
    by_id: dict[str, SubtaskRecord] = {str(st.task_id): st for st in subtasks}
    ready_ids: list[str] = []
    failed_reasons: dict[str, str] = {}

    for st in subtasks:
        if st.status != "blocked":
            continue
        tid = str(st.task_id)
        if not st.depends_on:
            ready_ids.append(tid)
            continue

        all_succeeded = True
        failed_reason: str | None = None
        for dep_id in st.depends_on:
            dep = by_id.get(str(dep_id))
            if dep is None:
                failed_reason = f"Upstream dependency {dep_id!r} not found."
                all_succeeded = False
                break
            if dep.status in ("error", "cancelled"):
                failed_reason = (
                    f"Upstream dependency {dep_id} ({dep.agent_type}) terminated "
                    f"with status={dep.status!r}."
                )
                all_succeeded = False
                break
            if dep.status != "success":
                all_succeeded = False

        if failed_reason is not None:
            failed_reasons[tid] = failed_reason
        elif all_succeeded:
            ready_ids.append(tid)

    return ready_ids, failed_reasons
