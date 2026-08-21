"""
AIDE search policy (Jiang et al., arXiv:2502.13138), re-implemented on top of
the existing single_large_step / single_small_step interface in this repo.

Faithful to AIDE's three-operator + draft-seed + greedy-improve + bounded-debug
policy. We deliberately reuse the existing reviser+tuner prompts (no new prompt
modules introduced); the improve/debug distinction is purely structural (parent
status), and the reviser+tuner already adapt based on the parent's metrics
(success vs. failure).

Operator mapping:
  - draft   = single_large_step(ref, server, [], [], args)
              # no pool context, no parent; matches MCTS's first large_step
              # from dummy_root, so the draft prompt is exactly the same one
              # used by the existing baselines on a cold start.
  - improve = single_small_step(ref, server, [parent.kernel], [parent.metrics], args)
              # parent is "good" (compiled and correct). Reviser runs because
              # all_previous_wrong=False; tuner produces an atomic edit.
  - debug   = single_small_step(ref, server, [parent.kernel], [parent.metrics], args)
              # parent is "buggy" (not compiled or not correct). We set
              # args.force_reviser=True so the reviser runs even when the
              # only prior is wrong; tuner then produces a fix.

Skill memory: AIDE doesn't use one. If args.general_memory_path is None or
points to a missing file, generate_experience_guidance_prompt() returns an
empty string and nothing is injected. To run vanilla AIDE, omit
--general_memory_path on the CLI / leave it empty in the YAML.
"""

import os
import json
import random
import logging
import argparse
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from tqdm import tqdm

from agent.actions import (
    single_large_step,
    single_small_step,
    dummy_large_step,
    dummy_small_step,
)
from agent.utils import calculate_score, dummy_metrics

logger = logging.getLogger(__name__)


def _is_buggy(metrics) -> bool:
    """AIDE's buggy = execution failed or no valid metric.
    Here: not compiled OR not correct."""
    if metrics is None:
        return True
    return (not getattr(metrics, "compiled", False)) or (
        not getattr(metrics, "correctness", False)
    )


@dataclass
class AIDENode:
    kernel: str
    metrics: Any
    parent: Optional["AIDENode"] = None
    children: List["AIDENode"] = field(default_factory=list)

    node_id: int = 0
    depth: int = 0
    created_by: str = "draft"  # "draft" | "improve" | "debug"
    debug_depth: int = 0  # consecutive debug ancestors (reset on improve)
    prompt: str = ""

    @property
    def is_buggy(self) -> bool:
        return _is_buggy(self.metrics)

    @property
    def score(self) -> tuple:
        return calculate_score(self.metrics)


class AIDESearch:
    """AIDE-style code-space tree search.

    No UCB, no visit counts, no ancestor-context windows. The tree is a forest
    of drafts; each draft becomes the root of a chain grown by improve/debug.
    Selection is the priority cascade described in the AIDE paper.
    """

    def __init__(
        self,
        ref_arch_src: str,
        inference_server,
        args: argparse.Namespace,
        log_path: Optional[str] = None,
    ):
        self.ref_arch_src = ref_arch_src
        self.inference_server = inference_server
        self.args = args
        self.log_path = log_path

        # AIDE hyperparameters
        self.num_drafts = int(getattr(args, "aide_num_drafts", 5))
        self.debug_prob = float(getattr(args, "aide_debug_prob", 0.5))
        self.max_debug_depth = int(getattr(args, "aide_max_debug_depth", 3))

        # Forest of drafts (no shared root: AIDE's drafts are independent roots).
        self.all_nodes: List[AIDENode] = []
        self.drafts: List[AIDENode] = []
        self.node_counter: int = 0
        self.global_best_node: Optional[AIDENode] = None

        # AIDE's debug operator must always invoke the reviser, even when the
        # only prior kernel is wrong. single_small_step skips the reviser by
        # default in that case unless force_reviser=True. Improve calls are
        # unaffected (parent is good, so all_previous_wrong=False already).
        # This mutation is local to the worker's args copy.
        self.args.force_reviser = True

        if log_path is not None:
            os.makedirs(log_path, exist_ok=True)

    # ------------------------------------------------------------------ tree

    def _create_node(
        self,
        kernel: str,
        metrics: Any,
        parent: Optional[AIDENode],
        created_by: str,
        prompt: str = "",
    ) -> AIDENode:
        if getattr(self.args, "dummy", False):
            metrics = dummy_metrics()

        if parent is None:
            depth = 0
            debug_depth = 0
        else:
            depth = parent.depth + 1
            debug_depth = parent.debug_depth + 1 if created_by == "debug" else 0

        node = AIDENode(
            kernel=kernel,
            metrics=metrics,
            parent=parent,
            node_id=self.node_counter,
            depth=depth,
            created_by=created_by,
            debug_depth=debug_depth,
            prompt=prompt,
        )
        self.node_counter += 1
        self.all_nodes.append(node)
        if parent is not None:
            parent.children.append(node)
        if created_by == "draft":
            self.drafts.append(node)

        if self.global_best_node is None or node.score > self.global_best_node.score:
            self.global_best_node = node
            logger.debug(
                f"New global best: node {node.node_id} score={node.score} via {created_by}"
            )
        return node

    # ----------------------------------------------------------------- query

    def _good_drafts(self) -> List[AIDENode]:
        return [d for d in self.drafts if not d.is_buggy]

    def _debuggable_buggy_leaves(self) -> List[AIDENode]:
        out = []
        for n in self.all_nodes:
            if not n.is_buggy or n.children:
                continue
            # n.debug_depth is the consecutive debug-edge count to reach n;
            # debugging n would produce a child with debug_depth+1, which we
            # allow up to max_debug_depth.
            if n.debug_depth >= self.max_debug_depth:
                continue
            out.append(n)
        return out

    def _best_good_node(self) -> Optional[AIDENode]:
        good = [n for n in self.all_nodes if not n.is_buggy]
        if not good:
            return None
        return max(good, key=lambda n: n.score)

    # ---------------------------------------------------------- search policy

    def _select(self) -> Tuple[str, Optional[AIDENode]]:
        """Return (action, parent) where action ∈ {'draft','improve','debug'}.
        parent is None for draft, otherwise a node already in the tree.
        """
        # (1) Seed-draft phase: keep drafting until we have num_drafts *good* drafts.
        # Faithful to AIDE: a failed draft does not count toward the quota.
        if len(self._good_drafts()) < self.num_drafts:
            return ("draft", None)

        # (2) Probabilistic debug: pick a buggy leaf whose debug chain isn't capped.
        if random.random() < self.debug_prob:
            buggy_leaves = self._debuggable_buggy_leaves()
            if buggy_leaves:
                return ("debug", random.choice(buggy_leaves))

        # (3) Fallback to draft if no good node exists anywhere (rare given step 1).
        best = self._best_good_node()
        if best is None:
            return ("draft", None)

        # (4) Greedy improve on the global best good node.
        return ("improve", best)

    # ------------------------------------------------------------------ step

    def _run_draft(self) -> Tuple[str, Any, dict]:
        fn = dummy_large_step if getattr(self.args, "dummy", False) else single_large_step
        return fn(self.ref_arch_src, self.inference_server, [], [], self.args)

    def _run_local(self, parent: AIDENode) -> Tuple[str, Any, dict]:
        fn = dummy_small_step if getattr(self.args, "dummy", False) else single_small_step
        return fn(
            self.ref_arch_src,
            self.inference_server,
            [parent.kernel],
            [parent.metrics],
            self.args,
        )

    def step(self, step_idx: int) -> AIDENode:
        action, parent = self._select()
        if action == "draft":
            kernel, metrics, logs = self._run_draft()
        else:
            kernel, metrics, logs = self._run_local(parent)

        prompt = (
            logs.get("prompt")
            or logs.get("proposer_prompt")
            or logs.get("tuner_prompt")
            or ""
        )
        node = self._create_node(
            kernel=kernel,
            metrics=metrics,
            parent=parent,
            created_by=action,
            prompt=prompt,
        )
        logger.debug(
            f"Step {step_idx}: action={action} parent="
            f"{parent.node_id if parent else None} -> node {node.node_id} "
            f"score={node.score} buggy={node.is_buggy}"
        )
        return node

    # ------------------------------------------------------------------- run

    def run(self, num_steps: int) -> Tuple[str, Any]:
        for i in tqdm(
            range(num_steps),
            desc=f"AIDE on problem {self.args.level}_{self.args.problem_id}",
        ):
            step_idx = i + 1
            new_node = self.step(step_idx)
            if self.log_path is not None:
                self._save_step_log(step_idx, new_node)

        assert self.global_best_node is not None, "AIDE produced no nodes"
        return self.global_best_node.kernel, self.global_best_node.metrics

    # --------------------------------------------------------------- logging

    def _save_step_log(self, step_idx: int, node: AIDENode):
        with open(os.path.join(self.log_path, f"step_{step_idx}.py"), "w") as f:
            f.write(node.kernel or "")
        with open(
            os.path.join(self.log_path, f"step_{step_idx}_metrics.json"), "w"
        ) as f:
            json.dump(node.metrics.to_dict(), f, indent=4)
        if node.prompt:
            with open(
                os.path.join(self.log_path, f"step_{step_idx}_prompt.txt"), "w"
            ) as f:
                f.write(node.prompt)

        log_dict = {
            "step": step_idx,
            "node_id": node.node_id,
            "parent_node_id": node.parent.node_id if node.parent else None,
            "depth": node.depth,
            "debug_depth": node.debug_depth,
            "created_by": node.created_by,
            "is_buggy": node.is_buggy,
            "score": list(node.score),
            "num_drafts_so_far": len(self.drafts),
            "num_good_drafts_so_far": len(self._good_drafts()),
            "total_nodes": len(self.all_nodes),
            "global_best_node_id": (
                self.global_best_node.node_id if self.global_best_node else None
            ),
            "global_best_score": (
                list(self.global_best_node.score) if self.global_best_node else None
            ),
        }
        with open(os.path.join(self.log_path, f"step_{step_idx}_log.json"), "w") as f:
            json.dump(log_dict, f, indent=4)


def aide_search(
    ref_arch_src: str,
    inference_server,
    args: argparse.Namespace,
    log_path: Optional[str] = None,
) -> Tuple[str, Any]:
    """Entry point matching the (kernel, metrics) contract used by the other agents."""
    searcher = AIDESearch(ref_arch_src, inference_server, args, log_path=log_path)
    return searcher.run(args.total_steps)
