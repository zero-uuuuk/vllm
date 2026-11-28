# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.quota_serve import QuotaServeAdapter
from vllm.v1.core.unicache import UniCacheAdapter
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.request import Request


class RequestObservation:
    """Report scheduler lifecycle events to the cache policies that use them."""

    def __init__(
        self, kv_cache_manager: KVCacheManager, context_parallel_size: int
    ) -> None:
        self._kv_cache_manager = kv_cache_manager
        self._context_parallel_size = context_parallel_size

    def on_request_queued(self, request: Request) -> None:
        policy = self._kv_cache_manager.block_pool.eviction_policy
        if not isinstance(policy, QuotaServeAdapter):
            return

        prompt_blocks = 0
        for group in self._kv_cache_manager.kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            if not isinstance(spec, FullAttentionSpec):
                prompt_blocks = 0
                break
            block_size = spec.block_size * self._context_parallel_size
            prompt_blocks += cdiv(request.num_prompt_tokens, block_size)
        policy.on_request_start(
            request.application_id, request.cache_session_id, prompt_blocks
        )

    def on_batch_admitted(
        self, new_requests: Sequence[Request], resumed_requests: Sequence[Request]
    ) -> None:
        policy = self._kv_cache_manager.block_pool.eviction_policy
        if isinstance(policy, UniCacheAdapter):
            for request in chain(new_requests, resumed_requests):
                policy.on_request_scheduled(request, request.num_computed_tokens)

    def on_request_finished(self, request: Request) -> None:
        policy = self._kv_cache_manager.block_pool.eviction_policy
        if not isinstance(policy, QuotaServeAdapter):
            return

        app, session = request.application_id, request.cache_session_id
        policy.on_request_finish(app, session)
        if request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            # Cached hits and partially filled blocks count toward the footprint.
            groups = self._kv_cache_manager.get_blocks(request.request_id).blocks
            footprint = len(
                {b.block_id for group in groups for b in group if not b.is_null}
            )
            policy.observe_demand(app, footprint, session)
