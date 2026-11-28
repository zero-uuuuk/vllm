# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.quota_serve import QuotaServeAdapter
from vllm.v1.core.sched.request_observation import RequestObservation
from vllm.v1.core.unicache import UniCacheAdapter
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture
def scheduler_model(tmp_path):
    from vllm.platforms import current_platform

    if not current_platform.device_type:
        pytest.skip("Scheduler integration needs a configured vLLM device platform")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128,
                "vocab_size": 128,
            }
        )
    )
    return str(tmp_path)


def test_unicache_observes_only_admissions_after_batch_allocation(
    monkeypatch, scheduler_model
):
    from tests.v1.core.utils import create_requests, create_scheduler

    monkeypatch.setenv("EVICTION_POLICY", "unicache")
    scheduler = create_scheduler(
        model=scheduler_model,
        num_blocks=5,
        max_num_seqs=3,
        max_num_batched_tokens=96,
        max_model_len=128,
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
    )
    cache = scheduler.kv_cache_manager
    policy = cache.block_pool.eviction_policy
    assert isinstance(policy, UniCacheAdapter)
    for request in create_requests(3, num_tokens=32):
        request.application_id = "chat"
        scheduler.add_request(request)

    allocate_slots = cache.allocate_slots

    def allocate_before_observation(*args, **kwargs):
        assert not policy.hit_history["chat"]
        return allocate_slots(*args, **kwargs)

    with patch.object(cache, "allocate_slots", side_effect=allocate_before_observation):
        output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 2
    assert len(scheduler.waiting) == 1
    assert list(policy.hit_history["chat"]) == [0, 0]


def test_quotaserve_observes_prompt_before_admission_and_footprint_before_free(
    monkeypatch, scheduler_model
):
    from tests.v1.core.utils import create_requests, create_scheduler

    monkeypatch.setenv("EVICTION_POLICY", "quotaserve_active_only")
    monkeypatch.setenv("QUOTASERVE_APPS", '["chat", "agent"]')
    scheduler = create_scheduler(
        model=scheduler_model,
        num_blocks=16,
        max_num_batched_tokens=128,
        max_model_len=128,
        enable_prefix_caching=True,
        skip_tokenizer_init=True,
    )
    policy = scheduler.kv_cache_manager.block_pool.eviction_policy
    assert isinstance(policy, QuotaServeAdapter)

    for request_id, tokens, status in (
        ("complete", 17, RequestStatus.FINISHED_LENGTH_CAPPED),
        ("abort", 49, RequestStatus.FINISHED_ABORTED),
    ):
        request = create_requests(1, num_tokens=tokens, req_ids=[request_id])[0]
        request.application_id = "chat"
        request.cache_session_id = request_id
        scheduler.add_request(request)
        assert policy.quotas["chat"] == (2 if request_id == "complete" else 4)
        assert len(scheduler.schedule().scheduled_new_reqs) == 1
        scheduler.finish_requests(request_id, status)
        assert policy.mean_demand == {"chat": 2.0}
        assert policy.quotas["chat"] == 2


@pytest.mark.parametrize("mixed_attention,queued_quota", [(False, 5), (True, 16)])
def test_quotaserve_counts_supported_prompt_groups_and_unique_physical_blocks(
    monkeypatch, mixed_attention, queued_quota
):
    monkeypatch.setenv("EVICTION_POLICY", "quotaserve")
    monkeypatch.setenv("QUOTASERVE_APPS", '["chat", "agent"]')
    pool = BlockPool(num_gpu_blocks=33, enable_caching=True, hash_block_size=16)
    policy = pool.eviction_policy
    assert isinstance(policy, QuotaServeAdapter)
    cache = Mock(block_pool=pool)
    cache.kv_cache_config.kv_cache_groups = [
        SimpleNamespace(kv_cache_spec=Mock(spec=FullAttentionSpec, block_size=16)),
        SimpleNamespace(
            kv_cache_spec=Mock(
                spec=SlidingWindowSpec if mixed_attention else FullAttentionSpec,
                block_size=32,
            )
        ),
    ]
    first, second = pool.get_new_blocks(2, "chat")
    cache.get_blocks.return_value.blocks = ((pool.null_block, first), (first, second))
    request = Mock(
        request_id="request",
        application_id="chat",
        cache_session_id="session",
        num_prompt_tokens=65,
        status=RequestStatus.FINISHED_STOPPED,
    )
    observation = RequestObservation(cache, context_parallel_size=2)

    observation.on_request_queued(request)
    assert policy.quotas["chat"] == queued_quota
    observation.on_request_finished(request)
    assert policy.mean_demand == {"chat": 2.0}
