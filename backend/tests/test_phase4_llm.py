"""Phase 4 tests: multi-provider adapters, retry/backoff, secret redaction, failure degradation, and 3-way transitions."""

import json
import httpx
import numpy as np
from sqlalchemy import select

from semantrix_core.clustering import ClusteringConfig, InMemoryCentroidIndex, IncrementalClusteringEngine
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.embedder import l2_normalize
from semantrix_core.llm_adjudicator import (
    AdjudicationRequest,
    AnthropicAdjudicator,
    CandidateClusterContext,
    GeminiAdjudicator,
    MockLLMAdjudicator,
    OpenAIAdjudicator,
    build_adjudicator,
)
from semantrix_core.models import Cluster, ClusterEvent, LLMCall, Record


def _sample_request() -> AdjudicationRequest:
    return AdjudicationRequest(
        record_id="q_new",
        record_title="How do I disable dark mode in VS Code?",
        record_text="How do I disable dark mode in VS Code?\nLooking to switch back to light theme.",
        candidates=[
            CandidateClusterContext(
                cluster_id="cl_1",
                similarity=0.41,
                label="How to enable dark mode?",
                representative_texts=["How to enable dark mode in VS Code?"],
            ),
            CandidateClusterContext(
                cluster_id="cl_2",
                similarity=0.38,
                label="Switch VS Code back to light mode",
                representative_texts=["Switch VS Code back to light mode?"],
            ),
        ],
    )


def test_openai_adapter_parse_and_cache() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.headers["Authorization"] == "Bearer sk-test-openai"
        body = json.loads(request.content.decode("utf-8"))
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "duplicate",
                                    "target_cluster_id": "cl_2",
                                    "explanation": "Both ask how to switch VS Code to light mode.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 250, "completion_tokens": 35},
            },
        )

    adj = OpenAIAdjudicator(
        api_key="sk-test-openai",
        model_name="gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )
    req = _sample_request()
    res1 = adj.adjudicate(req)
    res2 = adj.adjudicate(req)

    assert res1.status == "success"
    assert res1.decision == "duplicate"
    assert res1.target_cluster_id == "cl_2"
    assert res1.prompt_tokens == 250
    assert res1.estimated_cost_usd > 0.0
    assert res2.status == "cached"
    assert calls["count"] == 1
    adj.close()


def test_anthropic_adapter_and_summarize() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "sk-ant-secret"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content.decode("utf-8"))
        if "Candidate Clusters:" in body["messages"][0]["content"]:
            text = '```json\n{"decision": "related-but-distinct", "target_cluster_id": "cl_1", "explanation": "Opposite intent: enable vs disable."}\n```'
        else:
            text = '{"label": "Dark theme settings", "summary": "Questions on toggling editor themes."}'
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": 200, "output_tokens": 30},
            },
        )

    adj = AnthropicAdjudicator(api_key="sk-ant-secret", transport=httpx.MockTransport(handler))
    res = adj.adjudicate(_sample_request())
    assert res.status == "success"
    assert res.decision == "related-but-distinct"

    summary = adj.summarize_cluster("cl_1", ["How to enable dark mode?"])
    assert summary.status == "success"
    assert summary.label == "Dark theme settings"
    adj.close()


def test_gemini_adapter_key_in_header_and_retry_recovery() -> None:
    attempts = {"n": 0}
    secret = "AIzaTestSecretKey123"

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        assert secret not in str(request.url)
        assert request.headers["x-goog-api-key"] == secret
        if attempts["n"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"decision": "new-topic", "target_cluster_id": null, "explanation": "Distinct question."}'
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 190, "candidatesTokenCount": 25},
            },
        )

    adj = GeminiAdjudicator(
        api_key=secret,
        backoff_base_sec=0.001,
        max_retries=2,
        transport=httpx.MockTransport(handler),
    )
    res = adj.adjudicate(_sample_request())
    assert attempts["n"] == 2
    assert res.status == "success"
    assert res.decision == "new-topic"
    adj.close()


def test_api_failure_and_malformed_json_degrade_gracefully_with_secret_redaction() -> None:
    secret = "sk-super-secret-value"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timed out calling endpoint with {secret}")

    adj_timeout = OpenAIAdjudicator(
        api_key=secret,
        max_retries=0,
        transport=httpx.MockTransport(timeout_handler),
    )
    res_timeout = adj_timeout.adjudicate(_sample_request())
    assert res_timeout.status == "fallback_on_error"
    assert res_timeout.decision == "new-topic"
    assert secret not in (res_timeout.error_message or "")
    assert "***REDACTED***" in (res_timeout.error_message or "")
    adj_timeout.close()

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not valid json at all"}}], "usage": {}},
        )

    adj_bad = OpenAIAdjudicator(api_key=secret, max_retries=0, transport=httpx.MockTransport(bad_json_handler))
    res_bad = adj_bad.adjudicate(_sample_request())
    assert res_bad.status == "fallback_on_error"
    assert res_bad.decision == "new-topic"
    adj_bad.close()


def test_engine_three_way_transitions_failure_degradation_and_summary(tmp_path) -> None:
    db_path = tmp_path / "phase4.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)

    # Seed base vector and ambiguous vectors in [0.50, 0.85)
    v_base = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v_dup = l2_normalize(np.array([0.70, 0.71, 0.0, 0.0], dtype=np.float32))       # sim ~ 0.70
    v_rel = l2_normalize(np.array([0.65, 0.0, 0.76, 0.0], dtype=np.float32))       # sim ~ 0.65
    v_new = l2_normalize(np.array([0.60, 0.0, 0.0, 0.80], dtype=np.float32))       # sim ~ 0.60

    mock_adj = MockLLMAdjudicator(
        preset_decisions={
            "q_dup": ("duplicate", None, "Matched later dynamically"),
        }
    )

    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=InMemoryCentroidIndex(),
        config=ClusteringConfig(high_threshold=0.85, low_threshold=0.50),
        adjudicator=mock_adj,
    )

    r_base = clusterer.ingest_record("q_base", "Enable dark mode", "", "Enable dark mode", v_base)
    # Dynamically set preset target to the created cluster id
    mock_adj.preset_decisions = {
        "q_dup": ("duplicate", r_base.cluster_id, "Same intent: turning dark theme on."),
        "q_rel": ("related-but-distinct", r_base.cluster_id, "Opposite intent: disabling vs enabling."),
        "q_new": ("new-topic", None, "Unrelated setting."),
    }

    r_dup = clusterer.ingest_record("q_dup", "Turn on dark theme", "", "Turn on dark theme", v_dup)
    r_rel = clusterer.ingest_record("q_rel", "Disable dark mode", "", "Disable dark mode", v_rel)
    r_new = clusterer.ingest_record("q_new", "Configure font ligatures", "", "Configure font ligatures", v_new)

    assert r_dup.decision == "llm_assigned"
    assert r_dup.cluster_id == r_base.cluster_id
    assert r_rel.decision == "ambiguous_new"
    assert r_rel.cluster_id != r_base.cluster_id
    assert r_new.decision == "ambiguous_new"
    assert r_new.cluster_id != r_base.cluster_id

    # Simulate total LLM API failure on an incoming ambiguous record (0.62 to v_base, <0.50 to others)
    mock_adj.simulate_failure = True
    v_fail = l2_normalize(np.array([0.62, 0.0, 0.0, -0.78], dtype=np.float32))
    r_fail = clusterer.ingest_record("q_fail", "Ambiguous fallback post", "", "Ambiguous fallback post", v_fail)
    assert r_fail.llm_status == "fallback_on_error"
    assert r_fail.cluster_id != ""

    # Summarize cluster (success mode)
    mock_adj.simulate_failure = False
    summary = clusterer.summarize_and_save_cluster(r_base.cluster_id)
    assert summary is not None and summary.status == "success"

    with sf() as session:
        rec_dup = session.get(Record, "q_dup")
        rec_rel = session.get(Record, "q_rel")
        rec_new = session.get(Record, "q_new")
        rec_fail = session.get(Record, "q_fail")
        assert rec_dup is not None and rec_dup.assignment_method == "llm_adjudicated"
        assert rec_rel is not None and rec_rel.assignment_method == "llm_related_distinct"
        assert rec_new is not None and rec_new.assignment_method == "llm_new_topic"
        assert rec_fail is not None and rec_fail.assignment_method == "llm_fallback_new"

        llm_rows = session.scalars(select(LLMCall)).all()
        assert len(llm_rows) == 5  # 4 adjudications + 1 summarization
        assert any(row.status == "fallback_on_error" for row in llm_rows)

        c_base = session.get(Cluster, r_base.cluster_id)
        assert c_base is not None and c_base.summary is not None

        rel_events = session.scalars(select(ClusterEvent).where(ClusterEvent.cluster_id == r_rel.cluster_id)).all()
        assert json.loads(rel_events[0].evidence_json or "{}")["related_to_cluster_id"] == r_base.cluster_id

    engine.dispose()


def test_build_adjudicator_factory() -> None:
    assert isinstance(build_adjudicator("mock"), MockLLMAdjudicator)
    assert isinstance(build_adjudicator("openai", api_key="k"), OpenAIAdjudicator)
    assert isinstance(build_adjudicator("anthropic", api_key="k"), AnthropicAdjudicator)
    assert isinstance(build_adjudicator("gemini", api_key="k"), GeminiAdjudicator)
