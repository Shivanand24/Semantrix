"""Swappable LLMAdjudicator interface and multi-provider REST adapters (OpenAI, Anthropic, Gemini, Mock)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from typing import Literal, Protocol, Sequence

import httpx


AdjudicationDecision = Literal["duplicate", "related-but-distinct", "new-topic"]

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.5-flash",
    "mock": "mock-deterministic-v1",
}

# Approximate USD per 1M tokens (input, output) for cost tracking & telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "mock-deterministic-v1": (0.0, 0.0),
}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a single LLM call from token counts."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    cost = (prompt_tokens / 1_000_000.0) * in_price + (completion_tokens / 1_000_000.0) * out_price
    return round(cost, 8)


@dataclass(slots=True)
class CandidateClusterContext:
    """Candidate cluster context passed to LLMAdjudicator (medoid/top-k member texts)."""

    cluster_id: str
    similarity: float
    label: str | None
    representative_texts: list[str]


@dataclass(slots=True)
class AdjudicationRequest:
    """Input contract for ambiguous-record adjudication."""

    record_id: str
    record_title: str
    record_text: str
    candidates: list[CandidateClusterContext]


@dataclass(slots=True)
class AdjudicationResult:
    """Output contract returned by LLMAdjudicator."""

    decision: AdjudicationDecision
    target_cluster_id: str | None
    explanation: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    status: str = "success"  # "success" | "fallback_on_error" | "cached"
    error_message: str | None = None


@dataclass(slots=True)
class ClusterSummaryResult:
    """Short label and summary generated for a cluster."""

    label: str
    summary: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    status: str = "success"
    error_message: str | None = None


class LLMAdjudicator(Protocol):
    """Swappable interface for hosted or local LLM adjudication & summarization."""

    provider_name: str
    model_name: str

    def adjudicate(self, request: AdjudicationRequest) -> AdjudicationResult: ...
    def summarize_cluster(self, cluster_id: str, member_texts: Sequence[str]) -> ClusterSummaryResult: ...


_ADJUDICATION_SYSTEM_PROMPT = (
    "You are a strict semantic-duplicate adjudicator for technical Q&A posts. "
    "Compare an incoming question against candidate existing clusters and decide whether it asks the "
    "SAME underlying question ('duplicate'), is topically related or opposite in intent without asking "
    "the same question ('related-but-distinct'), or introduces a distinct topic ('new-topic'). "
    "Watch carefully for opposite-intent pairs (e.g., enable vs disable, client vs server, inheritance vs composition). "
    "Respond ONLY with valid JSON matching: "
    '{"decision": "duplicate" | "related-but-distinct" | "new-topic", '
    '"target_cluster_id": "<cluster_id or null>", '
    '"explanation": "<1-2 concise evidence-based sentences>"}.'
)

_SUMMARY_SYSTEM_PROMPT = (
    "Summarize a cluster of related Q&A questions into a short UI label (max 8 words) and a 1-2 sentence summary. "
    'Respond ONLY with valid JSON matching: {"label": "...", "summary": "..."}.'
)


def _format_adjudication_prompt(req: AdjudicationRequest) -> str:
    lines = [
        f"Incoming Question (id={req.record_id}):",
        f"Title: {req.record_title}",
        f"Body excerpt: {req.record_text[:900]}",
        "",
        "Candidate Clusters:",
    ]
    for idx, cand in enumerate(req.candidates, start=1):
        lines.append(f"[{idx}] cluster_id={cand.cluster_id} (cosine_similarity={cand.similarity:.4f}, label={cand.label or 'N/A'})")
        for r_idx, rep in enumerate(cand.representative_texts[:2], start=1):
            lines.append(f"   Representative {r_idx}: {rep[:500]}")
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> dict:
    text = raw_text.strip()
    match = _JSON_FENCE_RE.search(text)
    if match:
        text = match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON is not an object")
    return parsed


def _parse_adjudication_payload(
    parsed: dict,
    valid_cluster_ids: set[str],
) -> tuple[AdjudicationDecision, str | None, str]:
    raw_decision = str(parsed.get("decision", "")).strip().lower()
    if raw_decision not in {"duplicate", "related-but-distinct", "new-topic"}:
        raise ValueError(f"Unexpected adjudication decision: {raw_decision!r}")
    decision: AdjudicationDecision = raw_decision  # type: ignore[assignment]

    target = parsed.get("target_cluster_id")
    target_str = str(target).strip() if target else None
    if decision == "duplicate":
        if not target_str or target_str not in valid_cluster_ids:
            # If LLM omitted or hallucinated target_cluster_id while choosing duplicate, fail safely
            raise ValueError(f"Invalid target_cluster_id {target_str!r} for duplicate decision")
    else:
        if target_str and target_str not in valid_cluster_ids:
            target_str = None

    explanation = str(parsed.get("explanation", "")).strip() or "No explanation provided."
    return decision, target_str, explanation


def _sanitize_error(exc: Exception, secret: str = "") -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if secret:
        msg = msg.replace(secret, "***REDACTED***")
    return msg[:300]


class BaseHTTPAdjudicator:
    """Shared retry/backoff, caching, error-sanitization, and cost logic for REST LLM adapters."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        model_name: str | None = None,
        timeout_sec: float = 15.0,
        max_retries: int = 2,
        backoff_base_sec: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._api_key = api_key
        self.model_name = model_name or DEFAULT_MODELS[provider_name]
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.backoff_base_sec = backoff_base_sec
        self._client = httpx.Client(timeout=timeout_sec, transport=transport)
        self._cache: dict[tuple[str, tuple[str, ...]], AdjudicationResult] = {}

    def close(self) -> None:
        self._client.close()

    def _post_json(self, url: str, headers: dict[str, str], payload: dict) -> dict:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return resp.json()
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                is_transient = isinstance(exc, (httpx.TimeoutException, httpx.TransportError)) or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {429, 500, 502, 503, 504}
                )
                if not is_transient or attempt >= self.max_retries:
                    break
                time.sleep(self.backoff_base_sec * (2**attempt))
        assert last_exc is not None
        raise last_exc

    def _invoke_chat_json(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        raise NotImplementedError

    def adjudicate(self, request: AdjudicationRequest) -> AdjudicationResult:
        if not request.candidates:
            return AdjudicationResult(
                decision="new-topic",
                target_cluster_id=None,
                explanation="No candidate clusters supplied.",
                provider=self.provider_name,
                model=self.model_name,
            )

        cache_key = (request.record_id, tuple(c.cluster_id for c in request.candidates))
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return AdjudicationResult(
                decision=cached.decision,
                target_cluster_id=cached.target_cluster_id,
                explanation=cached.explanation,
                provider=cached.provider,
                model=cached.model,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=0.0,
                estimated_cost_usd=0.0,
                status="cached",
            )

        valid_ids = {c.cluster_id for c in request.candidates}
        user_prompt = _format_adjudication_prompt(request)
        t0 = time.perf_counter()

        try:
            if not self._api_key:
                raise ValueError(f"Missing API key for provider '{self.provider_name}'")
            raw_text, in_tok, out_tok = self._invoke_chat_json(_ADJUDICATION_SYSTEM_PROMPT, user_prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            parsed = _extract_json_object(raw_text)
            decision, target_id, explanation = _parse_adjudication_payload(parsed, valid_ids)
            cost = estimate_cost_usd(self.model_name, in_tok, out_tok)
            result = AdjudicationResult(
                decision=decision,
                target_cluster_id=target_id,
                explanation=explanation,
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                latency_ms=latency_ms,
                estimated_cost_usd=cost,
                status="success",
            )
            self._cache[cache_key] = result
            return result
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = _sanitize_error(exc, self._api_key)
            return AdjudicationResult(
                decision="new-topic",
                target_cluster_id=None,
                explanation=f"Fallback to conservative new cluster after LLM adjudication failure ({err}).",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=latency_ms,
                status="fallback_on_error",
                error_message=err,
            )

    def summarize_cluster(self, cluster_id: str, member_texts: Sequence[str]) -> ClusterSummaryResult:
        if not member_texts:
            return ClusterSummaryResult(
                label="Empty cluster",
                summary="No member texts available.",
                provider=self.provider_name,
                model=self.model_name,
            )

        user_prompt = f"Cluster ID: {cluster_id}\nSample member questions:\n" + "\n---\n".join(
            t[:400] for t in list(member_texts)[:5]
        )
        t0 = time.perf_counter()
        try:
            if not self._api_key:
                raise ValueError(f"Missing API key for provider '{self.provider_name}'")
            raw_text, in_tok, out_tok = self._invoke_chat_json(_SUMMARY_SYSTEM_PROMPT, user_prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            parsed = _extract_json_object(raw_text)
            label = str(parsed.get("label", "")).strip() or member_texts[0].splitlines()[0][:80]
            summary = str(parsed.get("summary", "")).strip() or "Cluster of semantically related questions."
            return ClusterSummaryResult(
                label=label[:256],
                summary=summary,
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                latency_ms=latency_ms,
                estimated_cost_usd=estimate_cost_usd(self.model_name, in_tok, out_tok),
                status="success",
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err = _sanitize_error(exc, self._api_key)
            fallback_label = member_texts[0].splitlines()[0][:80]
            return ClusterSummaryResult(
                label=fallback_label,
                summary=f"Fallback summary ({err}).",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=latency_ms,
                status="fallback_on_error",
                error_message=err,
            )


class OpenAIAdjudicator(BaseHTTPAdjudicator):
    """OpenAI (and OpenAI-compatible base_url) REST adapter."""

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_sec: float = 15.0,
        max_retries: int = 2,
        backoff_base_sec: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_name="openai",
            api_key=api_key,
            model_name=model_name,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            backoff_base_sec=backoff_base_sec,
            transport=transport,
        )
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")

    def _invoke_chat_json(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        data = self._post_json(
            url=f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            payload={
                "model": self.model_name,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return content, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


class AnthropicAdjudicator(BaseHTTPAdjudicator):
    """Anthropic Messages API REST adapter."""

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout_sec: float = 15.0,
        max_retries: int = 2,
        backoff_base_sec: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_name="anthropic",
            api_key=api_key,
            model_name=model_name,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            backoff_base_sec=backoff_base_sec,
            transport=transport,
        )
        self.base_url = (base_url or "https://api.anthropic.com").rstrip("/")

    def _invoke_chat_json(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        data = self._post_json(
            url=f"{self.base_url}/v1/messages",
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            payload={
                "model": self.model_name,
                "max_tokens": 300,
                "temperature": 0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
        )
        content = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
        usage = data.get("usage", {})
        return content, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


class GeminiAdjudicator(BaseHTTPAdjudicator):
    """Google Gemini generateContent REST adapter (uses x-goog-api-key header, never URL query key)."""

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_sec: float = 15.0,
        max_retries: int = 2,
        backoff_base_sec: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_name="gemini",
            api_key=api_key,
            model_name=model_name,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            backoff_base_sec=backoff_base_sec,
            transport=transport,
        )
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")

    def _invoke_chat_json(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        data = self._post_json(
            url=f"{self.base_url}/models/{self.model_name}:generateContent",
            headers={
                "x-goog-api-key": self._api_key,
                "Content-Type": "application/json",
            },
            payload={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                },
            },
        )
        parts = data["candidates"][0]["content"]["parts"]
        content = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata", {})
        return (
            content,
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
        )


class MockLLMAdjudicator:
    """Deterministic offline adjudicator for testing, failure simulation, and pipeline dry-runs."""

    def __init__(
        self,
        duplicate_threshold: float = 0.39,
        simulate_failure: bool = False,
        preset_decisions: dict[str, tuple[AdjudicationDecision, str | None, str]] | None = None,
    ) -> None:
        self.provider_name = "mock"
        self.model_name = DEFAULT_MODELS["mock"]
        self.duplicate_threshold = duplicate_threshold
        self.simulate_failure = simulate_failure
        self.preset_decisions = preset_decisions or {}
        self.calls: list[AdjudicationRequest] = []

    def adjudicate(self, request: AdjudicationRequest) -> AdjudicationResult:
        self.calls.append(request)
        if self.simulate_failure:
            return AdjudicationResult(
                decision="new-topic",
                target_cluster_id=None,
                explanation="Fallback after simulated mock LLM API failure.",
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=5.0,
                status="fallback_on_error",
                error_message="SimulatedTimeoutError: Upstream LLM timed out",
            )

        if request.record_id in self.preset_decisions:
            decision, target_id, explanation = self.preset_decisions[request.record_id]
            return AdjudicationResult(
                decision=decision,
                target_cluster_id=target_id,
                explanation=explanation,
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=180,
                completion_tokens=40,
                latency_ms=2.0,
                status="success",
            )

        best = max(request.candidates, key=lambda c: c.similarity)
        if best.similarity >= self.duplicate_threshold:
            return AdjudicationResult(
                decision="duplicate",
                target_cluster_id=best.cluster_id,
                explanation=f"Mock match: candidate {best.cluster_id} similarity {best.similarity:.4f} >= {self.duplicate_threshold}.",
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=180,
                completion_tokens=40,
                latency_ms=2.0,
                status="success",
            )
        return AdjudicationResult(
            decision="related-but-distinct",
            target_cluster_id=best.cluster_id,
            explanation=f"Mock related-but-distinct: similarity {best.similarity:.4f} < {self.duplicate_threshold}.",
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=180,
            completion_tokens=40,
            latency_ms=2.0,
            status="success",
        )

    def summarize_cluster(self, cluster_id: str, member_texts: Sequence[str]) -> ClusterSummaryResult:
        if self.simulate_failure:
            return ClusterSummaryResult(
                label=member_texts[0].splitlines()[0][:80] if member_texts else cluster_id,
                summary="Fallback summary after simulated failure.",
                provider=self.provider_name,
                model=self.model_name,
                status="fallback_on_error",
                error_message="SimulatedTimeoutError",
            )
        first_line = member_texts[0].splitlines()[0][:80] if member_texts else cluster_id
        return ClusterSummaryResult(
            label=first_line,
            summary=f"Cluster {cluster_id} covering {len(member_texts)} representative question(s) around: {first_line}.",
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=120,
            completion_tokens=30,
            latency_ms=1.5,
            status="success",
        )


def build_adjudicator(
    provider: str,
    api_key: str = "",
    model_name: str | None = None,
    base_url: str = "",
    timeout_sec: float = 15.0,
    max_retries: int = 2,
) -> LLMAdjudicator:
    """Factory returning the configured LLMAdjudicator adapter."""
    prov = provider.lower().strip()
    resolved_model = model_name.strip() if model_name else None

    if prov == "mock":
        return MockLLMAdjudicator()
    if prov == "openai":
        return OpenAIAdjudicator(
            api_key=api_key,
            model_name=resolved_model,
            base_url=base_url or "https://api.openai.com/v1",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
    if prov == "anthropic":
        return AnthropicAdjudicator(
            api_key=api_key,
            model_name=resolved_model,
            base_url=base_url or "https://api.anthropic.com",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
    if prov == "gemini":
        return GeminiAdjudicator(
            api_key=api_key,
            model_name=resolved_model,
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
    raise ValueError(f"Unsupported LLM provider: {provider!r}. Expected 'openai', 'anthropic', 'gemini', or 'mock'.")
