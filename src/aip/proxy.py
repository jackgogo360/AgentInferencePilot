import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import orjson
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from aip.clock import Clock
from aip.collector import SessionInferrer
from aip.graph import TokenizeFn, compute_prefix_hashes_for_text
from aip.interfaces import BackendRequest
from aip.models import InferenceRequestMeta, NodeRole, RequestOutcome
from aip.scheduler import PilotSchedulerService


def _extract_prompt_text(payload: dict[str, Any]) -> str:
    messages = payload.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, dict):
                role = str(msg.get("role", ""))
                content = msg.get("content", "")
                if isinstance(content, str):
                    parts.append(f"{role}:{content}")
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            parts.append(f"{role}:{item.get('text', '')}")
                tool_calls = msg.get("tool_calls")
                if tool_calls:
                    parts.append(orjson.dumps(tool_calls).decode("utf-8"))
        return "\n".join(parts)
    prompt = payload.get("prompt", "")
    return prompt if isinstance(prompt, str) else ""


def _parse_role(raw: str | None) -> NodeRole:
    if not raw:
        return NodeRole.SINGLE
    try:
        return NodeRole(raw.lower())
    except ValueError:
        return NodeRole.SINGLE


def _is_retryable_pre_token_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (502, 503, 504)
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "unhealthy" in msg or "unavailable" in msg
    return False


def build_openai_proxy_router(
    scheduler: PilotSchedulerService,
    clock: Clock,
    inferrer: SessionInferrer,
    tokenizer_fn: TokenizeFn | None = None,
    enable_partial_prefix_resume: bool = False,
) -> APIRouter:
    """Create FastAPI router implementing OpenAI-compatible /v1/chat/completions."""
    router = APIRouter()

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        raw_body = await request.body()
        try:
            payload = orjson.loads(raw_body)
        except orjson.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc

        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")

        # OpenAI SDK sends extra_body keys merged at top level, while raw curl may nest extra_body
        extra_body = payload.get("extra_body")
        nested_meta = extra_body.get("agent_meta") if isinstance(extra_body, dict) else None
        top_meta = payload.get("agent_meta")
        raw_agent_meta = top_meta if isinstance(top_meta, dict) else nested_meta
        agent_meta: dict[str, Any] = (
            raw_agent_meta if isinstance(raw_agent_meta, dict) else {}
        )

        # Strip AIP-private metadata fields before forwarding to strict OpenAI servers (e.g. vLLM)
        if "agent_meta" in payload or "extra_body" in payload:
            clean_payload = {
                k: v for k, v in payload.items() if k not in ("agent_meta", "extra_body")
            }
            forward_body = orjson.dumps(clean_payload)
        else:
            forward_body = raw_body

        headers = request.headers
        tenant_id = str(
            headers.get("x-aip-tenant-id") or agent_meta.get("tenant_id") or "default"
        )
        prompt_text = _extract_prompt_text(payload)
        approx_tokens = max(1, len(prompt_text) // 4)
        raw_max_out = payload.get("max_tokens") or payload.get("max_completion_tokens")
        stream = bool(payload.get("stream", False))

        block_size = max(1, getattr(scheduler, "_block_size", 16))
        approx_chars_per_block = max(1, 4 * block_size)
        client_key = headers.get("authorization") or headers.get("user-agent") or "anon"
        explicit_session = headers.get("x-aip-session-id") or agent_meta.get("session_id")
        inferred_turn_idx = 0
        if explicit_session:
            session_id = str(explicit_session)
            prefix_hashes = compute_prefix_hashes_for_text(
                prompt_text,
                block_size=block_size,
                approx_chars_per_block=approx_chars_per_block,
                tokenizer_fn=tokenizer_fn,
            )
        else:
            session_id, inferred_turn_idx, prefix_hashes, _ = inferrer.infer(
                tenant_id=tenant_id,
                client_key=client_key,
                prompt_text=prompt_text,
                approx_chars_per_block=approx_chars_per_block,
                tokenizer_fn=tokenizer_fn,
            )

        sys_prefix_hash = inferrer.compute_sys_prefix_hash(prefix_hashes)
        max_output_tokens = (
            int(raw_max_out)
            if raw_max_out is not None
            else inferrer.get_predicted_output_p75(tenant_id, sys_prefix_hash, default=256)
        )

        request_id = str(headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}")
        task_id = str(headers.get("x-aip-task-id") or agent_meta.get("task_id") or session_id)
        node_id = str(headers.get("x-aip-node-id") or agent_meta.get("node_id") or request_id)
        raw_parents = headers.get("x-aip-parent-ids") or agent_meta.get("parent_node_ids") or []
        parent_ids = (
            [p.strip() for p in raw_parents.split(",") if p.strip()]
            if isinstance(raw_parents, str)
            else [str(p) for p in raw_parents]
        )
        role = _parse_role(headers.get("x-aip-role") or agent_meta.get("node_role"))
        priority_class = str(
            headers.get("x-aip-priority") or agent_meta.get("priority_class") or "standard"
        )
        expected_fanout = int(agent_meta.get("expected_fanout") or 0)
        if expected_fanout == 0 and not explicit_session:
            expected_fanout = inferrer.get_expected_fanout(tenant_id, sys_prefix_hash)
        tool_queue_depth = max(
            0,
            int(headers.get("x-aip-tool-queue-depth") or agent_meta.get("tool_queue_depth") or 0),
        )
        raw_comp_sibs = headers.get("x-aip-completed-siblings") or agent_meta.get(
            "completed_siblings"
        )
        completed_siblings = max(0, int(raw_comp_sibs or 0))
        total_siblings = max(
            0,
            int(headers.get("x-aip-total-siblings") or agent_meta.get("total_siblings") or 0),
        )
        barrier_wait_ms = max(
            0.0,
            float(headers.get("x-aip-barrier-wait-ms") or agent_meta.get("barrier_wait_ms") or 0.0),
        )
        raw_tool_wait = headers.get("x-aip-expected-tool-wait-ms") or agent_meta.get(
            "expected_tool_wait_ms"
        )
        if raw_tool_wait is not None:
            expected_tool_wait_ms = max(0.0, float(raw_tool_wait))
        elif not explicit_session:
            expected_tool_wait_ms = inferrer.get_expected_tool_wait_ms(
                session_id,
                tenant_id=tenant_id,
                client_key=client_key,
                turn_idx=inferred_turn_idx,
            )
        else:
            expected_tool_wait_ms = 0.0

        raw_slo = headers.get("x-aip-task-slo-ms") or agent_meta.get("task_slo_ms")
        now_ms = clock.now_ms()
        deadline_ms = now_ms + float(raw_slo) if raw_slo is not None else None
        is_terminal = str(
            headers.get("x-aip-task-final") or agent_meta.get("is_final_node") or ""
        ).lower() in ("1", "true", "yes")

        meta = InferenceRequestMeta(
            request_id=request_id,
            tenant_id=tenant_id,
            session_id=session_id,
            task_id=task_id,
            node_id=node_id,
            parent_node_ids=parent_ids,
            node_role=role,
            priority_class=priority_class,
            prompt_token_count=approx_tokens,
            max_output_tokens=max_output_tokens,
            prefix_block_hashes=prefix_hashes,
            arrival_ts_ms=now_ms,
            task_deadline_ts_ms=deadline_ms,
            expected_fanout=expected_fanout,
            completed_siblings=completed_siblings,
            total_siblings=total_siblings,
            barrier_wait_ms=barrier_wait_ms,
            expected_tool_wait_ms=expected_tool_wait_ms,
            tool_queue_depth=tool_queue_depth,
        )

        excluded_backends: set[str] = set()
        decision = await scheduler.acquire_schedule(meta)
        if not decision.admitted or decision.lease is None:
            reason = decision.reject_reason or "overloaded"
            raise HTTPException(
                status_code=429,
                detail=f"Request rejected by AgentInferencePilot admission controller: {reason}",
                headers={"X-AIP-Reject-Reason": reason},
            )

        lease = decision.lease
        backend = scheduler.backends[lease.backend_id]

        async def _run_disaggregated_prefill(active_lease: Any, target_backend: Any) -> float:
            prefill_id = getattr(active_lease, "prefill_backend_id", None)
            if (
                not prefill_id
                or prefill_id == active_lease.backend_id
                or prefill_id not in scheduler.backends
            ):
                return 0.0
            prefill_backend = scheduler.backends[prefill_id]
            try:
                req_dict = orjson.loads(forward_body)
                if not isinstance(req_dict, dict):
                    req_dict = {}
            except orjson.JSONDecodeError:
                req_dict = {}
            prefill_payload = {
                **req_dict,
                "max_tokens": 1,
                "stream": False,
            }
            prefill_req = BackendRequest(
                request_id=f"{request_id}:prefill",
                raw_body=orjson.dumps(prefill_payload),
                prompt_tokens=approx_tokens,
                max_output_tokens=1,
                prefix_block_hashes=prefix_hashes,
                stream=False,
                extra_headers={
                    "X-AIP-Pool-Role": "prefill",
                    "X-AIP-Decode-Target": active_lease.backend_id,
                },
            )
            await prefill_backend.complete(prefill_req)
            recv_kv = getattr(target_backend, "receive_transferred_kv", None)
            transfer_ms = float(getattr(active_lease, "estimated_kv_transfer_ms", 0.0))
            if callable(recv_kv):
                await recv_kv(
                    prefix_hashes,
                    source_backend_id=prefill_id,
                    transfer_ms=transfer_ms,
                )
                return 0.0
            return transfer_ms

        residual_transfer_ms = await _run_disaggregated_prefill(lease, backend)
        backend_req = BackendRequest(
            request_id=request_id,
            raw_body=forward_body,
            prompt_tokens=approx_tokens,
            max_output_tokens=max_output_tokens,
            prefix_block_hashes=prefix_hashes,
            stream=stream,
            remote_kv_source=lease.prefill_backend_id,
            kv_transfer_ms=residual_transfer_ms,
        )

        if stream:
            first_chunk: Any = None
            first_token_ms: float | None = None
            stream_iter: AsyncIterator[Any] | None = None
            max_attempts = 2 if len(scheduler.backends) > 1 else 1
            for attempt in range(max_attempts):
                stream_iter = backend.generate_stream(backend_req)
                try:
                    first_chunk = await stream_iter.__anext__()
                    if first_chunk.is_first_token:
                        first_token_ms = clock.now_ms()
                    break
                except StopAsyncIteration:
                    first_chunk = None
                    break
                except Exception as exc:
                    aclose = getattr(stream_iter, "aclose", None)
                    if callable(aclose):
                        res = aclose()
                        if hasattr(res, "__await__"):
                            await res
                    end_fail_ms = clock.now_ms()
                    fail_outcome = RequestOutcome(
                        request_id=request_id,
                        backend_id=lease.backend_id,
                        success=False,
                        prompt_tokens=approx_tokens,
                        e2e_latency_ms=max(0.0, end_fail_ms - now_ms),
                        error_message=str(exc),
                    )
                    await scheduler.release_schedule(
                        lease, fail_outcome, is_terminal_node=False
                    )
                    if attempt == 0 and _is_retryable_pre_token_error(exc):
                        excluded_backends.add(lease.backend_id)
                        retry_dec = await scheduler.acquire_schedule(
                            meta, exclude_backends=excluded_backends
                        )
                        if retry_dec.admitted and retry_dec.lease is not None:
                            lease = retry_dec.lease
                            backend = scheduler.backends[lease.backend_id]
                            continue
                    if isinstance(exc, httpx.HTTPStatusError):
                        raise HTTPException(
                            status_code=exc.response.status_code,
                            detail=exc.response.text or str(exc),
                        ) from exc
                    raise HTTPException(status_code=502, detail=str(exc)) from exc

            assert stream_iter is not None

            async def sse_generator() -> AsyncIterator[bytes]:
                nonlocal first_token_ms, lease, backend
                cached_tokens = 0
                generated = 0
                preempted = 0
                recomputed = 0
                saw_done = False
                saw_tool_calls = False
                success = True
                client_aborted = False
                err_msg: str | None = None
                partial_text_parts: list[str] = []
                active_stream = stream_iter

                def _capture_chunk_text(raw: bytes) -> None:
                    if not enable_partial_prefix_resume:
                        return
                    text_s = raw.decode("utf-8", errors="ignore")
                    for line in text_s.splitlines():
                        if not line.startswith("data: "):
                            continue
                        body_s = line[6:].strip()
                        if not body_s or body_s == "[DONE]":
                            continue
                        try:
                            obj = orjson.loads(body_s)
                            chs = obj.get("choices") if isinstance(obj, dict) else None
                            if isinstance(chs, list) and chs:
                                delta = chs[0].get("delta") if isinstance(chs[0], dict) else None
                                if isinstance(delta, dict) and isinstance(
                                    delta.get("content"), str
                                ):
                                    partial_text_parts.append(delta["content"])
                        except orjson.JSONDecodeError:
                            pass

                try:
                    if first_chunk is not None:
                        if first_chunk.is_first_token and first_token_ms is None:
                            first_token_ms = clock.now_ms()
                        cached_tokens = max(cached_tokens, first_chunk.cached_prefix_tokens)
                        generated = max(generated, first_chunk.generated_tokens)
                        preempted = max(preempted, first_chunk.preempted_count)
                        recomputed = max(recomputed, first_chunk.recomputed_tokens)
                        _capture_chunk_text(first_chunk.raw_bytes)
                        if (
                            b'"tool_calls"' in first_chunk.raw_bytes
                            or b'"finish_reason":"tool_calls"' in first_chunk.raw_bytes
                        ):
                            saw_tool_calls = True
                        if first_chunk.is_finished and first_chunk.raw_bytes.startswith(
                            b"data: [DONE]"
                        ):
                            saw_done = True
                        yield first_chunk.raw_bytes

                    try:
                        async for chunk in active_stream:
                            if await request.is_disconnected():
                                client_aborted = True
                                success = False
                                err_msg = "client_disconnected"
                                break
                            if chunk.is_first_token and first_token_ms is None:
                                first_token_ms = clock.now_ms()
                            cached_tokens = max(cached_tokens, chunk.cached_prefix_tokens)
                            generated = max(generated, chunk.generated_tokens)
                            preempted = max(preempted, chunk.preempted_count)
                            recomputed = max(recomputed, chunk.recomputed_tokens)
                            if generated > 0 and generated % block_size == 0:
                                scheduler.dag_tracker.update_inflight_decode_blocks(
                                    task_id, request_id, approx_tokens + generated
                                )
                            _capture_chunk_text(chunk.raw_bytes)
                            if (
                                b'"tool_calls"' in chunk.raw_bytes
                                or b'"finish_reason":"tool_calls"' in chunk.raw_bytes
                            ):
                                saw_tool_calls = True
                            if chunk.is_finished and chunk.raw_bytes.startswith(b"data: [DONE]"):
                                saw_done = True
                            yield chunk.raw_bytes
                    except Exception as mid_exc:
                        if (
                            enable_partial_prefix_resume
                            and _is_retryable_pre_token_error(mid_exc)
                            and len(scheduler.backends) > len(excluded_backends) + 1
                            and generated > 0
                        ):
                            excluded_backends.add(lease.backend_id)
                            mid_fail = RequestOutcome(
                                request_id=request_id,
                                backend_id=lease.backend_id,
                                success=False,
                                prompt_tokens=approx_tokens,
                                output_tokens=generated,
                                error_message=str(mid_exc),
                            )
                            await scheduler.release_schedule(
                                lease, mid_fail, is_terminal_node=False
                            )
                            resume_dec = await scheduler.acquire_schedule(
                                meta, exclude_backends=excluded_backends
                            )
                            if not resume_dec.admitted or resume_dec.lease is None:
                                raise
                            lease = resume_dec.lease
                            backend = scheduler.backends[lease.backend_id]
                            try:
                                base_obj = orjson.loads(forward_body)
                            except orjson.JSONDecodeError:
                                base_obj = {}
                            partial_str = "".join(partial_text_parts)
                            if isinstance(base_obj.get("messages"), list) and partial_str:
                                msgs = list(base_obj["messages"])
                                msgs.append({"role": "assistant", "content": partial_str})
                                base_obj["messages"] = msgs
                            remaining_out = max(1, max_output_tokens - generated)
                            base_obj["max_tokens"] = remaining_out
                            resume_req = BackendRequest(
                                request_id=f"{request_id}-resume",
                                raw_body=orjson.dumps(base_obj),
                                prompt_tokens=approx_tokens + generated,
                                max_output_tokens=remaining_out,
                                prefix_block_hashes=prefix_hashes,
                                stream=True,
                            )
                            async for chunk in backend.generate_stream(resume_req):
                                if await request.is_disconnected():
                                    client_aborted = True
                                    success = False
                                    err_msg = "client_disconnected"
                                    break
                                cached_tokens = max(cached_tokens, chunk.cached_prefix_tokens)
                                generated += max(0, chunk.generated_tokens)
                                preempted = max(preempted, chunk.preempted_count)
                                recomputed = max(recomputed, chunk.recomputed_tokens)
                                if chunk.is_finished and chunk.raw_bytes.startswith(
                                    b"data: [DONE]"
                                ):
                                    saw_done = True
                                yield chunk.raw_bytes
                        else:
                            raise

                    if not saw_done and not client_aborted:
                        yield b"data: [DONE]\n\n"
                except asyncio.CancelledError:
                    client_aborted = True
                    success = False
                    err_msg = "client_cancelled"
                    raise
                except Exception as exc:
                    success = False
                    err_msg = str(exc)
                    raise
                finally:
                    end_ms = clock.now_ms()
                    if client_aborted:
                        await scheduler.cancel_task(
                            task_id, reason=err_msg or "client_disconnected"
                        )
                    else:
                        if success and generated > 0:
                            inferrer.observe_outcome(
                                tenant_id=tenant_id,
                                sys_prefix_hash=sys_prefix_hash,
                                output_tokens=generated,
                                observed_fanout=expected_fanout,
                            )
                        if not explicit_session and success:
                            inferrer.record_completion(
                                session_id,
                                has_tool_call=saw_tool_calls,
                                tenant_id=tenant_id,
                                output_tokens=generated,
                            )
                        ttft = (
                            max(0.0, first_token_ms - now_ms)
                            if first_token_ms is not None
                            else max(0.0, end_ms - now_ms)
                        )
                        tpot = (
                            max(0.0, (end_ms - first_token_ms) / max(1, generated - 1))
                            if first_token_ms is not None and generated > 1
                            else 0.0
                        )
                        outcome = RequestOutcome(
                            request_id=request_id,
                            backend_id=lease.backend_id,
                            success=success,
                            prompt_tokens=approx_tokens,
                            cached_prefix_tokens=cached_tokens,
                            output_tokens=generated,
                            ttft_ms=ttft,
                            tpot_ms=tpot,
                            e2e_latency_ms=max(0.0, end_ms - now_ms),
                            preempted_count=preempted,
                            recomputed_tokens=recomputed,
                            error_message=err_msg,
                        )
                        await scheduler.release_schedule(
                            lease, outcome, is_terminal_node=is_terminal
                        )

            stream_headers = {
                "X-AIP-Backend-Id": lease.backend_id,
                "X-AIP-Task-Id": task_id,
                "X-AIP-Session-Id": session_id,
            }
            if lease.prefill_backend_id:
                stream_headers["X-AIP-Prefill-Backend"] = lease.prefill_backend_id

            return StreamingResponse(
                sse_generator(),
                media_type="text/event-stream",
                headers=stream_headers,
            )

        # Non-streaming OpenAI chat completion pass-through with single pre-token failover retry
        max_attempts = 2 if len(scheduler.backends) > 1 else 1
        resp_bytes = b""
        for attempt in range(max_attempts):
            prompt_tokens_actual = approx_tokens
            cached_tokens = 0
            generated = 0
            preempted = 0
            recomputed = 0
            saw_tool_calls = False
            success = True
            err_msg = None
            retrying = False
            try:
                completion = await backend.complete(backend_req)
                prompt_tokens_actual = completion.prompt_tokens or approx_tokens
                cached_tokens = completion.cached_prefix_tokens
                generated = completion.generated_tokens
                preempted = completion.preempted_count
                recomputed = completion.recomputed_tokens
                resp_bytes = completion.raw_bytes
                try:
                    resp_obj = orjson.loads(resp_bytes)
                    choices = resp_obj.get("choices") if isinstance(resp_obj, dict) else None
                    if isinstance(choices, list) and choices:
                        ch0 = choices[0]
                        msg0 = ch0.get("message") if isinstance(ch0, dict) else None
                        if (
                            isinstance(ch0, dict) and ch0.get("finish_reason") == "tool_calls"
                        ) or (isinstance(msg0, dict) and bool(msg0.get("tool_calls"))):
                            saw_tool_calls = True
                except orjson.JSONDecodeError:
                    pass
                break
            except Exception as exc:
                success = False
                err_msg = (
                    exc.response.text or str(exc)
                    if isinstance(exc, httpx.HTTPStatusError)
                    else str(exc)
                )
                if attempt == 0 and _is_retryable_pre_token_error(exc):
                    retrying = True
                else:
                    if isinstance(exc, httpx.HTTPStatusError):
                        raise HTTPException(
                            status_code=exc.response.status_code, detail=err_msg
                        ) from exc
                    raise HTTPException(status_code=502, detail=err_msg) from exc
            finally:
                end_ms = clock.now_ms()
                if success and generated > 0:
                    inferrer.observe_outcome(
                        tenant_id=tenant_id,
                        sys_prefix_hash=sys_prefix_hash,
                        output_tokens=generated,
                        observed_fanout=expected_fanout,
                    )
                if not explicit_session and success:
                    inferrer.record_completion(
                        session_id,
                        has_tool_call=saw_tool_calls,
                        tenant_id=tenant_id,
                        output_tokens=generated,
                    )
                e2e = max(0.0, end_ms - now_ms)
                tpot = (e2e / generated) if generated > 0 else 0.0
                outcome = RequestOutcome(
                    request_id=request_id,
                    backend_id=lease.backend_id,
                    success=success,
                    prompt_tokens=prompt_tokens_actual,
                    cached_prefix_tokens=cached_tokens,
                    output_tokens=generated,
                    ttft_ms=e2e,
                    tpot_ms=tpot,
                    e2e_latency_ms=e2e,
                    preempted_count=preempted,
                    recomputed_tokens=recomputed,
                    error_message=err_msg,
                )
                await scheduler.release_schedule(
                    lease, outcome, is_terminal_node=False if retrying else is_terminal
                )

            if retrying:
                excluded_backends.add(lease.backend_id)
                retry_dec = await scheduler.acquire_schedule(
                    meta, exclude_backends=excluded_backends
                )
                if retry_dec.admitted and retry_dec.lease is not None:
                    lease = retry_dec.lease
                    backend = scheduler.backends[lease.backend_id]
                    residual_transfer_ms = await _run_disaggregated_prefill(lease, backend)
                    backend_req = BackendRequest(
                        request_id=request_id,
                        raw_body=forward_body,
                        prompt_tokens=approx_tokens,
                        max_output_tokens=max_output_tokens,
                        prefix_block_hashes=prefix_hashes,
                        stream=stream,
                        remote_kv_source=lease.prefill_backend_id,
                        kv_transfer_ms=residual_transfer_ms,
                    )
                    continue
                raise HTTPException(status_code=502, detail=err_msg or "No healthy backup backend")

        resp_headers = {
            "X-AIP-Backend-Id": lease.backend_id,
            "X-AIP-Task-Id": task_id,
            "X-AIP-Session-Id": session_id,
        }
        if lease.prefill_backend_id:
            resp_headers["X-AIP-Prefill-Backend"] = lease.prefill_backend_id

        return Response(
            content=resp_bytes,
            media_type="application/json",
            headers=resp_headers,
        )

    return router
