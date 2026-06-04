"""
FastAPI server for the Insurance Recommendation System.

Endpoints:
  GET  /                    — serves frontend/index.html
  POST /chat                — one conversation turn (stateless; caller holds state)
  GET  /recommend/stream    — SSE stream: status messages + policy cards
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    from db.policy_cache import init_db
    init_db()
    yield


app = FastAPI(title="Insurance Recommendation System", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND = Path(__file__).parent / "frontend"
app.mount("/static", StaticFiles(directory=str(_FRONTEND)), name="static")


# ── Comparison session registry ────────────────────────────────────────────────

@dataclasses.dataclass
class _CompareSession:
    answer_queue: queue.Queue        # blocking; comparison thread reads from here
    event_queue: asyncio.Queue       # async; SSE generator reads from here
    loop: asyncio.AbstractEventLoop  # captured in async context; used by thread
    thread: threading.Thread

_compare_sessions: Dict[str, _CompareSession] = {}


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]] = []
    user_profile: Optional[Dict[str, Any]] = None
    intent_confirmed: bool = False
    is_sufficient: bool = False
    missing_fields: List[str] = []
    sufficiency_reason: str = ""
    turn_count: int = 0


class ChatResponse(BaseModel):
    reply: str
    messages: List[Dict[str, str]]
    user_profile: Optional[Dict[str, Any]]
    intent_confirmed: bool
    is_sufficient: bool
    missing_fields: List[str]
    sufficiency_reason: str
    turn_count: int


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_index():
    return FileResponse(str(_FRONTEND / "index.html"))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Run one conversation turn and return the updated state."""
    from fastapi import HTTPException
    from conversation_engine.graph import app as conv_app
    from conversation_engine.state import ConversationState
    from schema.models import UserRequirements

    # Refuse new turns once requirements are gathered — recommendation is running.
    if req.is_sufficient:
        raise HTTPException(status_code=423, detail="Conversation locked: recommendation in progress.")

    profile: Optional[UserRequirements] = None
    if req.user_profile:
        try:
            profile = UserRequirements(**req.user_profile)
        except Exception:
            profile = None

    state: ConversationState = {
        "messages": req.messages,
        "user_profile": profile,
        "intent_confirmed": req.intent_confirmed,
        "is_sufficient": req.is_sufficient,
        "missing_fields": req.missing_fields,
        "sufficiency_reason": req.sufficiency_reason,
        "recommendation_result": None,
        "turn_count": req.turn_count,
    }

    # Run in a thread so we don't block the event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, conv_app.invoke, state)

    # Extract the latest assistant reply.
    # When is_sufficient=true the graph skips chat_node, so no new assistant
    # message is appended — fall back to the last assistant message in history.
    reply = ""
    for msg in reversed(result.get("messages", [])):
        if msg.get("role") == "assistant":
            reply = msg["content"]
            break

    updated_profile = result.get("user_profile")

    return ChatResponse(
        reply=reply,
        messages=result.get("messages", []),
        user_profile=updated_profile.model_dump() if updated_profile else None,
        intent_confirmed=result.get("intent_confirmed", False),
        is_sufficient=result.get("is_sufficient", False),
        missing_fields=result.get("missing_fields", []),
        sufficiency_reason=result.get("sufficiency_reason", ""),
        turn_count=result.get("turn_count", 0),
    )


@app.get("/recommend/stream")
async def recommend_stream(profile: str = "{}"):
    """
    SSE endpoint that runs the recommendation engine and streams events:
      event: status  — plain-text progress message
      event: policy  — JSON policy card object
      event: done    — JSON summary {count, simulator_paths}
      event: error   — JSON {message}
    """
    try:
        profile_dict = json.loads(profile)
    except json.JSONDecodeError:
        profile_dict = {}

    return StreamingResponse(
        _recommendation_stream(profile_dict),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── SSE generator ──────────────────────────────────────────────────────────────

async def _recommendation_stream(profile_dict: dict) -> AsyncGenerator[str, None]:
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def _sse(event: str, data: Any) -> str:
        payload = data if isinstance(data, str) else json.dumps(data, default=str)
        return f"event: {event}\ndata: {payload}\n\n"

    def _put(event: str, data: Any):
        loop.call_soon_threadsafe(queue.put_nowait, _sse(event, data))

    def run_engine():
        try:
            from schema.models import UserRequirements, Policy
            from tools.policy_tools import load_policy_document
            from recommendation_engine.subagents.policy_fetcher import PolicyFetcher as PF
            from recommendation_engine.subagents.key_info_retriever import KeyInfoRetriever as KIR, _key_info_to_payload
            from db.policy_cache import save_policy

            try:
                requirements = UserRequirements(**profile_dict)
            except Exception:
                requirements = UserRequirements()

            _put("status", "Connecting to comparefirst.sg…")

            # --- Policy fetch with streaming callback ---
            # raw_by_name tracks the raw dict for later key-info enrichment
            raw_by_name: dict = {}

            def on_policy_found(p: dict):
                name = p.get("policy_name", "")
                raw_by_name[name] = p
                roi = p.get("return_rate", 0.0) or 0.0
                card = {
                    "policy_name": name,
                    "insurer": p.get("insurer", ""),
                    "annual_premium": p.get("annual_premium", "N/A"),
                    "total_premium": p.get("total_premium", "N/A"),
                    "coverage_term_years": p.get("coverage_term_years", "N/A"),
                    "credit_rating": p.get("credit_rating", "N/A"),
                    "roi": round(roi * 100, 2),
                    "local_pdf_available": p.get("local_pdf_available", False),
                    "pdf_url": p.get("product_summary_url", ""),
                    "key_info": None,
                }
                try:
                    save_policy(card)
                except Exception as exc:
                    logger.warning("[Server] save_policy failed for %s: %s", name, exc)
                _put("policy", card)

            _put("status", "Searching for matching policies…")

            fetcher = PF(count=3)
            crawled = fetcher.fetch(requirements, on_policy_found=on_policy_found)

            _put("status", f"Found {len(crawled)} policies. Loading documents…")

            # Build Policy objects with documents
            policies = []
            for p in crawled:
                doc = load_policy_document(p.get("policy_name", ""))
                policies.append(Policy(
                    policy_name=p.get("policy_name", ""),
                    insurer=p.get("insurer", ""),
                    basic_info=p,
                    policy_document=doc,
                    return_rate=p.get("return_rate", 0.0),
                ))

            docs_available = sum(1 for p in policies if p.policy_document)
            _put("status", f"{docs_available} policy documents available. Retrieving key info…")

            # --- Key info retrieval ---
            retriever = KIR(retrieval="document")

            for policy in policies:
                if not policy.policy_document:
                    continue
                _put("status", f"Analysing key info for {policy.policy_name}…")
                try:
                    results, evaluation = retriever.retrieve(
                        policy_name=policy.policy_name,
                        policy_document=policy.policy_document,
                    )
                    _put("key_info", {
                        "policy_name": policy.policy_name,
                        "key_info": _key_info_to_payload(results),
                        "pros": evaluation.pros,
                        "cons": evaluation.cons,
                    })
                except Exception as exc:
                    logger.warning("[Server] Key info failed for %s: %s", policy.policy_name, exc)

            _put("status", "All done!")
            _put("done", {"count": len(crawled)})

        except Exception as exc:
            logger.error("[Server] recommendation stream error: %s", exc, exc_info=True)
            _put("error", {"message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

    thread = threading.Thread(target=run_engine, daemon=True)
    thread.start()

    while True:
        item = await queue.get()
        if item is None:
            break
        yield item


# ── Simulator endpoints ────────────────────────────────────────────────────────

class SimulatorBuildRequest(BaseModel):
    policy_name: str
    annual_premium: Optional[str] = None
    total_premium: Optional[str] = None
    sum_assured: Optional[float] = None


class SimulatorRunRequest(BaseModel):
    policy_name: str
    inputs: Dict[str, Any]


@app.get("/simulator/build")
async def simulator_build(policy_name: str, annual_premium: str = "", total_premium: str = "", sum_assured: float = 0):
    """
    SSE endpoint that runs claim_info_retriever then scenario_coder for a policy.
    Streams:
      event: status  — progress text
      event: schemas — JSON {input_schema, output_schema}
      event: done    — JSON {policy_name}
      event: error   — JSON {message}
    """
    return StreamingResponse(
        _simulator_build_stream(policy_name, annual_premium, total_premium, sum_assured),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _simulator_build_stream(
    policy_name: str,
    annual_premium: str,
    total_premium: str,
    sum_assured: float,
) -> AsyncGenerator[str, None]:
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def _sse(event: str, data: Any) -> str:
        payload = data if isinstance(data, str) else json.dumps(data, default=str)
        return f"event: {event}\ndata: {payload}\n\n"

    def _put(event: str, data: Any):
        loop.call_soon_threadsafe(queue.put_nowait, _sse(event, data))

    def run_build():
        try:
            from tools.policy_tools import load_policy_document
            from recommendation_engine.subagents.claim_info_retriever import ClaimInfoRetriever
            from recommendation_engine.subagents.scenario_coder import ScenarioCoder, codebank_path, load_schemas

            if codebank_path(policy_name).exists():
                _put("status", f"Simulator already exists for '{policy_name}'. Loading schemas…")
            else:
                doc = load_policy_document(policy_name)
                if not doc:
                    _put("error", {"message": f"No document found for '{policy_name}'. Cannot build simulator."})
                    return

                _put("status", f"Retrieving claim scenarios for {policy_name}…")
                retriever = ClaimInfoRetriever(retrieval="document")
                results = retriever.retrieve(
                    policy_name=policy_name,
                    policy_document=doc,
                )

                scenarios_found = [r.scenario_key for r in results if r.sufficient]
                _put("status", f"Found scenarios: {', '.join(scenarios_found) or 'none'}. Generating simulator code…")

                coder = ScenarioCoder()
                coder.generate(
                    policy_name=policy_name,
                    retrieval_results=results,
                    force=True,
                )

            _put("status", "Simulator built. Loading schemas…")
            schemas = load_schemas(policy_name)

            if "error" in schemas:
                _put("error", {"message": schemas["error"]})
                return

            _put("schemas", {
                "policy_name": policy_name,
                "annual_premium": annual_premium,
                "total_premium": total_premium,
                "sum_assured": sum_assured,
                "input_schema": schemas.get("input_schema", []),
                "output_schema": schemas.get("output_schema", []),
            })
            _put("done", {"policy_name": policy_name})

        except Exception as exc:
            logger.error("[Server] simulator build error for '%s': %s", policy_name, exc, exc_info=True)
            _put("error", {"message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    thread = threading.Thread(target=run_build, daemon=True)
    thread.start()

    while True:
        item = await queue.get()
        if item is None:
            break
        yield item


@app.post("/simulator/run")
async def simulator_run(req: SimulatorRunRequest):
    """Run a cached simulator with the provided inputs."""
    from recommendation_engine.subagents.scenario_coder import run_simulator

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, run_simulator, req.policy_name, req.inputs
    )
    return JSONResponse(content=result)


# ── Comparison engine endpoints ───────────────────────────────────────────────

class CompareStartRequest(BaseModel):
    session_id: str
    policy_names: List[str]
    user_profile: Optional[Dict[str, Any]] = None


class CompareReplyRequest(BaseModel):
    session_id: str
    text: str


def _compare_sse_put(session: _CompareSession, event: str, data: Any):
    """Thread-safe enqueue of an SSE-formatted string into the async event queue."""
    payload = data if isinstance(data, str) else json.dumps(data, default=str)
    msg = f"event: {event}\ndata: {payload}\n\n"
    session.loop.call_soon_threadsafe(session.event_queue.put_nowait, msg)


def _run_comparison(
    session_id: str,
    policy_names: List[str],
    user_requirements: Any,
    session: _CompareSession,
) -> None:
    """Background thread: runs Planner and bridges ask_user to the SSE stream."""
    try:
        from comparison_engine.workflow import Planner

        def ask_fn(question: str) -> str:
            # Send the question to the frontend via SSE
            _compare_sse_put(session, "ask_user", {"question": question})
            # Block until /compare/reply delivers the answer
            return session.answer_queue.get()

        _compare_sse_put(session, "status", "Starting comparison…")
        planner = Planner(ask_fn=ask_fn)
        recommendation = planner.run(policy_names, user_requirements)
        _compare_sse_put(session, "result", {"text": recommendation})
        _compare_sse_put(session, "done", {})
    except Exception as exc:
        logger.error("[Compare] session %s error: %s", session_id, exc, exc_info=True)
        _compare_sse_put(session, "error", {"message": str(exc)})
    finally:
        # Sentinel closes the SSE generator
        session.loop.call_soon_threadsafe(session.event_queue.put_nowait, None)
        _compare_sessions.pop(session_id, None)


@app.post("/compare/start")
async def compare_start(req: CompareStartRequest):
    """Create a comparison session and start the engine in the background."""
    from fastapi import HTTPException
    from schema.models import UserRequirements

    if not 2 <= len(req.policy_names) <= 5:
        raise HTTPException(status_code=422, detail="Select between 2 and 5 policies.")

    if req.session_id in _compare_sessions:
        raise HTTPException(status_code=409, detail="Session already exists.")

    user_req: UserRequirements
    if req.user_profile:
        try:
            user_req = UserRequirements(**req.user_profile)
        except Exception:
            user_req = UserRequirements()
    else:
        user_req = UserRequirements()

    session = _CompareSession(
        answer_queue=queue.Queue(),
        event_queue=asyncio.Queue(),
        loop=asyncio.get_event_loop(),
        thread=threading.Thread(target=lambda: None, daemon=True),  # placeholder
    )
    session.thread = threading.Thread(
        target=_run_comparison,
        args=(req.session_id, req.policy_names, user_req, session),
        daemon=True,
    )
    _compare_sessions[req.session_id] = session
    session.thread.start()
    return {"session_id": req.session_id}


@app.get("/compare/stream")
async def compare_stream(session_id: str):
    """SSE stream for a running comparison session."""
    from fastapi import HTTPException

    session = _compare_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    async def _generate() -> AsyncGenerator[str, None]:
        while True:
            item = await session.event_queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/compare/reply", status_code=204)
async def compare_reply(req: CompareReplyRequest):
    """Deliver the user's answer to a waiting comparison engine."""
    from fastapi import HTTPException

    session = _compare_sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or already finished.")
    session.answer_queue.put(req.text)


# ── Dev entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
