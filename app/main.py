from __future__ import annotations

import json
import smtplib
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.engine import (
    extract_text_from_pdf,
    generate_cold_email,
    generate_email_candidates,
    parse_profile,
    rank_startups,
    verify_domain_mx,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
STARTUPS_PATH = DATA_DIR / "startups.json"
OUTREACH_PATH = DATA_DIR / "outreach.json"
PROFILE_PATH = DATA_DIR / "profile_state.json"

VALID_STATUSES = {"Drafted", "Test Sent", "Follow-up Due", "Replied"}

DEMO_PROFILE_INPUT = {
    "name": "Aarav Sharma",
    "sender_email": "aarav.sharma@example.com",
    "skills": "Python, PyTorch, FastAPI, TypeScript, React, LLMs, Voice AI, RAG, Distributed Systems, PostgreSQL",
    "what_built": (
        "Built VaaniFlow, a low-latency Hindi-English voice AI agent using FastAPI and streaming TTS, "
        "plus an open-source RAG evaluation harness handling 50k+ daily queries."
    ),
    "target_roles": "Founding Engineer / AI Systems Engineer",
    "raw_text": (
        "Aarav Sharma — Bengaluru\n"
        "B.Tech Computer Science, IIIT Hyderabad\n"
        "Skills: Python, PyTorch, FastAPI, TypeScript, React, LLMs, Indic LLMs, Voice AI, Speech AI, "
        "AI Agents, Tool Calling, RAG, Distributed Systems, Kubernetes, PostgreSQL, GraphQL\n"
        "Experience & Projects:\n"
        "- Built VaaniFlow, a real-time bilingual Hindi/English voice agent pipeline (<320ms latency) with FastAPI and PyTorch.\n"
        "- Engineered a deterministic tool-calling & MCP integration layer for autonomous customer-support agents.\n"
        "- Scaled an async Python + PostgreSQL ingestion engine processing 50k+ daily documents."
    ),
}

app = FastAPI(
    title="ReachIndia AI",
    description="Zero-API-key, deterministic NLP cold-emailing workbench for reaching founders at top Indian startups.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_storage_lock = threading.Lock()
_memory_profile: dict[str, Any] = parse_profile()
_memory_outreach: list[dict[str, Any]] = []


def _load_startups() -> list[dict[str, Any]]:
    if not STARTUPS_PATH.exists():
        return []
    with STARTUPS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


STARTUPS: list[dict[str, Any]] = _load_startups()
STARTUPS_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in STARTUPS}


def _read_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write_json_safe(path: Path, payload: Any) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp_path.replace(path)
        return True
    except Exception:
        return False


def _get_current_profile() -> dict[str, Any]:
    global _memory_profile
    with _storage_lock:
        saved = _read_json_safe(PROFILE_PATH, None)
        if isinstance(saved, dict) and saved:
            _memory_profile = saved
        return dict(_memory_profile)


def _save_current_profile(profile: dict[str, Any]) -> None:
    global _memory_profile
    with _storage_lock:
        _memory_profile = profile
        _write_json_safe(PROFILE_PATH, profile)


def _get_outreach_items() -> list[dict[str, Any]]:
    global _memory_outreach
    with _storage_lock:
        saved = _read_json_safe(OUTREACH_PATH, None)
        if isinstance(saved, list):
            _memory_outreach = saved
        return list(_memory_outreach)


def _save_outreach_items(items: list[dict[str, Any]]) -> None:
    global _memory_outreach
    with _storage_lock:
        _memory_outreach = items
        _write_json_safe(OUTREACH_PATH, items)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _send_test_to_self_smtp(
    smtp_cfg: dict[str, Any],
    subject: str,
    body: str,
    target_founder: str,
    target_company: str,
    simulated_to_email: str,
) -> dict[str, Any]:
    """Send a safe test email ONLY to the user's own test_to_email address."""
    host = str(smtp_cfg.get("host", "")).strip()
    port = int(smtp_cfg.get("port", 587) or 587)
    username = str(smtp_cfg.get("username", "")).strip()
    password = str(smtp_cfg.get("password", ""))
    test_to_email = str(smtp_cfg.get("test_to_email", "")).strip()

    if not host or not test_to_email:
        raise HTTPException(
            status_code=400,
            detail="SMTP test-to-self requires both 'host' and 'test_to_email'.",
        )

    # Hard safety guardrail: refuse if user somehow puts the founder's email as test_to_email.
    if test_to_email.lower() == simulated_to_email.lower():
        raise HTTPException(
            status_code=400,
            detail="Safety block: SMTP test-to-self cannot target an external founder's address. Use your own inbox.",
        )

    msg = EmailMessage()
    sender_addr = username if "@" in username else test_to_email
    msg["From"] = sender_addr
    msg["To"] = test_to_email
    msg["Subject"] = f"[ReachIndia Test -> {target_company} / {target_founder}] {subject}"
    msg.set_content(
        f"--- ReachIndia AI Safe Test-to-Self Preview ---\n"
        f"Intended Target: {target_founder} ({target_company}) <{simulated_to_email}>\n"
        f"Safety Notice: External founder was NOT emailed.\n"
        f"------------------------------------------------\n\n"
        f"{body}"
    )

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=10) as server:
                if username and password:
                    server.login(username, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=10) as server:
                server.ehlo()
                try:
                    server.starttls()
                    server.ehlo()
                except smtplib.SMTPException:
                    pass
                if username and password:
                    server.login(username, password)
                server.send_message(msg)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"SMTP delivery failed: {type(exc).__name__}: {exc}",
        ) from exc

    return {
        "delivered_to": test_to_email,
        "smtp_host": host,
        "smtp_port": port,
    }


@app.get("/")
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/health")
@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ReachIndia AI",
        "startups_loaded": len(STARTUPS),
        "zero_api_key_mode": True,
    }


@app.get("/api/demo-profile")
async def get_demo_profile() -> dict[str, Any]:
    parsed = parse_profile(**DEMO_PROFILE_INPUT)
    parsed["is_demo"] = True
    _save_current_profile(parsed)
    return {"profile": parsed}


@app.get("/api/profile")
async def get_profile() -> dict[str, Any]:
    return {"profile": _get_current_profile()}


@app.post("/api/profile")
async def upsert_profile(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").lower()
    pdf_text = ""
    filename = ""

    if "multipart/form-data" in content_type:
        form = await request.form()
        resume_file = form.get("resume_pdf")
        if resume_file is not None and hasattr(resume_file, "read"):
            pdf_bytes = await resume_file.read()
            filename = getattr(resume_file, "filename", "") or ""
            if pdf_bytes:
                try:
                    pdf_text = extract_text_from_pdf(pdf_bytes)
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Could not parse uploaded PDF: {exc}",
                    ) from exc

        raw_text = str(form.get("raw_text", "") or "")
        combined_raw = "\n".join(part for part in [pdf_text, raw_text] if part.strip())
        parsed = parse_profile(
            raw_text=combined_raw,
            name=str(form.get("name", "") or ""),
            skills=str(form.get("skills", "") or ""),
            what_built=str(form.get("what_built", "") or ""),
            target_roles=str(form.get("target_roles", "") or ""),
            sender_email=str(form.get("sender_email", "") or ""),
        )
    else:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        parsed = parse_profile(
            raw_text=str(payload.get("raw_text", "") or ""),
            name=str(payload.get("name", "") or ""),
            skills=str(payload.get("skills", "") or ""),
            what_built=str(payload.get("what_built", "") or ""),
            target_roles=str(payload.get("target_roles", "") or ""),
            sender_email=str(payload.get("sender_email", "") or ""),
        )

    parsed["pdf_filename"] = filename
    parsed["pdf_char_count"] = len(pdf_text)
    parsed["updated_at"] = _utc_now_iso()
    _save_current_profile(parsed)
    return {"profile": parsed}


def _enrich_matches(
    profile: dict[str, Any],
    q: str = "",
    stage: str = "",
    location: str = "",
    min_score: int = 0,
    include_mx: bool = True,
) -> list[dict[str, Any]]:
    ranked = rank_startups(profile, STARTUPS)

    if include_mx and ranked:
        domains = list({s["domain"] for s in ranked})
        with ThreadPoolExecutor(max_workers=10) as pool:
            mx_results = dict(zip(domains, pool.map(verify_domain_mx, domains)))
    else:
        mx_results = {}

    enriched: list[dict[str, Any]] = []
    q_low = q.strip().lower()
    stage_low = stage.strip().lower()
    loc_low = location.strip().lower()

    for s in ranked:
        if s["match_score"] < min_score:
            continue
        if stage_low and stage_low != "all" and stage_low not in s.get("stage", "").lower():
            continue
        if loc_low and loc_low != "all" and loc_low not in s.get("location", "").lower():
            continue
        if q_low:
            haystack = " ".join(
                [
                    s["company"],
                    s["founder"],
                    s["role"],
                    s["location"],
                    s["stage"],
                    s["bio"],
                    s["recent_milestone"],
                    " ".join(s.get("tags", [])),
                ]
            ).lower()
            if q_low not in haystack:
                continue

        mx_info = mx_results.get(s["domain"])
        email_pack = generate_email_candidates(
            founder=s["founder"],
            domain=s["domain"],
            email_patterns=s.get("email_patterns"),
            mx_info=mx_info,
        )
        item = dict(s)
        item["email_guess"] = email_pack["primary_guess"]
        item["mx_status"] = email_pack["mx"]["status"]
        item["mx_valid"] = email_pack["mx"]["mx_valid"]
        item["mail_provider"] = email_pack["mx"]["provider"]
        item["email_candidates"] = email_pack["candidates"]
        item["mx_records"] = email_pack["mx"]["mx_records"]
        item["deliverability_note"] = email_pack["mx"]["deliverability_note"]
        enriched.append(item)

    return enriched


@app.get("/api/matches")
async def get_matches(
    q: str = Query(default=""),
    stage: str = Query(default=""),
    location: str = Query(default=""),
    min_score: int = Query(default=0, ge=0, le=99),
    include_mx: bool = Query(default=True),
) -> dict[str, Any]:
    profile = _get_current_profile()
    matches = _enrich_matches(
        profile=profile,
        q=q,
        stage=stage,
        location=location,
        min_score=min_score,
        include_mx=include_mx,
    )
    return {
        "count": len(matches),
        "total_startups": len(STARTUPS),
        "profile_name": profile.get("name", ""),
        "matches": matches,
    }


@app.post("/api/matches")
async def post_matches(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    profile = payload.get("profile")
    if isinstance(profile, dict) and profile:
        # Normalize if caller passed raw fields instead of parsed profile.
        if "extracted_skills" not in profile:
            profile = parse_profile(
                raw_text=str(profile.get("raw_text", "") or ""),
                name=str(profile.get("name", "") or ""),
                skills=str(profile.get("skills", "") or ""),
                what_built=str(profile.get("what_built", "") or ""),
                target_roles=str(profile.get("target_roles", "") or ""),
                sender_email=str(profile.get("sender_email", "") or ""),
            )
    else:
        profile = _get_current_profile()

    matches = _enrich_matches(
        profile=profile,
        q=str(payload.get("q", "") or ""),
        stage=str(payload.get("stage", "") or ""),
        location=str(payload.get("location", "") or ""),
        min_score=int(payload.get("min_score", 0) or 0),
        include_mx=bool(payload.get("include_mx", True)),
    )
    return {
        "count": len(matches),
        "total_startups": len(STARTUPS),
        "profile_name": profile.get("name", ""),
        "matches": matches,
    }


@app.get("/api/verify-email")
async def get_verify_email(
    startup_id: str = Query(default=""),
    founder: str = Query(default=""),
    domain: str = Query(default=""),
) -> dict[str, Any]:
    if startup_id:
        startup = STARTUPS_BY_ID.get(startup_id)
        if not startup:
            raise HTTPException(status_code=404, detail=f"Startup '{startup_id}' not found.")
        return generate_email_candidates(
            founder=startup["founder"],
            domain=startup["domain"],
            email_patterns=startup.get("email_patterns"),
        )
    if not founder or not domain:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'startup_id' or both 'founder' and 'domain'.",
        )
    return generate_email_candidates(founder=founder, domain=domain)


@app.post("/api/verify-email")
async def post_verify_email(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    startup_id = str(payload.get("startup_id", "") or "").strip()
    if startup_id:
        startup = STARTUPS_BY_ID.get(startup_id)
        if not startup:
            raise HTTPException(status_code=404, detail=f"Startup '{startup_id}' not found.")
        return generate_email_candidates(
            founder=startup["founder"],
            domain=startup["domain"],
            email_patterns=startup.get("email_patterns"),
        )

    founder = str(payload.get("founder", "") or "").strip()
    domain = str(payload.get("domain", "") or "").strip()
    patterns = payload.get("email_patterns")
    if not founder or not domain:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'startup_id' or both 'founder' and 'domain'.",
        )
    return generate_email_candidates(
        founder=founder,
        domain=domain,
        email_patterns=patterns if isinstance(patterns, list) else None,
    )


@app.post("/api/generate-email")
async def post_generate_email(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    startup_id = str(payload.get("startup_id", "") or "").strip()
    startup = STARTUPS_BY_ID.get(startup_id)
    if not startup:
        raise HTTPException(status_code=404, detail=f"Startup '{startup_id}' not found.")

    profile = payload.get("profile")
    if not isinstance(profile, dict) or not profile:
        profile = _get_current_profile()

    ranked_single = rank_startups(profile, [startup])[0]
    email_pack = generate_email_candidates(
        founder=startup["founder"],
        domain=startup["domain"],
        email_patterns=startup.get("email_patterns"),
    )
    candidate_email = str(payload.get("candidate_email", "") or "").strip() or email_pack["primary_guess"]
    tone = str(payload.get("tone", "Direct Builder") or "Direct Builder")

    draft = generate_cold_email(
        profile=profile,
        startup=ranked_single,
        tone=tone,
        candidate_email=candidate_email,
    )
    draft["mx"] = email_pack["mx"]
    draft["candidates"] = email_pack["candidates"]
    return draft


@app.get("/api/outreach")
async def list_outreach(status: str = Query(default="")) -> dict[str, Any]:
    items = _get_outreach_items()
    if status and status != "All":
        items = [item for item in items if item.get("status") == status]
    items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return {"count": len(items), "items": items}


@app.post("/api/outreach")
async def create_outreach(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    startup_id = str(payload.get("startup_id", "") or "").strip()
    startup = STARTUPS_BY_ID.get(startup_id)
    if not startup:
        raise HTTPException(status_code=404, detail=f"Startup '{startup_id}' not found.")

    subject = str(payload.get("subject", "") or "").strip()
    body = str(payload.get("body", "") or "").strip()
    if not subject or not body:
        raise HTTPException(status_code=400, detail="Both 'subject' and 'body' are required.")

    mode = str(payload.get("mode", "test_simulated") or "test_simulated").strip()
    tone = str(payload.get("tone", "Direct Builder") or "Direct Builder").strip()
    to_email = str(payload.get("to_email", "") or "").strip()
    if not to_email:
        to_email = generate_email_candidates(
            startup["founder"], startup["domain"], startup.get("email_patterns")
        )["primary_guess"]

    delivery_note = "Saved as local draft."
    status = "Drafted"
    smtp_receipt = None

    if mode == "test_smtp":
        smtp_cfg = payload.get("smtp_config") or {}
        if not isinstance(smtp_cfg, dict):
            raise HTTPException(status_code=400, detail="Invalid smtp_config.")
        smtp_receipt = _send_test_to_self_smtp(
            smtp_cfg=smtp_cfg,
            subject=subject,
            body=body,
            target_founder=startup["founder"],
            target_company=startup["company"],
            simulated_to_email=to_email,
        )
        status = "Test Sent"
        delivery_note = (
            f"Safe test email delivered to your inbox ({smtp_receipt['delivered_to']}). "
            f"External founder ({to_email}) was NOT contacted."
        )
    elif mode == "test_simulated":
        status = "Test Sent"
        delivery_note = (
            f"Simulated Safe Test logged at {datetime.now().strftime('%H:%M:%S')}. "
            f"No external email was sent to {to_email}."
        )

    now = _utc_now_iso()
    record = {
        "id": str(uuid.uuid4())[:8],
        "startup_id": startup["id"],
        "company": startup["company"],
        "founder": startup["founder"],
        "role": startup["role"],
        "to_email": to_email,
        "tone": tone,
        "subject": subject,
        "body": body,
        "word_count": len(body.split()),
        "status": status,
        "delivery_mode": mode,
        "delivery_note": delivery_note,
        "created_at": now,
        "updated_at": now,
    }

    items = _get_outreach_items()
    items.insert(0, record)
    _save_outreach_items(items)

    return {"item": record, "smtp_receipt": smtp_receipt}


@app.patch("/api/outreach/{item_id}")
async def update_outreach(item_id: str, request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    items = _get_outreach_items()
    target = next((item for item in items if item["id"] == item_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Outreach record '{item_id}' not found.")

    if "status" in payload:
        new_status = str(payload["status"]).strip()
        if new_status not in VALID_STATUSES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status '{new_status}'. Choose from {sorted(VALID_STATUSES)}.",
            )
        target["status"] = new_status

    if "subject" in payload and str(payload["subject"]).strip():
        target["subject"] = str(payload["subject"]).strip()
    if "body" in payload and str(payload["body"]).strip():
        target["body"] = str(payload["body"]).strip()
        target["word_count"] = len(target["body"].split())

    target["updated_at"] = _utc_now_iso()
    _save_outreach_items(items)
    return {"item": target}


@app.delete("/api/outreach/{item_id}")
async def delete_outreach(item_id: str) -> dict[str, Any]:
    items = _get_outreach_items()
    remaining = [item for item in items if item["id"] != item_id]
    if len(remaining) == len(items):
        raise HTTPException(status_code=404, detail=f"Outreach record '{item_id}' not found.")
    _save_outreach_items(remaining)
    return {"deleted": item_id, "remaining": len(remaining)}

