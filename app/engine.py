from __future__ import annotations

import io
import re
import time
from typing import Any

import dns.exception
import dns.resolver
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated technical, product, and domain vocabulary for deterministic CV/profile extraction.
SKILL_ALIASES: dict[str, str] = {
    "python": "Python",
    "py": "Python",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "react": "React",
    "reactjs": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "react native": "React Native",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "java": "Java",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "c++": "C++",
    "cpp": "C++",
    "haskell": "Haskell",
    "sql": "SQL",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "graphql": "GraphQL",
    "rest api": "APIs",
    "apis": "APIs",
    "api": "APIs",
    "microservices": "Microservices",
    "distributed systems": "Distributed Systems",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "gcp": "GCP",
    "devops": "DevOps",
    "ci/cd": "CI/CD",
    "mlops": "MLOps",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "indic llms": "Indic LLMs",
    "generative ai": "Generative AI",
    "genai": "Generative AI",
    "rag": "RAG",
    "ai agents": "AI Agents",
    "agents": "AI Agents",
    "voice ai": "Voice AI",
    "speech ai": "Speech AI",
    "tts": "TTS",
    "asr": "Speech AI",
    "computer vision": "Computer Vision",
    "multimodal": "Multimodal ML",
    "fine-tuning": "Fine-tuning",
    "pre-training": "Pre-training",
    "mcp": "MCP",
    "tool calling": "Tool Calling",
    "langchain": "AI Agents",
    "fintech": "Fintech",
    "payments": "Payments",
    "upi": "UPI",
    "wealthtech": "WealthTech",
    "trading": "Trading Systems",
    "fraud detection": "Fraud Detection",
    "quick commerce": "Quick Commerce",
    "supply chain": "Supply Chain",
    "logistics": "Logistics",
    "geospatial": "Geospatial AI",
    "remote sensing": "Remote Sensing",
    "cybersecurity": "Cybersecurity",
    "security": "Cloud Security",
    "compliance": "Compliance Automation",
    "soc 2": "GRC",
    "grc": "GRC",
    "embedded systems": "Embedded Systems",
    "firmware": "Embedded Firmware",
    "iot": "IoT",
    "telemetry": "Telemetry",
    "ev": "EV",
    "battery": "Battery Tech",
    "wearables": "Wearables",
    "healthtech": "HealthTech",
    "biometrics": "Biometrics",
    "signal processing": "Signal Processing",
    "time series": "Time Series ML",
    "b2b saas": "B2B SaaS",
    "saas": "B2B SaaS",
    "product design": "Product Design",
    "product growth": "Product Growth",
    "growth": "Product Growth",
    "data science": "Data Science",
    "recommendation systems": "Recommendation Systems",
    "personalization": "Personalization",
    "selenium": "Selenium",
    "playwright": "Playwright",
    "qa": "QA Automation",
    "testing": "QA Automation",
    "observability": "Observability",
    "gpu": "GPU Infrastructure",
    "cuda": "GPU Infrastructure",
    "spacetech": "SpaceTech",
    "satellite": "Satellite Data",
    "developer tools": "Developer Tools",
    "devtools": "Developer Tools",
    "sdk": "SDKs",
    "oauth": "OAuth",
    "open source": "Open Source AI",
    "android": "Mobile Engineering",
    "ios": "Mobile Engineering",
    "mobile": "Mobile Engineering",
    "data visualization": "Data Visualization",
    "knowledge graphs": "Knowledge Graphs",
}

DOMAIN_CLUSTERS: dict[str, set[str]] = {
    "AI, LLMs & Agents": {
        "Python", "PyTorch", "TensorFlow", "scikit-learn", "Machine Learning", "Deep Learning",
        "NLP", "LLMs", "Indic LLMs", "Generative AI", "RAG", "AI Agents", "Voice AI", "Speech AI",
        "TTS", "Computer Vision", "Multimodal ML", "Fine-tuning", "Pre-training", "MCP",
        "Tool Calling", "Open Source AI", "Recommendation Systems", "Knowledge Graphs",
    },
    "Developer Tools & Infra": {
        "APIs", "GraphQL", "Developer Tools", "SDKs", "OAuth", "Testing", "QA Automation",
        "Selenium", "Playwright", "DevOps", "CI/CD", "Kubernetes", "Docker", "Distributed Systems",
        "Observability", "GPU Infrastructure", "MLOps", "Go", "Rust", "Haskell", "TypeScript",
    },
    "Fintech & Commerce": {
        "Fintech", "Payments", "UPI", "WealthTech", "Trading Systems", "Fraud Detection",
        "Quick Commerce", "Supply Chain", "Logistics", "Product Growth",
    },
    "Hardware, DeepTech & Health": {
        "Embedded Systems", "Embedded Firmware", "IoT", "Telemetry", "EV", "Battery Tech",
        "SpaceTech", "Satellite Data", "Geospatial AI", "Remote Sensing", "Wearables",
        "HealthTech", "Biometrics", "Signal Processing", "C++",
    },
    "B2B SaaS & Security": {
        "B2B SaaS", "Cybersecurity", "Cloud Security", "Compliance Automation", "GRC",
        "Product Design", "React", "Next.js", "PostgreSQL",
    },
}

MX_CACHE_TTL_SECONDS = 900
_mx_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract clean text from an uploaded PDF resume."""
    if not pdf_bytes:
        return ""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            chunks.append(text.strip())
    raw = "\n".join(chunks)
    return re.sub(r"[ \t]+", " ", raw).strip()


def _extract_skills(text: str, explicit_skills: str = "") -> list[str]:
    """Extract canonical skills from free text and comma-separated explicit input."""
    found: list[str] = []
    seen: set[str] = set()

    # 1. Explicit user-supplied skills come first to preserve user priority.
    if explicit_skills:
        for item in re.split(r"[,;\n|/]+", explicit_skills):
            cleaned = item.strip()
            if not cleaned or len(cleaned) > 48:
                continue
            canonical = SKILL_ALIASES.get(cleaned.lower(), cleaned)
            key = canonical.lower()
            if key not in seen:
                seen.add(key)
                found.append(canonical)

    # 2. Match known skills/aliases across full text.
    lowered = text.lower()
    sorted_aliases = sorted(SKILL_ALIASES.keys(), key=len, reverse=True)
    for alias in sorted_aliases:
        # Use word-ish boundaries that still handle c++, next.js, node.js, ci/cd.
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            canonical = SKILL_ALIASES[alias]
            key = canonical.lower()
            if key not in seen:
                seen.add(key)
                found.append(canonical)

    return found[:24]


def _extract_education(text: str) -> list[str]:
    """Identify education lines (degrees or premier Indian/global universities)."""
    edu_pattern = re.compile(
        r"\b(B\.?Tech|M\.?Tech|B\.?E\.?|M\.?S\.?|B\.?Sc|M\.?Sc|MBA|Ph\.?D|"
        r"IIT|IIIT|NIT|BITS|IISc|IIM|DTU|NSUT|VIT|SRM|Stanford|MIT|Berkeley|"
        r"Computer Science|Electrical Engineering|Data Science)\b",
        re.IGNORECASE,
    )
    results: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        line_clean = line.strip("•-* \t")
        if 8 <= len(line_clean) <= 130 and edu_pattern.search(line_clean):
            key = line_clean.lower()
            if key not in seen:
                seen.add(key)
                results.append(line_clean)
        if len(results) >= 3:
            break
    return results


def _extract_projects(text: str, what_built: str = "") -> list[str]:
    """Extract concise project/build highlights from explicit input and CV lines."""
    highlights: list[str] = []
    if what_built.strip():
        for part in re.split(r"[\n;]+", what_built.strip()):
            cleaned = part.strip("•-* \t")
            if cleaned:
                highlights.append(cleaned)

    action_pattern = re.compile(
        r"\b(built|shipped|architected|designed|launched|trained|fine-tuned|"
        r"scaled|engineered|developed|created|reduced|optimized)\b",
        re.IGNORECASE,
    )
    for line in text.splitlines():
        cleaned = line.strip("•-* \t")
        if 20 <= len(cleaned) <= 180 and action_pattern.search(cleaned):
            if cleaned not in highlights:
                highlights.append(cleaned)
        if len(highlights) >= 5:
            break
    return highlights[:5]


def _infer_domains(skills: list[str], combined_text: str) -> list[str]:
    skill_set = {s.lower() for s in skills}
    lowered = combined_text.lower()
    scored_domains: list[tuple[int, str]] = []
    for domain_name, members in DOMAIN_CLUSTERS.items():
        score = sum(1 for m in members if m.lower() in skill_set or m.lower() in lowered)
        if score > 0:
            scored_domains.append((score, domain_name))
    scored_domains.sort(reverse=True)
    return [name for _, name in scored_domains[:3]]


def parse_profile(
    raw_text: str = "",
    name: str = "",
    skills: str = "",
    what_built: str = "",
    target_roles: str = "",
    sender_email: str = "",
) -> dict[str, Any]:
    """Parse CV text and structured builder answers into a normalized profile."""
    combined_text = "\n".join(
        part.strip()
        for part in [name, skills, what_built, target_roles, raw_text]
        if part and part.strip()
    )

    extracted_skills = _extract_skills(combined_text, explicit_skills=skills)
    education = _extract_education(raw_text or combined_text)
    projects = _extract_projects(raw_text, what_built=what_built)
    domain_interests = _infer_domains(extracted_skills, combined_text)

    # Derive a crisp single-clause summary hook for email generation.
    if what_built.strip():
        first_sentence = re.split(r"(?<=[.!?])\s+|\n", what_built.strip())[0].strip()
        summary_hook = first_sentence[:140].rstrip(".")
    elif projects:
        summary_hook = projects[0][:140].rstrip(".")
    elif extracted_skills:
        summary_hook = f"hands-on systems in {', '.join(extracted_skills[:3])}"
    else:
        summary_hook = "production software and early-stage product engineering"

    display_name = name.strip() or "Aarav Sharma"
    clean_roles = target_roles.strip() or "Founding Engineer / AI Product Builder"

    return {
        "name": display_name,
        "sender_email": sender_email.strip(),
        "target_roles": clean_roles,
        "skills_input": skills.strip(),
        "what_built": what_built.strip(),
        "raw_text": raw_text.strip(),
        "extracted_skills": extracted_skills,
        "education": education,
        "projects": projects,
        "domain_interests": domain_interests,
        "summary_hook": summary_hook,
    }


def _startup_document(startup: dict[str, Any]) -> str:
    tags = " ".join(startup.get("tags", []))
    return " ".join(
        [
            startup.get("company", ""),
            startup.get("founder", ""),
            startup.get("role", ""),
            startup.get("stage", ""),
            startup.get("location", ""),
            tags,
            tags,  # Up-weight tags deterministically in TF-IDF space.
            startup.get("bio", ""),
            startup.get("recent_milestone", ""),
        ]
    )


def _profile_document(profile: dict[str, Any]) -> str:
    skills = " ".join(profile.get("extracted_skills", []))
    domains = " ".join(profile.get("domain_interests", []))
    projects = " ".join(profile.get("projects", []))
    return " ".join(
        [
            skills,
            skills,
            domains,
            profile.get("target_roles", ""),
            profile.get("what_built", ""),
            projects,
            profile.get("raw_text", ""),
        ]
    ).strip()


def rank_startups(
    profile: dict[str, Any],
    startups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank startups using TF-IDF cosine similarity + deterministic tag-overlap boosting."""
    if not startups:
        return []

    profile_doc = _profile_document(profile)
    if not profile_doc:
        # Neutral baseline when profile is empty.
        ranked = []
        for s in startups:
            item = dict(s)
            item.update(
                {
                    "match_score": 50,
                    "semantic_score": 0.0,
                    "tag_score": 0.0,
                    "shared_skills": s.get("tags", [])[:3],
                    "why_match": f"Add your skills or resume to compute personalized alignment with {s['company']}'s focus on {', '.join(s.get('tags', [])[:2])}.",
                }
            )
            ranked.append(item)
        return ranked

    startup_docs = [_startup_document(s) for s in startups]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform([profile_doc] + startup_docs)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    profile_skills_lower = {sk.lower() for sk in profile.get("extracted_skills", [])}
    profile_tokens = set(re.findall(r"[a-z0-9+#.-]{2,}", profile_doc.lower()))

    raw_results: list[dict[str, Any]] = []
    max_sim = float(max(similarities)) if len(similarities) > 0 else 1.0
    max_sim = max(max_sim, 0.08)

    for idx, startup in enumerate(startups):
        sim = float(similarities[idx])
        tags = startup.get("tags", [])
        bio_lower = f"{startup.get('bio', '')} {startup.get('recent_milestone', '')}".lower()

        shared: list[str] = []
        tag_hits = 0.0
        for tag in tags:
            tag_l = tag.lower()
            tag_words = set(re.findall(r"[a-z0-9+#.-]{2,}", tag_l))
            if tag_l in profile_skills_lower or tag_l in profile_doc.lower():
                shared.append(tag)
                tag_hits += 1.0
            elif tag_words and len(tag_words & profile_tokens) >= 1 and (
                len(tag_words) == 1 or len(tag_words & profile_tokens) / len(tag_words) >= 0.5
            ):
                shared.append(tag)
                tag_hits += 0.65

        # Check additional profile skills appearing directly in startup bio/milestone.
        for sk in profile.get("extracted_skills", []):
            if sk not in shared and re.search(r"(?<![a-z0-9])" + re.escape(sk.lower()) + r"(?![a-z0-9])", bio_lower):
                shared.append(sk)
                tag_hits += 0.5

        tag_ratio = min(1.0, tag_hits / max(3.5, len(tags) * 0.45))
        norm_sim = min(1.0, sim / max_sim)

        # Blend absolute semantic signal, relative semantic rank, and tag overlap.
        blended = (0.45 * norm_sim) + (0.40 * tag_ratio) + (0.15 * min(1.0, sim * 2.4))
        match_score = int(round(max(18, min(98, 16 + blended * 82))))

        why_match = _build_why_match(profile, startup, shared, match_score)

        enriched = dict(startup)
        enriched.update(
            {
                "match_score": match_score,
                "semantic_score": round(sim * 100, 1),
                "tag_score": round(tag_ratio * 100, 1),
                "shared_skills": shared[:6] if shared else tags[:2],
                "has_direct_overlap": len(shared) > 0,
                "why_match": why_match,
            }
        )
        raw_results.append(enriched)

    raw_results.sort(key=lambda x: (x["match_score"], x["tag_score"], x["semantic_score"]), reverse=True)
    return raw_results


def _build_why_match(
    profile: dict[str, Any],
    startup: dict[str, Any],
    shared: list[str],
    score: int,
) -> str:
    company = startup["company"]
    tags = startup.get("tags", [])
    roles = profile.get("target_roles", "engineering")
    if shared:
        skill_phrase = ", ".join(shared[:3])
        return (
            f"Strong alignment on {skill_phrase} — directly relevant to {company}'s core stack "
            f"and recent push ({startup['recent_milestone'][:85].rstrip('.')})."
        )
    if profile.get("domain_interests"):
        return (
            f"Adjacent fit for {roles} via your background in {profile['domain_interests'][0]}, "
            f"mapping to {company}'s focus on {', '.join(tags[:2])}."
        )
    return (
        f"{score}% semantic alignment with {company}'s product thesis around {', '.join(tags[:3])}."
    )


def _infer_mail_provider(mx_hosts: list[str]) -> str:
    joined = " ".join(mx_hosts).lower()
    if "google" in joined or "gmail" in joined or "aspmx" in joined:
        return "Google Workspace"
    if "outlook" in joined or "protection.outlook" in joined:
        return "Microsoft 365"
    if "zoho" in joined:
        return "Zoho Mail"
    if "proton" in joined:
        return "Proton Mail"
    if "mimecast" in joined or "proofpoint" in joined or "barracuda" in joined:
        return "Enterprise Gateway"
    return "Custom / Self-Hosted MX" if mx_hosts else "Unknown"


def verify_domain_mx(domain: str) -> dict[str, Any]:
    """Perform live DNS MX record verification using dnspython with TTL caching."""
    clean_domain = domain.strip().lower()
    now = time.time()
    cached = _mx_cache.get(clean_domain)
    if cached and (now - cached[0]) < MX_CACHE_TTL_SECONDS:
        return cached[1]

    resolver = dns.resolver.Resolver()
    resolver.timeout = 2.5
    resolver.lifetime = 3.0

    try:
        answers = resolver.resolve(clean_domain, "MX")
        records = sorted(
            [
                {
                    "preference": int(rdata.preference),
                    "exchange": str(rdata.exchange).rstrip("."),
                }
                for rdata in answers
            ],
            key=lambda r: r["preference"],
        )
        exchanges = [r["exchange"] for r in records]
        result = {
            "domain": clean_domain,
            "mx_valid": len(records) > 0,
            "status": "verified" if records else "no_mx",
            "provider": _infer_mail_provider(exchanges),
            "mx_records": records[:5],
            "deliverability_note": (
                f"Live MX verified ({_infer_mail_provider(exchanges)} — {records[0]['exchange']})"
                if records
                else "No MX records published for domain."
            ),
        }
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
        result = {
            "domain": clean_domain,
            "mx_valid": False,
            "status": "no_mx",
            "provider": "None",
            "mx_records": [],
            "deliverability_note": f"Domain {clean_domain} returned no MX records.",
        }
    except (dns.exception.Timeout, dns.resolver.NoNameservers, Exception) as exc:
        result = {
            "domain": clean_domain,
            "mx_valid": False,
            "status": "lookup_unavailable",
            "provider": "DNS Timeout / Restricted",
            "mx_records": [],
            "deliverability_note": f"Live DNS lookup unavailable ({type(exc).__name__}); pattern generated from domain rules.",
        }

    _mx_cache[clean_domain] = (now, result)
    return result


def generate_email_candidates(
    founder: str,
    domain: str,
    email_patterns: list[str] | None = None,
    mx_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate probable founder email permutations and attach live MX deliverability."""
    mx_data = mx_info or verify_domain_mx(domain)
    parts = [p for p in re.split(r"\s+", re.sub(r"[^a-zA-Z\s]", "", founder).strip().lower()) if p]
    first = parts[0] if parts else "founder"
    last = parts[-1] if len(parts) > 1 else ""
    first_initial = first[0] if first else "f"

    default_patterns = ["first@domain", "first.last@domain", "f.last@domain", "firstlast@domain"]
    ordered_patterns = list(email_patterns or []) + [
        p for p in default_patterns if p not in (email_patterns or [])
    ]

    candidates: list[dict[str, str]] = []
    seen_emails: set[str] = set()
    clean_domain = domain.strip().lower()

    for idx, pattern in enumerate(ordered_patterns):
        if "last" in pattern and not last:
            continue
        email = (
            pattern.replace("first", first)
            .replace("last", last)
            .replace("f.", f"{first_initial}.")
            .replace("domain", clean_domain)
        )
        # Handle f.last when pattern was literally f.last@domain vs first.last@domain
        if pattern == "flast@domain":
            email = f"{first_initial}{last}@{clean_domain}"

        if email in seen_emails:
            continue
        seen_emails.add(email)

        if mx_data["mx_valid"]:
            confidence = "High" if idx == 0 else "Medium"
        else:
            confidence = "Pattern Only"

        candidates.append(
            {
                "email": email,
                "pattern": pattern,
                "confidence": confidence,
            }
        )

    primary = candidates[0]["email"] if candidates else f"{first}@{clean_domain}"
    return {
        "founder": founder,
        "domain": clean_domain,
        "primary_guess": primary,
        "candidates": candidates,
        "mx": mx_data,
    }


def _trim_to_word_limit(text: str, max_words: int = 108) -> str:
    """Ensure generated cold email strictly stays under 110 words."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()

    # Trim paragraph by paragraph from middle/end before signoff if ever needed.
    lines = [ln for ln in text.strip().splitlines()]
    while len(" ".join(lines).split()) > max_words and len(lines) > 4:
        # Remove the longest middle line to preserve greeting, hook, and sign-off.
        middle = lines[1:-2]
        if not middle:
            break
        longest_idx = max(range(len(middle)), key=lambda i: len(middle[i].split())) + 1
        lines.pop(longest_idx)

    joined = "\n".join(lines).strip()
    if len(joined.split()) <= max_words:
        return joined

    # Final hard sentence-safe trim preserving sign-off.
    trimmed_words = joined.split()[:max_words]
    return " ".join(trimmed_words).rstrip(",;:") + "."


def generate_cold_email(
    profile: dict[str, Any],
    startup: dict[str, Any],
    tone: str = "Direct Builder",
    candidate_email: str | None = None,
) -> dict[str, Any]:
    """Generate a grounded, <110-word cold email tailored to the founder and milestone."""
    founder_first = startup["founder"].split()[0]
    user_name = profile.get("name") or "Aarav"
    company = startup["company"]
    milestone = startup["recent_milestone"].rstrip(".")
    tags = startup.get("tags", [])
    shared = startup.get("shared_skills") or []
    user_skills = profile.get("extracted_skills") or []

    focus_skills = shared[:2] if shared else (user_skills[:2] or tags[:2])
    skill_str = " & ".join(focus_skills) if focus_skills else "full-stack AI systems"
    build_hook = profile.get("summary_hook") or f"production systems with {skill_str}"
    # Keep build_hook concise so total email remains under 110 words.
    build_words = build_hook.split()
    if len(build_words) > 18:
        build_hook = " ".join(build_words[:18]).rstrip(",.;:")

    target_role = profile.get("target_roles") or "engineering"
    short_role = target_role.split("/")[0].strip()
    primary_tag = tags[0] if tags else "core product"

    tone_key = tone.strip()
    if tone_key == "Product-Led":
        subject = f"{company}'s {primary_tag} push + quick build note"
        body = (
            f"Hi {founder_first},\n\n"
            f"Watched {company} ship {milestone[0].lower() + milestone[1:] if len(milestone) > 1 else milestone}. "
            f"That product wedge stood out because I recently built {build_hook} using {skill_str}.\n\n"
            f"I'd love to bring that user-focused execution to {company} in a {short_role} capacity. "
            f"Happy to share a 2-minute breakdown of an experiment I think could accelerate your {primary_tag} roadmap.\n\n"
            f"Open to a brief chat this week?\n\n"
            f"Best,\n{user_name}"
        )
    elif tone_key == "Concise Peer":
        subject = f"Quick note on {company} ({primary_tag})"
        body = (
            f"Hey {founder_first},\n\n"
            f"Congrats on {company}'s recent milestone — {milestone[0].lower() + milestone[1:] if len(milestone) > 1 else milestone}.\n\n"
            f"I work deeply in {skill_str} and recently shipped {build_hook}. "
            f"Would value 10 minutes to learn where your team is bottlenecked on {primary_tag} and see if I can contribute as a {short_role}.\n\n"
            f"Cheers,\n{user_name}"
        )
    else:
        tone_key = "Direct Builder"
        subject = f"{short_role} for {company} — {skill_str}"
        body = (
            f"Hi {founder_first},\n\n"
            f"Following {company}'s recent progress ({milestone[0].lower() + milestone[1:] if len(milestone) > 1 else milestone}), "
            f"I wanted to reach out directly.\n\n"
            f"I specialize in {skill_str} and recently built {build_hook}. "
            f"Given what you're scaling around {primary_tag}, I'd love to contribute high-velocity execution on your core engineering roadmap.\n\n"
            f"If you're open to a 10-minute call, I can send over live demos and code.\n\n"
            f"Best,\n{user_name}"
        )

    body = _trim_to_word_limit(body, max_words=106)
    word_count = len(body.split())

    return {
        "startup_id": startup["id"],
        "company": company,
        "founder": startup["founder"],
        "to_email": candidate_email or f"{founder_first.lower()}@{startup['domain']}",
        "tone": tone_key,
        "subject": subject,
        "body": body,
        "word_count": word_count,
        "hooks_used": {
            "milestone": startup["recent_milestone"],
            "shared_skills": focus_skills,
            "user_build_hook": build_hook,
        },
    }

