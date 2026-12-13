import os
import secrets
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

# ==============================================================================
# CONFIGURATION & ASCII GUARDRAILS
# ==============================================================================
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202504"


def _clean_ascii(value: Optional[str]) -> str:
    """Strip accidental whitespace and non-ASCII characters to prevent httpx header errors."""
    if not value:
        return ""
    stripped = str(value).strip()
    return "".join(ch for ch in stripped if ord(ch) < 128).strip()


def _get_secret(key: str) -> str:
    """Read configuration strictly from st.secrets first, then os.environ, sanitized to ASCII."""
    raw_val: Optional[str] = None
    try:
        if key in st.secrets:
            raw_val = st.secrets[key]
    except Exception:
        raw_val = None

    if not raw_val:
        raw_val = os.environ.get(key)

    return _clean_ascii(raw_val)


def load_config() -> Dict[str, str]:
    """Load and sanitize all backend credentials and settings."""
    return {
        "GROQ_API_KEY": _get_secret("GROQ_API_KEY"),
        "GROQ_MODEL": _get_secret("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
        "LINKEDIN_CLIENT_ID": _get_secret("LINKEDIN_CLIENT_ID"),
        "LINKEDIN_CLIENT_SECRET": _get_secret("LINKEDIN_CLIENT_SECRET"),
        "LINKEDIN_REDIRECT_URI": _get_secret("LINKEDIN_REDIRECT_URI"),
    }


def validate_backend_config(cfg: Dict[str, str]) -> List[str]:
    """Return missing required backend configuration keys without exposing secret values."""
    required = [
        "GROQ_API_KEY",
        "LINKEDIN_CLIENT_ID",
        "LINKEDIN_CLIENT_SECRET",
        "LINKEDIN_REDIRECT_URI",
    ]
    return [k for k in required if not cfg.get(k)]


# ==============================================================================
# GROQ AI POST GENERATOR
# ==============================================================================
def generate_linkedin_post(
    groq_api_key: str,
    model_name: str,
    topic: str,
    audience: str,
    tone: str,
    length_style: str,
    include_cta: bool,
    hashtag_count: int,
    custom_guidance: str = "",
) -> Tuple[Optional[str], Optional[str]]:
    """Generate a polished LinkedIn post via Groq API."""
    clean_key = _clean_ascii(groq_api_key)
    if not clean_key:
        return None, "Groq API key is missing on the server."

    system_prompt = (
        "You are an executive LinkedIn ghostwriter. Write clear, high-signal, human-sounding "
        "LinkedIn posts that earn genuine engagement without sounding like hype or spam.\n"
        "Rules:\n"
        "- Open with a strong, curiosity-driving first line.\n"
        "- Use short, readable paragraphs and crisp bullet points where helpful.\n"
        "- Avoid clichés like 'In today's fast-paced world', 'Game-changer', or 'Delve'.\n"
        "- Never include meta commentary, preamble, or quotation wrappers around the post."
    )

    length_map = {
        "Short & Punchy (90-140 words)": "Keep it concise, around 90-140 words.",
        "Standard Story/Insight (150-240 words)": "Write a balanced post, around 150-240 words.",
        "Deep-Dive Breakdown (250-380 words)": "Write a thorough, structured breakdown, around 250-380 words.",
    }

    user_prompt_parts = [
        f"Topic / Core Message: {topic.strip()}",
        f"Target Audience: {audience.strip() or 'Professionals and industry peers'}",
        f"Tone: {tone}",
        f"Length: {length_map.get(length_style, 'Write a clear, well-paced LinkedIn post.')}",
        f"Call to Action: {'Include a natural, thought-provoking closing question or CTA.' if include_cta else 'End cleanly without a pushy CTA.'}",
        f"Hashtags: Include {hashtag_count} relevant, clean hashtags at the very end."
        if hashtag_count > 0
        else "Hashtags: Do not include hashtags.",
    ]
    if custom_guidance.strip():
        user_prompt_parts.append(f"Additional Context: {custom_guidance.strip()}")

    try:
        client = Groq(api_key=clean_key)
        completion = client.chat.completions.create(
            model=model_name or DEFAULT_GROQ_MODEL,
            temperature=0.7,
            max_tokens=900,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n".join(user_prompt_parts)},
            ],
        )
        content = completion.choices[0].message.content if completion.choices else ""
        cleaned_post = (content or "").strip()
        if not cleaned_post:
            return None, "Groq returned an empty response. Please try again."
        return cleaned_post, None
    except Exception as exc:
        return None, f"Could not generate post: {exc}"


# ==============================================================================
# LINKEDIN OAUTH & REST API CLIENT
# ==============================================================================
def build_linkedin_auth_url(client_id: str, redirect_uri: str, state: str) -> str:
    """Build LinkedIn OAuth 2.0 authorization URL for OpenID Connect + w_member_social."""
    params = {
        "response_type": "code",
        "client_id": _clean_ascii(client_id),
        "redirect_uri": _clean_ascii(redirect_uri),
        "state": _clean_ascii(state),
        "scope": "openid profile email w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Exchange authorization code for a LinkedIn access token."""
    payload = {
        "grant_type": "authorization_code",
        "code": _clean_ascii(code),
        "redirect_uri": _clean_ascii(redirect_uri),
        "client_id": _clean_ascii(client_id),
        "client_secret": _clean_ascii(client_secret),
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    try:
        resp = requests.post(LINKEDIN_TOKEN_URL, data=payload, headers=headers, timeout=20)
        if resp.status_code != 200:
            return None, f"Token exchange failed ({resp.status_code}): {resp.text}"
        data = resp.json()
        token = _clean_ascii(data.get("access_token"))
        if not token:
            return None, "LinkedIn response did not contain an access_token."
        data["access_token"] = token
        return data, None
    except Exception as exc:
        return None, f"Network error during token exchange: {exc}"


def fetch_linkedin_profile(access_token: str) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Fetch authenticated member profile (sub/member ID, name, picture) via OpenID userinfo."""
    clean_token = _clean_ascii(access_token)
    headers = {"Authorization": f"Bearer {clean_token}"}
    try:
        resp = requests.get(LINKEDIN_USERINFO_URL, headers=headers, timeout=15)
        if resp.status_code != 200:
            return None, f"Profile lookup failed ({resp.status_code}): {resp.text}"
        info = resp.json()
        member_sub = _clean_ascii(str(info.get("sub", "")))
        if not member_sub:
            return None, "Could not retrieve LinkedIn member ID ('sub') from userinfo."
        full_name = info.get("name") or " ".join(
            part for part in [info.get("given_name", ""), info.get("family_name", "")] if part
        ).strip() or "LinkedIn Member"
        return {
            "sub": member_sub,
            "name": str(full_name),
            "email": str(info.get("email", "")),
            "picture": str(info.get("picture", "")),
        }, None
    except Exception as exc:
        return None, f"Network error fetching LinkedIn profile: {exc}"


def publish_linkedin_post(
    access_token: str, member_sub: str, commentary: str
) -> Tuple[Optional[str], Optional[str]]:
    """Publish a text post to LinkedIn using the versioned /rest/posts API."""
    clean_token = _clean_ascii(access_token)
    clean_sub = _clean_ascii(member_sub)
    text_body = (commentary or "").strip()

    if not text_body:
        return None, "Post text cannot be empty."
    if len(text_body) > 3000:
        return None, f"Post is {len(text_body)} characters; LinkedIn allows up to 3,000 characters."

    author_urn = f"urn:li:person:{clean_sub}"
    payload = {
        "author": author_urn,
        "commentary": text_body,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    headers = {
        "Authorization": f"Bearer {clean_token}",
        "Content-Type": "application/json",
        "X-Restli-Protocol-Version": "2.0.0",
        "LinkedIn-Version": LINKEDIN_API_VERSION,
    }

    try:
        resp = requests.post(LINKEDIN_POSTS_URL, json=payload, headers=headers, timeout=20)
        if resp.status_code in (200, 201):
            post_urn = (
                resp.headers.get("x-restli-id")
                or resp.headers.get("X-RestLi-Id")
                or (resp.json().get("id") if resp.content else "")
                or "Published"
            )
            return str(post_urn), None
        return None, f"LinkedIn publish failed ({resp.status_code}): {resp.text}"
    except Exception as exc:
        return None, f"Network error publishing to LinkedIn: {exc}"


# ==============================================================================
# SESSION STATE & OAUTH CALLBACK HANDLING
# ==============================================================================
def init_session_state() -> None:
    """Initialize session state keys safely."""
    defaults: Dict[str, Any] = {
        "oauth_state": secrets.token_urlsafe(24),
        "li_access_token": "",
        "li_profile": None,
        "generated_post": "",
        "last_published_urn": "",
        "oauth_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def handle_oauth_callback(cfg: Dict[str, str]) -> None:
    """Process OAuth redirect query parameters ('code' & 'state' or 'error') once."""
    params = st.query_params
    error_code = params.get("error")
    auth_code = params.get("code")
    returned_state = params.get("state")

    if not error_code and not auth_code:
        return

    expected_state = st.session_state.get("oauth_state", "")
    # Clear query params immediately so refreshes don't re-process stale codes
    st.query_params.clear()

    if error_code:
        desc = params.get("error_description", "Authorization was cancelled or denied.")
        st.session
