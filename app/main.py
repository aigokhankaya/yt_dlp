from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import random
import time
from typing import Any, Dict, List, Optional, Tuple
import tempfile

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl, Field
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, RetryError
import yt_dlp


logger = logging.getLogger("subtitle_api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


app = FastAPI(title="YouTube Subtitle API", version="1.0.0")


class SubtitleRequest(BaseModel):
    url: HttpUrl = Field(..., description="YouTube video URL")
    temizle: Optional[bool] = Field(False, description="True ise metin tam temizlenecek")
    dil: Optional[str] = Field(
        None,
        description=(
            "İstenen altyazı dili (ör. 'tr', 'en', 'en-US'). Verilmezse varsayılan/uygun dil seçilir."
        ),
    )
    cookie_header: Optional[str] = Field(
        None,
        description=(
            "Opsiyonel: YouTube için geçerli tarayıcı cookie header içeriği. Sadece lokal test için önerilir."
        ),
    )
    cookies_txt: Optional[str] = Field(
        None,
        description=(
            "Opsiyonel: Netscape formatında cookies.txt içerik metni. Daha stabil cookie aktarımı için."
        ),
    )
    proxy: Optional[str] = Field(
        None,
        description=(
            "Opsiyonel: Proxy adresi (örn. http://kullanici:parola@host:port). Hem yt_dlp hem indirme için kullanılır."
        ),
    )
    client_hint: Optional[str] = Field(
        None,
        description=(
            "Opsiyonel: YouTube istemci tipi ipucu (örn. 'android', 'web', 'ios', 'tvhtml5'). Varsayılan: android"
        ),
    )


class SubtitleResponse(BaseModel):
    language: str
    format: str
    source: str  # "subtitles" | "automatic_captions"
    text: str


def _best_lang_match(target_lang: str, available_langs: List[str]) -> Optional[str]:
    """
    Find best matching language code.
    Priority: exact (case-insensitive) -> startswith(target) -> startswith(base)
    """
    if not target_lang or not available_langs:
        return None

    tl = target_lang.lower()
    base = tl.split("-")[0]

    # exact, case-insensitive
    for lang in available_langs:
        if lang.lower() == tl:
            return lang

    # startswith full
    for lang in available_langs:
        if lang.lower().startswith(tl + "-"):
            return lang

    # startswith base
    for lang in available_langs:
        if lang.lower().startswith(base + "-") or lang.lower() == base:
            return lang

    return None


def _pick_format_url(tracks: List[Dict[str, Any]]) -> Tuple[str, str]:
    """
    Among a list of subtitle track entries, pick VTT if available, else first.
    Returns (ext, url)
    """
    if not tracks:
        raise ValueError("No subtitle formats available")

    vtt = next((t for t in tracks if t.get("ext") == "vtt" and t.get("url")), None)
    if vtt:
        return "vtt", vtt["url"]

    # otherwise first one with url
    for t in tracks:
        if t.get("url") and t.get("ext"):
            return str(t["ext"]), str(t["url"])  # type: ignore[return-value]

    # fallback
    t0 = tracks[0]
    return str(t0.get("ext", "unknown")), str(t0.get("url", ""))


def _choose_subtitle(info: Dict[str, Any], requested_lang: Optional[str]) -> Tuple[str, str, str]:
    """
    Decide which subtitle to use and return (language, ext, source_url_source)
    source_url_source is one of 'subtitles' or 'automatic_captions'
    """
    subs: Dict[str, List[Dict[str, Any]]] = info.get("subtitles") or {}
    autos: Dict[str, List[Dict[str, Any]]] = info.get("automatic_captions") or {}

    # Preferred languages when no specific language is requested
    default_lang_preferences = ["tr", "tr-TR", "turkish", "en", "en-US", "english"]

    # Helper to pick from a source dict
    def pick_from(source_dict: Dict[str, List[Dict[str, Any]]], lang_hint: Optional[str]) -> Optional[Tuple[str, str, str]]:
        if not source_dict:
            return None

        languages = list(source_dict.keys())

        chosen_lang: Optional[str] = None
        if lang_hint:
            chosen_lang = _best_lang_match(lang_hint, languages)

        if not chosen_lang:
            # Try preferred languages in order
            for pref_lang in default_lang_preferences:
                chosen_lang = _best_lang_match(pref_lang, languages)
                if chosen_lang:
                    logger.info(f"Selected preferred language: {chosen_lang} (matched {pref_lang})")
                    break
            
            if not chosen_lang:
                # "default" language: simply pick deterministically by preferring vtt availability
                # Try languages with at least one vtt track
                for lang in languages:
                    tracks = source_dict.get(lang) or []
                    if any(t.get("ext") == "vtt" for t in tracks):
                        chosen_lang = lang
                        logger.info(f"Selected language with VTT: {chosen_lang}")
                        break
                if not chosen_lang:
                    # else first language key (sorted for determinism)
                    languages.sort()
                    chosen_lang = languages[0]
                    logger.info(f"Selected first available language: {chosen_lang}")

        tracks = source_dict.get(chosen_lang) or []
        ext, url = _pick_format_url(tracks)
        return chosen_lang, ext, url

    # 1) Prefer manual subtitles
    picked = pick_from(subs, requested_lang)
    if picked:
        lang, ext, url = picked
        logger.info(f"Using manual subtitles: {lang} ({ext})")
        return lang, ext, "subtitles:" + url

    # 2) Fallback to automatic captions
    picked = pick_from(autos, requested_lang)
    if picked:
        lang, ext, url = picked
        logger.info(f"Using automatic captions: {lang} ({ext})")
        return lang, ext, "automatic_captions:" + url

    raise HTTPException(status_code=404, detail={"error_code": "NO_SUBTITLES", "message": "Altyazı bulunamadı."})


def _remove_duplicate_phrases(text: str) -> str:
    """
    Remove duplicate phrases that commonly occur in auto-generated subtitles.
    Handles cases where the same phrase appears multiple times in sequence.
    """
    if not text:
        return ""
    
    # Split into words for analysis
    words = text.split()
    if len(words) <= 3:
        return text
    
    # Look for repeating sequences of 3-15 words
    result_words = []
    i = 0
    
    while i < len(words):
        added_phrase = False
        
        # Try different phrase lengths (longer first to catch bigger duplicates)
        for phrase_len in range(min(15, len(words) - i), 2, -1):
            if i + phrase_len * 2 <= len(words):
                # Extract the current phrase
                phrase1 = words[i:i + phrase_len]
                phrase2 = words[i + phrase_len:i + phrase_len * 2]
                
                # Check if the next sequence is identical
                if phrase1 == phrase2:
                    # Found a duplicate - add only once and skip the repetitions
                    result_words.extend(phrase1)
                    
                    # Skip all consecutive identical repetitions
                    skip_pos = i + phrase_len * 2
                    while skip_pos + phrase_len <= len(words):
                        next_phrase = words[skip_pos:skip_pos + phrase_len]
                        if next_phrase == phrase1:
                            skip_pos += phrase_len
                        else:
                            break
                    
                    i = skip_pos
                    added_phrase = True
                    break
        
        if not added_phrase:
            # No duplicate found, add the current word
            result_words.append(words[i])
            i += 1
    
    return " ".join(result_words)


def _strip_subtitle_to_plain_text(content: str) -> str:
    """
    Convert VTT/SRT content to plain text.
    Removes headers, timestamps, indices, tags, notes, style/region, bracketed notes, etc.
    Also removes duplicate phrases common in auto-generated subtitles.
    Returns a single-space separated text.
    """
    if not content:
        return ""

    # Normalize newlines and unescape entities early
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    text = html.unescape(text)

    # Remove BOM
    text = text.lstrip("\ufeff")

    # Remove WEBVTT header line
    text = re.sub(r"^\s*WEBVTT.*\n", "", text, flags=re.IGNORECASE | re.MULTILINE)

    # Remove NOTE/STYLE/REGION blocks (until blank line)
    text = re.sub(r"^(NOTE|STYLE|REGION)\b[\s\S]*?(?:\n{2,}|$)", "", text, flags=re.MULTILINE)

    # Remove timing lines (VTT and SRT)
    vtt_time = r"^\s*\d{2}:\d{2}:\d{2}\.\d{3}\s*--\>\s*\d{2}:\d{2}:\d{2}\.\d{3}.*$"
    srt_time = r"^\s*\d{2}:\d{2}:\d{2},\d{3}\s*--\>\s*\d{2}:\d{2}:\d{2},\d{3}.*$"
    text = re.sub(vtt_time, "", text, flags=re.MULTILINE)
    text = re.sub(srt_time, "", text, flags=re.MULTILINE)

    # Remove numeric sequence lines (SRT indices)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # Remove HTML/WebVTT tags (e.g., <i>, <b>, <u>, <c>, <v Foo>, <ruby>, <rt>, etc.)
    text = re.sub(r"<[^>]+>", "", text)

    # Remove common bracketed/parenthetical notes like [Music], (Applause), etc.
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\([^\)]*\)", "", text)

    # Remove cue settings accidentally left inline (e.g., line:..., align:..., position:...)
    text = re.sub(r"\b(line|align|position|size|vertical):[^\s\n]+", "", text, flags=re.IGNORECASE)

    # Remove "Kind: captions Language: xx" metadata lines
    text = re.sub(r"\bKind:\s*\w+\s+Language:\s*\w+\b", "", text, flags=re.IGNORECASE)

    # Collapse whitespace and join lines into a single paragraph
    # Convert line breaks to spaces, then collapse multiple spaces
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text, flags=re.MULTILINE).strip()

    # Remove duplicate phrases (this is the key fix for repetition)
    text = _remove_duplicate_phrases(text)

    return text


def _extract_video_id(url: str) -> Optional[str]:
    """Extract video ID from YouTube URL for better headers."""
    import urllib.parse
    parsed = urllib.parse.urlparse(url)
    if "v=" in parsed.query:
        return urllib.parse.parse_qs(parsed.query).get("v", [None])[0]
    elif parsed.path.startswith("/watch"):
        return urllib.parse.parse_qs(parsed.query).get("v", [None])[0]
    return None


def _build_subtitle_headers(
    base_headers: Optional[Dict[str, str]] = None,
    video_url: Optional[str] = None,
    cookie_header: Optional[str] = None,
) -> Dict[str, str]:
    """Build enhanced headers for subtitle download."""
    user_agents = [
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    ]
    
    headers = {
        "User-Agent": random.choice(user_agents),
        "Accept": "text/vtt,text/plain,*/*;q=0.8",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }
    
    if video_url:
        headers["Referer"] = video_url
    
    if cookie_header:
        headers["Cookie"] = cookie_header
    
    # Override with any base headers
    if base_headers:
        headers.update(base_headers)
    
    return headers


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=3, max=30),
    retry=retry_if_exception_type(httpx.HTTPStatusError),
)
async def _download_text_with_retry(
    url: str,
    timeout_s: float = 30.0,
    headers: Optional[Dict[str, str]] = None,
    proxy: Optional[str] = None,
) -> str:
    """Download text with retry logic for rate limits."""
    async with httpx.AsyncClient(timeout=timeout_s, proxies=proxy) as client:
        resp = await client.get(url, headers=headers)
        if resp.status_code == 429:
            logger.warning(f"Rate limited (429) for URL {url}, will retry...")
            # Add a small delay before retry
            await asyncio.sleep(random.uniform(1, 3))
        resp.raise_for_status()
        resp.encoding = resp.encoding or "utf-8"
        return resp.text


async def _download_text(
    url: str,
    timeout_s: float = 30.0,
    headers: Optional[Dict[str, str]] = None,
    proxy: Optional[str] = None,
) -> str:
    """Main download function with enhanced error handling."""
    try:
        return await _download_text_with_retry(url, timeout_s, headers, proxy)
    except RetryError as e:
        # Extract the original exception from retry error
        if hasattr(e, 'last_attempt') and e.last_attempt.failed:
            original_exc = e.last_attempt.exception()
            if isinstance(original_exc, httpx.HTTPStatusError):
                if original_exc.response.status_code == 429:
                    logger.error(f"Persistent rate limiting (429) after retries for URL {url}")
                    raise HTTPException(
                        status_code=429,
                        detail={
                            "error_code": "RATE_LIMITED",
                            "message": "YouTube rate limited subtitle download after multiple retries. Try again later, use cookies from your browser, or use a proxy.",
                            "retry_attempts": 4,
                            "last_status": 429
                        }
                    )
                else:
                    logger.error(f"HTTP error {original_exc.response.status_code} after retries for URL {url}")
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error_code": "SUBTITLE_FETCH_FAILED",
                            "message": f"HTTP {original_exc.response.status_code}: {original_exc.response.text[:200]}",
                            "retry_attempts": 4
                        }
                    )
            else:
                logger.error(f"Non-HTTP error after retries for URL {url}: {original_exc}")
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error_code": "SUBTITLE_FETCH_FAILED",
                        "message": f"Download failed after retries: {str(original_exc)[:200]}",
                        "retry_attempts": 4
                    }
                )
        else:
            logger.error(f"Retry error without last_attempt for URL {url}: {e}")
            raise HTTPException(
                status_code=502,
                detail={
                    "error_code": "SUBTITLE_FETCH_FAILED",
                    "message": f"Download failed after retries: {str(e)[:200]}",
                    "retry_attempts": 4
                }
            )
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 429:
            logger.error(f"Rate limiting (429) for URL {url}")
            raise HTTPException(
                status_code=429,
                detail={
                    "error_code": "RATE_LIMITED",
                    "message": "YouTube rate limited subtitle download. Try again later or use cookies/proxy.",
                }
            )
        raise


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/")
async def root() -> Dict[str, str]:
    return {
        "service": "YouTube Subtitle API",
        "docs": "/docs",
        "healthz": "/healthz",
        "status": "/status",
        "subtitle_endpoint": "/api/subtitle",
    }


@app.get("/status")
async def status() -> Dict[str, bool]:
    return {"ok": True}


@app.get("/ping")
async def ping() -> Dict[str, bool]:
    return {"pong": True}


@app.post("/api/subtitle", response_model=SubtitleResponse)
async def get_subtitle(req: SubtitleRequest) -> SubtitleResponse:
    # Realistic headers can reduce bot checks
    default_headers: Dict[str, str] = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    if req.cookie_header:
        default_headers["Cookie"] = req.cookie_header

    # Choose a player client
    client_choice = (req.client_hint or "android").lower()
    allowed_clients = {"android", "web", "mweb", "ios", "tvhtml5"}
    if client_choice not in allowed_clients:
        client_choice = "android"

    ydl_opts: Dict[str, Any] = {
        "skip_download": True,
        # Avoid network-heavy ops we don't need
        "quiet": True,
        "no_warnings": True,
        "http_headers": default_headers,
        # Some YouTube bot/age gates may be bypassed by alternate client
        "extractor_args": {"youtube": {"player_client": [client_choice] }},
        "geo_bypass": True,
    }
    if req.proxy:
        ydl_opts["proxy"] = req.proxy

    tmp_cookie_path: Optional[str] = None
    if req.cookies_txt:
        # Write to a temporary file to pass to yt_dlp
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as tf:
            tf.write(req.cookies_txt)
            tmp_cookie_path = tf.name
        ydl_opts["cookiefile"] = tmp_cookie_path

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(str(req.url), download=False)
    except yt_dlp.utils.DownloadError as e:
        logger.exception("yt_dlp error")
        raise HTTPException(status_code=404, detail={"error_code": "VIDEO_NOT_FOUND", "message": str(e)})
    except Exception as e:  # pragma: no cover - safety net
        logger.exception("Unexpected error during extract_info")
        raise HTTPException(status_code=502, detail={"error_code": "YT_DLP_ERROR", "message": str(e)})
    finally:
        if tmp_cookie_path:
            try:
                os.unlink(tmp_cookie_path)
            except OSError:
                pass

    try:
        lang, ext, src_plus_url = _choose_subtitle(info, req.dil)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Subtitle selection failed")
        raise HTTPException(status_code=404, detail={"error_code": "NO_SUBTITLES", "message": str(e)})

    # separate source and url
    if ":" not in src_plus_url:
        raise HTTPException(status_code=502, detail={"error_code": "INTERNAL", "message": "Invalid subtitle URL source"})
    source_key, sub_url = src_plus_url.split(":", 1)

    try:
        # Build enhanced headers for subtitle download
        video_id = _extract_video_id(str(req.url))
        subtitle_headers = _build_subtitle_headers(
            base_headers=default_headers,
            video_url=str(req.url) if video_id else None,
            cookie_header=req.cookie_header,
        )
        
        content = await _download_text(sub_url, headers=subtitle_headers, proxy=req.proxy)
    except httpx.HTTPStatusError as e:
        logger.exception("Subtitle download failed: status error")
        raise HTTPException(status_code=502, detail={"error_code": "SUBTITLE_FETCH_FAILED", "message": str(e)})
    except Exception as e:
        logger.exception("Subtitle download failed")
        raise HTTPException(status_code=502, detail={"error_code": "SUBTITLE_FETCH_FAILED", "message": str(e)})

    if req.temizle:
        try:
            text = _strip_subtitle_to_plain_text(content)
        except Exception as e:
            logger.exception("Subtitle cleaning failed")
            raise HTTPException(status_code=500, detail={"error_code": "CLEAN_FAILED", "message": str(e)})
    else:
        text = content

    return SubtitleResponse(language=lang, format=ext, source=source_key, text=text)


# Entrypoint for local debugging: `uvicorn app.main:app --reload`


