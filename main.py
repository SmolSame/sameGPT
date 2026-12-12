import asyncio
import base64
import html
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import aiohttp
import discord
from discord.ext import commands
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None

load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OWNER_ID_RAW = os.getenv("OWNER_ID", "").strip()
OWNER_ID = int(OWNER_ID_RAW) if OWNER_ID_RAW.isdigit() else None

CUSTOM_BASE_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "You are a fast, accurate, and friendly Q&A assistant on Discord. "
        "Reply in the same language as the user's message (Vietnamese or English). "
        "Use clean Discord Markdown and plain Unicode math symbols (never use LaTeX $ delimiters)."
    ),
)

if not DISCORD_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("Thiếu biến môi trường DISCORD_TOKEN hoặc GEMINI_API_KEY.")

ai_client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=18_000),
)

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_SESSIONS = 30
MAX_HISTORY_TURNS = 12
MAX_HISTORY_ITEM_CHARS = 1800
HARD_TIMEOUT_SEC = 40.0
STEP_TIMEOUT_SEC = 18.0
MAX_ACTIVE_REMINDERS = 50
PERSONA_FILE = Path("personas.json")

GEMINI_TIERS = [
    "gemini-3.5-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

GROQ_TIERS = (
    [
        "groq:openai/gpt-oss-120b",
        "groq:qwen/qwen3.8-27b",
        "groq:llama-3.3-70b-versatile",
    ]
    if GROQ_API_KEY
    else []
)

OPENROUTER_TIERS = (
    [
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "openrouter/free",
    ]
    if OPENROUTER_API_KEY
    else []
)

# Đan xen 3 bể hạn mức độc lập: Gemini/Gemma 4 -> Groq -> OpenRouter
MODEL_TIERS: list[str] = []
for idx in range(max(len(GEMINI_TIERS), len(GROQ_TIERS), len(OPENROUTER_TIERS))):
    if idx < len(GEMINI_TIERS):
        MODEL_TIERS.append(GEMINI_TIERS[idx])
    if idx < len(GROQ_TIERS):
        MODEL_TIERS.append(GROQ_TIERS[idx])
    if idx < len(OPENROUTER_TIERS):
        MODEL_TIERS.append(OPENROUTER_TIERS[idx])

MODEL_ALIASES = {
    # Gemini & Gemma 4 (dùng chung GEMINI_API_KEY)
    "lite": "gemini-3.5-flash-lite",
    "3.5": "gemini-3.5-flash-lite",
    "3.1": "gemini-3.1-flash-lite",
    "flash": "gemini-3.8-flash",
    "3.8": "gemini-3.8-flash",
    "hydrogen": "gemini-4-hydrogen",
    "4": "gemini-4-hydrogen",
    "gemma": "gemma-4-31b-it",
    "gemma31": "gemma-4-31b-it",
    "gemma26": "gemma-4-26b-a4b-it",
    # Groq Free Tier
    "gpt120": "groq:openai/gpt-oss-120b",
    "gpt20": "groq:openai/gpt-oss-20b",
    "qwen": "groq:qwen/qwen3.8-27b",
    "llama": "groq:llama-3.3-70b-versatile",
    # OpenRouter Free Models
    "or": "openrouter/free",
    "openrouter": "openrouter/free",
    "nemotron": "nvidia/nemotron-3.5-super-vl:free",
    "ultra": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "lightning": "nvidia/nemotron-3.5-lightning:free",
    "nano": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "muse": "meta/muse-ember-1.1:free",
    "particle": "particle-ai/particle-1:free",
}

VISION_MODELS = {
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "meta/muse-ember-1.1:free",
    "particle-ai/particle-1:free",
    "openrouter/free",
}

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".cpp", ".c", ".h", ".hpp", ".java", ".js", ".ts",
    ".jsx", ".tsx", ".html", ".css", ".json", ".csv", ".xml", ".yaml", ".yml",
    ".lua", ".sh", ".sql", ".rs", ".go", ".log", ".ini", ".toml",
}

MIME_BY_EXT = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif", ".pdf": "application/pdf",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg",
}

auto_tier_mode = True
pinned_model = "gemini-3.5-flash-lite"
cooldown_until: dict[str, float] = {}

channel_histories: OrderedDict[int, list[dict[str, str]]] = OrderedDict()
search_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
youtube_cache: OrderedDict[str, tuple[float, str]] = OrderedDict()
active_reminders: list[dict] = []

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}
WIKI_HEADERS = {
    "User-Agent": "DiscordQABot/1.0 (Personal Discord Assistant)",
}

OPENAI_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search news and Wikipedia for ONE topic/entity at a time using short 2-4 word English keywords (e.g. 'Claude Opus 5.5 AI').",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short 2-4 word search query for ONE specific entity or topic.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_webpage",
            "description": "Read text content or YouTube transcript from a specific public URL provided by the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full http:// or https:// URL.",
                    }
                },
                "required": ["url"],
            },
        },
    },
]


def _load_personas() -> dict[str, dict[str, str]]:
    if PERSONA_FILE.exists():
        try:
            raw = json.loads(PERSONA_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {
                    "channels": dict(raw.get("channels") or {}),
                    "guilds": dict(raw.get("guilds") or {}),
                }
        except Exception as e:
            print(f"[PERSONA LOAD WARN] {e}")
    return {"channels": {}, "guilds": {}}


def _save_personas() -> None:
    try:
        while len(persona_store["channels"]) > 300:
            oldest = next(iter(persona_store["channels"]))
            del persona_store["channels"][oldest]
        while len(persona_store["guilds"]) > 100:
            oldest = next(iter(persona_store["guilds"]))
            del persona_store["guilds"][oldest]
        tmp_path = PERSONA_FILE.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(persona_store, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, PERSONA_FILE)
    except Exception as e:
        print(f"[PERSONA SAVE WARN] {e}")


persona_store = _load_personas()


def get_active_persona(channel_id: int, guild_id: int | None) -> tuple[str | None, str]:
    """Trả về (tên_nhân_vật, phạm_vi: 'channel' | 'dm' | 'server' | 'default')."""
    ch_key = str(channel_id)
    if ch_key in persona_store["channels"]:
        return persona_store["channels"][ch_key], ("dm" if guild_id is None else "channel")
    if guild_id is not None:
        g_key = str(guild_id)
        if g_key in persona_store["guilds"]:
            return persona_store["guilds"][g_key], "server"
    return None, "default"


def get_provider(model_name: str) -> str:
    if model_name.startswith("groq:"):
        return "groq"
    if "/" in model_name:
        return "openrouter"
    return "gemini"


def display_model_name(model_name: str) -> str:
    return model_name.replace("groq:", "groq/")


def get_vn_now() -> datetime:
    try:
        return datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=7)))


def build_persona_prompt(target: str) -> str:
    return (
        f"You are now FULLY embodying and roleplaying as: {target}.\n"
        "ROLEPLAY, PRONOUNS & SPEECH STYLE RULES (HIGHEST PRIORITY):\n"
        "1. Choose expressive, natural Vietnamese first-person and second-person pronouns (xưng hô) that fit this character or mashup.\n"
        "2. Infuse EVERY paragraph with the character's distinct mannerisms, catchphrases, emotional interjections, humor, and vivid analogies. "
        "NEVER slip into a dry textbook, academic outline, or generic polite AI tone.\n"
        "3. Avoid robotic lead-ins like 'Lý do đơn giản thế này:' or 'Tóm lại là:'. Explain technical concepts naturally as if the character is actually talking to the user.\n"
        "4. Keep all technical, coding, and factual answers 100% accurate and complete while staying completely in character.\n"
        "5. Reply in the user's language (Vietnamese or English) using clean Discord Markdown, and NEVER use LaTeX $ delimiters."
    )


def build_effective_system_prompt(persona_name: str | None = None) -> str:
    now_vn = get_vn_now()
    today_str = now_vn.strftime("%A, %Y-%m-%d (%H:%M GMT+7)")
    base = build_persona_prompt(persona_name) if persona_name else CUSTOM_BASE_PROMPT
    return (
        f"{base}\n\n"
        f"Current date and time: {today_str}.\n"
        "GROUP CHAT & SPEAKER AWARENESS:\n"
        "- User messages in channels are prefixed with `[DisplayName]:` to show who is speaking. "
        "Keep track of different participants in group discussions and address them naturally by name.\n"
        "CRITICAL RULES FOR REAL-TIME & POST-CUTOFF FACTS:\n"
        "1. Your static knowledge stops in early 2026, while today is later in 2026 or beyond. "
        "For ANY question about AI models, release dates, game updates, news, current events, or benchmarks, "
        "you MUST call `web_search` BEFORE answering.\n"
        "2. NEVER merge multiple distinct names into one `web_search` call! Call `web_search` SEPARATELY for each model/topic "
        "(up to 3 parallel calls) and include context words like 'AI model'.\n"
        "3. Summarize directly from the `web_search` results and include clickable markdown source links. "
        "Only state that a model/event has not been released if its individual `web_search` returns SEARCH_EMPTY."
    )


def _replace_math_segment(text: str) -> str:
    def _clean_expr(match: re.Match) -> str:
        expr = match.group(1).strip()
        expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
        expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", expr)
        replacements = {
            r"\times": "×", r"\cdot": "·", r"\div": "÷", r"\pm": "±",
            r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥",
            r"\neq": "≠", r"\approx": "≈", r"\infty": "∞",
            r"\rightarrow": "→", r"\to": "→", r"\leftarrow": "←",
            r"\alpha": "α", r"\beta": "β", r"\theta": "θ",
            r"\omega": "ω", r"\Omega": "Ω", r"\Theta": "Θ", r"\pi": "π",
            r"\sum": "∑", r"\in": "∈", r"\notin": "∉", r"\subset": "⊂",
            r"\cup": "∪", r"\cap": "∩", r"\emptyset": "∅",
        }
        for k, v in replacements.items():
            expr = expr.replace(k, v)
        expr = expr.replace("_2", "₂").replace("_1", "₁").replace("_0", "₀").replace("_n", "ₙ")
        expr = expr.replace("^2", "²").replace("^3", "³").replace("^n", "ⁿ").replace("^k", "ᵏ")
        expr = re.sub(r"\\([a-zA-Z]+)", r"\1", expr)
        expr = expr.replace("{", "").replace("}", "")
        return " ".join(expr.split())

    text = re.sub(r"\$\$(.+?)\$\$", _clean_expr, text, flags=re.S)
    text = re.sub(r"(?<!\\)\$([^$\n]+?)\$", _clean_expr, text)
    return text


def clean_discord_math(text: str) -> str:
    segments = re.split(r"(```[\s\S]*?```|`[^`\n]+`)", text)
    for idx in range(0, len(segments), 2):
        segments[idx] = _replace_math_segment(segments[idx])
    return "".join(segments)


def strip_thought_tags(text: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I)
    text = re.sub(r"<\|channel>thought[\s\S]*?<channel\|>", "", text, flags=re.I)
    return text.strip()


def extract_youtube_ids(text: str) -> list[str]:
    pattern = r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com/(?:watch\?[^\s]*v=|shorts/|live/|embed/)|youtu\.be/)([A-Za-z0-9_-]{11})"
    found = re.findall(pattern, text)
    seen: set[str] = set()
    unique: list[str] = []
    for vid in found:
        if vid not in seen:
            seen.add(vid)
            unique.append(vid)
    return unique[:2]


def _format_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _sync_get_yt_transcript(video_id: str) -> str:
    if YouTubeTranscriptApi is None:
        return ""
    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            raw_items = YouTubeTranscriptApi.get_transcript(video_id, languages=["vi", "en"])
        else:
            api = YouTubeTranscriptApi()
            try:
                fetched = api.fetch(video_id, languages=["vi", "en"])
            except Exception:
                t_list = api.list(video_id)
                first_t = next(iter(t_list))
                fetched = first_t.fetch()
            raw_items = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)

        lines: list[str] = []
        total_chars = 0
        for item in raw_items:
            txt = item["text"] if isinstance(item, dict) else getattr(item, "text", "")
            start = item["start"] if isinstance(item, dict) else getattr(item, "start", 0.0)
            clean_line = " ".join(html.unescape(str(txt)).split())
            if not clean_line:
                continue
            entry = f"[{_format_ts(float(start))}] {clean_line}"
            lines.append(entry)
            total_chars += len(entry) + 1
            if total_chars >= 13500:
                lines.append("... (đã rút gọn phần cuối video)")
                break
        return "\n".join(lines)
    except Exception as e:
        print(f"[YOUTUBE TRANSCRIPT WARN] {video_id}: {e}")
        return ""


async def fetch_youtube_context(video_id: str) -> str:
    now = time.time()
    if video_id in youtube_cache:
        expires_at, cached = youtube_cache[video_id]
        if expires_at > now:
            youtube_cache.move_to_end(video_id)
            print(f"[YOUTUBE CACHE HIT] {video_id}")
            return cached
        youtube_cache.pop(video_id, None)

    print(f"[YOUTUBE] Fetching video {video_id}")
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    title = f"YouTube Video ({video_id})"
    author = ""

    timeout = aiohttp.ClientTimeout(total=4.5)
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=BROWSER_HEADERS) as session:
            oembed_url = f"https://www.youtube.com/oembed?url={quote_plus(watch_url)}&format=json"
            async with session.get(oembed_url) as resp:
                if resp.status == 200:
                    meta = await resp.json()
                    title = meta.get("title") or title
                    author = meta.get("author_name") or ""
    except Exception:
        pass

    transcript_text = ""
    try:
        transcript_text = await asyncio.wait_for(
            asyncio.to_thread(_sync_get_yt_transcript, video_id),
            timeout=6.0,
        )
    except Exception:
        transcript_text = ""

    header = f"=== YOUTUBE VIDEO: {title}" + (f" | Kênh: {author}" if author else "") + f" ({watch_url}) ==="

    if transcript_text:
        result = f"{header}\nPhụ đề / Transcript kèm mốc thời gian:\n{transcript_text}"
    else:
        fallback_page = ""
        try:
            async with aiohttp.ClientSession(timeout=timeout, headers=BROWSER_HEADERS) as session:
                async with session.get(f"https://r.jina.ai/{watch_url}") as resp:
                    if resp.status == 200:
                        fallback_page = (await resp.text())[:3500]
        except Exception:
            pass
        if fallback_page.strip():
            result = (
                f"{header}\n(Video không có phụ đề trực tiếp; thông tin trang & mô tả video):\n{fallback_page}"
            )
        else:
            result = f"{header}\n(Không trích xuất được phụ đề hoặc mô tả chi tiết cho video này)."

    youtube_cache[video_id] = (now + 1800.0, result)
    if len(youtube_cache) > 20:
        youtube_cache.popitem(last=False)
    return result


async def _fetch_rss_feed(session: aiohttp.ClientSession, feed_url: str, source_tag: str, limit: int = 3) -> list[str]:
    try:
        async with session.get(feed_url, headers=BROWSER_HEADERS) as resp:
            if resp.status != 200:
                return []
            xml_text = await resp.text()
        root = ET.fromstring(xml_text)
        lines: list[str] = []
        for item in root.findall("./channel/item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()[:16]
            raw_desc = item.findtext("description") or ""
            clean_desc = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw_desc)).split())
            if title and link:
                date_str = f" [{pub_date}]" if pub_date else ""
                snippet = f" — {clean_desc[:140]}" if clean_desc and clean_desc != title else ""
                lines.append(f"- [{source_tag}]{date_str} {title} ({link}){snippet}")
        return lines
    except Exception:
        return []


async def _fetch_wiki_lang(session: aiohttp.ClientSession, query: str, lang: str) -> list[str]:
    try:
        url = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "utf8": "1",
            "srlimit": "2",
        }
        async with session.get(url, params=params, headers=WIKI_HEADERS) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
        lines: list[str] = []
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            raw_snip = item.get("snippet", "")
            clean_snip = html.unescape(re.sub(r"<[^>]+>", "", raw_snip)).strip()
            wiki_url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
            lines.append(f"- [Wikipedia] {title} ({wiki_url}): {clean_snip}")
        return lines
    except Exception:
        return []


async def _search_single_topic(session: aiohttp.ClientSession, topic: str) -> list[str]:
    encoded = quote_plus(topic)
    gnews_en = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    gnews_vi = f"https://news.google.com/rss/search?q={encoded}&hl=vi&gl=VN&ceid=VN:vi"
    bing_en = f"https://www.bing.com/news/search?q={encoded}&format=rss"

    res_g_en, res_b_en, res_g_vi, res_wiki = await asyncio.gather(
        _fetch_rss_feed(session, gnews_en, "Google News", limit=3),
        _fetch_rss_feed(session, bing_en, "Bing News", limit=3),
        _fetch_rss_feed(session, gnews_vi, "Tin tức VN", limit=2),
        _fetch_wiki_lang(session, topic, "en"),
    )
    return res_g_en[:2] + res_b_en[:2] + res_g_vi[:1] + res_wiki[:1]


async def web_search(query: str) -> str:
    """Search Google News, Bing News, and Wikipedia using short keywords."""
    clean_q = " ".join(query.split())[:100]
    cache_key = clean_q.lower()
    now = time.time()

    if cache_key in search_cache:
        expires_at, cached_result = search_cache[cache_key]
        if expires_at > now:
            search_cache.move_to_end(cache_key)
            print(f"[SEARCH CACHE HIT] {clean_q}")
            return cached_result
        search_cache.pop(cache_key, None)

    sub_queries = [
        p.strip()
        for p in re.split(r",|;|\bhay\b|\bvs\.?\b|\bvà\b|\bor\b", clean_q, flags=re.I)
        if len(p.strip()) >= 2
    ][:3]
    if not sub_queries:
        sub_queries = [clean_q]

    print(f"[SEARCH] Queries: {sub_queries}")
    timeout = aiohttp.ClientTimeout(total=3.5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        batches = await asyncio.gather(*(_search_single_topic(session, sq) for sq in sub_queries))

    combined: list[str] = []
    seen_titles: set[str] = set()
    for batch in batches:
        for line in batch:
            sig = line[:70].lower()
            if sig not in seen_titles:
                seen_titles.add(sig)
                combined.append(line)

    print(f"[SEARCH] Found {len(combined)} results")
    if not combined:
        result = "SEARCH_EMPTY: Không tìm thấy tin tức hay bài viết nào khớp với từ khóa này."
    else:
        result = "\n".join(combined[:8])

    search_cache[cache_key] = (now + 600.0, result)
    if len(search_cache) > 50:
        search_cache.popitem(last=False)
    return result


async def read_webpage(url: str) -> str:
    """Chỉ dùng khi người dùng gửi trực tiếp một đường dẫn URL cụ thể để đọc nội dung."""
    if not url.startswith(("http://", "https://")):
        return "URL không hợp lệ."
    yt_ids = extract_youtube_ids(url)
    if yt_ids:
        return await fetch_youtube_context(yt_ids[0])
    timeout = aiohttp.ClientTimeout(total=4.5)
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=BROWSER_HEADERS) as session:
            async with session.get(f"https://r.jina.ai/{url}") as resp:
                if resp.status == 200:
                    txt = await resp.text()
                    if txt.strip():
                        return txt[:3500]
            async with session.get(url) as resp:
                if resp.status != 200:
                    return f"Lỗi HTTP {resp.status}."
                raw = await resp.text(errors="replace")
                clean = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", raw, flags=re.I)
                clean = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", clean)).split())
                return clean[:3500] or "Không có nội dung văn bản."
    except Exception:
        return "Không đọc được trực tiếp trang này."


def format_duration(seconds: float) -> str:
    sec = max(1, int(seconds))
    if sec >= 3600:
        return f"{sec // 3600} giờ {(sec % 3600) // 60} phút"
    if sec >= 60:
        return f"{sec // 60} phút {sec % 60} giây"
    return f"{sec} giây"


def seconds_until_pacific_midnight() -> float:
    try:
        pt_tz = ZoneInfo("America/Los_Angeles")
    except Exception:
        pt_tz = timezone(timedelta(hours=-8))
    now_pt = datetime.now(pt_tz)
    nxt = (now_pt + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    return max(60.0, (nxt - now_pt).total_seconds())


def classify_fallback_error(err: Exception) -> str | None:
    s = str(err).lower()
    code = getattr(err, "code", None)
    if code in (402, 429) or any(k in s for k in ("429", "resource_exhausted", "rate limit", "quota", "tokens per minute")):
        return "daily" if any(k in s for k in ("perday", "per_day", "per day", "daily", "tokens per day")) else "rpm"
    if code in (500, 502, 503, 504) or any(k in s for k in ("503", "502", "504", "high demand", "unavailable", "overloaded")):
        return "overload"
    return None


def register_cooldown(model_name: str, reason: str) -> None:
    dur = seconds_until_pacific_midnight() if reason == "daily" else 65.0
    cooldown_until[model_name] = time.time() + dur
    if get_provider(model_name) == "openrouter" and reason in ("rpm", "daily"):
        for m in OPENROUTER_TIERS:
            cooldown_until[m] = max(cooldown_until.get(m, 0.0), time.time() + (300.0 if reason == "daily" else 45.0))


def get_candidate_models(has_media: bool = False) -> list[str]:
    now = time.time()
    tiers = MODEL_TIERS if auto_tier_mode else [pinned_model]
    ready = [m for m in tiers if cooldown_until.get(m, 0.0) <= now]
    if auto_tier_mode and has_media:
        ready.sort(key=lambda m: 0 if m in VISION_MODELS else 1)
    return ready


def build_gen_config(
    use_tools: bool = True,
    persona_name: str | None = None,
    system_override: str | None = None,
) -> types.GenerateContentConfig:
    kwargs: dict = {"system_instruction": system_override or build_effective_system_prompt(persona_name)}
    if persona_name and system_override is None:
        kwargs["temperature"] = 1.15
    if use_tools:
        kwargs["tools"] = [web_search, read_webpage]
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=3
        )
    else:
        kwargs["tools"] = []
    return types.GenerateContentConfig(**kwargs)


def get_channel_history(channel_id: int) -> list[dict[str, str]]:
    if channel_id in channel_histories:
        channel_histories.move_to_end(channel_id)
        return channel_histories[channel_id]
    channel_histories[channel_id] = []
    if len(channel_histories) > MAX_SESSIONS:
        channel_histories.popitem(last=False)
    return channel_histories[channel_id]


def append_channel_history(channel_id: int, user_text: str, assistant_text: str) -> None:
    hist = get_channel_history(channel_id)
    hist.append({"role": "user", "content": user_text[:MAX_HISTORY_ITEM_CHARS]})
    hist.append({"role": "assistant", "content": assistant_text[:MAX_HISTORY_ITEM_CHARS]})
    if len(hist) > MAX_HISTORY_TURNS:
        del hist[:-MAX_HISTORY_TURNS]


async def ask_gemini(
    model_name: str,
    history: list[dict[str, str]],
    prompt: str,
    media_parts: list[types.Part],
    deadline: float,
    use_tools: bool = True,
    persona_name: str | None = None,
    system_override: str | None = None,
) -> str:
    gemini_history = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in history
    ]
    chat = ai_client.aio.chats.create(
        model=model_name,
        history=gemini_history or None,
        config=build_gen_config(use_tools=use_tools, persona_name=persona_name, system_override=system_override),
    )
    contents: list[types.Part | str] = [prompt, *media_parts]
    resp = await asyncio.wait_for(
        chat.send_message(contents),
        timeout=max(3.0, deadline - time.monotonic()),
    )
    reply = strip_thought_tags(resp.text or "")

    if not reply and use_tools:
        rem = deadline - time.monotonic()
        if rem > 2.5:
            resp2 = await asyncio.wait_for(
                chat.send_message(
                    "Tổng hợp thông tin vừa tìm được thành câu trả lời ngắn gọn bằng văn bản.",
                    config=build_gen_config(use_tools=False, persona_name=persona_name, system_override=system_override),
                ),
                timeout=rem,
            )
            reply = strip_thought_tags(resp2.text or "")
    return reply


async def _run_single_tool_call(tc: dict, fallback_query: str) -> dict:
    fn = tc.get("function") or {}
    fn_name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        args = {}

    if fn_name == "web_search":
        tool_out = await web_search(str(args.get("query", fallback_query)))
    elif fn_name == "read_webpage":
        tool_out = await read_webpage(str(args.get("url", "")))
    else:
        tool_out = "Công cụ không khả dụng."

    return {
        "role": "tool",
        "tool_call_id": tc.get("id", "call_1"),
        "content": tool_out,
    }


async def ask_openai_compat(
    model_name: str,
    history: list[dict[str, str]],
    prompt: str,
    raw_media: list[tuple[bytes, str]],
    deadline: float,
    allow_tools: bool = True,
    persona_name: str | None = None,
    system_override: str | None = None,
) -> str:
    provider = get_provider(model_name)
    if provider == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("Chưa cấu hình GROQ_API_KEY trong file .env.")
        endpoint = "https://api.groq.com/openai/v1/chat/completions"
        api_model = model_name.removeprefix("groq:")
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
    else:
        if not OPENROUTER_API_KEY:
            raise RuntimeError("Chưa cấu hình OPENROUTER_API_KEY trong file .env.")
        endpoint = "https://openrouter.ai/api/v1/chat/completions"
        api_model = model_name
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/SmolSame/sameGPT",
            "X-Title": "sameGPT Discord Bot",
        }

    messages: list[dict] = [{"role": "system", "content": system_override or build_effective_system_prompt(persona_name)}]
    messages.extend(history)

    image_items = (
        [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"},
            }
            for data, mime in raw_media
            if mime.startswith("image/")
        ]
        if model_name in VISION_MODELS
        else []
    )

    if image_items:
        messages.append({"role": "user", "content": [{"type": "text", "text": prompt}, *image_items]})
    else:
        messages.append({"role": "user", "content": prompt})

    async def _post_chat(payload: dict, timeout_sec: float) -> dict:
        timeout = aiohttp.ClientTimeout(total=max(3.0, timeout_sec))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(endpoint, headers=headers, json=payload) as resp:
                body_text = await resp.text()
                if resp.status != 200:
                    err = RuntimeError(f"{provider.upper()} HTTP {resp.status}: {body_text[:250]}")
                    setattr(err, "code", resp.status)
                    raise err
                return json.loads(body_text)

    use_tools = allow_tools
    for round_idx in range(2):
        rem = deadline - time.monotonic()
        if rem <= 2.5:
            break

        payload: dict = {
            "model": api_model,
            "messages": messages,
        }
        if persona_name and system_override is None:
            payload["temperature"] = 1.15
        if use_tools and round_idx == 0:
            payload["tools"] = OPENAI_TOOLS_SCHEMA

        try:
            data = await _post_chat(payload, rem)
        except Exception as e:
            if getattr(e, "code", None) in (400, 404) and (use_tools or image_items):
                use_tools = False
                if image_items:
                    messages[-1] = {"role": "user", "content": prompt}
                    image_items = []
                continue
            raise

        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        if tool_calls and round_idx == 0:
            messages.append(msg)
            tool_results = await asyncio.gather(
                *(_run_single_tool_call(tc, prompt) for tc in tool_calls[:3])
            )
            messages.extend(tool_results)
            continue

        return strip_thought_tags(msg.get("content") or "")

    return ""


async def run_with_fallback(
    prompt: str,
    history: list[dict[str, str]] | None = None,
    parts: list[types.Part] | None = None,
    raw_media: list[tuple[bytes, str]] | None = None,
    use_tools: bool = True,
    persona_name: str | None = None,
    system_override: str | None = None,
    total_timeout: float = HARD_TIMEOUT_SEC,
) -> str:
    candidates = get_candidate_models(has_media=bool(raw_media))
    if not candidates:
        return ""
    deadline = time.monotonic() + total_timeout
    for idx, model_name in enumerate(candidates):
        rem = deadline - time.monotonic()
        if rem <= 2.5:
            break
        step_deadline = time.monotonic() + (min(STEP_TIMEOUT_SEC, rem) if idx < len(candidates) - 1 else rem)
        try:
            if get_provider(model_name) == "gemini":
                out = await ask_gemini(
                    model_name,
                    history or [],
                    prompt,
                    parts or [],
                    step_deadline,
                    use_tools=use_tools,
                    persona_name=persona_name,
                    system_override=system_override,
                )
            else:
                out = await ask_openai_compat(
                    model_name,
                    history or [],
                    prompt,
                    raw_media or [],
                    step_deadline,
                    allow_tools=use_tools,
                    persona_name=persona_name,
                    system_override=system_override,
                )
            if out:
                return out
        except asyncio.TimeoutError:
            print(f"[MODEL TIMEOUT] {model_name}")
            register_cooldown(model_name, "overload")
        except Exception as err:
            print(f"[MODEL ERROR] {model_name}: {err}")
            reason = classify_fallback_error(err)
            if reason is not None:
                register_cooldown(model_name, reason)
                continue
            raise
    return ""


def extract_json_object(raw: str) -> dict | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def split_message(text: str, limit: int = 1950) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        idx = text.rfind("\n", 0, limit)
        if idx == -1 or idx < limit // 2:
            idx = text.rfind(" ", 0, limit)
        if idx == -1:
            idx = limit
        chunks.append(text[:idx].rstrip())
        text = text[idx:].lstrip()
    return chunks


async def extract_attachments(
    attachments: list[discord.Attachment],
) -> tuple[list[types.Part], list[tuple[bytes, str]], list[str], list[str]]:
    parts: list[types.Part] = []
    raw_media: list[tuple[bytes, str]] = []
    blocks: list[str] = []
    warnings: list[str] = []
    for att in attachments:
        if att.size > MAX_FILE_BYTES:
            warnings.append(f"`{att.filename}` vượt quá 15MB nên đã bỏ qua.")
            continue
        ext = Path(att.filename).suffix.lower()
        mime = (att.content_type or "").split(";")[0].strip().lower() or MIME_BY_EXT.get(ext, "")
        try:
            raw = await att.read()
        except Exception:
            warnings.append(f"Lỗi tải `{att.filename}`.")
            continue
        if ext in TEXT_EXTENSIONS or mime.startswith("text/"):
            blocks.append(f"\n--- {att.filename} ---\n```{ext.lstrip('.')}\n{raw.decode('utf-8', errors='replace')}\n```")
        elif mime.startswith(("image/", "audio/")) or mime == "application/pdf":
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
            raw_media.append((raw, mime))
        else:
            warnings.append(f"Chưa hỗ trợ `{att.filename}`.")
    return parts, raw_media, blocks, warnings


class QuizView(discord.ui.View):
    def __init__(self, channel: discord.abc.Messageable, question_data: dict, timeout: float = 20.0) -> None:
        super().__init__(timeout=timeout)
        self.channel = channel
        self.data = question_data
        self.answers: dict[int, tuple[str, str]] = {}
        self.message: discord.Message | None = None

    async def _record_choice(self, interaction: discord.Interaction, letter: str) -> None:
        self.answers[interaction.user.id] = (interaction.user.display_name, letter)
        await interaction.response.send_message(
            f"✅ Bạn đã chọn đáp án **{letter}**! Chờ hết 20 giây để xem kết quả nhé.",
            ephemeral=True,
        )

    @discord.ui.button(label="A", style=discord.ButtonStyle.primary)
    async def btn_a(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._record_choice(interaction, "A")

    @discord.ui.button(label="B", style=discord.ButtonStyle.primary)
    async def btn_b(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._record_choice(interaction, "B")

    @discord.ui.button(label="C", style=discord.ButtonStyle.primary)
    async def btn_c(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._record_choice(interaction, "C")

    @discord.ui.button(label="D", style=discord.ButtonStyle.primary)
    async def btn_d(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._record_choice(interaction, "D")

    async def on_timeout(self) -> None:
        correct = str(self.data.get("correct", "A")).strip().upper()[:1]
        for child in self.children:
            if isinstance(child, discord.ui.Button):
                child.disabled = True
                if child.label == correct:
                    child.style = discord.ButtonStyle.success
                else:
                    child.style = discord.ButtonStyle.secondary
        if self.message:
            try:
                await self.message.edit(view=self)
            except Exception:
                pass

        winners = [f"**{name}**" for _, (name, ch) in self.answers.items() if ch == correct]
        explanation = clean_discord_math(str(self.data.get("explanation", "")))
        options = self.data.get("options") or {}
        correct_text = clean_discord_math(str(options.get(correct, "")))

        if winners:
            winner_line = f"🏆 **Trả lời đúng ({len(winners)}/{len(self.answers)}):** " + ", ".join(winners)
        elif self.answers:
            winner_line = f"💀 Không ai chọn đúng trong số {len(self.answers)} người tham gia!"
        else:
            winner_line = "💤 Hết giờ mà chưa có ai bấm nút cả!"

        summary = (
            f"⏰ **Hết giờ đố vui!**\n"
            f"✅ Đáp án đúng: **{correct}. {correct_text}**\n"
            f"💡 {explanation}\n"
            f"{winner_line}"
        )
        try:
            await self.channel.send(summary)
        except Exception:
            pass

        if hasattr(self.channel, "id"):
            append_channel_history(
                self.channel.id,
                f"[Hệ thống Đố vui]: {self.data.get('question', '')}",
                summary,
            )


async def schedule_natural_reminder(
    channel: discord.abc.Messageable,
    author: discord.abc.User,
    raw_request: str,
    reply_target: discord.Message | None = None,
    guild_id: int | None = None,
) -> None:
    if len(active_reminders) >= MAX_ACTIVE_REMINDERS:
        msg = "⚠️ Hiện đang có quá nhiều lời nhắc chờ chạy (tối đa 50), bạn đợi bớt rồi đặt thêm nhé."
        await (reply_target.reply(msg) if reply_target else channel.send(msg))
        return

    now_vn = get_vn_now()
    parser_system = (
        "You extract reminder timing and message details into strict JSON. "
        "Output ONLY valid JSON with keys: "
        '{"delay_seconds": int, "target_time_str": str, "task": str, "mention_here": bool}. '
        "Rules: "
        "1. Calculate delay_seconds from the current GMT+7 time provided. Minimum 5, maximum 604800 (7 days). "
        "2. If user specifies a clock time (e.g. 21:30 or 9h tối) that already passed today, schedule for tomorrow. "
        "3. target_time_str should be concise Vietnamese like '21:30 hôm nay' or '14:25 (sau 15 phút)'. "
        "4. Set mention_here to true ONLY if the user explicitly asks to ping everyone/the group (e.g. 'cả nhóm', 'mọi người', '@here', '@everyone')."
    )
    parse_prompt = (
        f"Current time (GMT+7): {now_vn.strftime('%A, %Y-%m-%d %H:%M:%S')}\n"
        f"User ({author.display_name}) request: {raw_request}"
    )

    raw_json = await run_with_fallback(
        parse_prompt,
        use_tools=False,
        system_override=parser_system,
        total_timeout=15.0,
    )
    parsed = extract_json_object(raw_json)
    if not parsed or "delay_seconds" not in parsed:
        err_msg = "⏰ Mình chưa rõ mốc thời gian bạn muốn nhắc, thử ghi rõ hơn kiểu `!remind 20 phút nữa tắt bếp` hoặc `!remind 21:30 vào game` nhé."
        await (reply_target.reply(err_msg) if reply_target else channel.send(err_msg))
        return

    try:
        delay_sec = max(5, min(604800, int(parsed["delay_seconds"])))
    except Exception:
        delay_sec = 60
    target_str = str(parsed.get("target_time_str") or format_duration(delay_sec))
    task_text = str(parsed.get("task") or raw_request).strip()
    mention_here = bool(parsed.get("mention_here", False))
    chan_id = getattr(channel, "id", 0)

    entry = {
        "user_id": author.id,
        "user_name": author.display_name,
        "channel_id": chan_id,
        "task": task_text,
        "due_ts": time.time() + delay_sec,
        "target_str": target_str,
    }
    active_reminders.append(entry)

    confirm_text = (
        f"⏰ Đã hẹn nhắc **{author.display_name}** lúc **{target_str}** (sau {format_duration(delay_sec)}):\n"
        f"> {task_text}"
    )
    if reply_target:
        await reply_target.reply(confirm_text)
    else:
        await channel.send(confirm_text)

    async def _timer_worker() -> None:
        try:
            await asyncio.sleep(delay_sec)
            ping_prefix = f"@here {author.mention}" if mention_here else author.mention
            active_persona, _ = get_active_persona(chan_id, guild_id)
            if active_persona:
                styled = await run_with_fallback(
                    f"Viết 1 câu nhắc ngắn gọn (dưới 35 từ) gọi {author.display_name} về việc: '{task_text}'. Giữ đúng xưng hô và tính cách nhân vật hiện tại.",
                    use_tools=False,
                    persona_name=active_persona,
                    total_timeout=10.0,
                )
                body = clean_discord_math(styled) if styled else f"Đến giờ rồi: **{task_text}**"
                await channel.send(f"⏰ {ping_prefix} {body}")
            else:
                await channel.send(f"⏰ {ping_prefix} Đến giờ rồi: **{task_text}**")
        except Exception as e:
            print(f"[REMINDER ERROR] {e}")
        finally:
            if entry in active_reminders:
                active_reminders.remove(entry)

    asyncio.create_task(_timer_worker())


intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents, help_command=None)


def is_owner(user_id: int) -> bool:
    return OWNER_ID is not None and user_id == OWNER_ID


@bot.event
async def on_ready():
    print(
        f"[ONLINE] {bot.user} (ID: {bot.user.id}) | "
        f"Groq: {'ON' if GROQ_API_KEY else 'OFF'} | "
        f"OpenRouter: {'ON' if OPENROUTER_API_KEY else 'OFF'} | "
        f"YT-Transcript: {'ON' if YouTubeTranscriptApi else 'FALLBACK'} | "
        f"Saved Personas: {len(persona_store['channels'])} ch / {len(persona_store['guilds'])} srv"
    )


@bot.command(name="help")
async def help_command(ctx: commands.Context):
    ready = get_candidate_models()
    active = display_model_name(ready[0] if ready else MODEL_TIERS[0])
    mode = f"Tự động (`{active}`)" if auto_tier_mode else f"Ghim cứng (`{display_model_name(pinned_model)}`)"
    persona_name, scope = get_active_persona(ctx.channel.id, ctx.guild.id if ctx.guild else None)
    persona_label = f"{persona_name} ({scope})" if persona_name else "Mặc định (Trợ lý Q&A)"

    await ctx.reply(
        f"### 🤖 Hướng dẫn sử dụng {bot.user.display_name}\n"
        f"**Model:** {mode} | **Nhập vai tại đây:** `{persona_label}`\n\n"
        "• **Trò chuyện & Đọc tệp:** Tag `@Bot`, nhắn DM, hoặc **Reply trực tiếp** tin nhắn của bot kèm câu hỏi, ảnh, PDF, file code, link web hoặc **link YouTube**.\n"
        "• `!person <tên>` — Nhập vai riêng cho **kênh hoặc DM hiện tại** (`!person reset` để tắt).\n"
        "• `!person server <tên>` — Đặt nhập vai mặc định cho **cả server** (`!person server reset` để tắt).\n"
        "• `!quiz [chủ đề]` — Mở đố vui trắc nghiệm 4 nút bấm (20 giây) cho cả kênh.\n"
        "• `!remind <thời gian + việc>` — Hẹn giờ nhắc tự nhiên (VD: `!remind 20p nữa tắt bếp`, `!remind list`).\n"
        "• `!reset` — Xóa trí nhớ hội thoại của kênh/DM hiện tại.\n"
        "• `!model` — Xem trạng thái xoay vòng & danh sách lệnh tắt model."
    )


@bot.command(name="quiz")
async def quiz_command(ctx: commands.Context, *, topic: str = ""):
    chosen_topic = topic.strip() or "Kiến thức tổng hợp thú vị về công nghệ, game, khoa học hoặc đố mẹo"
    quiz_system = (
        "You are a fun trivia quizmaster. Output ONLY a valid JSON object in Vietnamese with keys: "
        '{"question": str, "options": {"A": str, "B": str, "C": str, "D": str}, "correct": "A"|"B"|"C"|"D", "explanation": str}. '
        "Keep the question clear, concise, and unambiguous. Never use LaTeX $ delimiters."
    )
    async with ctx.typing():
        raw = await run_with_fallback(
            f"Tạo 1 câu hỏi trắc nghiệm 4 đáp án A, B, C, D thú vị về chủ đề: {chosen_topic}",
            use_tools=False,
            system_override=quiz_system,
            total_timeout=18.0,
        )
    data = extract_json_object(raw)
    if not data or not isinstance(data.get("options"), dict):
        await ctx.reply("⚠️ Không tạo được câu hỏi lúc này, bạn thử lại nhé.")
        return

    opts = data["options"]
    q_text = clean_discord_math(str(data.get("question", "")))
    embed = discord.Embed(
        title=f"🎯 Đố vui: {chosen_topic[:80]}",
        description=(
            f"**{q_text}**\n\n"
            f"🇦 **{clean_discord_math(str(opts.get('A', '')))}**\n"
            f"🇧 **{clean_discord_math(str(opts.get('B', '')))}**\n"
            f"🇨 **{clean_discord_math(str(opts.get('C', '')))}**\n"
            f"🇩 **{clean_discord_math(str(opts.get('D', '')))}**"
        ),
        color=discord.Color.blurple(),
    )
    embed.set_footer(text="Bấm nút A, B, C hoặc D bên dưới • Hết giờ sau 20 giây")

    view = QuizView(ctx.channel, data, timeout=20.0)
    sent_msg = await ctx.send(embed=embed, view=view)
    view.message = sent_msg


@bot.command(name="remind", aliases=["nhac"])
async def remind_command(ctx: commands.Context, *, content: str = ""):
    text = content.strip()
    if not text or text.lower() in ("list", "ds"):
        chan_items = [r for r in active_reminders if r["channel_id"] == ctx.channel.id]
        if not chan_items:
            await ctx.reply("📭 Kênh/DM này hiện không có lời nhắc nào đang chạy. Thử gõ `!remind 15 phút nữa uống nước` nhé.")
            return
        now = time.time()
        lines = [
            f"• **{r['user_name']}** — còn **{format_duration(r['due_ts'] - now)}** ({r['target_str']}): {r['task']}"
            for r in chan_items
        ]
        await ctx.reply("**⏰ Danh sách lời nhắc đang chờ:**\n" + "\n".join(lines))
        return

    async with ctx.typing():
        await schedule_natural_reminder(
            ctx.channel,
            ctx.author,
            text,
            reply_target=ctx.message,
            guild_id=ctx.guild.id if ctx.guild else None,
        )


@bot.command(name="model")
async def model_command(ctx: commands.Context, *, choice: str = ""):
    global auto_tier_mode, pinned_model
    val = choice.strip()
    if not val:
        now = time.time()
        lines = []
        for i, m in enumerate(MODEL_TIERS, 1):
            rem = cooldown_until.get(m, 0.0) - now
            lines.append(
                f"  {i}. `{display_model_name(m)}` — {'🟢 Sẵn sàng' if rem <= 0 else f'⏳ Chờ {format_duration(rem)}'}"
            )
        desc = "Tự động xoay vòng (`auto`)" if auto_tier_mode else f"Ghim cứng (`{display_model_name(pinned_model)}`)"
        groq_note = (
            "• **Groq:** `!model gpt120` | `qwen` | `llama` | `gpt20`"
            if GROQ_API_KEY
            else "• *(Chưa nạp `GROQ_API_KEY` trong `.env`)*"
        )
        or_note = (
            "• **OpenRouter:** `!model or` | `ultra` | `nemotron` | `lightning` | `nano` | `muse` | `particle`"
            if OPENROUTER_API_KEY
            else "• *(Chưa nạp `OPENROUTER_API_KEY` trong `.env`)*"
        )
        await ctx.reply(
            f"**Chế độ:** {desc}\n"
            + "\n".join(lines)
            + "\n\n• **Gemini & Gemma 4:** `!model auto` | `lite` | `gemma` | `gemma26` | `flash` | `hydrogen`\n"
            + groq_note
            + "\n"
            + or_note
        )
        return

    if not is_owner(ctx.author.id):
        await ctx.reply("⛔ Chỉ chủ bot mới được đổi model.")
        return

    if val.lower() == "auto":
        auto_tier_mode = True
        cooldown_until.clear()
        await ctx.reply("✅ Đã bật chế độ **Tự động xoay vòng**.")
        return

    normalized = val.replace("groq/", "groq:", 1) if val.lower().startswith("groq/") else val
    resolved = MODEL_ALIASES.get(normalized.lower(), normalized)
    provider = get_provider(resolved)

    if provider == "groq" and not GROQ_API_KEY:
        await ctx.reply("⚠️ Bạn chưa thêm `GROQ_API_KEY` vào file `.env`.")
        return
    if provider == "openrouter" and not OPENROUTER_API_KEY:
        await ctx.reply("⚠️ Bạn chưa thêm `OPENROUTER_API_KEY` vào file `.env`.")
        return

    auto_tier_mode = False
    pinned_model = resolved
    cooldown_until.pop(resolved, None)
    await ctx.reply(f"✅ Đã chuyển sang model **`{display_model_name(pinned_model)}`**.")


@bot.command(name="reset")
async def reset_command(ctx: commands.Context):
    channel_histories.pop(ctx.channel.id, None)
    await ctx.reply("🧹 Đã xóa bộ nhớ hội thoại của kênh/DM này.")


@bot.command(name="person", aliases=["persona"])
async def person_command(ctx: commands.Context, *, name: str = ""):
    target = name.strip()
    ch_id = ctx.channel.id
    g_id = ctx.guild.id if ctx.guild else None
    ch_key = str(ch_id)

    # Xem nhân vật hiện tại
    if not target:
        active_name, scope = get_active_persona(ch_id, g_id)
        if not active_name:
            await ctx.reply("**Nhân vật tại đây:** `Mặc định (Trợ lý Q&A)`")
        elif scope == "dm":
            await ctx.reply(f"**Nhân vật trong DM này:** `{active_name}`")
        elif scope == "channel":
            await ctx.reply(f"**Nhân vật riêng của kênh này:** `{active_name}`")
        else:
            await ctx.reply(f"**Nhân vật mặc định của server:** `{active_name}`")
        return

    # Cài đặt cấp Server: !person server <tên> hoặc !person server reset
    if target.lower() == "server" or target.lower().startswith("server "):
        if g_id is None:
            await ctx.reply("⚠️ Lệnh `!person server` chỉ dùng trong server, còn ở DM bạn chỉ cần gõ `!person <tên>`.")
            return
        g_key = str(g_id)
        sub = target[6:].strip()
        if not sub:
            srv_p = persona_store["guilds"].get(g_key)
            await ctx.reply(
                f"**Nhân vật mặc định của server:** `{srv_p or 'Mặc định (Trợ lý Q&A)'}`"
            )
            return
        if sub.lower() == "reset":
            persona_store["guilds"].pop(g_key, None)
            _save_personas()
            for ch in ctx.guild.text_channels:
                channel_histories.pop(ch.id, None)
            await ctx.reply("Đã tắt nhân vật mặc định của **cả server**.")
            return
        persona_store["guilds"][g_key] = sub
        _save_personas()
        for ch in ctx.guild.text_channels:
            channel_histories.pop(ch.id, None)
        await ctx.reply(f"🎭 Đã đặt nhân vật mặc định cho **cả server**: **{sub}**.")
        return

    # Reset kênh / DM hiện tại
    if target.lower() == "reset":
        had_channel_p = ch_key in persona_store["channels"]
        persona_store["channels"].pop(ch_key, None)
        _save_personas()
        channel_histories.pop(ch_id, None)

        if g_id is None:
            await ctx.reply("Đã đưa **DM này** về trợ lý mặc định.")
        else:
            srv_p = persona_store["guilds"].get(str(g_id))
            if srv_p and not had_channel_p:
                await ctx.reply(
                    f"Kênh này không đặt nhân vật riêng, nhưng **server** vẫn đang dùng `{srv_p}`. "
                    "Gõ `!person server reset` nếu muốn tắt cho cả server."
                )
            elif srv_p:
                await ctx.reply(f"Đã xóa nhân vật riêng của kênh này (kênh sẽ dùng lại mặc định server `{srv_p}`).")
            else:
                await ctx.reply("Đã đưa **kênh này** về trợ lý mặc định.")
        return

    # Đặt nhân vật riêng cho kênh hoặc DM hiện tại
    persona_store["channels"][ch_key] = target
    _save_personas()
    channel_histories.pop(ch_id, None)
    where_label = "DM này" if g_id is None else "kênh này"
    await ctx.reply(f"🎭 Đã bật nhập vai cho **{where_label}**: **{target}**.")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.content.strip().startswith("!"):
        await bot.process_commands(message)
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    is_mentioned = bot.user is not None and bot.user in message.mentions

    ref_msg: discord.Message | None = None
    is_reply_to_bot = False
    if message.reference and message.reference.message_id:
        if isinstance(message.reference.resolved, discord.Message):
            ref_msg = message.reference.resolved
        elif not isinstance(message.reference.resolved, discord.DeletedReferencedMessage):
            try:
                ref_msg = await message.channel.fetch_message(message.reference.message_id)
            except Exception:
                ref_msg = None
        if ref_msg and bot.user and ref_msg.author.id == bot.user.id:
            is_reply_to_bot = True

    if not (is_dm or is_mentioned or is_reply_to_bot):
        return

    prompt = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip() if bot.user else message.content.strip()
    if prompt.startswith("!"):
        message.content = prompt
        await bot.process_commands(message)
        return

    guild_id = message.guild.id if message.guild else None

    if re.match(r"^(?:nhắc|nhac|remind)\b", prompt, flags=re.I) and not message.attachments:
        async with message.channel.typing():
            await schedule_natural_reminder(
                message.channel,
                message.author,
                prompt,
                reply_target=message,
                guild_id=guild_id,
            )
        return

    if not prompt and not message.attachments:
        await message.reply("Hãy nhập câu hỏi hoặc gửi kèm ảnh/file/link nhé.")
        return

    speaker_name = message.author.display_name
    active_persona, _ = get_active_persona(message.channel.id, guild_id)

    async with message.channel.typing():
        try:
            parts, raw_media, blocks, warnings = await extract_attachments(message.attachments)

            yt_ids = extract_youtube_ids(prompt)
            yt_blocks: list[str] = []
            if yt_ids:
                yt_blocks = await asyncio.gather(*(fetch_youtube_context(vid) for vid in yt_ids))

            reply_context = ""
            if ref_msg:
                ref_snippet = (ref_msg.content or "").strip()
                if not ref_snippet and ref_msg.embeds:
                    ref_snippet = ref_msg.embeds[0].description or ref_msg.embeds[0].title or ""
                if ref_snippet:
                    ref_snippet = ref_snippet[:700]
                    if is_reply_to_bot:
                        reply_context = f"[Đang reply tin nhắn của bạn]: \"{ref_snippet}\"\n"
                    else:
                        reply_context = f"[Đang reply tin nhắn của {ref_msg.author.display_name}]: \"{ref_snippet}\"\n"

            user_core_text = prompt if prompt else "Phân tích và giải đáp chi tiết nội dung đính kèm."
            if yt_blocks and re.fullmatch(r"https?://\S+", user_core_text.strip()):
                user_core_text = "Tóm tắt chi tiết nội dung chính và các mốc thời gian đáng chú ý của video YouTube này."

            full_prompt = f"[{speaker_name}]: {reply_context}{user_core_text}"
            if blocks:
                full_prompt += "\n" + "\n".join(blocks)
            if yt_blocks:
                full_prompt += "\n\n" + "\n\n".join(yt_blocks)

            candidates = get_candidate_models(has_media=bool(raw_media))
            if not candidates:
                now = time.time()
                tiers = MODEL_TIERS if auto_tier_mode else [pinned_model]
                earliest = min(tiers, key=lambda m: cooldown_until.get(m, 0.0))
                wait_str = format_duration(cooldown_until.get(earliest, now) - now)
                await message.reply(f"⏳ Các model đang tạm chạm giới hạn, tự mở lại sau **{wait_str}**.")
                return

            history = get_channel_history(message.channel.id)
            reply_text = await run_with_fallback(
                full_prompt,
                history=history,
                parts=parts,
                raw_media=raw_media,
                use_tools=True,
                persona_name=active_persona,
                total_timeout=HARD_TIMEOUT_SEC,
            )

            if not reply_text:
                reply_text = "Hệ thống đang bận hoặc quá thời gian phản hồi, bạn thử gửi lại nhé."
            else:
                history_user_entry = f"[{speaker_name}]: {user_core_text}"
                if yt_ids:
                    history_user_entry += f" (Video YouTube: {', '.join(yt_ids)})"
                append_channel_history(message.channel.id, history_user_entry, reply_text)

            reply_text = clean_discord_math(reply_text)

            if warnings:
                reply_text += "\n\n*Lưu ý: " + " ".join(warnings) + "*"

            for idx, chunk in enumerate(split_message(reply_text)):
                if idx == 0:
                    await message.reply(chunk)
                else:
                    await message.channel.send(chunk)

        except errors.APIError as e:
            await message.reply(f"Lỗi từ Gemini API (mã {e.code}): {e.message}")
        except Exception as e:
            await message.reply(f"Lỗi xử lý ({type(e).__name__}): {e}")


if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)