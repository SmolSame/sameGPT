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
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, quote_plus, urlparse
from zoneinfo import ZoneInfo

import aiohttp
import discord
from discord.ext import commands
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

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
        "You are a fast, accurate Q&A assistant on Discord. "
        "Reply in the same language as the user's message (Vietnamese or English). "
        "Use clean Discord Markdown and plain Unicode math symbols (never use LaTeX $ delimiters)."
    ),
)

if not DISCORD_TOKEN or not GEMINI_API_KEY:
    raise RuntimeError("Thiếu biến môi trường DISCORD_TOKEN hoặc GEMINI_API_KEY.")

ai_client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=12_000),
)

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_SESSIONS = 30
MAX_HISTORY_TURNS = 10
MAX_HISTORY_ITEM_CHARS = 1800
HARD_TIMEOUT_SEC = 32.0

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

is_persona_active = False
current_persona_name = "Mặc định (Trợ lý Q&A)"
current_custom_prompt = CUSTOM_BASE_PROMPT
channel_histories: OrderedDict[int, list[dict[str, str]]] = OrderedDict()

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
            "description": "Search Google News, DuckDuckGo, and Wikipedia for up-to-date facts, release dates, news, prices, or events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short 2-6 word search query (use English keywords for games/tech/AI, Vietnamese for Vietnam news).",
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
            "description": "Read text content from a specific public URL provided by the user.",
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


def build_effective_system_prompt() -> str:
    now_vn = get_vn_now()
    today_str = now_vn.strftime("%A, %Y-%m-%d (%H:%M GMT+7)")
    return (
        f"{current_custom_prompt}\n\n"
        f"Current date and time: {today_str}.\n"
        "CRITICAL RULES FOR REAL-TIME & POST-CUTOFF FACTS:\n"
        "1. Your static knowledge stops in early 2026, while today is later in 2026 or beyond. "
        "For ANY question about release dates, game updates, AI models, news, current events, prices, or recent announcements, "
        "you MUST call `web_search` with a short 2-6 word English query (e.g. 'Silksong Sea of Sorrow release date') BEFORE answering "
        "(only use Vietnamese keywords for Vietnam-specific local news).\n"
        "2. Never claim something has not been announced or released without searching first.\n"
        "3. Summarize directly from the `web_search` results and include clickable markdown source links. "
        "If `web_search` fails or returns no results, state clearly that live web search could not retrieve current data instead of guessing from old knowledge."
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


class _DDGLiteParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._title: list[str] = []
        self._snippet: list[str] = []
        self._href = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = dict(attrs)
        cls = d.get("class") or ""
        if tag == "a" and ("result-link" in cls or "result__a" in cls):
            self._in_title = True
            self._title = []
            href = d.get("href") or ""
            if href.startswith("//"):
                href = "https:" + href
            parsed = urlparse(href)
            if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
                uddg = parse_qs(parsed.query).get("uddg")
                if uddg:
                    href = uddg[0]
            self._href = href
        elif "result-snippet" in cls or "result__snippet" in cls:
            self._in_snippet = True
            self._snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif self._in_snippet and tag in ("td", "div", "span", "a"):
            self._in_snippet = False
            t = " ".join("".join(self._title).split())
            s = " ".join("".join(self._snippet).split())
            if t and self._href:
                self.results.append({"title": t, "href": self._href, "body": s})
            self._title, self._snippet, self._href = [], [], ""

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title.append(data)
        elif self._in_snippet:
            self._snippet.append(data)


async def _search_google_news(session: aiohttp.ClientSession, query: str) -> list[str]:
    lines: list[str] = []
    encoded = quote_plus(query)
    feeds = [
        f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en",
        f"https://news.google.com/rss/search?q={encoded}&hl=vi&gl=VN&ceid=VN:vi",
    ]
    for feed_url in feeds:
        try:
            async with session.get(feed_url, headers=BROWSER_HEADERS) as resp:
                if resp.status != 200:
                    continue
                xml_text = await resp.text()
            root = ET.fromstring(xml_text)
            for item in root.findall("./channel/item")[:4]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()[:16]
                raw_desc = item.findtext("description") or ""
                clean_desc = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw_desc)).split())
                if title and link:
                    date_str = f" [{pub_date}]" if pub_date else ""
                    extra = f" — {clean_desc[:180]}" if clean_desc else ""
                    lines.append(f"- [Google News]{date_str} {title} ({link}){extra}")
        except Exception:
            continue
    return lines[:5]


async def _search_ddg_lite(session: aiohttp.ClientSession, query: str) -> list[str]:
    try:
        async with session.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": query},
            headers=BROWSER_HEADERS,
        ) as resp:
            if resp.status != 200:
                return []
            page = await resp.text()
        parser = _DDGLiteParser()
        parser.feed(page)
        return [f"- [Web] {r['title']} ({r['href']}): {r['body']}" for r in parser.results[:3]]
    except Exception:
        return []


async def _search_wikipedia(session: aiohttp.ClientSession, query: str) -> list[str]:
    lines: list[str] = []
    for lang in ("en", "vi"):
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
                    continue
                data = await resp.json()
            for item in data.get("query", {}).get("search", []):
                title = item.get("title", "")
                raw_snip = item.get("snippet", "")
                clean_snip = html.unescape(re.sub(r"<[^>]+>", "", raw_snip)).strip()
                wiki_url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
                lines.append(f"- [Wikipedia] {title} ({wiki_url}): {clean_snip}")
        except Exception:
            continue
    return lines


async def web_search(query: str) -> str:
    """Search Google News, DuckDuckGo, and Wikipedia using short keywords (2-6 words)."""
    print(f"[SEARCH] Query: {query}")
    timeout = aiohttp.ClientTimeout(total=6.5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        news_res, ddg_res, wiki_res = await asyncio.gather(
            _search_google_news(session, query),
            _search_ddg_lite(session, query),
            _search_wikipedia(session, query),
        )

    combined = news_res[:4] + ddg_res[:2] + wiki_res[:2]
    print(f"[SEARCH] Found {len(combined)} results (News={len(news_res)}, DDG={len(ddg_res)}, Wiki={len(wiki_res)})")
    if not combined:
        return "SEARCH_EMPTY: Không lấy được kết quả từ công cụ tìm kiếm trực tuyến. Hãy báo rõ cho người dùng biết không truy xuất được dữ liệu mới, tuyệt đối không đoán từ dữ liệu cũ."
    return "\n".join(combined[:6])


async def read_webpage(url: str) -> str:
    """Chỉ dùng khi người dùng gửi trực tiếp một đường dẫn URL cụ thể để đọc nội dung."""
    if not url.startswith(("http://", "https://")):
        return "URL không hợp lệ."
    timeout = aiohttp.ClientTimeout(total=5.0)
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
    until = time.time() + dur
    cooldown_until[model_name] = until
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


def build_gen_config(use_tools: bool = True) -> types.GenerateContentConfig:
    kwargs: dict = {"system_instruction": build_effective_system_prompt()}
    if is_persona_active:
        kwargs["temperature"] = 1.15
    if use_tools:
        kwargs["tools"] = [web_search, read_webpage]
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=2
        )
    else:
        kwargs["tools"] = []
    return types.GenerateContentConfig(**kwargs)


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
        config=build_gen_config(use_tools=True),
    )
    contents: list[types.Part | str] = [prompt, *media_parts]
    resp = await asyncio.wait_for(
        chat.send_message(contents),
        timeout=max(2.5, deadline - time.monotonic()),
    )
    reply = strip_thought_tags(resp.text or "")

    if not reply:
        rem = deadline - time.monotonic()
        if rem > 2.5:
            resp2 = await asyncio.wait_for(
                chat.send_message(
                    "Tổng hợp thông tin vừa tìm được thành câu trả lời ngắn gọn bằng văn bản.",
                    config=build_gen_config(use_tools=False),
                ),
                timeout=rem,
            )
            reply = strip_thought_tags(resp2.text or "")
    return reply


async def ask_openai_compat(
    model_name: str,
    history: list[dict[str, str]],
    prompt: str,
    raw_media: list[tuple[bytes, str]],
    deadline: float,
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

    messages: list[dict] = [{"role": "system", "content": build_effective_system_prompt()}]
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

    use_tools = True
    for round_idx in range(3):
        rem = deadline - time.monotonic()
        if rem <= 2.5:
            break

        payload: dict = {
            "model": api_model,
            "messages": messages,
        }
        if is_persona_active:
            payload["temperature"] = 1.15
        if use_tools and round_idx < 2:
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

        if tool_calls and round_idx < 2:
            messages.append(msg)
            for tc in tool_calls[:2]:
                fn = tc.get("function") or {}
                fn_name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}

                if fn_name == "web_search":
                    tool_out = await web_search(str(args.get("query", prompt)))
                elif fn_name == "read_webpage":
                    tool_out = await read_webpage(str(args.get("url", "")))
                else:
                    tool_out = "Công cụ không khả dụng."

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_1"),
                        "content": tool_out,
                    }
                )
            continue

        return strip_thought_tags(msg.get("content") or "")

    return ""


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
        f"Tiers: {len(MODEL_TIERS)}"
    )


@bot.command(name="help")
async def help_command(ctx: commands.Context):
    ready = get_candidate_models()
    active = display_model_name(ready[0] if ready else MODEL_TIERS[0])
    mode = f"Tự động (`{active}`)" if auto_tier_mode else f"Ghim cứng (`{display_model_name(pinned_model)}`)"
    await ctx.reply(
        f"### 🤖 Hướng dẫn sử dụng {bot.user.display_name}\n"
        f"**Model:** {mode} | **Nhập vai:** `{current_persona_name}`\n\n"
        "• **Hỏi đáp & Đọc tệp:** Nhắn DM trực tiếp hoặc tag `@Bot` kèm câu hỏi, ảnh, PDF, file code hoặc link web.\n"
        "• `!person <tên>` — Nhập vai nhân vật (`!person reset` để về mặc định).\n"
        "• `!reset` — Xóa trí nhớ hội thoại của kênh/DM hiện tại.\n"
        "• `!model` — Xem trạng thái xoay vòng & danh sách lệnh tắt Gemini / Gemma 4 / Groq / OpenRouter."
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
    await ctx.reply("🧹 Đã xóa bộ nhớ hội thoại của kênh này.")


@bot.command(name="person", aliases=["persona"])
async def person_command(ctx: commands.Context, *, name: str = ""):
    global is_persona_active, current_persona_name, current_custom_prompt
    target = name.strip()
    if not target:
        await ctx.reply(f"**Nhân vật hiện tại:** `{current_persona_name}`")
        return
    if target.lower() == "reset":
        is_persona_active = False
        current_persona_name = "Mặc định (Trợ lý Q&A)"
        current_custom_prompt = CUSTOM_BASE_PROMPT
        channel_histories.clear()
        await ctx.reply("Đã về trợ lý mặc định.")
        return
    is_persona_active = True
    current_persona_name = target
    current_custom_prompt = build_persona_prompt(target)
    channel_histories.clear()
    await ctx.reply(f"🎭 Đã bật nhập vai: **{target}**.")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.content.strip().startswith("!"):
        await bot.process_commands(message)
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    is_mentioned = bot.user is not None and bot.user in message.mentions
    if not (is_dm or is_mentioned):
        return

    prompt = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
    if prompt.startswith("!"):
        message.content = prompt
        await bot.process_commands(message)
        return

    if not prompt and not message.attachments:
        await message.reply("Hãy nhập câu hỏi hoặc gửi kèm ảnh/file nhé.")
        return

    deadline = time.monotonic() + HARD_TIMEOUT_SEC

    async with message.channel.typing():
        try:
            parts, raw_media, blocks, warnings = await extract_attachments(message.attachments)
            if not prompt:
                prompt = "Phân tích và giải đáp chi tiết nội dung đính kèm."
            if blocks:
                prompt += "\n" + "\n".join(blocks)

            candidates = get_candidate_models(has_media=bool(raw_media))
            if not candidates:
                now = time.time()
                tiers = MODEL_TIERS if auto_tier_mode else [pinned_model]
                earliest = min(tiers, key=lambda m: cooldown_until.get(m, 0.0))
                wait_str = format_duration(cooldown_until.get(earliest, now) - now)
                await message.reply(f"⏳ Các model đang tạm chạm giới hạn, tự mở lại sau **{wait_str}**.")
                return

            history = get_channel_history(message.channel.id)
            reply_text = ""

            for idx, model_name in enumerate(candidates):
                rem = deadline - time.monotonic()
                if rem <= 2.0:
                    break
                step_deadline = time.monotonic() + (min(11.0, rem) if idx < len(candidates) - 1 else rem)

                try:
                    if get_provider(model_name) == "gemini":
                        reply_text = await ask_gemini(model_name, history, prompt, parts, step_deadline)
                    else:
                        reply_text = await ask_openai_compat(model_name, history, prompt, raw_media, step_deadline)

                    if reply_text:
                        break
                except asyncio.TimeoutError:
                    register_cooldown(model_name, "overload")
                    continue
                except Exception as err:
                    print(f"[MODEL ERROR] {model_name}: {err}")
                    reason = classify_fallback_error(err)
                    if reason is not None:
                        register_cooldown(model_name, reason)
                        continue
                    raise

            if not reply_text:
                reply_text = "Hệ thống đang bận hoặc quá thời gian phản hồi, bạn thử gửi lại nhé."
            else:
                append_channel_history(message.channel.id, prompt, reply_text)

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