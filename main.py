import asyncio
import html
import os
import re
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlparse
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
    http_options=types.HttpOptions(timeout=10_000),
)

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_SESSIONS = 30
HARD_TIMEOUT_SEC = 18.0

MODEL_TIERS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]

MODEL_ALIASES = {
    "lite": "gemini-3.5-flash-lite",
    "3.5": "gemini-3.5-flash-lite",
    "3.1": "gemini-3.1-flash-lite",
    "flash": "gemini-3.8-flash",
    "3.8": "gemini-3.8-flash",
    "hydrogen": "gemini-4-hydrogen",
    "4": "gemini-4-hydrogen",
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
chat_sessions: OrderedDict[int, tuple[str, str, genai.chats.AsyncChat]] = OrderedDict()

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}
WIKI_HEADERS = {
    "User-Agent": "DiscordQABot/1.0 (Personal Discord Assistant)",
}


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
        "1. Your static knowledge stops in March 2026, while today is later in 2026 or beyond. "
        "For ANY question about release dates, game updates, news, current events, prices, or recent announcements, "
        "you MUST call `web_search` (using concise English keywords for international games/tech, or Vietnamese keywords for local news) BEFORE answering.\n"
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
            r"\times": "×",
            r"\cdot": "·",
            r"\div": "÷",
            r"\pm": "±",
            r"\leq": "≤",
            r"\le": "≤",
            r"\geq": "≥",
            r"\ge": "≥",
            r"\neq": "≠",
            r"\approx": "≈",
            r"\infty": "∞",
            r"\rightarrow": "→",
            r"\to": "→",
            r"\leftarrow": "←",
            r"\alpha": "α",
            r"\beta": "β",
            r"\theta": "θ",
            r"\omega": "ω",
            r"\Omega": "Ω",
            r"\Theta": "Θ",
            r"\pi": "π",
            r"\sum": "∑",
            r"\in": "∈",
            r"\notin": "∉",
            r"\subset": "⊂",
            r"\cup": "∪",
            r"\cap": "∩",
            r"\emptyset": "∅",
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
    """Chuyển đổi LaTeX sang Unicode thuần bên ngoài các khối code."""
    segments = re.split(r"(```[\s\S]*?```|`[^`\n]+`)", text)
    for idx in range(0, len(segments), 2):
        segments[idx] = _replace_math_segment(segments[idx])
    return "".join(segments)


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
        return [
            f"- [Web] {r['title']} ({r['href']}): {r['body']}"
            for r in parser.results[:4]
        ]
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
    """Tìm kiếm thông tin mới nhất trên internet và Wikipedia.

    Args:
        query: Từ khóa tìm kiếm ngắn gọn (ưu tiên tiếng Anh cho game/công nghệ quốc tế).
    """
    print(f"[SEARCH] Query: {query}")
    timeout = aiohttp.ClientTimeout(total=4.0)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        ddg_res, wiki_res = await asyncio.gather(
            _search_ddg_lite(session, query),
            _search_wikipedia(session, query),
        )

    combined = ddg_res + wiki_res
    print(f"[SEARCH] Found {len(combined)} results (DDG={len(ddg_res)}, Wiki={len(wiki_res)})")
    if not combined:
        return "SEARCH_EMPTY: Không lấy được kết quả từ công cụ tìm kiếm trực tuyến. Hãy báo rõ cho người dùng biết không truy xuất được dữ liệu mới, tuyệt đối không đoán từ dữ liệu cũ."
    return "\n".join(combined[:6])


async def read_webpage(url: str) -> str:
    """Chỉ dùng khi người dùng gửi trực tiếp một đường dẫn URL cụ thể để đọc nội dung."""
    if not url.startswith(("http://", "https://")):
        return "URL không hợp lệ."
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
    if code == 429 or "429" in s or "resource_exhausted" in s:
        return "daily" if any(k in s for k in ("perday", "per_day", "per day", "daily")) else "rpm"
    if code in (500, 502, 503, 504) or any(k in s for k in ("503", "high demand", "unavailable", "overloaded")):
        return "overload"
    return None


def register_cooldown(model_name: str, reason: str) -> None:
    if reason == "daily":
        cooldown_until[model_name] = time.time() + seconds_until_pacific_midnight()
    else:
        cooldown_until[model_name] = time.time() + 65.0


def get_candidate_models() -> list[str]:
    now = time.time()
    tiers = MODEL_TIERS if auto_tier_mode else [pinned_model]
    return [m for m in tiers if cooldown_until.get(m, 0.0) <= now]


def build_gen_config(target_model: str, use_tools: bool = True) -> types.GenerateContentConfig:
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
        "1. Choose expressive, natural Vietnamese first-person and second-person pronouns (xưng hô) that fit this character or mashup "
        "(for example: ta/ngươi, bổn tọa, anh/em, tôi/các cậu, or an entertaining blend when the prompt mixes two tropes like a politician + anime girl).\n"
        "2. Infuse EVERY paragraph with the character's distinct mannerisms, catchphrases, emotional interjections, humor, and vivid analogies. "
        "NEVER slip into a dry textbook, academic outline, or generic polite AI tone.\n"
        "3. Avoid robotic lead-ins like 'Lý do đơn giản thế này:' or 'Tóm lại là:'. Explain technical concepts naturally as if the character is actually talking to the user.\n"
        "4. Keep all technical, coding, and factual answers 100% accurate and complete while staying completely in character.\n"
        "5. Reply in the user's language (Vietnamese or English) using clean Discord Markdown, and NEVER use LaTeX $ delimiters."
    )


def get_or_create_chat(channel_id: int, target_model: str, force_new: bool = False) -> genai.chats.AsyncChat:
    today_key = get_vn_now().strftime("%Y-%m-%d")
    history: list[types.Content] = []

    if channel_id in chat_sessions:
        sess_date, session_model, existing = chat_sessions[channel_id]
        if sess_date == today_key and session_model == target_model and not force_new:
            chat_sessions.move_to_end(channel_id)
            return existing
        try:
            history = list(existing.get_history())
        except Exception:
            history = []

    new_chat = ai_client.aio.chats.create(
        model=target_model,
        history=history or None,
        config=build_gen_config(target_model, use_tools=True),
    )
    chat_sessions[channel_id] = (today_key, target_model, new_chat)
    if len(chat_sessions) > MAX_SESSIONS:
        chat_sessions.popitem(last=False)
    return new_chat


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


async def extract_attachments(attachments: list[discord.Attachment]) -> tuple[list[types.Part], list[str], list[str]]:
    parts: list[types.Part] = []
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
        else:
            warnings.append(f"Chưa hỗ trợ `{att.filename}`.")
    return parts, blocks, warnings


intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents, help_command=None)


def is_owner(user_id: int) -> bool:
    return OWNER_ID is not None and user_id == OWNER_ID


@bot.event
async def on_ready():
    print(f"[ONLINE] {bot.user} (ID: {bot.user.id}) | Date: {get_vn_now().strftime('%Y-%m-%d')} | Top: {MODEL_TIERS[0]}")


@bot.command(name="help")
async def help_command(ctx: commands.Context):
    active = get_candidate_models()[0] if get_candidate_models() else MODEL_TIERS[0]
    mode = f"Tự động nhanh (`{active}`)" if auto_tier_mode else f"Ghim cứng (`{pinned_model}`)"
    await ctx.reply(
        f"### 🤖 Hướng dẫn sử dụng {bot.user.display_name}\n"
        f"**Model:** {mode} | **Nhập vai:** `{current_persona_name}`\n\n"
        "• **Hỏi đáp & Đọc tệp:** Nhắn DM trực tiếp hoặc tag `@Bot` kèm câu hỏi, ảnh, PDF, file code hoặc link web.\n"
        "• `!person <tên>` — Nhập vai nhân vật/người nổi tiếng (`!person reset` để về mặc định).\n"
        "• `!reset` — Xóa trí nhớ hội thoại của kênh/DM hiện tại.\n"
        "• `!model` — Xem trạng thái model (`!model auto`, `!model lite`, `!model flash`, `!model hydrogen`)."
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
            lines.append(f"  {i}. `{m}` — {'🟢 Sẵn sàng' if rem <= 0 else f'⏳ Chờ {format_duration(rem)}'}")
        desc = "Tự động nhanh (`auto`)" if auto_tier_mode else f"Ghim cứng (`{pinned_model}`)"
        await ctx.reply(f"**Chế độ:** {desc}\n" + "\n".join(lines))
        return

    if not is_owner(ctx.author.id):
        await ctx.reply("⛔ Chỉ chủ bot mới được đổi model.")
        return

    if val.lower() == "auto":
        auto_tier_mode = True
        cooldown_until.clear()
        await ctx.reply("✅ Đã bật chế độ **Tự động tốc độ cao**.")
        return

    resolved = MODEL_ALIASES.get(val.lower(), val)
    auto_tier_mode = False
    pinned_model = resolved
    cooldown_until.pop(resolved, None)
    await ctx.reply(f"✅ Đã chuyển sang model **`{pinned_model}`**.")


@bot.command(name="reset")
async def reset_command(ctx: commands.Context):
    chat_sessions.pop(ctx.channel.id, None)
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
        chat_sessions.clear()
        await ctx.reply("Đã về trợ lý mặc định.")
        return
    is_persona_active = True
    current_persona_name = target
    current_custom_prompt = build_persona_prompt(target)
    chat_sessions.clear()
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
            parts, blocks, warnings = await extract_attachments(message.attachments)
            if not prompt:
                prompt = "Phân tích và giải đáp chi tiết nội dung đính kèm."
            if blocks:
                prompt += "\n" + "\n".join(blocks)

            contents: list[types.Part | str] = [prompt, *parts]
            candidates = get_candidate_models()
            if not candidates:
                now = time.time()
                tiers = MODEL_TIERS if auto_tier_mode else [pinned_model]
                earliest = min(tiers, key=lambda m: cooldown_until.get(m, 0.0))
                wait_str = format_duration(cooldown_until.get(earliest, now) - now)
                await message.reply(f"⏳ Các model đang tạm chạm giới hạn, tự mở lại sau **{wait_str}**.")
                return

            reply_text = ""
            for idx, model_name in enumerate(candidates):
                rem = deadline - time.monotonic()
                if rem <= 1.5:
                    break
                step_timeout = min(9.5, rem) if idx < len(candidates) - 1 else rem

                try:
                    chat = get_or_create_chat(message.channel.id, model_name)
                    resp = await asyncio.wait_for(chat.send_message(contents), timeout=step_timeout)
                    reply_text = (resp.text or "").strip()

                    if not reply_text:
                        rem2 = deadline - time.monotonic()
                        if rem2 > 2.0:
                            resp2 = await asyncio.wait_for(
                                chat.send_message(
                                    "Tổng hợp thông tin vừa tìm được thành câu trả lời ngắn gọn bằng văn bản.",
                                    config=build_gen_config(model_name, use_tools=False),
                                ),
                                timeout=rem2,
                            )
                            reply_text = (resp2.text or "").strip()
                    if reply_text:
                        break
                except asyncio.TimeoutError:
                    register_cooldown(model_name, "overload")
                    continue
                except Exception as err:
                    reason = classify_fallback_error(err)
                    if reason is not None:
                        register_cooldown(model_name, reason)
                        continue
                    raise

            if not reply_text:
                reply_text = "Hệ thống đang bận hoặc quá thời gian phản hồi, bạn thử gửi lại nhé."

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
            await message.reply(f"Lỗi xử lý: `{type(e).__name__}`")


if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)