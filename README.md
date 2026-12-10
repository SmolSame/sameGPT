# 🤖 sameGPT — Multi-Model Discord AI Bot

🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

A lightweight, multi-purpose Discord Q&A assistant built with `discord.py`. It automatically rotates across multiple free-tier AI providers (**Google Gemini / Gemma 4**, **Groq**, and **OpenRouter**) and is optimized to run 24/7 on low-RAM free hosting (512MB RAM).

---

## ✨ Key Features

* **Auto-Tier Multi-Model Fallback (`!model auto`):** Automatically cycles through independent rate-limit pools (**Gemini / Gemma 4** → **Groq** → **OpenRouter**) whenever a model hits rate limits (`429`), server overload (`503`), or slow response times without losing conversation context.
* **Real-Time Web Search & URL Reader:** Automatically tracks the current date/time (`GMT+7`), performs live searches via DuckDuckGo Lite + Wikipedia API, and extracts text from user-provided URLs.
* **Multimodal Support:** Directly reads and analyzes images, PDFs, audio files, and source code/text files (up to `15MB`) in memory.
* **Character Roleplay Mode (`!person`):** Dynamically adapts tone, pronouns, and personality to match any requested character.
* **Discord-Friendly Formatting:** Automatically converts LaTeX math (`$...$`) into clean Unicode symbols (`²`, `×`, `≤`, `√`...) and splits long replies under `1950` characters.

---

## 💬 Discord Commands

| Command | Description | Permission |
| :--- | :--- | :--- |
| `@Bot <question>` or **DM** | Ask questions, solve problems, or analyze images, PDFs, code files, and web links | Everyone |
| `!help` | Show quick usage guide and currently active model | Everyone |
| `!person <character>` | Enable roleplay mode (run `!person` alone to check active persona) | Everyone |
| `!person reset` | Disable roleplay and return to the default assistant | Everyone |
| `!reset` | Clear conversation memory for the current channel or DM | Everyone |
| `!model` | View model rotation status and available aliases | Everyone |
| `!model auto` | Re-enable automatic multi-model rotation | `OWNER_ID` only |
| `!model <alias>` | Pin a specific model (e.g., `lite`, `gemma`, `gemma26`, `flash`, `hydrogen`, `gpt120`, `qwen`, `llama`, `ultra`, `or`) | `OWNER_ID` only |

---

## 🛠️ Self-Hosting Guide

### Step 1: Create a Discord Bot
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications) → click **New Application** and name your bot.
2. Open the **Bot** tab on the left menu:
   * Click **Reset Token** and copy your `DISCORD_TOKEN`.
   * Scroll down to **Privileged Gateway Intents**, enable **Message Content Intent**, and click **Save Changes**.
3. Open **OAuth2 → URL Generator**:
   * Check **`bot`** and **`applications.commands`**.
   * Under **Bot Permissions**, select: `View Channels`, `Send Messages`, `Send Messages in Threads`, `Read Message History`, and `Attach Files`.
   * Copy the generated URL at the bottom to invite the bot to your Discord server.

### Step 2: Get Free API Keys & Your Discord ID
1. **Gemini API Key (Required):** Get a free key at [Google AI Studio](https://aistudio.google.com/apikey) for `GEMINI_API_KEY` *(powers both Gemini and Gemma 4 models)*.
2. **Groq API Key (Recommended — Free):** Get a free key at [Groq Console](https://console.groq.com/keys) for `GROQ_API_KEY` to unlock high-speed models (`gpt-oss-120b`, `qwen3.8-27b`, `llama-3.3-70b`).
3. **OpenRouter API Key (Optional — Free):** Get a free key at [OpenRouter Keys](https://openrouter.ai/settings/keys) for `OPENROUTER_API_KEY` as an extra fallback layer.
4. **Find `OWNER_ID`:** Open Discord → **User Settings → Advanced** → enable **Developer Mode** → right-click your profile → **Copy User ID**.

### Step 3: Configure Environment Variables (`.env`)
Copy `.env.example` to `.env` and fill in your credentials:

```env
DISCORD_TOKEN=your_discord_bot_token_here
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
OWNER_ID=your_discord_user_id_here
```
*(If you skip Groq or OpenRouter, leave those lines blank—the bot will automatically run with the configured providers).*

---

## 🚀 Running the Bot

### Option 1: Run Locally (Windows / Linux / macOS)
Requires **Python 3.10+**:

```bash
git clone [https://github.com/SmolSame/sameGPT.git](https://github.com/SmolSame/sameGPT.git)
cd sameGPT
python -m venv venv

# Activate virtual environment:
# - Linux/macOS: source venv/bin/activate
# - Windows:     venv\Scripts\activate

pip install -r requirements.txt
python main.py
```

### Option 2: Host 24/7 for Free on Wispbyte
1. Create a new Python server on Wispbyte using the **Python 3.11** Docker image and set **App py file** to `main.py`.
2. Upload `main.py` and `requirements.txt` in **Files** (or link your GitHub repository under **Startup**).
3. Go to **Configuration → Environment → `/.env`**, paste your `.env` variables, and click **Save**.
4. Open **Console** and click **Start**.