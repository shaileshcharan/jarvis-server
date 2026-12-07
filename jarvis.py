"""Jarvis: voice assistant that runs on the laptop and uses the Fire tablet as its face, ears and voice.

When the tablet is plugged in over USB, Jarvis opens on its screen automatically.
Unplug it and the tablet is a normal tablet again.
"""
import asyncio
import base64
import datetime as dt
import difflib
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path

import aiohttp
import numpy as np
from aiohttp import web

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
ADB = str(HERE / "platform-tools" / "adb.exe")
# CLOUD mode: Jarvis runs on the internet (Hugging Face). The AI brain is Claude, speech runs on the server,
# and everything that happens ON the laptop is sent to the small laptop helper (helper.py).
CLOUD = os.environ.get("JARVIS_MODE") == "cloud"
PORT = int(os.environ.get("PORT", 7860)) if CLOUD else int(CFG.get("port", 8765))
WAKE = CFG.get("wake_word", "jarvis").lower()
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(HERE / "jarvis.log", encoding="utf-8")],
)
log = logging.getLogger("jarvis")
for noisy in ("httpx", "httpx2","faster_whisper", "huggingface_hub", "aiohttp.access"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ----------------------------------------------------------------- speech to text
_whisper = None


def WAKE_RE():
    """Wake word must open the sentence (optionally after hey/ok/hi): 'Jarvis, open Chrome'."""
    return re.compile(rf"^\W*(?:(hey|ok|okay|hi|hello)\W+)?({re.escape(WAKE)}|jarvi[sz]e?|jarvis's|javis|jervis|jarves|"
                      rf"jarwis|charvis|harvis)\b[\s,.!?]*(.*)$", re.S)


def _add_cuda_dlls():
    """NVIDIA's pip packages (cuBLAS, cuDNN) put their DLLs here; make them findable so Whisper runs on the GPU."""
    import site
    if os.name != "nt":
        return
    for sp in site.getsitepackages():
        base = Path(sp) / "nvidia"
        for b in base.glob("*/bin"):
            os.add_dll_directory(str(b))
            os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")


ON_GPU = False


def load_whisper():
    global _whisper, ON_GPU
    _add_cuda_dlls()
    from faster_whisper import WhisperModel
    name = os.environ.get("WHISPER_MODEL", "base.en") if CLOUD else CFG.get("whisper_model", "small.en")
    for device, ctype in ((("cpu", "int8"),) if CLOUD else (("cuda", "float16"), ("cpu", "int8"))):
        try:
            m = WhisperModel(name, device=device, compute_type=ctype)
            list(m.transcribe(np.zeros(16000, dtype=np.float32))[0])  # smoke test
            _whisper, ON_GPU = m, device == "cuda"
            log.info("Speech recognition ready (%s on %s)", name, device)
            return
        except Exception as e:  # missing CUDA libraries etc.
            log.info("Whisper on %s unavailable: %s", device, str(e)[:120])
    raise RuntimeError("Could not load speech recognition")


HALLUCINATIONS = {"you", "thank you", "thanks for watching", "bye", "okay", "."}


def transcribe(pcm16: bytes, quick: bool = False) -> str:
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if 0.003 < peak < 0.5:  # the Fire's mic is quiet: raise soft speech to a normal level
        audio = audio * min(0.6 / peak, 12.0)
    segs, _ = _whisper.transcribe(
        audio, language="en", beam_size=1 if quick else 2, vad_filter=not quick,
        vad_parameters={"threshold": 0.3, "min_silence_duration_ms": 400, "speech_pad_ms": 300},
        initial_prompt=f"{WAKE.capitalize()}, open Chrome. {WAKE.capitalize()}, play some music. {WAKE.capitalize()}, what time is it?",
    )
    text = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.7).strip()
    return clean_transcript(text)


def clean_transcript(text: str) -> str:
    text = (text or "").strip()
    if text.lower().strip(" .!?") in HALLUCINATIONS:
        return ""
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) >= 3 and len(set(words)) == 1:  # noise misheard as "five, five, five..."
        return ""
    return fix_words(text)


# Words Whisper often mishears for the names you use (sound-alike -> right word).
FIXES = [
    (r"\b(charge|chad|chat|char|jet|chair|shad)[\s-]?(g\.?\s?p\.?\s?t|g\.?\s?b\.?\s?t|gbd|gpd|gpt)\b", "ChatGPT"),
    (r"\bchat\s?g\s?p\s?t\b", "ChatGPT"),
    (r"\b(ask|open|tell|use)\s+(cloud|clod|claud|clawed|klaud)\b", r"\1 Claude"),
    (r"\b(cloud|claud)\s+(ai|dot ai)\b", "Claude AI"),
    (r"\b(really\s?o|rilio|reeli\s?o|realio|rillio|relio|reel\s?io)\b", "Reelio"),
    (r"\b(what'?s\s?app|watts\s?app|wats\s?app)\b", "WhatsApp"),
    (r"\byou\s?tube\s?music\b", "YouTube Music"),
    (r"\b(jar\s?vis|jervis|javis|jarvas|jarves)\b", "Jarvis"),
    (r"^(\W*(?:hey|ok|okay|hi|hello)?\W*)(travis|service|jarvie|jarvy)\b", r"\1Jarvis"),   # only as the first word
    (r"\binsta\s?gram\b", "Instagram"),
]


def fix_words(text: str) -> str:
    for pat, rep in FIXES:
        text = re.sub(pat, rep, text, flags=re.I)
    return text


def speech_hint() -> str:
    """A short example sentence with the names you use, so Whisper spells them right."""
    names = [t.get("label", "") for t in CFG.get("deck", []) if t.get("label")][:10]
    w = WAKE.capitalize()
    return (f"{w}, open ChatGPT. {w}, ask Claude. {w}, play music on YouTube Music. "
            f"Open {', '.join(names)}. WhatsApp, Instagram, Reelio, Chrome, Spotify, Gmail.")[:600]


async def groq_transcribe(pcm16: bytes) -> str:
    """Online (Render): speech-to-text through Groq's free Whisper API (key from the GROQ_API_KEY setting)."""
    import io
    import wave
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
    if audio.size > 1:
        audio = audio - float(np.mean(audio))                    # remove DC offset
        hp = np.empty_like(audio); hp[0] = audio[0]; a = 0.97     # gentle high-pass: cuts hum/rumble below ~80 Hz
        hp[1:] = audio[1:] - a * audio[:-1]
        audio = 0.6 * audio + 0.4 * hp                            # keeps warmth, adds clarity to consonants
    peak = float(np.percentile(np.abs(audio), 99.9)) if audio.size else 0.0
    if 100 < peak < 16000:  # the Fire's mic is quiet: raise soft speech to a normal level
        audio = audio * min(20000 / peak, 12.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(audio, -32768, 32767).astype(np.int16).tobytes())
    form = aiohttp.FormData()
    form.add_field("file", buf.getvalue(), filename="speech.wav", content_type="audio/wav")
    form.add_field("model", os.environ.get("GROQ_MODEL", "whisper-large-v3"))   # the most accurate Whisper
    form.add_field("language", "en")
    form.add_field("temperature", "0")
    form.add_field("response_format", "json")
    form.add_field("prompt", speech_hint())
    async with aiohttp.ClientSession() as s:
        async with s.post("https://api.groq.com/openai/v1/audio/transcriptions", data=form,
                          headers={"Authorization": "Bearer " + os.environ.get("GROQ_API_KEY", "")},
                          timeout=aiohttp.ClientTimeout(total=20)) as r:
            if r.status != 200:
                log.info("Groq speech error %s: %s", r.status, (await r.text())[:200])
                return ""
            data = await r.json()
    return clean_transcript(data.get("text", ""))


# ----------------------------------------------------------------- laptop apps
class Apps:
    ALIASES = {
        "chrome": "google chrome", "browser": "microsoft edge", "edge": "microsoft edge",
        "files": "file explorer", "explorer": "file explorer", "my files": "file explorer",
        "cmd": "command prompt", "terminal": "terminal", "calculator": "calculator",
        "settings": "settings", "word": "word", "excel": "excel", "powerpoint": "powerpoint",
        "vs code": "visual studio code", "vscode": "visual studio code", "code": "visual studio code",
    }
    BUILTIN = {
        "file explorer": ["explorer.exe"], "command prompt": ["cmd.exe", "/c", "start", "cmd.exe"],
        "task manager": ["taskmgr.exe"], "notepad": ["notepad.exe"],
        "control panel": ["control.exe"], "paint": ["mspaint.exe"],
    }
    SITES = {
        "youtube": "https://www.youtube.com", "google": "https://www.google.com",
        "gmail": "https://mail.google.com", "instagram": "https://www.instagram.com",
        "facebook": "https://www.facebook.com", "netflix": "https://www.netflix.com",
        "github": "https://github.com", "whatsapp": "https://web.whatsapp.com",
        "amazon": "https://www.amazon.in", "twitter": "https://x.com", "x": "https://x.com",
        "linkedin": "https://www.linkedin.com", "spotify web": "https://open.spotify.com",
        "chatgpt": "https://chatgpt.com", "claude": "https://claude.ai", "maps": "https://maps.google.com",
        "website": "https://www.reelio.agency/", "site": "https://www.reelio.agency/", "reelio": "https://www.reelio.agency/",
        "reelio website": "https://www.reelio.agency/", "agency": "https://www.reelio.agency/",
        "youtube music": "https://music.youtube.com",
    }

    def __init__(self):
        self.lnk: dict[str, str] = {}
        self.uwp: dict[str, str] = {}

    def index(self):
        roots = [Path(os.environ.get("ProgramData", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
                 Path(os.environ["APPDATA"]) / r"Microsoft\Windows\Start Menu\Programs"]
        for root in roots:
            for p in root.rglob("*.lnk"):
                n = p.stem.lower()
                if any(w in n for w in ("uninstall", "readme", "help", "website", "web site", "home page")):
                    continue
                self.lnk.setdefault(n, str(p))
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-StartApps | ConvertTo-Json -Compress"],
                                 capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW).stdout
            for a in json.loads(out or "[]"):
                n = a["Name"].lower()
                if not any(w in n for w in ("uninstall", "readme", "website", "web site", "home page")):
                    self.uwp.setdefault(n, a["AppID"])
        except Exception as e:
            log.info("Start-menu app list failed: %s", e)
        log.info("Indexed %d laptop apps", len(set(self.lnk) | set(self.uwp)))

    def _match(self, name: str):
        names = list(set(self.lnk) | set(self.uwp) | set(self.BUILTIN))
        if name in names:
            return name
        starts = [n for n in names if n.startswith(name)]
        if starts:
            return min(starts, key=len)
        contains = [n for n in names if re.search(rf"\b{re.escape(name)}\b", n)]
        if contains:
            return min(contains, key=len)
        close = difflib.get_close_matches(name, names, n=1, cutoff=0.75)
        return close[0] if close else None

    def open(self, raw: str) -> str | None:
        """Return the display name of what was opened, or None."""
        name = re.sub(r"\b(the|app|application|please|for me|on my laptop|my)\b", " ", raw.lower())
        name = re.sub(r"[^\w\s.+-]", " ", name).strip()
        name = re.sub(r"\s+", " ", name)
        if not name:
            return None
        name = self.ALIASES.get(name, name)
        if name in self.SITES and self._match(name) != name:  # "youtube" = the site, not "YouTube Music"
            open_url(self.SITES[name])
            return name.capitalize()
        hit = self._match(name)
        if hit:
            if hit in self.BUILTIN:
                subprocess.Popen(self.BUILTIN[hit], creationflags=NO_WINDOW if hit == "command prompt" else 0)
            elif hit in self.lnk:
                os.startfile(self.lnk[hit])
            else:
                subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{self.uwp[hit]}"])
            return hit.title()
        if name in self.SITES:
            open_url(self.SITES[name])
            return name.capitalize()
        if re.fullmatch(r"[\w-]+(\.[\w-]+)+(/\S*)?", name):
            open_url("https://" + name)
            return name
        return None

    @staticmethod
    def close(raw: str) -> bool:
        name = re.sub(r"[^\w\s]", "", raw.lower()).strip()
        name = Apps.ALIASES.get(name, name).replace("'", "")
        if not name:
            return False
        ps = ("$n='%s'; $p = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and "
              "($_.ProcessName -like \"*$($n -replace ' ','')*\" -or $_.MainWindowTitle -like \"*$n*\") }; "
              "$p | ForEach-Object { [void]$_.CloseMainWindow() }; $p.Count") % name
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                             text=True, timeout=20, creationflags=NO_WINDOW).stdout.strip()
        return out not in ("", "0")


APPS = Apps()

# ----------------------------------------------------------------- brain
SYSTEM = """You are JARVIS, a witty, warm and highly capable AI assistant with a calm British butler manner, \
running on the user's laptop and speaking through their tablet. You talk like a real person: natural, \
friendly, a touch of dry humour, never robotic. Keep every reply SHORT (1-2 sentences) because it is spoken aloud. \
No markdown, no emojis, no lists. Don't call the user sir or madam; use their name if you know it.{name_line}
Current local date and time: {now}.

You remember the conversation from the last 2 hours (earlier messages below), so refer back to it naturally.

You can control the laptop, including multi-step tasks. Reply ONLY with JSON of this shape:
{{"say": "<what you say aloud>", "steps": [{{"action": "<action>", "target": "<text>"}}, ...]}}
Actions (use as many steps as the task needs, in order; use an empty list if nothing needs doing):
- open_app: any program on the laptop (Chrome, Spotify, Word, Settings, Calculator...)
- open_website: a specific site or URL. search_web: look something up on Google.
- youtube_video: open YouTube and play the first video for a search (target = what to search).
- youtube_search: open YouTube search results (target = what to search).
- play_music: actually play a song, artist, genre or mood (target = what to search).
- ask_claude / ask_chatgpt: open Claude or ChatGPT in Chrome with the target text typed in as the question.
- type_text: type the target text into whatever window is active. press_enter: press Enter (target empty).
- wait: pause before the next step (target = seconds, e.g. "2").
- media: pause, resume, next, previous, volume_up, volume_down, mute.
- shortcut: desktop, new_tab, close_tab, next_tab, reopen_tab, back, refresh, fullscreen, switch_window, minimize, \
maximize, close_window, screenshot, lock.
- close_app: close a program.
Rules: type_text must contain EXACTLY the words the user asked you to write, nothing else. Put a wait of 2 after open_app \
before typing. "say" is only what you speak; it never goes into type_text.
Examples:
"open notepad and write hello from jarvis" -> {{"say": "Done.", "steps": [{{"action": "open_app", "target": "notepad"}}, \
{{"action": "wait", "target": "2"}}, {{"action": "type_text", "target": "hello from jarvis"}}]}}
"search lofi on youtube and play the first video" -> {{"say": "Playing it.", "steps": [{{"action": "youtube_video", "target": "lofi"}}]}}
"ask claude to plan my day" -> {{"say": "Asking Claude.", "steps": [{{"action": "ask_claude", "target": "plan my day"}}]}}
Never claim you did something unless a step does it.
Only add steps when the user clearly asked you to DO something and named it. If the words are unclear, garbled, \
or just chat, use no steps and ask a short question instead. Never guess an app, website or shortcut."""

MEMORY_FILE = HERE / "memory.jsonl"
MEMORY_HOURS = 2          # short memory: keeps the free AI fast and inside its limits


class Brain:
    def __init__(self):
        self.model = CFG.get("ollama_model", "llama3.1:8b")

    # ---- memory: every exchange is saved with a timestamp; the last 12 hours are fed back to the AI
    def remember(self, user: str, said: str):
        try:
            with MEMORY_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.time(), "user": user, "jarvis": said}, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def recent(self, limit: int = 6) -> list[dict]:
        cutoff, out = time.time() - MEMORY_HOURS * 3600, []
        try:
            lines = MEMORY_FILE.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        kept = []
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("t", 0) >= cutoff:
                kept.append(e)
        if len(kept) < len(lines):  # forget anything older than 2 hours
            MEMORY_FILE.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept), encoding="utf-8")
        for e in kept[-limit:]:
            when = dt.datetime.fromtimestamp(e["t"]).strftime("%I:%M %p").lstrip("0")
            out += [{"role": "user", "content": f"[{when}] {e['user'][:300]}"}, {"role": "assistant", "content": e["jarvis"][:300]}]
        return out

    async def think(self, text: str) -> tuple[str, list]:
        name = CFG.get("user_name", "").strip()
        sys_prompt = SYSTEM.format(
            now=dt.datetime.now().strftime("%A %d %B %Y, %I:%M %p"),
            name_line=f" The user's name is {name}." if name else "")
        history = await asyncio.to_thread(self.recent)
        try:
            if CLOUD and os.environ.get("JARVIS_BRAIN", "groq") == "groq":
                try:
                    raw = await self._groq(sys_prompt, history, text)   # free brain (Groq)
                except Exception as e:                                 # too busy / too long: try once more, no memory
                    log.info("Brain retry without memory: %s", e)
                    await asyncio.sleep(1)
                    raw = await self._groq(sys_prompt, [], text)
            elif CLOUD:
                raw = await self._claude(sys_prompt, history, text)
            else:
                msgs = [{"role": "system", "content": sys_prompt}] + history + [{"role": "user", "content": text}]
                async with aiohttp.ClientSession() as s:
                    async with s.post("http://127.0.0.1:11434/api/chat", timeout=aiohttp.ClientTimeout(total=90),
                                      json={"model": self.model, "messages": msgs, "stream": False,
                                            "format": "json", "keep_alive": "30m",
                                            "options": {"temperature": 0.7}}) as r:
                        data = await r.json()
                raw = data["message"]["content"]
            m = re.search(r"\{.*\}", raw, re.S)   # the reply is JSON (sometimes wrapped in a code fence)
            obj = json.loads(m.group(0) if m else raw)
            say = str(obj.get("say", "")).strip() or "Done."
            steps = obj.get("steps") or []
            if not steps and obj.get("action") not in (None, "", "none"):
                steps = [{"action": obj.get("action"), "target": obj.get("target", "")}]
            steps = [{"action": str(s.get("action", "")).strip().lower(), "target": str(s.get("target", "") or "").strip()}
                     for s in steps if isinstance(s, dict)][:8]
        except Exception as e:
            log.info("Brain error: %s", e)
            return ("My thinking engine isn't responding just now." if CLOUD
                    else "My thinking engine isn't responding just now. Is Ollama running?"), []
        return say, steps

    async def _groq(self, system: str, history: list[dict], text: str) -> str:
        """Free cloud brain: Groq (same GROQ_API_KEY as speech)."""
        msgs = [{"role": "system", "content": system}] + \
               [m for m in history if m["role"] in ("user", "assistant")] + [{"role": "user", "content": text}]
        hdr = {"Authorization": "Bearer " + os.environ.get("GROQ_API_KEY", "")}
        async with aiohttp.ClientSession(headers=hdr) as s:
            if not getattr(self, "_groq_model", None):
                self._groq_model = os.environ.get("GROQ_CHAT_MODEL") or await self._pick_groq_model(s)
                log.info("Brain: Groq model %s", self._groq_model)
            async with s.post("https://api.groq.com/openai/v1/chat/completions",
                              json={"model": self._groq_model, "messages": msgs, "temperature": 0.6,
                                    "max_tokens": 600, "response_format": {"type": "json_object"}},
                              timeout=aiohttp.ClientTimeout(total=30)) as r:
                data = await r.json()
                if r.status != 200:
                    self._groq_model = None          # model gone? pick again next time
                    raise RuntimeError(f"Groq brain error {r.status}: {str(data)[:200]}")
        return data["choices"][0]["message"]["content"]

    @staticmethod
    async def _pick_groq_model(s) -> str:
        """Choose the best chat model Groq offers right now (model names change over time)."""
        async with s.get("https://api.groq.com/openai/v1/models", timeout=aiohttp.ClientTimeout(total=15)) as r:
            ids = [m["id"] for m in (await r.json()).get("data", []) if m.get("active", True)]
        ids = [i for i in ids if not re.search(r"whisper|guard|tts|playai|distil|orpheus|prompt", i, re.I)]
        for pref in ("gpt-oss-120b", "llama-4-maverick", "70b", "llama-4", "qwen", "kimi", "gpt-oss", "llama"):
            hit = [i for i in ids if pref in i.lower()]
            if hit:
                return sorted(hit)[-1]
        if not ids:
            raise RuntimeError("Groq offered no chat models")
        return ids[0]

    async def _claude(self, system: str, history: list[dict], text: str) -> str:
        """Cloud brain: Claude via the official Anthropic SDK (key from the ANTHROPIC_API_KEY secret)."""
        import anthropic
        if not hasattr(self, "_client"):
            self._client = anthropic.AsyncAnthropic()
        msgs = [m for m in history if m["role"] in ("user", "assistant")] + [{"role": "user", "content": text}]
        try:
            resp = await self._client.beta.messages.create(
                model=os.environ.get("JARVIS_MODEL", "claude-opus-5-5"),
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                    # if Claude declines, the API retries on a suitable model
                output_config={"effort": "low"},        # spoken one-liners: fast and cheap
                system=system,
                messages=msgs,
            )
        except anthropic.AuthenticationError:
            raise RuntimeError("Claude API key is missing or wrong (Space secret ANTHROPIC_API_KEY)")
        except anthropic.RateLimitError:
            raise RuntimeError("Claude is rate-limited right now")
        except anthropic.APIConnectionError:
            raise RuntimeError("can't reach Claude")
        if resp.stop_reason == "refusal":
            return '{"say": "Sorry, I can\'t help with that one.", "steps": []}'
        return "".join(b.text for b in resp.content if b.type == "text")


BRAIN = Brain()


# ----------------------------------------------------------------- music on the laptop
MEDIA_KEYS = {"playpause": 0xB3, "next": 0xB0, "previous": 0xB1,
              "volume_up": 0xAF, "volume_down": 0xAE, "mute": 0xAD}
MUSIC = {"playing": False}


def media_key(name: str, times: int = 1):
    """Press a keyboard media key, so it controls whatever is playing (YouTube in the browser, Spotify...)."""
    import ctypes
    vk = MEDIA_KEYS[name]
    for _ in range(times):
        ctypes.windll.user32.keybd_event(vk, 0, 1, 0)      # key down (extended key)
        ctypes.windll.user32.keybd_event(vk, 0, 1 | 2, 0)  # key up
        time.sleep(0.03)


# ----------------------------------------------------------------- YouTube Music (browse + play from the tablet)
_YTM = None
_HOME_CACHE: dict = {"t": 0.0, "sections": []}


def _ytm():
    global _YTM
    if _YTM is None:
        from ytmusicapi import YTMusic
        _YTM = YTMusic(language="en", location=CFG.get("music_region", "IN"))
    return _YTM


def _thumb(item) -> str:
    th = sorted(item.get("thumbnails") or [], key=lambda t: t.get("width", 0))
    good = [t for t in th if t.get("width", 0) >= 120]
    return (good[0] if good else th[-1])["url"] if th else ""


def _ytm_item(it) -> dict | None:
    artists = ", ".join(a["name"] for a in (it.get("artists") or []) if a.get("name"))
    if it.get("videoId"):
        return {"kind": "song", "id": it["videoId"], "title": it.get("title", ""), "thumb": _thumb(it),
                "sub": " · ".join(x for x in (artists, it.get("duration") or "") if x)}
    if it.get("playlistId"):
        return {"kind": "list", "id": it["playlistId"], "title": it.get("title", ""), "thumb": _thumb(it),
                "sub": it.get("description") or artists or "Playlist"}
    return None


def music_home() -> list:
    if time.time() - _HOME_CACHE["t"] < 900 and _HOME_CACHE["sections"]:
        return _HOME_CACHE["sections"]
    out = []
    for sec in _ytm().get_home(limit=6)[:6]:
        items = [x for x in (_ytm_item(c) for c in sec.get("contents", [])[:14]) if x]
        if items:
            out.append({"title": sec.get("title", ""), "items": items})
    _HOME_CACHE.update(t=time.time(), sections=out)
    return out


def music_search(q: str) -> list:
    songs = [x for x in (_ytm_item(s) for s in _ytm().search(q, filter="songs", limit=20)) if x]
    lists = [x for x in (_ytm_item(s) for s in _ytm().search(q, filter="community_playlists", limit=8)) if x]
    return [s for s in ({"title": "Songs", "items": songs}, {"title": "Playlists", "items": lists}) if s["items"]]


YTM_STARTED: dict = {"t": 0.0}


async def play_liked(shuffle: bool = False):
    """Your Liked songs (YouTube Music playlist "LM") in your own signed-in Chrome."""
    await asyncio.to_thread(media_ctl, "pause_all")
    await asyncio.to_thread(open_url, "https://music.youtube.com/watch?list=LM")
    YTM_STARTED["t"] = time.time()


async def play_ytm(kind: str, item_id: str):
    """Play on YouTube Music in your own Chrome (your account), followed by a radio of similar songs."""
    await asyncio.to_thread(media_ctl, "pause_all")      # stop the old song first…
    await asyncio.sleep(0.6)
    await asyncio.to_thread(media_ctl, "pause_all")      # …and once more, in case Chrome switched tabs
    if kind == "list":
        url = f"https://music.youtube.com/watch?list={urllib.parse.quote(item_id)}"
    else:
        url = f"https://music.youtube.com/watch?v={urllib.parse.quote(item_id)}&list=RDAMVM{urllib.parse.quote(item_id)}"
    await asyncio.to_thread(open_url, url)
    YTM_STARTED["t"] = time.time()  # the music card shows for music started from YouTube Music


async def play_music(query: str, shuffle: bool = False) -> bool:
    """Play a song on YouTube Music (falls back to YouTube), followed by a mix of similar songs."""
    try:
        songs = await asyncio.to_thread(lambda: _ytm().search(query, filter="songs", limit=10))
        ids = [s["videoId"] for s in songs if s.get("videoId")]
        if ids:
            import random
            await play_ytm("song", random.choice(ids[:6]) if shuffle else ids[0])
            return True
    except Exception as e:
        log.info("YouTube Music search failed (%s), using YouTube", e)
    try:
        async with aiohttp.ClientSession(headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/130.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}) as s:
            async with s.get("https://www.youtube.com/results", params={"search_query": query},
                             timeout=aiohttp.ClientTimeout(total=10)) as r:
                html = await r.text()
        ids = list(dict.fromkeys(re.findall(r'"videoId":"([\w-]{11})"', html)))
    except Exception as e:
        log.info("YouTube search failed: %s", e)
        ids = []
    # Pause whatever is really playing first (checked with Windows, never a blind toggle),
    # then the new song opens in a new Chrome tab. An old paused song is never touched again.
    await asyncio.to_thread(media_ctl, "pause_all")
    if ids:
        import random
        vid = random.choice(ids[:8]) if shuffle else ids[0]  # "play some music" picks something different each time
        await asyncio.to_thread(open_url, f"https://www.youtube.com/watch?v={vid}&list=RD{vid}")
    else:
        await asyncio.to_thread(open_url, "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query))
    return bool(ids)


def chrome_exe() -> str | None:
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")):
        if os.path.exists(p):
            return p
    return None


def open_url(url: str):
    """Websites (YouTube included) always open as a tab in your normal Chrome."""
    exe = chrome_exe()
    if exe:
        subprocess.Popen([exe, url])
    else:
        webbrowser.open(url)


def media_ctl(action: str) -> str:
    """pause_all / play / next / previous / status through Windows' real media sessions."""
    try:
        return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                               str(HERE / "media.ps1"), action], capture_output=True, text=True,
                              timeout=15, creationflags=NO_WINDOW).stdout.strip()
    except Exception as e:
        log.info("Media control failed: %s", e)
        return ""


def media(cmd: str) -> str:
    cmd = cmd.lower().replace(" ", "_")
    if cmd in ("pause", "stop"):
        media_ctl("pause_all")
        return "Paused."
    if cmd == "toggle":
        return "Paused." if media_ctl("toggle") == "paused" else "Playing."
    if cmd in ("resume", "play", "continue"):
        media_ctl("play")
        return "Resuming."
    if cmd in ("next", "skip"):
        media_ctl("next")
        return "Next one."
    if cmd in ("previous", "back"):
        media_ctl("previous")
        return "Going back."
    if cmd == "volume_up":
        media_key("volume_up", 5)
        return "Louder."
    if cmd == "volume_down":
        media_key("volume_down", 5)
        return "Quieter."
    if cmd in ("mute", "unmute"):
        media_key("mute")
        return "Done."
    return "I'm not sure how to do that with the music."


GENERIC_MUSIC = (r"(some |a |my |any |the |new |good |another |different |other )*"
                 r"(music|songs?|tunes|something( else)?|anything|track|one)( for me| please| now)?")

# ----------------------------------------------------------------- desktop & browser shortcuts
VK = {"win": 0x5B, "ctrl": 0x11, "alt": 0x12, "shift": 0x10, "tab": 0x09, "left": 0x25, "up": 0x26,
      "down": 0x28, "f5": 0x74, "f11": 0x7A, "esc": 0x1B, "space": 0x20,
      **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz"}}
SHORTCUTS = {  # name: (keys, what Jarvis says)
    "desktop": (["win", "d"], "Here's your desktop."),
    "new_tab": (["ctrl", "t"], "New tab open."),
    "close_tab": (["ctrl", "w"], "Tab closed."),
    "next_tab": (["ctrl", "tab"], "Next tab."),
    "reopen_tab": (["ctrl", "shift", "t"], "Tab restored."),
    "back": (["alt", "left"], "Going back."),
    "refresh": (["f5"], "Refreshed."),
    "fullscreen": (["f11"], "Full screen toggled."),
    "switch_window": (["alt", "tab"], "Switched window."),
    "minimize": (["win", "down"], "Minimised."),
    "maximize": (["win", "up"], "Maximised."),
    "close_window": (["alt", "f4"], "Window closed."),
    "screenshot": (["win", "shift", "s"], "Select the area to capture."),
    "lock": (["win", "l"], "Locking your laptop."),
}
VK["f4"] = 0x73
SHORTCUT_PHRASES = [
    (r"(go to |show )?(the )?(home ?screen|desktop)|show (me )?(my )?desktop|minimi[sz]e (everything|all)", "desktop"),
    (r"(open |new )(a )?new tab|new tab", "new_tab"),
    (r"close (this |the )?tab", "close_tab"),
    (r"(next|switch) tab", "next_tab"),
    (r"(re ?open|restore) (the )?(last |closed )?tab", "reopen_tab"),
    (r"go back( a page)?|back page|previous page", "back"),
    (r"refresh|reload( the page)?|refresh (the )?page", "refresh"),
    (r"(go |make it |toggle )?full ?screen|exit full ?screen", "fullscreen"),
    (r"switch (the )?(window|app)|alt tab", "switch_window"),
    (r"minimi[sz]e( this| the window| it)?", "minimize"),
    (r"maximi[sz]e( this| the window| it)?", "maximize"),
    (r"close (this |the )?(window|app)", "close_window"),
    (r"take a screenshot|screenshot", "screenshot"),
    (r"lock (my |the )?(laptop|computer|pc|screen)", "lock"),
]


def press(keys: list[str]):
    import ctypes
    kb = ctypes.windll.user32.keybd_event
    for k in keys:
        kb(VK[k], 0, 0, 0)
    for k in reversed(keys):
        kb(VK[k], 0, 2, 0)


def shortcut_command(t: str):
    for pat, name in SHORTCUT_PHRASES:
        if re.fullmatch(pat, t):
            return name
    return None


def music_command(t: str):
    """Recognise music requests. Returns ("play", query) / ("media", cmd) / None."""
    if re.fullmatch(r"(stop|close|turn off)( the)? (music|song|songs|player|playing)", t):
        return "media", "stop"
    if re.fullmatch(r"(pause|stop)( the)?( music| song| songs| video| playback| it| playing)?", t):
        return "media", "pause"
    if re.fullmatch(r"(resume|continue|unpause)( the)?( music| song| playback| it| playing)?"
                    r"|play( it| that| the (first )?(video|song|result))?", t):
        return "media", "resume"
    if re.fullmatch(r"(next|skip)( song| track| one| this( song)?| it)?|play the next( song| one)?", t):
        return "media", "next"
    if re.fullmatch(r"(previous|last)( song| track| one)?|go back a (song|track)|play the previous( song| one)?", t):
        return "media", "previous"
    if re.fullmatch(r"(turn (it |the volume )?up|volume up|louder|increase (the )?volume|make it louder)", t):
        return "media", "volume_up"
    if re.fullmatch(r"(turn (it |the volume )?down|volume down|quieter|lower (the )?volume|decrease (the )?volume|make it quieter)", t):
        return "media", "volume_down"
    if re.fullmatch(r"(mute|unmute)( it| the music| the volume)?", t):
        return "media", "mute"
    if re.fullmatch(r"(play )?(my )?(liked|favou?rite|loved) (songs|music|playlist)", t):
        return "liked", ""
    if re.fullmatch(r"change (the )?(song|music)|something else", t):
        return "play_any", CFG.get("default_music", "top hit songs mix")
    m = re.fullmatch(r"(?:can you |could you |please )?(?:play|put on)\s+(.+?)(?:\s+on youtube)?(?:\s+please)?", t)
    if m:
        q = m.group(1)
        if re.fullmatch(GENERIC_MUSIC, q):
            return "play_any", CFG.get("default_music", "top hit songs mix")
        return "play", q
    return None


def do_action(action: str, target: str) -> str | None:
    """Run an action on the laptop. Returns a replacement sentence if it failed."""
    if action == "open_app" and target:
        return None if APPS.open(target) else f"I couldn't find an app called {target} on your laptop."
    if action == "close_app" and target:
        return None if APPS.close(target) else f"{target} doesn't seem to be open."
    if action == "open_website" and target:
        url = target if target.startswith("http") else "https://" + target.replace(" ", "")
        open_url(url)
    elif action == "search_web" and target:
        open_url("https://www.google.com/search?q=" + urllib.parse.quote(target))
    elif action == "play_youtube" and target:
        open_url("https://www.youtube.com/results?search_query=" + urllib.parse.quote(target))
    return None


# ----------------------------------------------------------------- multi-step tasks
LAST_YT: dict = {"q": "", "ids": [], "t": 0.0}


async def yt_ids(query: str) -> list[str]:
    try:
        async with aiohttp.ClientSession(headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/130.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}) as s:
            async with s.get("https://www.youtube.com/results", params={"search_query": query},
                             timeout=aiohttp.ClientTimeout(total=10)) as r:
                html = await r.text()
        ids = list(dict.fromkeys(re.findall(r'"videoId":"([\w-]{11})"', html)))
    except Exception as e:
        log.info("YouTube search failed: %s", e)
        ids = []
    LAST_YT.update(q=query, ids=ids, t=time.time())
    return ids


async def youtube_video(query: str, index: int = 0) -> bool:
    """Open YouTube in Chrome and play the first (or nth) video for the search."""
    ids = LAST_YT["ids"] if (not query and time.time() - LAST_YT["t"] < 1800) else await yt_ids(query)
    if len(ids) <= index:
        return False
    await asyncio.to_thread(media_ctl, "pause_all")
    await asyncio.to_thread(open_url, f"https://www.youtube.com/watch?v={ids[index]}")
    return True


def type_text(text: str):
    """Type into whatever window is active (SendKeys, with its special characters escaped)."""
    esc = re.sub(r"([+^%~(){}\[\]])", r"{\1}", text).replace("'", "''")
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    f"[System.Windows.Forms.SendKeys]::SendWait('{esc}')"], timeout=30, creationflags=NO_WINDOW)


def press_enter():
    subprocess.run(["powershell", "-NoProfile", "-Command", "Add-Type -AssemblyName System.Windows.Forms; "
                    "[System.Windows.Forms.SendKeys]::SendWait('~')"], timeout=15, creationflags=NO_WINDOW)


def ai_chat_url(service: str, prompt: str) -> str:
    q = urllib.parse.quote(prompt)
    return f"https://chatgpt.com/?q={q}" if service == "chatgpt" else f"https://claude.ai/new?q={q}"


async def run_steps(steps: list) -> str | None:
    """Run the AI's plan step by step. Returns a sentence if something failed."""
    for st in steps:
        a, tg = st["action"], st["target"]
        log.info("Step: %s %s", a, tg)
        if a == "wait":
            await asyncio.sleep(min(float(re.sub(r"[^\d.]", "", tg) or 1), 8))
        elif a == "youtube_video":
            if not await youtube_video(tg):
                return f"I couldn't find a video for {tg}."
            await asyncio.sleep(1.5)
        elif a == "youtube_search":
            await yt_ids(tg)
            await asyncio.to_thread(open_url, "https://www.youtube.com/results?search_query=" + urllib.parse.quote(tg))
        elif a in ("play_music", "play_youtube"):
            await play_music(tg)
        elif a in ("ask_claude", "ask_chatgpt"):
            await asyncio.to_thread(open_url, ai_chat_url(a[4:], tg))
            await asyncio.sleep(2)
        elif a == "type_text":
            await asyncio.sleep(0.4)
            await asyncio.to_thread(type_text, tg)
        elif a == "press_enter":
            await asyncio.to_thread(press_enter)
        elif a == "media":
            await asyncio.to_thread(media, tg)
        elif a == "shortcut" and tg in SHORTCUTS:
            await asyncio.to_thread(press, SHORTCUTS[tg][0])
        elif a in ("open_app", "close_app", "open_website", "search_web"):
            failed = await asyncio.to_thread(do_action, a, tg)
            if failed:
                return failed
            if a == "open_app":
                await asyncio.sleep(1.5)  # give the app a moment before typing into it
    return None


DO_WORDS = r"\b(open|launch|start|run|play|put on|watch|show|go to|visit|search|look up|find|ask|type|write|press|close|quit|" \
           r"exit|minimi[sz]e|maximi[sz]e|switch|pause|stop|resume|next|skip|previous|mute|volume|louder|quieter|" \
           r"lock|refresh|reload|screenshot|send|message|tab|desktop|full ?screen|take me|bring up|pull up|load)\b"


def grounded(step: dict, said: str) -> bool:
    """Only act when you actually asked for it: the brain must not open apps on a misheard or chatty sentence."""
    low = said.lower()
    if not re.search(DO_WORDS, low):
        return False                                  # no request to do anything at all -> just talk
    a, tg = step["action"], step["target"].lower()
    if a in ("wait", "press_enter", "media", "type_text"):
        return True
    if a == "shortcut":
        key = tg.replace("_", " ")
        return any(w in low for w in key.split()) or (tg == "desktop" and "home screen" in low)
    words = [w for w in re.findall(r"[a-z0-9]+", tg) if len(w) > 2 and w not in ("www", "com", "https", "http", "the", "and")]
    if not words:
        return True
    said_words = re.findall(r"[a-z0-9]+", low)
    for w in words:                                   # the thing it wants to open must be something you said
        if w in low or difflib.get_close_matches(w, said_words, n=1, cutoff=0.8):
            return True
    return a in ("play_music", "youtube_video", "youtube_search", "ask_claude", "ask_chatgpt", "search_web") and \
        re.search(r"\b(play|watch|search|look up|find|ask)\b", low) is not None


async def handle_command(text: str) -> str:
    try:
        reply = await _handle(text)
    except LaptopOffline:
        reply = OFFLINE_REPLY
    BRAIN.remember(text, reply)  # everything goes into the 12-hour memory
    return reply


async def _handle(text: str) -> str:
    """Fast paths for common commands, everything else goes to the brain."""
    t = text.lower().strip(" .!?,")
    t = re.sub(r"^(can you |could you |please |now )+", "", t)
    raw = re.sub(r"^\W*(can you |could you |please |now )+", "", text.strip(" .!?,"), flags=re.I)

    # "open YouTube and play X" / "play X on YouTube" / "watch X on YouTube" -> first video plays
    m = re.fullmatch(r"(?:open youtube and |go to youtube and |on youtube )?(?:play|watch|put on)\s+(.+?)\s+on youtube"
                     r"|open youtube and (?:play|watch|search(?: for)?|find)\s+(?:the first video (?:of|for)\s+)?(.+)", t)
    if m:
        q = (m.group(1) or m.group(2)).strip()
        return f"Playing {q} on YouTube." if await youtube_video(q) else f"I couldn't find {q} on YouTube."
    m = re.fullmatch(r"(?:open youtube and )?(?:search|look up|find)(?: for)?\s+(.+?)(?:\s+on youtube)?\s+and\s+"
                     r"(?:play|open|watch)\s+(?:the\s+)?(?:first|1st|top)\s+(?:video|one|result)", t)
    if m:
        q = m.group(1).strip()
        return f"Playing the first video for {q}." if await youtube_video(q) else f"I couldn't find {q} on YouTube."
    m = re.fullmatch(r"(?:search|look up|find)\s+(.+?)\s+on youtube|youtube search\s+(.+)", t)
    if m:
        q = (m.group(1) or m.group(2)).strip()
        await yt_ids(q)
        await asyncio.to_thread(open_url, "https://www.youtube.com/results?search_query=" + urllib.parse.quote(q))
        return f"Here are the YouTube results for {q}. Say play the first video when you're ready."
    m = re.fullmatch(r"(?:play|open|watch) the (first|second|third|1st|2nd|3rd) (?:video|one|result)", t)
    if m and time.time() - LAST_YT["t"] < 1800 and LAST_YT["ids"]:
        idx = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2}[m.group(1)]
        return "Playing it." if await youtube_video("", idx) else "I couldn't find that video."

    # "open Claude and type/ask X", "ask ChatGPT X"
    m = re.fullmatch(r"(?:open |go to )?(claude|chat ?gpt)(?: and)?\s*(?:type|ask|write|say|tell it|search)?\s*[:,]?\s*(.*)"
                     r"|ask (claude|chat ?gpt)\s*[:,]?\s*(.+)", raw, flags=re.I)
    if m and (m.group(2) or m.group(4)):
        service = (m.group(1) or m.group(3)).lower().replace(" ", "")
        prompt = (m.group(2) or m.group(4)).strip()
        name = 'ChatGPT' if service == 'chatgpt' else 'Claude'
        if re.fullmatch(r"(for me|please|now|for me please|up|it|on (my )?laptop|on chrome|in chrome)?[.!?]*", prompt, flags=re.I):
            await asyncio.to_thread(open_url, "https://chatgpt.com/" if service == "chatgpt" else "https://claude.ai/new")
            return f"Opening {name}."                # "open ChatGPT for me" just opens it
        await asyncio.to_thread(open_url, ai_chat_url(service, prompt))
        return f"Asking {name}: {prompt}"

    # "type X" (into the active window), "press enter"
    m = re.fullmatch(r"type\s+(.+?)(\s+and (?:press enter|send it|hit enter))?", raw, flags=re.I)
    if m:
        await asyncio.to_thread(type_text, m.group(1))
        if m.group(2):
            await asyncio.to_thread(press_enter)
        return "Typed."
    if re.fullmatch(r"(press|hit) enter|send it|send", t):
        await asyncio.to_thread(press_enter)
        return "Sent."

    t = re.sub(r"^(can you |could you |please |now )+", "", t)
    sc = shortcut_command(t)  # before open/close, so "close this tab" isn't treated as an app name
    if sc:
        keys, said = SHORTCUTS[sc]
        await asyncio.to_thread(press, keys)
        return said
    m = re.match(r"^(?:can you |could you |please )?(open|launch|start|run)\s+(?:up\s+)?(.+)$", t)
    if m:
        what = re.sub(r"\s+(please|for me|now)$", "", m.group(2))
        opened = await asyncio.to_thread(APPS.open, what)
        if opened:
            return f"Opening {opened}."
    m = re.match(r"^(close|quit|exit|kill)\s+(.+)$", t)
    if m:
        ok = await asyncio.to_thread(APPS.close, m.group(2))
        return f"Closing {m.group(2)}." if ok else f"{m.group(2).capitalize()} doesn't seem to be open."
    if re.fullmatch(r"(what('s| is) the )?time( is it)?( now)?|what time is it( now)?", t):
        return "It's " + dt.datetime.now().strftime("%I:%M %p").lstrip("0") + "."
    mc = music_command(t)
    if mc:
        kind, arg = mc
        if kind == "media":
            return await asyncio.to_thread(media, arg)
        if kind == "liked":
            await play_liked()
            return "Playing your liked songs."
        if kind == "play_any":
            return "Here's some music." if await play_music(arg, shuffle=True) else "I've opened YouTube for you."
        return f"Playing {arg}." if await play_music(arg) else f"I've opened YouTube results for {arg}."
    say, steps = await BRAIN.think(text)
    steps = [s for s in steps if s["action"] not in ("", "none")]
    kept = [s for s in steps if grounded(s, text)]
    if len(kept) < len(steps):
        log.info("(dropped actions you didn't ask for: %s)", [s for s in steps if s not in kept])
        if not kept:
            return "Sorry, I didn't quite get that. What should I do?" if steps else say
    steps = kept
    if not steps and re.search(r"\b(opening|opened|displaying|closing|closed|switching|showing|typing|typed)\b", say.lower()):
        return "I can't do that one yet, sorry."  # never pretend an action happened
    failed = await run_steps(steps)
    return failed or say


# ----------------------------------------------------------------- voice
_VOICE_CACHE: dict[str, str] = {}


async def speak_audio(text: str) -> str | None:
    """Return base64 mp3 of a natural voice, or None so the tablet uses its own voice."""
    if not CFG.get("use_online_voice", True):
        return None
    if text in _VOICE_CACHE:  # short replies like "Yes?" play instantly the second time
        return _VOICE_CACHE[text]
    audio = await _synth(text)
    if audio and len(text) <= 40:
        _VOICE_CACHE[text] = audio
    return audio


async def _synth(text: str) -> str | None:
    try:
        import edge_tts
        buf = bytearray()
        async for chunk in edge_tts.Communicate(text, CFG.get("voice", "en-GB-RyanNeural"), rate="+5%").stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]
        return base64.b64encode(bytes(buf)).decode() if buf else None
    except Exception as e:
        log.info("Online voice unavailable (%s); tablet voice will be used", e)
        return None


# ----------------------------------------------------------------- tablet session
class Session:
    FRAME = 480  # 30 ms at 16 kHz

    def __init__(self, ws):
        self.ws = ws
        self.buf = bytearray()
        self.speech = bytearray()
        self.in_speech = False
        self.silence = 0
        self.voiced = 0
        self.noise = 300.0
        self.preroll: list[bytes] = []
        self.speaking = False
        self.speak_started = 0.0
        self.utt_start = 0.0
        self.partial_busy = False
        self.partial_at = 0
        self.busy = False
        self.awake_until = 0.0
        # Sentences wait in a queue, so nothing you say is lost while Jarvis works on the previous one.
        self.queue: asyncio.Queue = asyncio.Queue()
        self.worker = asyncio.create_task(self._work())

    async def _work(self):
        while True:
            utt, started = await self.queue.get()
            await self.process(utt, started)

    def close(self):
        self.worker.cancel()

    async def send(self, **msg):
        if not self.ws.closed:
            await self.ws.send_json(msg)

    async def say(self, text: str):
        log.info("JARVIS: %s", text)
        self.speaking, self.speak_started = True, time.time()
        await self.send(type="state", value="speaking")
        await self.send(type="reply", text=text, audio=await speak_audio(text))

    def feed(self, data: bytes):
        if self.speaking:
            if time.time() - self.speak_started < 30:  # ignore Jarvis hearing its own voice
                return
            log.info("(speaking flag stuck, resetting)")  # the tablet never said playback ended
            self.speaking = False
        self.buf += data
        while len(self.buf) >= self.FRAME * 2:
            frame = bytes(self.buf[: self.FRAME * 2])
            del self.buf[: self.FRAME * 2]
            rms = float(np.sqrt(np.mean(np.frombuffer(frame, np.int16).astype(np.float32) ** 2)))
            thr = max(self.noise * 2.3, 220.0)  # sensitive enough for the Fire's quiet microphone
            if not self.in_speech:
                self.noise = 0.95 * self.noise + 0.05 * rms if rms < thr else self.noise
                self.preroll = (self.preroll + [frame])[-14:]
                self.voiced = self.voiced + 1 if rms > thr else 0
                if self.voiced >= 2:
                    self.in_speech, self.silence = True, 0
                    self.speech = bytearray(b"".join(self.preroll))
                    self.utt_start = time.time() - len(self.preroll) * 0.03
            else:
                self.speech += frame
                self.silence = self.silence + 1 if rms < thr * 0.75 else 0
                if ON_GPU and not self.partial_busy and len(self.speech) - self.partial_at > 32000 * 0.9:
                    self.partial_at = len(self.speech)
                    asyncio.create_task(self._partial(bytes(self.speech), self.utt_start))
                if self.silence > 27 or len(self.speech) > 16000 * 2 * 15:  # ~800 ms pause or 15 s
                    utt, self.speech, self.in_speech, self.voiced, self.preroll = bytes(self.speech), bytearray(), False, 0, []
                    self.partial_at = 0
                    if len(utt) > 16000 * 2 * 0.35:
                        self.queue.put_nowait((utt, self.utt_start))

    async def _partial(self, audio: bytes, started: float):
        """Live words while you're still talking (GPU only) — shown under the mic, only when you're talking to Jarvis."""
        self.partial_busy = True
        try:
            text = await asyncio.to_thread(transcribe, audio, True)
            if text and (WAKE_RE().match(text.lower()) or started < self.awake_until):
                m = WAKE_RE().match(text.lower())
                shown = text[m.start(3):].strip(" ,.") if m else text
                await self.send(type="partial", text=shown, wake=bool(m))
        except Exception:
            pass
        finally:
            self.partial_busy = False

    async def _standby_after(self, until: float):
        """After a bare "Jarvis": if you don't start speaking within the window, go back to standby quietly."""
        await asyncio.sleep(max(0.0, until - time.time()) + 0.3)
        if time.time() >= self.awake_until and not self.in_speech and not self.busy and self.queue.empty():
            await self.send(type="state", value="listening")

    async def process(self, utt: bytes, started: float = 0.0):
        self.busy = True
        try:
            await self.send(type="state", value="hearing")
            t0 = time.time()
            text = await groq_transcribe(utt) if CLOUD else await asyncio.to_thread(transcribe, utt)
            secs = len(utt) / 32000
            if not text:
                log.info("(heard %.1fs of sound, no words)", secs)
                return
            log.info("(heard %.1fs -> %r in %.1fs)", secs, text, time.time() - t0)
            low = text.lower()
            awake = (started or time.time()) < self.awake_until  # you started talking inside the window
            m = WAKE_RE().match(low)
            if not m and not awake:
                log.info("(ignored, not addressed to Jarvis) %s", text)
                return
            if not m and awake and (len(re.findall(r"[a-zA-Z']+", text)) < 2 or secs < 0.6):
                log.info("(ignored in follow-up: too short / likely noise) %s", text)   # stops stray noise acting
                return
            # Only sentences that START with the wake word count ("Jarvis, open Chrome"), so TV and chatter are ignored.
            command = m.group(3).strip(" .,!?") if m else text.strip()
            log.info("YOU: %s", text)
            await self.send(type="transcript", text=text)
            if not command:  # just "Jarvis": chime and listen for a couple of seconds, no speech
                self.awake_until = time.time() + float(CFG.get("wake_listen_seconds", 5))
                await self.send(type="state", value="awake")
                asyncio.create_task(self._standby_after(self.awake_until))
                return
            else:
                self.awake_until = 0.0
                await self.send(type="state", value="thinking")
                await self.say(await handle_command(command))
        except Exception:
            log.exception("Error handling speech")
        finally:
            self.busy = False
            if not self.speaking and self.queue.empty():
                await self.send(type="state", value="listening")

    async def typed(self, text: str):
        self.busy = True
        try:
            await self.send(type="state", value="thinking")
            log.info("YOU (typed): %s", text)
            await self.say(await handle_command(text))
        finally:
            self.busy = False

    def done_speaking(self):
        self.speaking = False
        # conversation mode: after each reply, keep listening without "Jarvis" for a while (default 10 s)
        self.awake_until = time.time() + float(CFG.get("follow_up_seconds", 10))
        self.buf.clear()
        asyncio.ensure_future(self.send(type="state", value="awake"))
        asyncio.ensure_future(self._standby_after(self.awake_until))


# ----------------------------------------------------------------- Stream Deck tiles on the tablet
YT_MUSIC_TILE = {"label": "YouTube Music", "icon": "youtubemusic", "do": "panel:ytmusic"}
MUSIC_TILE = {"label": "Play music", "icon": "music", "do": "music:"}
DEFAULT_DECK = [
    {"label": "YouTube", "icon": "youtube", "do": "url:https://www.youtube.com"},
    YT_MUSIC_TILE,
    {"label": "Chrome", "icon": "chrome", "do": "app:chrome"},
    {"label": "WhatsApp", "icon": "whatsapp", "do": "app:whatsapp"},
    {"label": "Instagram", "icon": "instagram", "do": "url:https://www.instagram.com"},
    {"label": "Reelio", "icon": "reelio", "do": "url:https://www.reelio.agency/"},
    {"label": "Desktop", "icon": "desktop", "do": "shortcut:desktop"},
    MUSIC_TILE,
]
EXTRA_TILES = [
    {"label": "Gmail", "icon": "gmail", "do": "url:https://mail.google.com/mail/u/0/#inbox"},
    {"label": "Drive", "icon": "googledrive", "do": "url:https://drive.google.com/drive/my-drive"},
    {"label": "Outlook", "icon": "outlook", "do": "url:https://outlook.live.com/mail/0/"},
    {"label": "MP3 Convert", "icon": "ytmp3", "do": "url:https://ytmp3.gl/"},
    {"label": "myCamu", "icon": "camu", "do": "url:https://student.camu.in/v2/?id=660d0537891a441e413e9da7"},
]
UI_DEFAULTS = {
    "theme": "dark",            # dark | light | auto (light in the day, dark at night)
    "skin": "editorial",        # whole-interface style: editorial | glass | aurora | sunset | ocean | berry
    "accent": "#ff2a00",
    "clock_color": "",          # empty = same as the text colour
    "clock_style": "dot",       # dot | thin | serif
    "clock_24h": False,
    "brand": "Jarvis", "subtitle": "OS 2",
    "show_greeting": True, "greeting_text": "",
    "show_voice": True, "show_numbers": True, "grain": True,
    "deck_columns": 3,
    "label_time": "Local time", "label_voice": "Voice", "label_deck": "Deck",
    "font": "geist",            # the interface font (Studio)
    "mascot_on": True, "mascot_name": "Bit", "mascot_color": "", "mascot_size": 100,
    "brand_font": "default",    # the "Jarvis / subtitle" lettering (long-press it on the tablet)
}
CLOCK_STYLES = ("dot", "thin", "serif", "bold", "mono", "outline", "pixel", "round", "gradient")
BRAND_FONTS = ("default", "audiowide", "unbounded", "syne", "bricolage", "dela-gothic", "bagel", "rubik-mono", "michroma", "climate-crisis", "tilt-warp", "righteous", "space-grotesk", "instrument")


def tablet_settable(key, value) -> bool:
    """What the tablet itself may change (theme button, long-press pickers)."""
    hexc = isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) is not None
    return ((key == "theme" and value in ("dark", "light", "auto")) or (key == "clock_style" and value in CLOCK_STYLES)
            or (key == "brand_font" and value in BRAND_FONTS) or (key == "accent" and hexc)
            or (key == "mascot_color" and (hexc or value == ""))
            or (key == "skin" and value in SKINS))


SKINS = ("editorial", "glass", "aurora", "sunset", "ocean", "berry")   # whole-interface styles (colour box → Interface)


def save_config():
    (HERE / "config.json").write_text(json.dumps(CFG, indent=2, ensure_ascii=False), encoding="utf-8")
    # Online, the server's disk is wiped on restart: keep a copy of your settings on the laptop (via the helper).
    if CLOUD and "HELPER" in globals() and HELPER.online:
        try:
            asyncio.get_running_loop()
            asyncio.ensure_future(HELPER.call("save_config", cfg={k: CFG[k] for k in SYNC_KEYS if k in CFG}))
        except RuntimeError:
            pass


SYNC_KEYS = ("ui", "deck", "deck_version", "user_name", "wake_word", "voice", "use_online_voice", "awake_seconds",
             "default_music", "wifi_mode", "tablet_display", "wake_listen_seconds", "agency")


CFG["ui"] = {**UI_DEFAULTS, **CFG.get("ui", {})}
if not CFG.get("deck"):  # the deck is edited in Jarvis Studio (http://localhost:8766)
    CFG["deck"] = DEFAULT_DECK
if CFG.get("deck_version", 0) < 3:
    # v3: volume moved to a swipe slider, Screenshot removed, YouTube Music + Play music added (other edits kept)
    deck = [t for t in CFG["deck"] if t.get("do") not in
            ("media:volume_up", "media:volume_down", "shortcut:screenshot")]
    if not any(t.get("icon") == "youtubemusic" for t in deck):
        pos = next((i + 1 for i, t in enumerate(deck) if t.get("icon") == "youtube"), 0)
        deck.insert(pos, dict(YT_MUSIC_TILE))
    if not any(t.get("do", "").startswith("music:") for t in deck):
        deck.append(dict(MUSIC_TILE))
    CFG["deck"] = deck[:16]
    if len(deck) == 8 and CFG["ui"].get("deck_columns") == 3:
        CFG["ui"]["deck_columns"] = 4  # 8 buttons sit neatly as 2 rows of 4
    CFG["deck_version"] = 3
if CFG.get("deck_version", 0) < 4:
    # v4: the YouTube Music button opens the music browser inside Jarvis; quicker follow-up window
    for t in CFG["deck"]:
        if t.get("icon") == "youtubemusic" and t.get("do", "").startswith("url:"):
            t["do"] = "panel:ytmusic"
    if CFG.get("awake_seconds", 10) == 10:
        CFG["awake_seconds"] = 3
    CFG["deck_version"] = 4
def upgrade_deck():
    """v5: a second page of apps (swipe up on the apps): Gmail, Drive, Outlook, MP3 converter, myCamu."""
    if CFG.get("deck_version", 0) < 5:
        have = {t.get("label", "").lower() for t in CFG.get("deck", [])}
        for extra in EXTRA_TILES:
            if extra["label"].lower() not in have and len(CFG["deck"]) < 16:
                CFG["deck"].append(dict(extra))
        CFG["deck_version"] = 5


upgrade_deck()
CFG.setdefault("wifi_mode", True)  # keep working over the same Wi-Fi after unplugging
save_config()


def _panel_of(t: dict) -> str:
    """A YouTube Music button always opens the music library inside Jarvis (even if saved as a link)."""
    do = t.get("do", "")
    if do.startswith("panel:"):
        return do[6:]
    if t.get("icon") == "youtubemusic" or "music.youtube.com" in do:
        return "ytmusic"
    return ""


def ui_payload() -> dict:
    deck = [{"label": t.get("label", ""), "icon": t.get("icon", ""), "panel": _panel_of(t),
             "closable": CLOUD and tile_tab_words(t) is not None and not _panel_of(t)} for t in CFG.get("deck", [])]
    name = str(CFG.get("user_name") or "").strip()
    out = {"ui": CFG["ui"], "deck": deck, "name": "" if name.lower() in ("none", "null") else name}
    if CLOUD:   # the tablet keeps a copy, so a server restart never loses your settings
        out["sync"] = {k: CFG[k] for k in SYNC_KEYS if k in CFG}
    return out


RESTORED = False   # online: have this run's settings come back from the tablet or the laptop yet?


async def restore_settings(saved, source: str) -> bool:
    """Put back your settings after the online server restarted (its disk starts empty)."""
    global RESTORED, WAKE
    if RESTORED or not isinstance(saved, dict) or not saved.get("ui"):
        return False
    for k in SYNC_KEYS:
        if k in saved and saved[k] is not None:
            CFG[k] = saved[k]
    CFG["ui"] = {**UI_DEFAULTS, **(CFG.get("ui") or {})}
    upgrade_deck()                                  # an older saved copy still gets the newer apps
    WAKE = (CFG.get("wake_word") or "jarvis").strip().lower()
    RESTORED = True
    save_config()
    await push_config()
    log.info("Restored your settings from the %s", source)
    return True


async def push_config():
    """Send the current look and deck to every open screen (tablet and Studio preview) instantly."""
    for s in list(SESSIONS) + list(PREVIEWS):
        try:
            await s.send_json({"type": "config", **ui_payload()}) if isinstance(s, web.WebSocketResponse) \
                else await s.send(type="config", **ui_payload())
        except Exception:
            pass


def tile_tab_words(t: dict) -> str | None:
    """Words that identify a button's Chrome tabs by their title (None = this button has no tabs to close)."""
    kind, _, arg = t.get("do", "").partition(":")
    if kind == "app" and arg.lower() in ("chrome", "google chrome", "browser"):
        return ""                                   # the Chrome button: every tab
    if kind == "url" and arg:
        host = urllib.parse.urlparse(arg if "://" in arg else "https://" + arg).hostname or ""
        skip = {"www", "m", "web", "com", "in", "co", "org", "net", "gl", "io", "app", "agency", "live", "student", "drive", "mail", "google", "my"}
        words = {p for p in host.split(".") if p not in skip}
        words |= {w.lower() for w in re.findall(r"[A-Za-z0-9]+", t.get("label", ""))}
        if "mail.google" in host:
            words |= {"gmail", "inbox"}
        if "drive.google" in host:
            words |= {"drive"}
        if "music.youtube" in host:
            words = {"youtube music"}
        return " ".join(w for w in words if len(w) > 2)
    return None


async def tile_tabs(i: int, sess):
    """× on a button: close the Chrome tab it opened; if there are several, let you pick which."""
    deck = CFG.get("deck", [])
    if not 0 <= i < len(deck) or tile_tab_words(deck[i]) is None:
        return
    label, words = deck[i].get("label", ""), tile_tab_words(deck[i])
    try:
        titles = await HELPER.call("chrome_tabs", match=words)
    except LaptopOffline:
        await sess.send(type="toast", text="Start Jarvis Helper on the laptop first"); return
    except Exception as e:
        log.info("Tabs: %s", e); await sess.send(type="toast", text="Couldn't read Chrome's tabs"); return
    titles = [str(x) for x in (titles or []) if x][:30]
    if not titles:
        await sess.send(type="toast", text=f"No {label} tabs open")
    elif len(titles) == 1:
        n = await HELPER.call("close_tabs", titles=titles)
        await sess.send(type="toast", text=f"Closed {titles[0][:40]}" if n else "Couldn't close it")
    else:
        await sess.send(type="tabs_list", label=label, titles=titles)


async def run_tile(i: int, sess=None) -> str:
    try:
        return await _run_tile(i, sess)
    except LaptopOffline:
        return "Start Jarvis Helper on the laptop first"


async def _run_tile(i: int, sess=None) -> str:
    deck = CFG.get("deck", [])
    if not 0 <= i < len(deck):
        return "Unknown button"
    tile = deck[i]
    kind, _, arg = tile.get("do", "").partition(":")
    log.info("Button: %s", tile.get("label"))
    if kind == "url":
        if not arg:
            return f"Add a link for {tile.get('label')} in Jarvis Studio"
        if not re.match(r"^[a-z]+://", arg):
            arg = "https://" + arg
        open_url(arg)
    elif kind == "say":  # the tile runs a Jarvis command, and Jarvis answers out loud
        reply = await handle_command(arg)
        if sess is not None:
            await sess.say(reply)
        return reply
    elif kind == "app":
        if not await asyncio.to_thread(APPS.open, arg):
            return f"{tile.get('label')} isn't installed"
    elif kind == "music":
        await play_music(arg or CFG.get("default_music", "top hit songs mix"), shuffle=True)
    elif kind == "media":
        return await asyncio.to_thread(media, arg)
    elif kind == "shortcut" and arg in SHORTCUTS:
        await asyncio.to_thread(press, SHORTCUTS[arg][0])
    return f"{tile.get('label')} opened" if kind in ("url", "app") else tile.get("label", "Done")


DISPLAY: dict = {}             # real screen size (Fire OS reports a too-tall screen to the browser)
PLUGGED: set[str] = set()      # tablets connected by USB right now
SESSIONS: set["Session"] = set()  # open Jarvis screens
PREVIEWS: set = set()          # live previews open in Jarvis Studio


async def ws_handler(request):
    if request.query.get("k") != TOKEN:
        raise web.HTTPForbidden()
    if not PLUGGED and not CFG.get("wifi_mode", True):  # Wi-Fi mode off: only while plugged in
        raise web.HTTPConflict(text="not plugged in")
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)
    s = Session(ws)
    SESSIONS.add(s)
    log.info("Tablet screen connected (%s)", "USB" if PLUGGED else "Wi-Fi")
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                s.feed(msg.data)
            elif msg.type == web.WSMsgType.TEXT:
                d = json.loads(msg.data)
                if d.get("type") == "hello":
                    if CLOUD:
                        await restore_settings(d.get("cfg"), "tablet")
                    await s.send(type="hello", display=DISPLAY.get("size") or CFG.get("tablet_display"), **ui_payload())
                    if CLOUD:
                        await s.send(type="laptop", online=HELPER.online)
                    await s.send(type="state", value="listening")
                    await s.send(type="volume", value=await volume_get())
                    if MEDIA_NOW:
                        await s.send(type="media", **MEDIA_NOW)
                    await s.send(type="agency", **agency_payload())
                elif d.get("type") in ("music_home", "music_search"):
                    async def _music(d=d, sess=s):
                        try:
                            q = str(d.get("q", "")).strip()[:100]
                            secs = await asyncio.to_thread(music_search if q else music_home, *([q] if q else []))
                            await sess.send(type="music_results", q=q, sections=secs)
                        except Exception as e:
                            log.info("YouTube Music: %s", e)
                            await sess.send(type="music_results", q="", sections=[], error="YouTube Music isn't reachable right now")
                    asyncio.create_task(_music())
                elif d.get("type") == "music_play" and d.get("kind") in ("liked", "liked_shuffle"):
                    log.info("Music pick: Liked songs%s", " (shuffle)" if d["kind"] == "liked_shuffle" else "")
                    asyncio.create_task(play_liked(d["kind"] == "liked_shuffle"))
                elif d.get("type") == "music_play" and d.get("kind") in ("song", "list") and d.get("id"):
                    log.info("Music pick: %s", d.get("title", ""))
                    asyncio.create_task(play_ytm(d["kind"], str(d["id"])[:80]))
                elif d.get("type") == "volume":
                    await volume_set(int(d.get("value", 0)))
                elif d.get("type") == "media_cmd" and d.get("cmd") in ("toggle", "next", "previous"):
                    asyncio.create_task(asyncio.to_thread(media_ctl, d["cmd"]))
                elif d.get("type") == "mic_ok":
                    log.info("Tablet microphone: %s", d.get("info"))
                elif d.get("type") == "done_speaking":
                    s.done_speaking()
                    await s.send(type="state", value="listening")
                elif d.get("type") == "tile":
                    async def _tile(i=int(d.get("i", -1)), sess=s):
                        deck = CFG.get("deck", [])
                        is_say = 0 <= i < len(deck) and deck[i].get("do", "").startswith("say:")
                        msg = await run_tile(i, sess)
                        if not is_say:  # "say" tiles answer out loud instead of a toast
                            await sess.send(type="toast", text=msg)
                    asyncio.create_task(_tile())
                elif d.get("type") == "set_ui" and tablet_settable(d.get("key"), d.get("value")):
                    CFG["ui"][d["key"]] = d["value"]  # theme button / long-press clock styles on the tablet
                    save_config()
                    await push_config()
                elif d.get("type") == "agency_bump" and d.get("field") in ("leads", "messages", "followers", "projects"):
                    a = agency(); f = d["field"]
                    a[f] = max(0, int(a.get(f, 0)) + (1 if int(d.get("delta", 1)) > 0 else -1))
                    a["updated"] = time.time(); CFG["agency"] = a; save_config()
                    await push_agency()
                elif d.get("type") == "deck_order" and isinstance(d.get("order"), list):   # apps rearranged on the tablet
                    deck = CFG.get("deck", [])
                    order = [int(x) for x in d["order"] if isinstance(x, (int, float))]
                    if sorted(order) == list(range(len(deck))):
                        CFG["deck"] = [deck[n] for n in order]
                        save_config()
                        await push_config()
                elif d.get("type") == "tile_close" and CLOUD:
                    asyncio.create_task(tile_tabs(int(d.get("i", -1)), s))
                elif d.get("type") == "tabs_close" and CLOUD and isinstance(d.get("titles"), list):
                    async def _close(titles=[str(x) for x in d["titles"]][:30], sess=s):
                        try:
                            n = await HELPER.call("close_tabs", titles=titles)
                            await sess.send(type="toast", text=f"Closed {n} tab{'s' if n != 1 else ''}")
                        except Exception:
                            await sess.send(type="toast", text="Couldn't close the tabs")
                    asyncio.create_task(_close())
                elif d.get("type") == "keys" and CLOUD:      # typing from the touchpad screen
                    txt, key = str(d.get("text", ""))[:500], str(d.get("key", ""))
                    if txt:
                        asyncio.create_task(HELPER.fire("type_text", text=txt))
                    elif key == "enter":
                        asyncio.create_task(HELPER.fire("press_enter"))
                    elif key in ("backspace", "esc", "tab", "left", "right", "up", "down"):
                        asyncio.create_task(HELPER.fire("key", name=key))
                elif d.get("type") == "pc_watch" and CLOUD:   # the PC stats screen opened / is still open / closed
                    s.pc_until = time.time() + 25 if d.get("on") else 0
                    await HELPER.fire("pc_watch", on=any(getattr(x, "pc_until", 0) > time.time() for x in SESSIONS))
                elif d.get("type") == "speed_test" and CLOUD:
                    async def _speed(sess=s):
                        try:
                            await sess.send(type="speed", mbps=await HELPER.call("speed_test"))
                        except Exception as e:
                            log.info("Speed test: %s", e)
                            await sess.send(type="speed", mbps=None)
                    asyncio.create_task(_speed())
                elif d.get("type") == "mouse" and CLOUD:      # the touchpad screen
                    act = str(d.get("op", ""))
                    if act in ("move", "click", "scroll", "down", "up"):
                        await HELPER.fire("mouse", op=act, dx=float(d.get("dx", 0)), dy=float(d.get("dy", 0)),
                                          button=str(d.get("button", "left")))
                elif d.get("type") == "text" and d.get("text", "").strip():
                    asyncio.create_task(s.typed(d["text"].strip()))
    finally:
        SESSIONS.discard(s)
        s.close()
        log.info("Tablet screen disconnected")
    return ws


async def ping(request):
    """The sleeping tablet screen asks this to know when it may wake up again."""
    if request.query.get("k") != TOKEN:
        raise web.HTTPForbidden()
    ok = bool(PLUGGED) or CFG.get("wifi_mode", True)
    return web.Response(status=200 if ok else 409, text="ok" if ok else "sleep")


# ----------------------------------------------------------------- laptop volume (swipe slider on the tablet)
_AUDIO_POOL = None


def _audio_call(fn):
    """Windows audio (COM) calls run on one dedicated thread."""
    global _AUDIO_POOL
    if _AUDIO_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        import comtypes
        _AUDIO_POOL = ThreadPoolExecutor(1, initializer=comtypes.CoInitialize)
    return asyncio.get_running_loop().run_in_executor(_AUDIO_POOL, fn)


def _endpoint():
    from pycaw.pycaw import AudioUtilities
    return AudioUtilities.GetSpeakers().EndpointVolume


async def volume_get() -> int:
    try:
        return await _audio_call(lambda: round(_endpoint().GetMasterVolumeLevelScalar() * 100))
    except Exception as e:
        log.info("Volume read failed: %s", e)
        return 50


async def volume_set(v: int):
    v = max(0, min(100, v))
    def _set():
        ep = _endpoint()
        ep.SetMasterVolumeLevelScalar(v / 100, None)
        if v > 0 and ep.GetMute():
            ep.SetMute(0, None)
    try:
        await _audio_call(_set)
    except Exception as e:
        log.info("Volume change failed: %s", e)


# ----------------------------------------------------------------- now playing (song title + controls on the tablet)
MEDIA_NOW: dict = {}
_ART_CACHE: dict = {}


async def album_art(title: str, artist: str) -> str:
    """Find the album cover for what's playing (YouTube Music catalogue), cached per song."""
    key = f"{title}|{artist}"
    if key in _ART_CACHE:
        return _ART_CACHE[key]
    url = ""
    try:
        clean = re.sub(r"\(.*?\)|\[.*?\]|\b(official|lyrical|lyrics|video|audio|full song|hd|4k)\b|[|｜].*$", " ", title, flags=re.I)
        q = " ".join(f"{clean} {'' if artist.lower().endswith(('topic', 'vevo', 'music india', 'records')) else artist}".split())[:120]
        res = await asyncio.to_thread(lambda: _ytm().search(q, filter="songs", limit=3))
        if res and res[0].get("thumbnails"):
            url = sorted(res[0]["thumbnails"], key=lambda t: t.get("width", 0))[-1]["url"]
            url = re.sub(r"=w\d+-h\d+", "=w320-h320", url)  # a sharper square cover
    except Exception as e:
        log.info("Album cover lookup failed: %s", e)
    _ART_CACHE[key] = url
    return url


async def watch_media():
    """A small PowerShell helper reports what Windows is playing; changes are sent to the tablet."""
    while True:
        try:
            p = await asyncio.create_subprocess_exec(
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "media.ps1"), "watch",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, creationflags=NO_WINDOW)
            async for line in p.stdout:
                try:
                    info = json.loads(line.decode("utf-8", "replace"))
                except ValueError:
                    continue
                await publish_media(info)
            await p.wait()
        except Exception as e:
            log.info("Now-playing watcher: %s", e)
        await asyncio.sleep(5)


async def publish_media(info: dict):
    """Add the album cover + 'is this music' flag, then send what's playing to every tablet screen."""
    info = {k: info.get(k) for k in ("playing", "title", "artist", "album", "app")}
    if info.get("title"):
        info["art"] = await album_art(info["title"], info.get("artist") or "")
    # YouTube Music reports an album; a plain YouTube video doesn't. Music started by Jarvis counts too.
    info["music"] = bool(bool(info.get("album")) or (info.get("title") and time.time() - YTM_STARTED["t"] < 20)
                         or (info.get("title") and info.get("title") == MEDIA_NOW.get("title") and MEDIA_NOW.get("music", False)))
    MEDIA_NOW.clear()
    MEDIA_NOW.update(info)
    for s in list(SESSIONS):
        await s.send(type="media", **info)


# ----------------------------------------------------------------- cloud: link to the laptop helper
class LaptopOffline(Exception):
    """The laptop helper isn't running, so Jarvis can't do things on the laptop right now."""


class HelperLink:
    def __init__(self):
        self.ws = None
        self.pending: dict[int, asyncio.Future] = {}
        self.n = 0
        self.apps: list[str] = []

    @property
    def online(self) -> bool:
        return self.ws is not None and not self.ws.closed

    async def call(self, op: str, **args):
        if not self.online:
            raise LaptopOffline()
        self.n += 1
        rid, fut = self.n, asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        try:
            await self.ws.send_json({"type": "op", "id": rid, "op": op, "args": args})
            return await asyncio.wait_for(fut, 30)
        finally:
            self.pending.pop(rid, None)

    async def fire(self, op_name: str, **args):
        """Fast one-way action (touchpad moves): no answer is waited for."""
        if self.online:
            try:
                await self.ws.send_json({"type": "op", "id": 0, "op": op_name, "args": args})
            except Exception:
                pass


HELPER = HelperLink()
LOOP: asyncio.AbstractEventLoop | None = None
HELPER_KEY = os.environ.get("HELPER_KEY", "")


def _remote(op: str, **args):
    """Run a laptop action through the helper. From a worker thread it waits for the answer;
    on the event-loop thread it fires and forgets."""
    if not HELPER.online:
        raise LaptopOffline()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run_coroutine_threadsafe(HELPER.call(op, **args), LOOP).result(35)
    asyncio.ensure_future(HELPER.call(op, **args))
    return None


async def helper_ws(request):
    if not HELPER_KEY or request.query.get("k") != HELPER_KEY:
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(heartbeat=25, max_msg_size=4 * 1024 * 1024)
    await ws.prepare(request)
    if HELPER.online:
        await HELPER.ws.close()          # a newer helper replaces the old one
    HELPER.ws = ws
    log.info("Laptop helper connected")
    for s in list(SESSIONS):
        await s.send(type="laptop", online=True)
    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            d = json.loads(msg.data)
            if d.get("type") == "result":
                fut = HELPER.pending.get(d.get("id"))
                if fut and not fut.done():
                    fut.set_exception(RuntimeError(d["error"])) if d.get("error") else fut.set_result(d.get("result"))
            elif d.get("type") == "hello":
                HELPER.apps = [str(a) for a in d.get("apps", [])][:2000]
                if not await restore_settings(d.get("config"), "laptop"):
                    save_config()                          # server already has them: refresh the laptop's copy
                for s in list(SESSIONS):
                    await s.send(type="volume", value=d.get("volume", 50))
            elif d.get("type") == "media":
                asyncio.create_task(publish_media(d))
            elif d.get("type") == "pc":                        # laptop statistics: only to screens showing them
                for s in list(SESSIONS):
                    if getattr(s, "pc_until", 0) > time.time():
                        try:
                            await s.send(**d)
                        except Exception:
                            pass
    finally:
        if HELPER.ws is ws:
            HELPER.ws = None
            for fut in HELPER.pending.values():
                if not fut.done():
                    fut.set_exception(LaptopOffline())
            for s in list(SESSIONS):
                await s.send(type="laptop", online=False)
        log.info("Laptop helper disconnected")
    return ws


async def index(request):
    if request.query.get("k") != TOKEN:  # only the tablet (which gets the secret key over USB) may use Jarvis
        raise web.HTTPForbidden(text="Jarvis: plug the tablet into the laptop to open me.")
    return web.FileResponse(HERE / "web" / "index.html", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------- Jarvis Studio (customise everything)
# Runs only on the laptop (127.0.0.1:8766), so nobody else on the Wi-Fi can reach it.
STUDIO_PORT = int(CFG.get("studio_port", 8766))
VOICES = ["en-GB-RyanNeural", "en-GB-SoniaNeural", "en-GB-ThomasNeural", "en-US-GuyNeural", "en-US-AndrewNeural",
          "en-US-JennyNeural", "en-US-AriaNeural", "en-IN-PrabhatNeural", "en-IN-NeerjaNeural", "en-AU-WilliamNeural"]
SETTINGS = {"user_name": str, "wake_word": str, "voice": str, "use_online_voice": bool, "awake_seconds": int,
            "default_music": str, "ollama_model": str, "wifi_mode": bool}
TILE_KINDS = {"url", "app", "shortcut", "media", "music", "say", "panel"}
MEDIA_CMDS = ["volume_up", "volume_down", "mute", "pause", "play", "next", "previous"]


def _studio_local(request):
    """Studio: on the laptop only localhost may open it; on the internet it needs the secret key."""
    if CLOUD:
        if request.query.get("k") != TOKEN:
            raise web.HTTPForbidden()
    elif request.remote not in ("127.0.0.1", "::1"):
        raise web.HTTPForbidden()




async def studio_page(request):
    _studio_local(request)
    return web.FileResponse(HERE / "web" / "studio.html", headers={"Cache-Control": "no-store"})


async def studio_tablet(request):
    _studio_local(request)
    return web.FileResponse(HERE / "web" / "index.html", headers={"Cache-Control": "no-store"})


async def studio_state(request):
    _studio_local(request)
    apps = HELPER.apps if CLOUD else sorted({n.title() for n in list(APPS.lnk) + list(APPS.uwp)})
    icons = sorted(p.name for p in (HERE / "web" / "icons").glob("custom-*"))
    return web.json_response({
        "settings": {k: CFG.get(k) for k in SETTINGS}, "ui": CFG["ui"], "deck": CFG.get("deck", []),
        "options": {"voices": VOICES, "apps": apps, "shortcuts": list(SHORTCUTS), "media": MEDIA_CMDS,
                    "custom_icons": icons, "ui_defaults": UI_DEFAULTS},
        "status": {"plugged": bool(PLUGGED), "screens": len(SESSIONS), "laptop_ip": lan_ip(), "port": PORT},
    })


def _clean_tile(t: dict) -> dict | None:
    label = str(t.get("label", "")).strip()[:40]
    kind, _, arg = str(t.get("do", "")).partition(":")
    if not label or kind not in TILE_KINDS:
        return None
    icon = re.sub(r"[^\w.\-]", "", str(t.get("icon", "")))[:80]
    return {"label": label, "icon": icon, "do": f"{kind}:{arg.strip()[:500]}"}


async def studio_save(request):
    _studio_local(request)
    body = await request.json()
    global WAKE, RESTORED
    RESTORED = True          # what you just saved wins over any older copy
    for k, typ in SETTINGS.items():
        if k in body.get("settings", {}):
            v = body["settings"][k]
            if v is None or (typ is str and str(v).strip().lower() in ("none", "null")):
                continue                     # an empty field never overwrites a real setting
            try:
                CFG[k] = typ(v) if typ is not bool else bool(v)
            except (TypeError, ValueError):
                pass
    if CFG.get("voice") not in VOICES:
        CFG["voice"] = "en-GB-RyanNeural"
    CFG["awake_seconds"] = max(3, min(60, int(CFG.get("awake_seconds", 10))))
    WAKE = (CFG.get("wake_word") or "jarvis").strip().lower()
    _VOICE_CACHE.clear()
    if isinstance(body.get("ui"), dict):
        ui = {**CFG["ui"]}
        for k, default in UI_DEFAULTS.items():
            if k in body["ui"]:
                v = body["ui"][k]
                ui[k] = (bool(v) if isinstance(default, bool) else int(v) if isinstance(default, int)
                         else str(v)[:60])
        ui["deck_columns"] = max(2, min(4, ui["deck_columns"]))
        if ui.get("skin") not in SKINS:
            ui["skin"] = "editorial"
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", ui["accent"]):
            ui["accent"] = UI_DEFAULTS["accent"]
        for k in ("clock_color", "mascot_color"):
            if ui[k] and not re.fullmatch(r"#[0-9a-fA-F]{6}", ui[k]):
                ui[k] = ""
        ui["mascot_size"] = max(60, min(160, ui["mascot_size"]))
        if ui["brand_font"] not in BRAND_FONTS:
            ui["brand_font"] = "default"
        if ui["clock_style"] not in CLOCK_STYLES:
            ui["clock_style"] = "dot"
        CFG["ui"] = ui
    if isinstance(body.get("deck"), list):
        CFG["deck"] = [t for t in (_clean_tile(x) for x in body["deck"][:16]) if t]
    save_config()
    await push_config()
    return web.json_response({"ok": True})


async def studio_upload(request):
    _studio_local(request)
    reader = await request.multipart()
    part = await reader.next()
    ext = Path(part.filename or "").suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"):
        raise web.HTTPBadRequest(text="Use a PNG, JPG, WEBP, GIF or SVG image")
    import secrets
    name = f"custom-{secrets.token_hex(4)}{ext}"
    data = await part.read(decode=False)
    if len(data) > 2_000_000:
        raise web.HTTPBadRequest(text="Image is over 2 MB")
    (HERE / "web" / "icons" / name).write_bytes(data)
    return web.json_response({"icon": name})


async def studio_test(request):
    _studio_local(request)
    body = await request.json()
    sess = next(iter(SESSIONS), None)
    return web.json_response({"message": await run_tile(int(body.get("i", -1)), sess)})


async def studio_voice(request):
    _studio_local(request)
    voice = request.query.get("voice", "")
    if voice not in VOICES:
        raise web.HTTPBadRequest()
    import edge_tts
    buf = bytearray()
    async for c in edge_tts.Communicate("Good evening. Jarvis at your service.", voice).stream():
        if c["type"] == "audio":
            buf += c["data"]
    return web.Response(body=bytes(buf), content_type="audio/mpeg")


async def studio_ws(request):
    """Live preview socket: same look as the tablet, no microphone, buttons don't fire."""
    _studio_local(request)
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    PREVIEWS.add(ws)
    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            d = json.loads(msg.data)
            if d.get("type") == "hello":
                await ws.send_json({"type": "hello", **ui_payload()})
                await ws.send_json({"type": "state", "value": "listening"})
            elif d.get("type") == "tile":
                await ws.send_json({"type": "toast", "text": "Preview — tap it on the tablet"})
            elif d.get("type") in ("music_home", "music_search"):
                q = str(d.get("q", "")).strip()[:100]
                try:
                    secs = await asyncio.to_thread(music_search if q else music_home, *([q] if q else []))
                except Exception:
                    secs = []
                await ws.send_json({"type": "music_results", "q": q, "sections": secs})
            elif d.get("type") == "set_ui" and tablet_settable(d.get("key"), d.get("value")):
                CFG["ui"][d["key"]] = d["value"]
                save_config()
                await push_config()
    finally:
        PREVIEWS.discard(ws)
    return ws


# ----------------------------------------------------------------- Wi-Fi link (HTTPS + secret key)
def _secret() -> str:
    """A random key only the tablet learns (over USB). Anyone else on the Wi-Fi is refused."""
    if not CFG.get("token"):
        import secrets
        CFG["token"] = secrets.token_urlsafe(18)
        (HERE / "config.json").write_text(json.dumps(CFG, indent=2), encoding="utf-8")
    return CFG["token"]


TOKEN = os.environ.get("JARVIS_KEY", "") if CLOUD else _secret()


def lan_ip() -> str:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.168.0.1", 9))  # no packet is sent; this just picks the Wi-Fi interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ssl_context():
    """HTTPS is required for the tablet's browser to allow the microphone."""
    import ssl
    cert, key = HERE / "cert.pem", HERE / "key.pem"
    if not cert.exists():
        import ipaddress
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
        k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Jarvis")])
        now = dt.datetime.now(dt.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
             .serial_number(x509.random_serial_number())
             .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=3650))
             .add_extension(x509.SubjectAlternativeName([x509.DNSName("jarvis.local"),
                                                         x509.IPAddress(ipaddress.ip_address(lan_ip()))]), False)
             .sign(k, hashes.SHA256()))
        cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
        key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                        serialization.NoEncryption()))
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    return ctx


# ----------------------------------------------------------------- USB watcher
async def adb(*args, timeout=15) -> str:
    p = await asyncio.create_subprocess_exec(ADB, *args, stdout=asyncio.subprocess.PIPE,
                                             stderr=asyncio.subprocess.STDOUT, creationflags=NO_WINDOW)
    try:
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill()
        return ""
    return out.decode(errors="replace")


async def watch_usb():
    ready = PLUGGED
    warned: set[str] = set()
    while True:
        try:
            out = await adb("devices")
            states = dict(l.split("\t")[:2] for l in out.splitlines()[1:] if "\t" in l)
            for serial, state in states.items():
                if state == "unauthorized" and serial not in warned:
                    log.info("Tablet %s found: tap ALLOW (and 'Always allow') on the tablet screen.", serial)
                    warned.add(serial)
                if state == "device" and serial not in ready:
                    log.info("Tablet %s plugged in: switching it to Jarvis mode", serial)
                    # NOTE: "adb reverse" freezes adbd on Fire OS 5, so the tablet reaches Jarvis over Wi-Fi.
                    wifi = await adb("-s", serial, "shell", "ip", "-f", "inet", "addr", "show", "wlan0")
                    if "inet " not in wifi:
                        log.info("Tablet is not on Wi-Fi: connect it to the same Wi-Fi as the laptop.")
                    ip = lan_ip()
                    m = re.search(r"(\d+)x(\d+)", await adb("-s", serial, "shell", "wm", "size"))
                    if m:
                        a, b = int(m.group(1)), int(m.group(2))
                        dens = re.search(r"(\d+)", await adb("-s", serial, "shell", "wm", "density"))
                        scale = (int(dens.group(1)) / 160) if dens else 1
                        DISPLAY["size"] = [round(max(a, b) / scale), round(min(a, b) / scale)]
                        if CFG.get("tablet_display") != DISPLAY["size"]:
                            CFG["tablet_display"] = DISPLAY["size"]  # remembered for Wi-Fi-only use
                            save_config()
                    await adb("-s", serial, "shell", "svc", "power", "stayon", "usb")
                    await adb("-s", serial, "shell", "input", "keyevent", "KEYCODE_WAKEUP")
                    await adb("-s", serial, "shell", "input", "keyevent", "82")  # dismiss swipe lock screen
                    ready.add(serial)
                    # A Jarvis screen that is already open wakes up by itself within a few seconds.
                    for _ in range(12):
                        if SESSIONS:
                            break
                        await asyncio.sleep(0.5)
                    if SESSIONS:
                        log.info("Jarvis screen on the tablet woke up")
                    else:
                        # application_id makes the browser reuse one Jarvis tab instead of opening new ones.
                        await adb("-s", serial, "shell", "am", "start", "-a", "android.intent.action.VIEW",
                                  "-d", f"'https://{ip}:{PORT}/?k={TOKEN}'",
                                  "--es", "com.android.browser.application_id", "jarvis")
                        log.info("Opened Jarvis on the tablet (https://%s:%d)", ip, PORT)
            for serial in list(ready):
                if states.get(serial) != "device":
                    log.info("Tablet %s unplugged: it is a normal tablet again", serial)
                    ready.discard(serial)
                    warned.discard(serial)
                    if not ready and not CFG.get("wifi_mode", True):
                        for s in list(SESSIONS):  # tell the screen to sleep and let go of the microphone
                            await s.send(type="sleep")
                            await s.ws.close()
        except Exception as e:
            log.info("USB watcher: %s", e)
        await asyncio.sleep(2)


# ----------------------------------------------------------------- cloud: laptop actions go to the helper
if CLOUD:
    APPS.open = lambda raw: _remote("open_app", raw=raw)
    APPS.close = lambda raw: _remote("close_app", raw=raw)
    open_url = lambda url: _remote("open_url", url=url)                         # noqa: E731
    media_ctl = lambda action: _remote("media_ctl", action=action) or ""       # noqa: E731
    media_key = lambda name, times=1: _remote("media_key", name=name, times=times)  # noqa: E731
    press = lambda keys: _remote("press", keys=list(keys))                     # noqa: E731
    type_text = lambda text: _remote("type_text", text=text)                   # noqa: E731
    press_enter = lambda: _remote("press_enter")                               # noqa: E731

    async def volume_get() -> int:  # noqa: F811
        try:
            return int(await HELPER.call("volume_get"))
        except Exception:
            return 50

    async def volume_set(v: int):  # noqa: F811
        try:
            await HELPER.call("volume_set", value=max(0, min(100, int(v))))
        except Exception as e:
            log.info("Volume change failed: %s", e)

OFFLINE_REPLY = "Your laptop helper isn't running. Double-click Jarvis Helper on the laptop and I'll take it from there."


async def warm_up_brain():
    """Load the AI model into the GPU now so the first question isn't slow."""
    for _ in range(10):
        try:
            async with aiohttp.ClientSession() as s:
                async with s.post("http://127.0.0.1:11434/api/generate", timeout=aiohttp.ClientTimeout(total=180),
                                  json={"model": BRAIN.model, "prompt": "hi", "keep_alive": "30m",
                                        "options": {"num_predict": 1}}) as r:
                    await r.read()
            log.info("AI brain loaded (%s)", BRAIN.model)
            return
        except Exception:
            await asyncio.sleep(5)
    log.info("AI brain not reachable: is Ollama running?")


# ----------------------------------------------------------------- Reelio agency stats (3-finger swipe right)
AGENCY_DEFAULTS = {
    "name": "Reelio", "site": "reelio.agency", "instagram": "reelio.agency",
    "followers": 0, "followers_goal": 10000, "followers_week": 0,     # Instagram (typed in Studio)
    "messages": 0, "messages_unread": 0, "messages_week": 0,          # DMs / enquiries (Instagram via Composio)
    "leads": 0, "pipeline": {"new": 0, "talking": 0, "proposal": 0, "won": 0},
    "projects": 0, "revenue": "", "lead_list": [],                    # [{"name","from","stage","note"}]
    "visits": {},                                                     # {"2026-11-29": 12, ...} counted live
    "updated": 0,
}


def agency() -> dict:
    a = {**AGENCY_DEFAULTS, **(CFG.get("agency") or {})}
    a["pipeline"] = {**AGENCY_DEFAULTS["pipeline"], **(a.get("pipeline") or {})}
    return a


def agency_payload() -> dict:
    a = agency()
    today = dt.date.today()
    days = [(today - dt.timedelta(days=i)).isoformat() for i in range(13, -1, -1)]
    series = [int(a["visits"].get(d, 0)) for d in days]
    return {**{k: v for k, v in a.items() if k != "visits"}, "visits_days": days, "visits_series": series,
            "visits_today": series[-1], "visits_week": sum(series[-7:]), "visits_prev_week": sum(series[:7])}


async def push_agency():
    for s in list(SESSIONS):
        try:
            await s.send(type="agency", **agency_payload())
        except Exception:
            pass


_GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
_SEEN: dict[str, float] = {}


async def agency_hit(request):
    """Tiny visit counter for reelio.agency: <img src=".../hit.gif" width=1 height=1> on the site counts a visit."""
    ip = request.headers.get("X-Forwarded-For", request.remote or "").split(",")[0].strip()
    if time.time() - _SEEN.get(ip, 0) > 1800:            # one visit per person per 30 minutes
        _SEEN[ip] = time.time()
        a = agency()
        day = dt.date.today().isoformat()
        a["visits"] = {d: n for d, n in a["visits"].items() if d >= (dt.date.today() - dt.timedelta(days=40)).isoformat()}
        a["visits"][day] = int(a["visits"].get(day, 0)) + 1
        CFG["agency"] = a
        save_config()
        asyncio.create_task(push_agency())
    return web.Response(body=_GIF, content_type="image/gif", headers={"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"})


async def agency_get(request):
    _studio_local(request)
    return web.json_response(agency_payload())


async def agency_save(request):
    """Studio (or anything with your key) updates the agency numbers."""
    _studio_local(request)
    body = await request.json()
    a = agency()
    for k in ("followers", "followers_goal", "followers_week", "messages", "messages_unread", "messages_week", "leads", "projects"):
        if k in body:
            try:
                a[k] = max(0, int(body[k]))
            except (TypeError, ValueError):
                pass
    for k in ("name", "site", "instagram", "revenue"):
        if k in body:
            a[k] = str(body[k])[:60]
    if isinstance(body.get("pipeline"), dict):
        for k in a["pipeline"]:
            try:
                a["pipeline"][k] = max(0, int(body["pipeline"].get(k, a["pipeline"][k])))
            except (TypeError, ValueError):
                pass
    if isinstance(body.get("lead_list"), list):
        a["lead_list"] = [{f: str(x.get(f, ""))[:60] for f in ("name", "from", "stage", "note")}
                          for x in body["lead_list"][:30] if isinstance(x, dict) and x.get("name")]
    a["updated"] = time.time()
    CFG["agency"] = a
    save_config()
    await push_agency()
    return web.json_response({"ok": True})


def studio_routes(app: web.Application):
    app.router.add_get("/pws", studio_ws)
    app.router.add_get("/api/agency", agency_get)
    app.router.add_post("/api/agency", agency_save)
    app.router.add_get("/api/state", studio_state)
    app.router.add_post("/api/save", studio_save)
    app.router.add_post("/api/upload-icon", studio_upload)
    app.router.add_post("/api/test-tile", studio_test)
    app.router.add_get("/api/voice-sample", studio_voice)


async def health(_):
    return web.Response(text="Jarvis is running.")


async def main_cloud():
    """On the internet: one HTTPS address (Hugging Face adds the HTTPS) for the tablet, Studio and the laptop helper."""
    global LOOP
    LOOP = asyncio.get_running_loop()
    if not TOKEN or not HELPER_KEY:
        raise SystemExit("Set the JARVIS_KEY and HELPER_KEY secrets.")
    if not os.environ.get("GROQ_API_KEY"):
        log.info("GROQ_API_KEY is not set: speech recognition will not work")
    for phrase in ("Paused.", "Resuming.", "Next one.", "Louder.", "Quieter.", "Here's some music.", OFFLINE_REPLY):
        asyncio.create_task(speak_audio(phrase))
    app = web.Application(client_max_size=3 * 1024 * 1024)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/hit.gif", agency_hit)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/ping", ping)
    app.router.add_get("/helper", helper_ws)
    app.router.add_get("/studio", studio_page)
    app.router.add_get("/tablet", studio_tablet)
    studio_routes(app)
    app.router.add_static("/icons/", HERE / "web" / "icons")
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()
    log.info("Jarvis (cloud) listening on port %d", PORT)
    await asyncio.Event().wait()


async def main():
    if CLOUD:
        return await main_cloud()
    await asyncio.to_thread(load_whisper)
    await asyncio.to_thread(APPS.index)
    asyncio.create_task(warm_up_brain())
    asyncio.create_task(watch_media())
    for phrase in ("Yes?", "Paused.", "Resuming.", "Next one.", "Louder.", "Quieter.", "Here's some music."):
        asyncio.create_task(speak_audio(phrase))  # pre-make common replies so they play instantly
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/ping", ping)
    app.router.add_static("/icons/", HERE / "web" / "icons")
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT, ssl_context=ssl_context()).start()
    log.info("Jarvis is running on https://%s:%d  (plug in the tablet to start)", lan_ip(), PORT)
    studio = web.Application(client_max_size=3 * 1024 * 1024)
    studio.router.add_get("/", studio_page)
    studio.router.add_get("/tablet", studio_tablet)
    studio.router.add_get("/ws", studio_ws)
    studio.router.add_get("/pws", studio_ws)
    studio.router.add_get("/api/state", studio_state)
    studio.router.add_post("/api/save", studio_save)
    studio.router.add_post("/api/upload-icon", studio_upload)
    studio.router.add_post("/api/test-tile", studio_test)
    studio.router.add_get("/api/voice-sample", studio_voice)
    studio.router.add_static("/icons/", HERE / "web" / "icons")
    srunner = web.AppRunner(studio)
    await srunner.setup()
    await web.TCPSite(srunner, "127.0.0.1", STUDIO_PORT).start()
    log.info("Jarvis Studio (customise everything): http://localhost:%d", STUDIO_PORT)
    await watch_usb()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
