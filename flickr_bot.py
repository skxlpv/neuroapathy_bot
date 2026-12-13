import asyncio
import html
import json
import logging
import os
import random
import re
import threading
import time
from collections import Counter
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, InputMediaPhoto, Update
from telegram.constants import ChatMemberStatus, ChatType
from telegram.error import BadRequest, NetworkError, TelegramError, TimedOut
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

try:
    import cv2
    import numpy as np

    HAS_CV2 = True
except ImportError:
    cv2 = None
    np = None
    HAS_CV2 = False

load_dotenv()

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO
)
log = logging.getLogger("flickr-bot")

# httpx logs every request URL at INFO level, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "flickr_config.json"  # ONLY the first-run seed; the live config is in Redis
LOCAL_SEEN_PATH = BASE_DIR / "flickr_seen_ids.json"  # used only without Upstash
LOCAL_SETTINGS_PATH = BASE_DIR / "flickr_settings.json"  # used only without Upstash
LOCAL_CONFIG_PATH = BASE_DIR / "flickr_config_live.json"  # used only without Upstash
YUNET_MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
]

OPENVERSE_IMAGES_URL = "https://api.openverse.org/v1/images/"
FLICKR_PUBLIC_FEED_URL = "https://www.flickr.com/services/feeds/photos_public.gne"
FLICKR_API_URL = "https://www.flickr.com/services/rest/"
# Free key from flickr.com/services/apps/create/apply - enables popularity-ranked search
FLICKR_API_KEY = os.getenv("FLICKR_API_KEY", "").strip()
HTTP_HEADERS = {"User-Agent": "TelegramWeirdcoreBot/1.0"}

CAPTION_LIMIT = 1024  # Telegram caption limit
MAX_TELEGRAM_PHOTO_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_BYTES = 3 * 1024 * 1024  # bigger photos are re-encoded before uploading
UPLOAD_MAX_SIDE = 2560  # Telegram shrinks photos to this anyway
# Uploading an album of 5 photos is slow; PTB's default 5 s timeouts are far too short
SEND_TIMEOUTS = {"read_timeout": 60, "write_timeout": 120, "connect_timeout": 15, "pool_timeout": 15}
YUNET_INPUT_SIZE = 640

# ---------- access control ----------

# The ONLY Telegram user who can use or control the bot.
OWNER_ID = int(os.getenv("OWNER_ID", "762760360"))


def normalize_channel_id(value) -> int:
    """Channel IDs shown without the prefix (e.g. in t.me/c/762760360/5 links)
    are really -100762760360 for the Bot API."""
    number = int(value)
    return int(f"-100{number}") if number > 0 else number


_raw_allowed_channel = os.getenv("ALLOWED_CHANNEL_ID", "").strip()
# If set, the bot refuses to connect to (and leaves) any other channel.
ALLOWED_CHANNEL: int | None = (
    normalize_channel_id(_raw_allowed_channel) if _raw_allowed_channel else None
)

_detector_lock = threading.Lock()
_yunet_detector = None
_yunet_failed = False

# Serialises batches so a manual "Send now" can't overlap a scheduled one
POST_LOCK = asyncio.Lock()

# Buffers unused results from 20-item Openverse pages so we stay well under the API limits
_candidate_buffer: list[dict] = []


class RateLimited(Exception):
    """Rate limit hit on Openverse or Flickr."""

    def __init__(self, retry_after: int | None = None):
        super().__init__("Rate limit reached")
        self.retry_after = retry_after


_pause_until: datetime | None = None


def pause_for_rate_limit(config: dict, retry_after: int | None = None) -> datetime:
    global _pause_until
    seconds = (
        retry_after
        if retry_after and retry_after > 0
        else int(config.get("rate_limit_pause_seconds", 180))
    )
    _pause_until = datetime.now() + timedelta(seconds=seconds)
    return _pause_until


def paused_until() -> datetime | None:
    global _pause_until
    if _pause_until and datetime.now() >= _pause_until:
        _pause_until = None
    return _pause_until


# ---------- storage: Upstash Redis (REST) with a local-file fallback ----------

def _read_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


class Store:
    """Keeps the posted-photo IDs and the bot's settings (channel, on/off, batch size,
    interval). With UPSTASH_REDIS_REST_URL/TOKEN set they live in Redis, so they survive
    restarts and redeploys. Without them it falls back to local JSON files."""

    SEEN_KEY = "flickrbot:seen"
    SETTINGS_KEY = "flickrbot:settings"
    CONFIG_KEY = "flickrbot:config"

    def __init__(self) -> None:
        self.url = os.getenv("UPSTASH_REDIS_REST_URL", "").rstrip("/")
        self.token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "")
        self.remote = bool(self.url and self.token)
        if self.remote:
            log.info("Storage: Upstash Redis")
        else:
            log.warning(
                "UPSTASH_REDIS_REST_URL/TOKEN not set - using local JSON files "
                "(state is lost on hosts with an ephemeral disk)"
            )

    def _cmd(self, *args):
        response = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.token}"},
            json=[str(a) for a in args],
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        if data.get("error"):
            raise RuntimeError(f"Upstash error: {data['error']}")
        return data.get("result")

    # settings
    def get_settings(self) -> dict:
        if self.remote:
            raw = self._cmd("GET", self.SETTINGS_KEY)
            return json.loads(raw) if raw else {}
        return _read_json(LOCAL_SETTINGS_PATH, {})

    def update_settings(self, **changes) -> dict:
        settings = self.get_settings()
        for key, value in changes.items():
            if value is None:
                settings.pop(key, None)
            else:
                settings[key] = value
        if self.remote:
            self._cmd("SET", self.SETTINGS_KEY, json.dumps(settings))
        else:
            LOCAL_SETTINGS_PATH.write_text(json.dumps(settings), encoding="utf-8")
        return settings

    # config: every tunable (topics, filters, batch size, interval, ...)
    def load_all(self) -> tuple[dict | None, dict]:
        """Config and settings in ONE Redis command. The config is None if it was never saved."""
        if self.remote:
            raw_config, raw_settings = self._cmd("MGET", self.CONFIG_KEY, self.SETTINGS_KEY)
        else:
            raw_config = (
                LOCAL_CONFIG_PATH.read_text(encoding="utf-8")
                if LOCAL_CONFIG_PATH.exists()
                else None
            )
            raw_settings = (
                LOCAL_SETTINGS_PATH.read_text(encoding="utf-8")
                if LOCAL_SETTINGS_PATH.exists()
                else None
            )

        config = None
        if raw_config:
            try:
                config = json.loads(raw_config)
                if not isinstance(config, dict):
                    raise ValueError("config is not a JSON object")
            except ValueError:
                log.error("The config stored in Redis is not valid JSON - using defaults")
                config = {}
        settings = json.loads(raw_settings) if raw_settings else {}
        return config, settings

    def set_config(self, config: dict) -> None:
        text = json.dumps(config, ensure_ascii=False)
        if self.remote:
            self._cmd("SET", self.CONFIG_KEY, text)
        else:
            LOCAL_CONFIG_PATH.write_text(text, encoding="utf-8")

    # posted-photo IDs
    def which_seen(self, ids: list[str]) -> set[str]:
        if not ids:
            return set()
        if self.remote:
            flags = self._cmd("SMISMEMBER", self.SEEN_KEY, *ids)
            return {i for i, flag in zip(ids, flags) if flag}
        known = set(_read_json(LOCAL_SEEN_PATH, []))
        return {i for i in ids if i in known}

    def add_seen(self, ids: list[str]) -> None:
        if not ids:
            return
        if self.remote:
            self._cmd("SADD", self.SEEN_KEY, *ids)
        else:
            seen = _read_json(LOCAL_SEEN_PATH, [])
            LOCAL_SEEN_PATH.write_text(json.dumps((seen + ids)[-3000:]), encoding="utf-8")


STORE = Store()


# ---------- config ----------

DEFAULT_CONFIG: dict = json.loads(
    """
{
  "batch_size": 5,
  "batch_interval_minutes": 15,
  "rate_limit_pause_seconds": 180,
  "max_fetch_attempts": 15,
  "queries_per_batch": 2,
  "query_groups": {
    "surreal_dreamy": [
      "surreal photography",
      "magical realism",
      "dreamlike",
      "dreamy landscape",
      "ethereal",
      "overgrown interior",
      "nature reclaiming building"
    ],
    "analog_film": [
      "35mm film",
      "film grain",
      "light leak",
      "expired film",
      "disposable camera",
      "double exposure"
    ],
    "sky_light": [
      "dusk sky",
      "moody clouds",
      "sunset city film",
      "blue hour",
      "fog morning",
      "overcast sky grain",
      "window light",
      "golden hour film",
      "pastel sky"
    ],
    "nature_details": [
      "forest",
      "wildflowers",
      "dried flowers"
    ],
    "city_windows": [
      "city lights blur",
      "neon reflection"
    ],
    "signature": [
      "dreamcore",
      "aesthetic",
      "motion blur",
      "dreamlike",
      "optimistic"
    ]
  },
  "prefer_words": [],
  "primary_topic_weight": 0.75,
  "primary_topics": [
    "dreamcore"
  ],
  "similar_topics": [
    "motion blur",
    "dreamlike",
    "optimistic"
  ],
  "openverse_sources": [
    "flickr"
  ],
  "fallback_all_openverse_sources": true,
  "use_flickr_public_feed": false,
  "max_search_pages": 12,
  "use_flickr_api": true,
  "flickr_sort": "interestingness-desc",
  "flickr_licenses": "1,2,3,4,5,6,9,10",
  "flickr_page_depth": 10,
  "min_views": 0,
  "openverse_size": "any",
  "openverse_category": "photograph",
  "min_width": 1200,
  "min_height": 800,
  "orientation": "any",
  "exclude_faces": true,
  "face_min_score": 0.55,
  "remember_rejected_faces": true,
  "exclude_words": [
    "person",
    "people",
    "man",
    "men",
    "woman",
    "women",
    "girl",
    "boy",
    "child",
    "children",
    "kid",
    "baby",
    "face",
    "portrait",
    "selfie",
    "couple",
    "crowd",
    "model",
    "human",
    "cosplay",
    "avatar",
    "stock",
    "stockphoto",
    "wallpaper",
    "ai",
    "midjourney",
    "render",
    "3d",
    "meme",
    "screenshot",
    "quote",
    "text",
    "wedding",
    "bride",
    "fashion",
    "hdr",
    "travel",
    "instagood",
    "horror",
    "creepy",
    "scary",
    "uncanny",
    "skull",
    "skeleton",
    "gore",
    "blood",
    "halloween",
    "ghost",
    "zombie",
    "corpse",
    "grave",
    "cemetery",
    "spider"
  ],
  "show_credit": false,
  "caption_text": "𝙣 𝙚 𝙪 𝙧 𝙤 𝙖 𝙥 𝙖 𝙩 𝙝 𝙮",
  "caption_url": "https://t.me/neuroapathy"
}
"""
)

# Checked whenever you change the config from the bot (or load it from Redis)
CHOICES = {
    "orientation": {"any", "landscape", "portrait", "square"},
    "flickr_sort": {"interestingness-desc", "relevance", "date-posted-desc"},
    "openverse_size": {"any", "small", "medium", "large"},
    "openverse_category": {"any", "photograph", "illustration", "digitized_artwork"},
}
RANGES = {
    "batch_size": (1, 10),
    "batch_interval_minutes": (0.5, 1440),
    "primary_topic_weight": (0, 1),
    "face_min_score": (0, 1),
    "max_fetch_attempts": (1, 40),
    "queries_per_batch": (1, 3),
    "flickr_page_depth": (1, 40),
    "min_views": (0, 100_000_000),
    "max_search_pages": (1, 12),
    "rate_limit_pause_seconds": (5, 3600),
    "min_width": (0, 10000),
    "min_height": (0, 10000),
}
FLOAT_KEYS = {"batch_interval_minutes", "primary_topic_weight", "face_min_score"}


def validate_value(key: str, value, reference):
    """Check/convert `value` against the type of the default, or raise ValueError."""
    if isinstance(reference, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{key} expects true or false")
    elif isinstance(reference, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} expects a number")
        if key in FLOAT_KEYS:
            value = float(value)
        elif float(value) != int(value):
            raise ValueError(f"{key} expects a whole number")
        else:
            value = int(value)
        low, high = RANGES.get(key, (None, None))
        if low is not None and not (low <= value <= high):
            raise ValueError(f"{key} must be between {low} and {high}")
    elif isinstance(reference, list):
        if not isinstance(value, list):
            raise ValueError(f"{key} expects a list")
        value = [str(v).strip() for v in value if str(v).strip()]
    elif isinstance(reference, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{key} expects an object like {{\"group\": [\"query\", ...]}}")
        cleaned = {}
        for name, queries in value.items():
            if not isinstance(queries, list):
                raise ValueError(f"{key}.{name} must be a list of queries")
            items = [str(q).strip() for q in queries if str(q).strip()]
            if items:
                cleaned[str(name).strip()] = items
        value = cleaned
    elif isinstance(reference, str):
        value = str(value).strip()
    if key in CHOICES and value not in CHOICES[key]:
        raise ValueError(f"{key} must be one of: {', '.join(sorted(CHOICES[key]))}")
    if key == "flickr_licenses":
        value = value.replace(" ", "")
        if not re.fullmatch(r"\d{1,2}(,\d{1,2})*", value):
            raise ValueError("flickr_licenses must be license numbers like 1,2,3,4,5,6,9,10")
    if key == "caption_url" and value and not value.startswith(("http://", "https://", "tg://")):
        raise ValueError("caption_url must start with http://, https:// or tg://")
    return value


def seed_config() -> dict:
    """Starting values: flickr_config.json if it exists, otherwise the built-in defaults.
    Only used on the first run and by /resetconfig - after that Redis is the source of truth."""
    config = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            for key, value in data.items():
                if key in DEFAULT_CONFIG:
                    config[key] = validate_value(key, value, DEFAULT_CONFIG[key])
        except (ValueError, OSError, AttributeError) as err:
            log.warning("Ignoring %s: %s", CONFIG_PATH.name, err)
    return config


def apply_config_changes(changes: dict) -> dict:
    """Validate `changes`, save them into the live config in storage, return the new config."""
    stored, _ = STORE.load_all()
    config = {**DEFAULT_CONFIG, **(stored or seed_config())}
    for key, value in changes.items():
        if key not in DEFAULT_CONFIG:
            raise ValueError(f"Unknown setting '{key}'. /config shows all of them.")
        config[key] = validate_value(key, value, DEFAULT_CONFIG[key])
    STORE.set_config(config)
    return config


def load_config() -> dict:
    """The live config from Redis (+ the on/off and channel state). Called on every tick,
    so changes made from the bot - or directly in the Upstash console - apply without a restart."""
    stored, settings = STORE.load_all()
    if stored is None:
        stored = seed_config()
        STORE.set_config(stored)
        log.info("No config in storage yet - saved the starting config")

    config = {**DEFAULT_CONFIG, **stored}
    for key, default in DEFAULT_CONFIG.items():
        try:
            config[key] = validate_value(key, config[key], default)
        except ValueError as err:
            log.warning("Bad value in the stored config (%s) - using the default", err)
            config[key] = default

    config["_enabled"] = bool(settings.get("enabled", False))
    config["_channel_id"] = settings.get("channel_id")
    config["_channel_title"] = settings.get("channel_title")
    return config


def batch_size(config: dict) -> int:
    return max(1, min(int(config.get("batch_size", 5)), 10))  # Telegram albums: max 10


# ---------- visual face filtering ----------

def _ensure_yunet_model() -> Path | None:
    global _yunet_failed
    if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 100_000:
        return YUNET_MODEL_PATH
    if _yunet_failed:
        return None

    YUNET_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = YUNET_MODEL_PATH.with_suffix(".onnx.tmp")
    for url in YUNET_MODEL_URLS:
        try:
            log.info("Downloading YuNet face detection model (%s)...", url)
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=30)
            resp.raise_for_status()
            tmp_path.write_bytes(resp.content)
            tmp_path.replace(YUNET_MODEL_PATH)
            log.info("Saved YuNet model to %s", YUNET_MODEL_PATH)
            return YUNET_MODEL_PATH
        except requests.RequestException as err:
            log.warning("Could not download YuNet model from %s: %s", url, err)

    _yunet_failed = True
    return None


def _get_yunet_detector():
    global _yunet_detector
    if _yunet_detector is not None:
        return _yunet_detector
    if not HAS_CV2 or not hasattr(cv2, "FaceDetectorYN"):
        return None

    model_path = _ensure_yunet_model()
    if not model_path:
        return None

    _yunet_detector = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (YUNET_INPUT_SIZE, YUNET_INPUT_SIZE),
        score_threshold=0.3,
        nms_threshold=0.3,
        top_k=5000,
    )
    return _yunet_detector


def _letterbox_bgr(img, target_size: int = YUNET_INPUT_SIZE):
    h, w = img.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas


def visual_face_reject_reason(image_bytes: bytes, config: dict) -> str | None:
    if not config.get("exclude_faces", True) or not HAS_CV2:
        return None

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None

    min_score = float(config.get("face_min_score", 0.55))
    with _detector_lock:
        detector = _get_yunet_detector()
        if detector is None:
            return None
        canvas = _letterbox_bgr(img, YUNET_INPUT_SIZE)
        detector.setInputSize((YUNET_INPUT_SIZE, YUNET_INPUT_SIZE))
        _, faces = detector.detect(canvas)
        if faces is not None and len(faces) > 0:
            max_score = float(max(face[-1] for face in faces))
            if max_score >= min_score:
                return f"face detected (score={max_score:.2f})"
    return None


# ---------- keyless Flickr + Openverse fetching ----------

def _parse_retry_after(response: requests.Response) -> int | None:
    raw = response.headers.get("Retry-After")
    if raw and raw.isdigit():
        return int(raw)
    return None


def _pick_topic(config: dict) -> str:
    primary = [t for t in (config.get("primary_topics") or []) if t]
    similar = [t for t in (config.get("similar_topics") or []) if t]
    weight = float(config.get("primary_topic_weight", 0.65))

    if primary and similar:
        return random.choice(primary) if random.random() < weight else random.choice(similar)
    if primary:
        return random.choice(primary)
    if similar:
        return random.choice(similar)
    return "weirdcore"


def _plan_queries(config: dict) -> list[str]:
    """One random group per batch, then `queries_per_batch` random queries from it,
    so a batch feels coherent and the feed as a whole keeps mixing themes."""
    groups = {k: v for k, v in (config.get("query_groups") or {}).items() if v}
    if not groups:
        return [_pick_topic(config)]
    name = random.choice(list(groups))
    count = max(1, min(int(config.get("queries_per_batch", 2)), len(groups[name])))
    queries = random.sample(groups[name], count)
    log.info("Batch group '%s': %s", name, queries)
    return queries


def _prefer_score(item: dict, words: list[str]) -> int:
    text = f"{item.get('title', '')} {item.get('tags', '')}".lower()
    return sum(1 for w in words if re.search(rf"\b{re.escape(w.lower())}\b", text))


def _normalize_openverse_item(raw: dict) -> dict:
    tags = " ".join(
        t.get("name", "") for t in (raw.get("tags") or []) if isinstance(t, dict)
    )
    url = raw.get("url")
    thumb = raw.get("thumbnail")
    urls = [u for u in (url, thumb) if u]
    return {
        "id": f"ov:{raw['id']}",
        "title": raw.get("title") or "",
        "tags": tags,
        "author": raw.get("creator") or raw.get("source") or "Flickr",
        "landing_url": raw.get("foreign_landing_url") or url or "",
        "check_url": thumb or url,
        "download_urls": urls,
        "width": raw.get("width"),
        "height": raw.get("height"),
        "source": raw.get("source") or "openverse",
    }


def _normalize_flickr_feed_item(raw: dict) -> dict | None:
    media = raw.get("media") if isinstance(raw.get("media"), dict) else {}
    m_url = media.get("m")
    if not m_url:
        return None

    link = raw.get("link") or m_url
    match = re.search(r"/(\d+)/?$", link)
    item_id = f"fl:{match.group(1)}" if match else f"fl:{link}"

    # Upgrade Flickr _m.jpg (240px) -> _b.jpg (1024px) / _c.jpg (800px) / _z.jpg (640px)
    if m_url.endswith("_m.jpg"):
        base = m_url[:-6]
        urls = [f"{base}_b.jpg", f"{base}_c.jpg", f"{base}_z.jpg", m_url]
        check_url = f"{base}_z.jpg"
    else:
        urls = [m_url]
        check_url = m_url

    author_raw = raw.get("author") or ""
    author_match = re.search(r'\("(.+?)"\)', author_raw)
    author = author_match.group(1) if author_match else "Flickr user"

    return {
        "id": item_id,
        "title": raw.get("title") or "",
        "tags": raw.get("tags") or "",
        "author": author,
        "landing_url": link,
        "check_url": check_url,
        "download_urls": urls,
        "width": None,
        "height": None,
        "source": "flickr_feed",
    }


def _fetch_openverse(topic: str, config: dict, use_source_filter: bool = True) -> tuple[list[dict], str]:
    page_size = 20  # Openverse anonymous tier max page_size is 20
    max_anon_pages = 240 // page_size  # Anonymous pagination depth limit is 240 items (max page 12)
    max_pages = max(1, min(int(config.get("max_search_pages", max_anon_pages)), max_anon_pages))
    page = random.randint(1, max_pages)

    params: dict = {
        "q": topic,
        "page_size": page_size,
        "page": page,
        "mature": "false",
    }
    sources = config.get("openverse_sources") or ["flickr"]
    if use_source_filter and sources:
        params["source"] = ",".join(sources)
    # Optional quality filters (items without that metadata are skipped by Openverse)
    if config.get("openverse_size", "any") != "any":
        params["size"] = config["openverse_size"]
    if config.get("openverse_category", "any") != "any":
        params["category"] = config["openverse_category"]

    response = requests.get(
        OPENVERSE_IMAGES_URL, params=params, headers=HTTP_HEADERS, timeout=20
    )
    if response.status_code == 429:
        raise RateLimited(_parse_retry_after(response))

    # If random page exceeds available page_count or depth limit, retry page 1
    if response.status_code in (400, 401, 404) and page > 1:
        params["page"] = 1
        page = 1
        response = requests.get(
            OPENVERSE_IMAGES_URL, params=params, headers=HTTP_HEADERS, timeout=20
        )
        if response.status_code == 429:
            raise RateLimited(_parse_retry_after(response))

    response.raise_for_status()
    data = response.json()
    page_count = int(data.get("page_count") or 0)
    results = data.get("results") or []

    if not results and page_count > 0 and page > page_count:
        params["page"] = random.randint(1, min(page_count, max_pages))
        page = params["page"]
        response = requests.get(
            OPENVERSE_IMAGES_URL, params=params, headers=HTTP_HEADERS, timeout=20
        )
        if response.status_code == 429:
            raise RateLimited(_parse_retry_after(response))
        response.raise_for_status()
        results = response.json().get("results") or []

    items = [_normalize_openverse_item(r) for r in results if r.get("url")]
    src_label = params.get("source", "all")
    return items, f"openverse({src_label}) query='{topic}' page={page}/{page_count or '?'}"


def _fetch_flickr_public_feed(topic: str) -> tuple[list[dict], str]:
    tag = topic.replace(" ", "")
    params = {
        "format": "json",
        "nojsoncallback": 1,
        "tags": tag,
        "tagmode": "any",
    }
    response = requests.get(
        FLICKR_PUBLIC_FEED_URL, params=params, headers=HTTP_HEADERS, timeout=20
    )
    if response.status_code == 429:
        raise RateLimited(_parse_retry_after(response))
    response.raise_for_status()

    raw_items = response.json().get("items") or []
    items = [
        item for item in (_normalize_flickr_feed_item(r) for r in raw_items) if item
    ]
    return items, f"flickr_feed tag='{tag}'"


def _normalize_flickr_api_item(raw: dict) -> dict | None:
    urls = [raw[k] for k in ("url_l", "url_c", "url_z") if raw.get(k)]
    if not urls or not raw.get("id"):
        return None

    def to_int(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    pid, owner = raw["id"], raw.get("owner") or ""
    return {
        "id": f"fl:{pid}",  # same ID scheme as the public feed, so repeats are caught across sources
        "title": raw.get("title") or "",
        "tags": raw.get("tags") or "",
        "author": raw.get("ownername") or "Flickr user",
        "landing_url": f"https://www.flickr.com/photos/{owner}/{pid}",
        "check_url": raw.get("url_z") or raw.get("url_c") or urls[0],
        "download_urls": urls,
        "width": to_int(raw.get("o_width")) or to_int(raw.get("width_l")),
        "height": to_int(raw.get("o_height")) or to_int(raw.get("height_l")),
        "views": to_int(raw.get("views")),
        "source": "flickr_api",
    }


def _fetch_flickr_api(topic: str, config: dict) -> tuple[list[dict], str]:
    """Flickr's official search, ranked by 'interestingness' (faves, comments, views): the
    popular photos come first. Needs the free FLICKR_API_KEY; only CC / public-domain photos."""
    depth = max(1, min(int(config.get("flickr_page_depth", 10)), 40))
    params = {
        "method": "flickr.photos.search",
        "api_key": FLICKR_API_KEY,
        "text": topic,
        "sort": config.get("flickr_sort", "interestingness-desc"),
        "license": config.get("flickr_licenses", "1,2,3,4,5,6,9,10"),
        "media": "photos",
        "content_types": 0,
        "safe_search": 1,
        "per_page": 100,
        "page": random.randint(1, depth),
        "extras": "tags,views,owner_name,license,o_dims,url_l,url_c,url_z",
        "format": "json",
        "nojsoncallback": 1,
    }

    for _ in range(2):  # the random page may be past the end of a short result list
        response = requests.get(
            FLICKR_API_URL, params=params, headers=HTTP_HEADERS, timeout=20
        )
        if response.status_code == 429:
            raise RateLimited(_parse_retry_after(response))
        response.raise_for_status()
        data = response.json()
        if data.get("stat") != "ok":
            log.warning("Flickr API error %s: %s", data.get("code"), data.get("message"))
            return [], f"flickr_api error {data.get('code')}"
        photos = data.get("photos") or {}
        pages = int(photos.get("pages") or 0)
        if photos.get("photo") or not pages or params["page"] <= pages:
            break
        params["page"] = random.randint(1, pages)

    items = [
        item
        for item in (_normalize_flickr_api_item(r) for r in photos.get("photo") or [])
        if item
    ]
    label = f"flickr_api sort={params['sort']} query='{topic}' page={params['page']}/{pages or '?'}"
    return items, label


def has_excluded_words(item: dict, config: dict) -> bool:
    words = config.get("exclude_words", [])
    if not words:
        return False

    text = " ".join(
        [item.get("title", ""), item.get("tags", ""), item.get("author", "")]
    ).lower()
    if not text.strip():
        return False
    return any(re.search(rf"\b{re.escape(w.lower())}\b", text) for w in words)


def reject_reason(item: dict, config: dict) -> str | None:
    if not item.get("download_urls"):
        return "no image URL"

    sample_url = item["download_urls"][0].lower().split("?")[0]
    if sample_url.endswith((".svg", ".gif")):
        return "unsupported extension"

    min_views = config.get("min_views") or 0
    if min_views and item.get("views") is not None and item["views"] < min_views:
        return "too few views"

    w, h = item.get("width"), item.get("height")
    min_width = config.get("min_width") or 0
    min_height = config.get("min_height") or 0
    if w is not None and w < min_width:
        return "too narrow"
    if h is not None and h < min_height:
        return "too short"

    orientation = (config.get("orientation") or "any").lower()
    if orientation != "any" and w and h:
        aspect = w / h
        if orientation == "landscape" and aspect <= 1.05:
            return "not landscape"
        if orientation == "portrait" and aspect >= 0.95:
            return "not portrait"
        if orientation == "square" and not (0.9 <= aspect <= 1.1):
            return "not square"

    if has_excluded_words(item, config):
        return "excluded words"

    return None


def _filter_items(items: list[dict], seen_now: set[str], config: dict) -> tuple[list[dict], Counter, int]:
    already = STORE.which_seen([it["id"] for it in items])
    fresh = [it for it in items if it["id"] not in already and it["id"] not in seen_now]
    good: list[dict] = []
    rejected: Counter = Counter()
    for it in fresh:
        reason = reject_reason(it, config)
        if reason:
            rejected[reason] += 1
        else:
            good.append(it)
    return good, rejected, len(fresh)


def _return_to_buffer(items: list[dict]) -> None:
    """Candidates that were found but not needed stay available for the next search."""
    global _candidate_buffer
    _candidate_buffer = (items + _candidate_buffer)[:60]


def fetch_batch(
    config: dict,
    topic_override: str | None = None,
    need: int | None = None,
    exclude_ids: set[str] | None = None,
    attempts: int | None = None,
) -> tuple[list[dict], int]:
    """Search until there are enough usable candidates for `need` more photos, or until the
    search budget (`attempts`, default max_fetch_attempts) is used up.
    Returns (candidates, number_of_searches_used)."""
    global _candidate_buffer
    wanted = need if need is not None else batch_size(config)
    candidate_limit = wanted * 4 if config.get("exclude_faces", True) else wanted
    budget = attempts if attempts is not None else max(1, int(config.get("max_fetch_attempts", 15)))

    collected: list[dict] = []
    seen_now: set[str] = set(exclude_ids or ())

    # Candidates left over from earlier searches cost no request: use them first
    if not topic_override and _candidate_buffer:
        already = STORE.which_seen([it["id"] for it in _candidate_buffer])
        for it in _candidate_buffer:
            if it["id"] not in already and it["id"] not in seen_now:
                seen_now.add(it["id"])
                collected.append(it)
        _candidate_buffer = []
        if collected:
            log.info("Using %d buffered candidates", len(collected))

    use_flickr_feed = bool(config.get("use_flickr_public_feed", True))
    use_api = bool(config.get("use_flickr_api", True)) and bool(FLICKR_API_KEY)
    fallback_all = bool(config.get("fallback_all_openverse_sources", True))
    plan = [topic_override.strip()] if topic_override else _plan_queries(config)

    used = 0
    rate_limited: RateLimited | None = None

    while len(collected) < candidate_limit and used < budget:
        attempt = used
        topic = plan[attempt % len(plan)]
        used += 1

        try:
            if use_api:
                # Popularity-ranked Flickr search; Openverse only if it fails or finds nothing
                try:
                    items, label = _fetch_flickr_api(topic, config)
                except requests.RequestException as err:
                    log.warning("Flickr API request failed (%s) - using Openverse for this query", err)
                    items, label = [], "flickr_api failed"
                if not items:
                    items, label = _fetch_openverse(topic, config, use_source_filter=True)
            # Mix in Flickr's live keyless feed occasionally, otherwise use Openverse
            elif use_flickr_feed and attempt == 0 and random.random() < 0.25:
                items, label = _fetch_flickr_public_feed(topic)
                if not items:
                    items, label = _fetch_openverse(topic, config, use_source_filter=True)
            else:
                items, label = _fetch_openverse(topic, config, use_source_filter=True)
                if not items and fallback_all:
                    items, label = _fetch_openverse(topic, config, use_source_filter=False)
        except RateLimited as err:
            rate_limited = err
            break

        good, rejected, fresh_count = _filter_items(items, seen_now, config)
        log.info(
            "Search %d/%d (%s) -> %d returned, %d new, %d kept | rejected: %s",
            used,
            budget,
            label,
            len(items),
            fresh_count,
            len(good),
            dict(rejected) or "-",
        )
        for it in good:
            seen_now.add(it["id"])
            collected.append(it)

    if rate_limited:
        resume = pause_for_rate_limit(config, rate_limited.retry_after)
        log.warning("Rate limit reached - pausing until %s", resume.strftime("%H:%M:%S"))
        if not collected:
            raise rate_limited

    random.shuffle(collected)
    prefer = config.get("prefer_words") or []
    if prefer:  # amateur/analog signals first; the shuffled order is kept among equals
        collected.sort(key=lambda it: -_prefer_score(it, prefer))
    if len(collected) > candidate_limit:
        extra = collected[candidate_limit:]
        collected = collected[:candidate_limit]
        if not topic_override:
            _return_to_buffer(extra)
    return collected, used


def _download_first_working(urls: list[str]) -> bytes:
    last_exc: Exception | None = None
    for url in urls:
        try:
            response = requests.get(url, headers=HTTP_HEADERS, timeout=30)
            if response.status_code == 429:
                raise RateLimited(_parse_retry_after(response))
            response.raise_for_status()
            if len(response.content) <= MAX_TELEGRAM_PHOTO_BYTES:
                return response.content
        except requests.RequestException as exc:
            last_exc = exc
    raise last_exc or requests.RequestException("No downloadable image within 10 MB")


def _download_and_check_item(item: dict, config: dict) -> tuple[bytes | None, str | None]:
    if not (HAS_CV2 and config.get("exclude_faces", True)):
        return _download_first_working(item["download_urls"]), None

    check_url = item.get("check_url") or item["download_urls"][0]
    preview_bytes = _download_first_working([check_url] + item["download_urls"])
    reason = visual_face_reject_reason(preview_bytes, config)
    if reason:
        return None, reason

    primary_url = item["download_urls"][0]
    if primary_url == check_url:
        return preview_bytes, None

    try:
        return _download_first_working(item["download_urls"]), None
    except requests.RequestException:
        return preview_bytes, None


def _shrink_for_telegram(data: bytes) -> bytes:
    """Re-encode big photos (max side 2560 px, JPEG 90). Smaller uploads are much less
    likely to time out when an album of several photos is sent."""
    if len(data) <= MAX_UPLOAD_BYTES or not HAS_CV2:
        return data
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return data
    h, w = img.shape[:2]
    scale = min(1.0, UPLOAD_MAX_SIDE / max(h, w))
    if scale < 1.0:
        img = cv2.resize(
            img,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok and len(encoded) < len(data):
        return encoded.tobytes()
    return data


def build_caption(items: list[dict], config: dict) -> str | None:
    """Caption for the post (the first photo carries it for albums): the signature text
    (caption_text) linked to caption_url, plus photo credits below it if show_credit is on."""
    head = ""
    text = (config.get("caption_text") or "").strip()
    link = (config.get("caption_url") or "").strip()
    if text:
        head = html.escape(text)
        if link:
            head = f'<a href="{html.escape(link, quote=True)}">{head}</a>'

    credit_line = ""
    if config.get("show_credit", False):

        def credit(item: dict, with_links: bool) -> str:
            author = html.escape(str(item.get("author") or "Flickr"))
            if with_links and item.get("landing_url"):
                return f'<a href="{html.escape(item["landing_url"], quote=True)}">{author}</a>'
            return author

        room = CAPTION_LIMIT - len(head) - 1
        for with_links in (True, False):
            names = ", ".join(credit(it, with_links) for it in items)
            candidate = f"Photos by {names}"
            if len(candidate) <= room:
                credit_line = candidate
                break

    caption = "\n".join(part for part in (head, credit_line) if part)
    return caption or None


def _caption_kwargs(caption: str | None) -> dict:
    return {"caption": caption, "parse_mode": "HTML"} if caption else {}


# ---------- posting ----------

async def post_batch(bot, chat_id, config: dict, topic_override: str | None = None) -> str:
    async with POST_LOCK:
        return await _post_batch(bot, chat_id, config, topic_override)


async def _post_batch(bot, chat_id, config: dict, topic_override: str | None) -> str:
    resume = paused_until()
    if resume:
        log.info("Rate-limit pause until %s - skipping this batch", resume.strftime("%H:%M:%S"))
        return "paused"

    wanted = batch_size(config)
    searches_left = max(1, int(config.get("max_fetch_attempts", 15)))
    searches_used = 0
    downloaded: list[tuple[dict, bytes]] = []
    tried: set[str] = set()  # IDs already handled in this batch, never fetched twice
    rejected_face_ids: list[str] = []
    rejected_count = 0
    stop = False

    # Keep searching until the batch is full: every round asks only for what is still missing.
    # It stops early only on a rate limit or when the search budget is used up.
    while len(downloaded) < wanted and searches_left > 0 and not stop and not paused_until():
        try:
            candidates, used = await asyncio.to_thread(
                fetch_batch, config, topic_override, wanted - len(downloaded), tried, searches_left
            )
        except RateLimited:
            break  # fetch_batch already started the pause
        searches_left -= used
        searches_used += used
        if not candidates and used == 0:
            break

        leftover: list[dict] = []
        for index, item in enumerate(candidates):
            if len(downloaded) >= wanted:
                leftover = candidates[index:]
                break
            tried.add(item["id"])
            try:
                data, reject = await asyncio.to_thread(_download_and_check_item, item, config)
            except RateLimited as err:
                resume = pause_for_rate_limit(config, err.retry_after)
                log.warning("CDN rate limit reached - pausing until %s", resume.strftime("%H:%M:%S"))
                leftover = candidates[index + 1:]
                stop = True
                break
            except requests.RequestException:
                log.warning("Failed to download %s, skipping that photo", item["id"])
                continue

            if reject:
                rejected_count += 1
                if config.get("remember_rejected_faces", True):
                    rejected_face_ids.append(item["id"])
                log.info("Dropped %s: %s", item["id"], reject)
                continue

            if data:
                downloaded.append((item, data))

        if leftover and not topic_override:
            _return_to_buffer(leftover)

    if rejected_face_ids:
        await asyncio.to_thread(STORE.add_seen, rejected_face_ids)

    if not downloaded:
        log.info("No usable photos found after %d searches - skipping this batch", searches_used)
        return "paused" if paused_until() else "empty"
    if len(downloaded) < wanted:
        log.warning(
            "Only %d of %d photos found (%d searches%s) - posting what we have",
            len(downloaded),
            wanted,
            searches_used,
            ", rate limit" if paused_until() else "",
        )

    used_items = [it for it, _ in downloaded]
    used_ids = [it["id"] for it in used_items]
    caption = build_caption(used_items, config)
    photos = [await asyncio.to_thread(_shrink_for_telegram, data) for _, data in downloaded]

    try:
        if len(photos) == 1:
            await bot.send_photo(
                chat_id=chat_id, photo=photos[0], **_caption_kwargs(caption), **SEND_TIMEOUTS
            )
        else:
            media = [
                InputMediaPhoto(media=data, **(_caption_kwargs(caption) if i == 0 else {}))
                for i, data in enumerate(photos)
            ]
            await bot.send_media_group(chat_id=chat_id, media=media, **SEND_TIMEOUTS)
    except TimedOut:
        # Telegram may have received the batch even though its answer didn't arrive in time.
        # Mark the photos as posted so the same batch can never be sent twice.
        await asyncio.to_thread(STORE.add_seen, used_ids)
        log.warning("Timed out while sending - the batch may or may not have arrived")
        return "timeout"

    await asyncio.to_thread(STORE.add_seen, used_ids)
    log.info(
        "Posted %d photos (%d searches, dropped %d with faces, topic=%s)",
        len(used_items),
        searches_used,
        rejected_count,
        topic_override or "auto",
    )
    return "ok"


async def notify_owner(bot, text: str, bot_data: dict | None = None, key: str | None = None,
                       cooldown: int = 3600) -> None:
    """Message the owner; with `key` set, at most once per `cooldown` seconds."""
    if bot_data is not None and key:
        if time.time() - bot_data.get(key, 0) < cooldown:
            return
        bot_data[key] = time.time()
    try:
        await bot.send_message(OWNER_ID, text)
    except TelegramError as err:
        log.warning("Could not message the owner: %s", err)


async def scheduled_batch(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs every batch_interval_minutes. Any failure just skips this tick."""
    try:
        config = await asyncio.to_thread(load_config)
        sync_schedule(context.application, config)
        if not config["_enabled"]:
            return
        if not config["_channel_id"]:
            log.info("Posting is on but no channel is connected - skipping")
            return
        await post_batch(context.bot, config["_channel_id"], config)
    except NetworkError as err:  # includes TimedOut
        log.warning("Network problem while posting (%s) - will retry on the next tick", err)
    except TelegramError as err:
        log.error("Telegram error while posting: %s", err)
        await notify_owner(
            context.bot,
            f"Posting to the channel failed: {err}\n"
            "Check that the bot is still an admin with permission to post.",
            context.bot_data,
            "post_error_notice",
        )
    except Exception:
        log.exception("Scheduled batch failed - will retry on the next tick")


_scheduled_interval: float | None = None


def schedule_batch_job(app: Application, minutes: float, first: float = 10) -> None:
    global _scheduled_interval
    minutes = max(0.5, float(minutes))
    for job in app.job_queue.get_jobs_by_name("batch"):
        job.schedule_removal()
    app.job_queue.run_repeating(
        scheduled_batch, interval=minutes * 60, first=first, name="batch"
    )
    _scheduled_interval = minutes


def sync_schedule(app: Application, config: dict) -> None:
    """Re-schedule the batch job if batch_interval_minutes was changed (from the bot, a
    config file, or the Upstash console). The next batch comes one full interval later."""
    minutes = max(0.5, float(config["batch_interval_minutes"]))
    if minutes != _scheduled_interval:
        log.info("Interval changed to %g min - rescheduling", minutes)
        schedule_batch_job(app, minutes, first=minutes * 60)


# ---------- channel connection ----------

async def connect_channel(bot, raw: str | None) -> tuple[bool, str]:
    """Verify the channel and the bot's rights, then remember it as the posting target."""
    try:
        if raw:
            raw = raw.strip()
            target = raw if raw.startswith("@") else normalize_channel_id(raw)
        elif ALLOWED_CHANNEL is not None:
            target = ALLOWED_CHANNEL
        else:
            return False, "Tell me which channel: /connect @channelname or /connect -100..."
    except ValueError:
        return False, "That doesn't look like a channel ID or @username."

    try:
        chat = await bot.get_chat(target)
    except TelegramError as err:
        return False, (
            f"Can't open that channel ({err.message}). Add the bot to the channel as an "
            "admin first, and double-check the channel ID."
        )

    if chat.type != ChatType.CHANNEL:
        return False, "That chat is not a channel."
    if ALLOWED_CHANNEL is not None and chat.id != ALLOWED_CHANNEL:
        return False, "That is not the channel this bot is allowed to use."

    try:
        member = await bot.get_chat_member(chat.id, bot.id)
    except TelegramError as err:
        return False, f"Couldn't check the bot's rights there ({err.message})."
    if member.status != ChatMemberStatus.ADMINISTRATOR or not getattr(
        member, "can_post_messages", False
    ):
        return False, (
            f"The bot is not an admin with 'Post messages' in {chat.title}. "
            "Add it as an admin with that permission, then connect again."
        )

    await asyncio.to_thread(
        STORE.update_settings, channel_id=chat.id, channel_title=chat.title
    )
    return True, f"Connected to {chat.title}."


async def on_my_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fires when the bot is added to / removed from a chat. Adding the bot as an admin of
    the allowed channel (by the owner) connects it automatically; every other chat is
    left immediately."""
    event = update.my_chat_member
    chat, new = event.chat, event.new_chat_member
    if chat.type == ChatType.PRIVATE:
        return

    # The bot only works in the one channel; never stay in groups
    if chat.type != ChatType.CHANNEL:
        if new.status in (ChatMemberStatus.MEMBER, ChatMemberStatus.ADMINISTRATOR):
            await chat.leave()
        return

    if new.status in (ChatMemberStatus.LEFT, ChatMemberStatus.BANNED):
        settings = await asyncio.to_thread(STORE.get_settings)
        if settings.get("channel_id") == chat.id:
            await asyncio.to_thread(
                STORE.update_settings, channel_id=None, channel_title=None, enabled=False
            )
            await notify_owner(
                context.bot, f"The bot was removed from {chat.title}. Posting is off."
            )
        return

    if new.status != ChatMemberStatus.ADMINISTRATOR:
        return

    by_owner = event.from_user.id == OWNER_ID
    allowed = ALLOWED_CHANNEL is None or chat.id == ALLOWED_CHANNEL
    if not by_owner or not allowed:
        log.warning("Leaving channel %s (added by %s)", chat.id, event.from_user.id)
        await chat.leave()
        if not by_owner:
            await notify_owner(
                context.bot,
                f"{event.from_user.full_name} (id {event.from_user.id}) added the bot "
                f"to '{chat.title}'. I left.",
            )
        return

    ok, message = await connect_channel(context.bot, str(chat.id))
    await notify_owner(context.bot, message)


# ---------- control panel (owner only) ----------

BATCH_MIN, BATCH_MAX = 1, 10
INTERVAL_STEPS = [1, 2, 3, 5, 10, 15, 30, 60]


def _step_interval(current: float, direction: int) -> int:
    idx = min(range(len(INTERVAL_STEPS)), key=lambda i: abs(INTERVAL_STEPS[i] - current))
    idx = max(0, min(len(INTERVAL_STEPS) - 1, idx + direction))
    return INTERVAL_STEPS[idx]


def panel_text(config: dict, notice: str | None = None) -> str:
    channel = (
        f"{config['_channel_title']} ({config['_channel_id']})"
        if config["_channel_id"]
        else "not connected"
    )
    if config.get("exclude_faces", True):
        faces = "on" if HAS_CV2 else "off (opencv-python-headless not installed)"
    else:
        faces = "off"
    lines = [
        f"Posting: {'ON' if config['_enabled'] else 'OFF'}",
        f"Channel: {channel}",
        f"Batch: {batch_size(config)} photos every {config['batch_interval_minutes']:g} min",
        f"Face filter: {faces}",
    ]
    resume = paused_until()
    if resume:
        lines.append(f"Rate-limit pause until {resume:%H:%M:%S}")
    if notice:
        lines += ["", notice]
    return "\n".join(lines)


def panel_keyboard(config: dict) -> InlineKeyboardMarkup:
    interval = f"{config['batch_interval_minutes']:g}"
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Stop" if config["_enabled"] else "Start", callback_data="toggle"
                ),
                InlineKeyboardButton("Send now", callback_data="send"),
            ],
            [
                InlineKeyboardButton("Connect channel", callback_data="connect"),
                InlineKeyboardButton("Disconnect", callback_data="disconnect"),
            ],
            [
                InlineKeyboardButton("-", callback_data="bs:-1"),
                InlineKeyboardButton(f"{batch_size(config)} photos", callback_data="noop"),
                InlineKeyboardButton("+", callback_data="bs:1"),
            ],
            [
                InlineKeyboardButton("-", callback_data="iv:-1"),
                InlineKeyboardButton(f"every {interval} min", callback_data="noop"),
                InlineKeyboardButton("+", callback_data="iv:1"),
            ],
            [InlineKeyboardButton("Refresh", callback_data="refresh")],
        ]
    )


async def send_now(bot, config: dict, topic: str | None) -> str:
    """One batch right now: to the connected channel, or to the owner if none is connected."""
    chat_id = config["_channel_id"] or OWNER_ID
    try:
        status = await post_batch(bot, chat_id, config, topic)
    except requests.HTTPError as err:
        return f"Source API error: {err}"
    except TelegramError as err:
        return f"Telegram error: {err.message}"

    if status == "ok":
        return "Batch sent." if config["_channel_id"] else "Batch sent here (no channel connected)."
    resume = paused_until()
    return {
        "paused": (
            f"Rate limit reached, resuming at {resume:%H:%M:%S}."
            if resume
            else "Rate limit reached, try again soon."
        ),
        "empty": "No usable new photos this time, try again.",
        "timeout": "Telegram timed out. The batch may still have arrived - check the channel.",
    }.get(status, status)


async def cmd_panel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config = await asyncio.to_thread(load_config)
    await update.message.reply_text(panel_text(config), reply_markup=panel_keyboard(config))


async def cmd_connect(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    ok, message = await connect_channel(
        context.bot, context.args[0] if context.args else None
    )
    await update.message.reply_text(message)


async def cmd_disconnect(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await asyncio.to_thread(
        STORE.update_settings, channel_id=None, channel_title=None, enabled=False
    )
    await update.message.reply_text("Channel disconnected, posting is off.")


async def cmd_start_posting(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config = await asyncio.to_thread(load_config)
    if not config["_channel_id"]:
        await update.message.reply_text("Connect a channel first: /connect")
        return
    await asyncio.to_thread(STORE.update_settings, enabled=True)
    await update.message.reply_text(
        f"Posting ON: {batch_size(config)} photos every {config['batch_interval_minutes']:g} min."
    )


async def cmd_stop_posting(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await asyncio.to_thread(STORE.update_settings, enabled=False)
    await update.message.reply_text("Posting paused. /start_posting to resume.")


async def cmd_send_new_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Manual batch right now. Optional topic: /send_new_image weirdcore"""
    config = await asyncio.to_thread(load_config)
    topic = " ".join(context.args).strip() if context.args else None
    await update.message.reply_text(await send_now(context.bot, config, topic))


HELP_TEXT = (
    "Panel: /start\n"
    "Channel: /connect, /disconnect\n"
    "Posting: /start_posting, /stop_posting, /send_new_image [topic]\n\n"
    "Config (stored in Redis, applied on the next batch):\n"
    "/config - the whole config as a JSON file. Edit it and send the file back to replace "
    "the config (settings you leave out go back to their defaults)\n"
    "/set <key> <value> - e.g. /set face_min_score 0.6, /set orientation portrait, "
    "/set primary_topics weirdcore, liminal\n"
    "/add <key> <item> - add to a list, e.g. /add exclude_words selfie\n"
    "/remove <key> <item> - remove from a list\n"
    "Search queries live in groups: /add query_groups.analog_film pinhole camera, "
    "/remove query_groups.sky_light blue hour\n"
    "/resetconfig confirm - back to the starting config"
)


def _parse_value(raw: str, reference):
    """'0.6' -> 0.6, 'true' -> True, '["a","b"]' -> list, plain text -> string;
    for list settings a comma-separated text also works."""
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    if isinstance(reference, list) and not isinstance(value, list):
        value = [part.strip() for part in raw.split(",")]
    return value


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT)


async def cmd_config(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config = await asyncio.to_thread(load_config)
    public = {k: v for k, v in config.items() if not k.startswith("_")}
    data = json.dumps(public, indent=2, ensure_ascii=False).encode("utf-8")
    await update.message.reply_document(
        document=data,
        filename="flickr_config.json",
        caption="Current config. Edit it and send the file back to replace the config, "
        "or use /set, /add, /remove. /help lists everything.",
    )


async def cmd_set(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    parts = update.message.text.split(maxsplit=2)
    if len(parts) < 3:
        await update.message.reply_text("Usage: /set <key> <value>   (see /help)")
        return
    key, raw = parts[1], parts[2]
    if key not in DEFAULT_CONFIG:
        await update.message.reply_text(f"Unknown setting '{key}'. /config shows all of them.")
        return
    try:
        value = _parse_value(raw, DEFAULT_CONFIG[key])
        config = await asyncio.to_thread(apply_config_changes, {key: value})
    except ValueError as err:
        await update.message.reply_text(f"Not changed: {err}")
        return
    sync_schedule(context.application, config)
    await update.message.reply_text(f"{key} = {json.dumps(config[key], ensure_ascii=False)}")


async def _edit_list(update: Update, context: ContextTypes.DEFAULT_TYPE, action: str) -> None:
    parts = update.message.text.split(maxsplit=2)
    if len(parts) < 3:
        await update.message.reply_text(f"Usage: /{action} <key> <item>   (see /help)")
        return
    key, item = parts[1], parts[2].strip()
    # "query_groups.<group>" edits the queries of one group (a new name creates a group)
    base_key, _, group = key.partition(".")
    reference = DEFAULT_CONFIG.get(base_key)
    if group and base_key != "query_groups":
        await update.message.reply_text("Only query_groups.<group> can be edited that way.")
        return
    if not (isinstance(reference, list) or (base_key == "query_groups" and group)):
        await update.message.reply_text(
            f"'{key}' is not a list setting. For search queries use query_groups.<group>."
        )
        return

    config = await asyncio.to_thread(load_config)
    items = list(config["query_groups"].get(group, [])) if group else list(config[base_key])
    if action == "add":
        if item in items:
            await update.message.reply_text(f"'{item}' is already in {key}.")
            return
        items.append(item)
    else:
        if item not in items:
            await update.message.reply_text(f"'{item}' is not in {key}.")
            return
        items.remove(item)

    change = {base_key: items}
    if group:
        groups = dict(config["query_groups"])
        groups[group] = items
        change = {"query_groups": groups}
    try:
        new_config = await asyncio.to_thread(apply_config_changes, change)
    except ValueError as err:
        await update.message.reply_text(f"Not changed: {err}")
        return
    count = len(new_config["query_groups"].get(group, [])) if group else len(new_config[base_key])
    await update.message.reply_text(f"{key} now has {count} items.")


async def cmd_add(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _edit_list(update, context, "add")


async def cmd_remove(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _edit_list(update, context, "remove")


async def cmd_resetconfig(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if context.args != ["confirm"]:
        await update.message.reply_text(
            "This replaces ALL settings with the starting config. "
            "Send /resetconfig confirm to do it."
        )
        return
    config = seed_config()
    await asyncio.to_thread(STORE.set_config, config)
    sync_schedule(context.application, config)
    await update.message.reply_text("Config reset to the starting config.")


async def on_config_file(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Owner sends a .json file -> it replaces the whole config (missing keys = defaults)."""
    document = update.message.document
    if document.file_size and document.file_size > 100_000:
        await update.message.reply_text("Config not changed: the file is too big.")
        return
    try:
        file = await document.get_file()
        data = json.loads(bytes(await file.download_as_bytearray()).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("the file must contain a JSON object")
        unknown = [key for key in data if key not in DEFAULT_CONFIG]
        if unknown:
            raise ValueError("unknown settings: " + ", ".join(unknown))
        new_config = {
            key: validate_value(key, data.get(key, default), default)
            for key, default in DEFAULT_CONFIG.items()
        }
    except (ValueError, UnicodeDecodeError) as err:
        await update.message.reply_text(f"Config not changed: {err}")
        return

    await asyncio.to_thread(STORE.set_config, new_config)
    sync_schedule(context.application, new_config)
    await update.message.reply_text("Config replaced.")


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query.from_user.id != OWNER_ID:
        await query.answer("This bot is private.", show_alert=True)
        return

    try:
        await query.answer()  # stop the spinner right away; real work may take a while
    except BadRequest:
        pass

    data = query.data
    if data == "noop":
        return

    config = await asyncio.to_thread(load_config)
    notice = None

    if data == "toggle":
        if not config["_enabled"] and not config["_channel_id"]:
            notice = "Connect a channel first."
        else:
            await asyncio.to_thread(STORE.update_settings, enabled=not config["_enabled"])
    elif data == "send":
        notice = await send_now(context.bot, config, None)
    elif data == "connect":
        _, notice = await connect_channel(context.bot, None)
    elif data == "disconnect":
        await asyncio.to_thread(
            STORE.update_settings, channel_id=None, channel_title=None, enabled=False
        )
        notice = "Channel disconnected, posting is off."
    elif data.startswith("bs:"):
        new_size = max(BATCH_MIN, min(BATCH_MAX, batch_size(config) + int(data[3:])))
        await asyncio.to_thread(apply_config_changes, {"batch_size": new_size})
    elif data.startswith("iv:"):
        new_interval = _step_interval(float(config["batch_interval_minutes"]), int(data[3:]))
        await asyncio.to_thread(
            apply_config_changes, {"batch_interval_minutes": new_interval}
        )
        sync_schedule(context.application, {"batch_interval_minutes": new_interval})

    config = await asyncio.to_thread(load_config)
    try:
        await query.edit_message_text(
            panel_text(config, notice), reply_markup=panel_keyboard(config)
        )
    except BadRequest as err:
        if "not modified" not in str(err).lower():
            raise


def _start_health_server() -> None:
    """Render web services must listen on $PORT; answers 200 so an uptime pinger can keep it awake."""
    raw_port = os.environ.get("PORT", "").strip()
    if not raw_port:
        return

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            return

    port = int(raw_port)
    server = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Health server listening on port %d", port)


def main() -> None:
    config = load_config()
    if config.get("exclude_faces", True) and not HAS_CV2:
        log.warning(
            "Visual face filtering is enabled, but OpenCV is not installed. "
            "Run: pip install opencv-python-headless"
        )
    if FLICKR_API_KEY and config.get("use_flickr_api", True):
        log.info("Flickr API: on (search ranked by %s)", config.get("flickr_sort"))
    else:
        log.info("Flickr API: off - using keyless Openverse search (set FLICKR_API_KEY to enable)")
    if ALLOWED_CHANNEL is not None:
        log.info("Locked to channel %s and owner %s", ALLOWED_CHANNEL, OWNER_ID)
    else:
        log.info("Locked to owner %s (any channel the owner adds the bot to)", OWNER_ID)

    bot_token = os.environ.get("FLICKR_BOT_TOKEN") or os.environ["BOT_TOKEN"]
    app = (
        Application.builder()
        .token(bot_token)
        .connect_timeout(15)
        .read_timeout(30)
        .write_timeout(60)
        .pool_timeout(15)
        .build()
    )

    # Everything below is limited to the owner, in a private chat with the bot.
    # Messages from anyone else match no handler and are ignored.
    owner = filters.User(user_id=OWNER_ID) & filters.ChatType.PRIVATE
    app.add_handler(CommandHandler(["start", "panel", "status"], cmd_panel, filters=owner))
    app.add_handler(CommandHandler("connect", cmd_connect, filters=owner))
    app.add_handler(CommandHandler("disconnect", cmd_disconnect, filters=owner))
    app.add_handler(CommandHandler("start_posting", cmd_start_posting, filters=owner))
    app.add_handler(CommandHandler("stop_posting", cmd_stop_posting, filters=owner))
    app.add_handler(CommandHandler("send_new_image", cmd_send_new_image, filters=owner))
    app.add_handler(CommandHandler("help", cmd_help, filters=owner))
    app.add_handler(CommandHandler("config", cmd_config, filters=owner))
    app.add_handler(CommandHandler("set", cmd_set, filters=owner))
    app.add_handler(CommandHandler("add", cmd_add, filters=owner))
    app.add_handler(CommandHandler("remove", cmd_remove, filters=owner))
    app.add_handler(CommandHandler("resetconfig", cmd_resetconfig, filters=owner))
    app.add_handler(
        MessageHandler(owner & filters.Document.FileExtension("json"), on_config_file)
    )
    app.add_handler(CallbackQueryHandler(on_button))  # owner check is inside
    app.add_handler(
        ChatMemberHandler(on_my_chat_member, ChatMemberHandler.MY_CHAT_MEMBER)
    )

    schedule_batch_job(app, float(config["batch_interval_minutes"]))

    _start_health_server()
    log.info("Flickr/Openverse bot started (batch every %s min)", config["batch_interval_minutes"])
    app.run_polling(allowed_updates=["message", "callback_query", "my_chat_member"])


if __name__ == "__main__":
    main()