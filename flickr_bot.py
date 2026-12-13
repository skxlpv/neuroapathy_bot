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
log = logging.getLogger("unsplash-bot")

# httpx logs every request URL at INFO level, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "unsplash_config.json"  # first-run seed; live config is in Redis
LOCAL_SEEN_PATH = BASE_DIR / "unsplash_seen_ids.json"
LOCAL_SETTINGS_PATH = BASE_DIR / "unsplash_settings.json"
LOCAL_CONFIG_PATH = BASE_DIR / "unsplash_config_live.json"
LOCAL_TOPICS_PATH = BASE_DIR / "unsplash_topics_cache.json"
YUNET_MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
]

UNSPLASH_RANDOM_URL = "https://api.unsplash.com/photos/random"
UNSPLASH_TOPICS_URL = "https://api.unsplash.com/topics"
UNSPLASH_ACCESS_KEY = (
    os.getenv("UNSPLASH_ACCESS_KEY") or os.getenv("API_ACCESS_KEY") or ""
).strip()
UNSPLASH_HEADERS = {"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"}
UTM = "utm_source=telegram_image_bot&utm_medium=referral"
HTTP_HEADERS = {"User-Agent": "TelegramImageBot/1.0"}

CAPTION_LIMIT = 1024  # Telegram caption limit
MAX_TELEGRAM_PHOTO_BYTES = 10 * 1024 * 1024
SEND_TIMEOUTS = {"read_timeout": 60, "write_timeout": 120, "connect_timeout": 15, "pool_timeout": 15}
YUNET_INPUT_SIZE = 640

# ---------- access control ----------

OWNER_ID = int(os.getenv("OWNER_ID", "762760360"))


def normalize_channel_id(value) -> int:
    """Channel IDs shown without the prefix (e.g. in t.me/c/762760360/5 links)
    are really -100762760360 for the Bot API."""
    number = int(value)
    return int(f"-100{number}") if number > 0 else number


_raw_allowed_channel = os.getenv("ALLOWED_CHANNEL_ID", "").strip()
ALLOWED_CHANNEL: int | None = (
    normalize_channel_id(_raw_allowed_channel) if _raw_allowed_channel else None
)

_detector_lock = threading.Lock()
_yunet_detector = None
_yunet_failed = False

POST_LOCK = asyncio.Lock()
_candidate_buffer: list[dict] = []


class RateLimited(Exception):
    """Unsplash says we're out of requests for this hour."""


_pause_until: datetime | None = None


def pause_until_next_hour(config: dict) -> datetime:
    global _pause_until
    minute = int(config.get("rate_limit_resume_minute", 1))
    next_hour = datetime.now().replace(minute=0, second=0, microsecond=0) + timedelta(
        hours=1
    )
    _pause_until = next_hour + timedelta(minutes=minute)
    return _pause_until


def paused_until() -> datetime | None:
    global _pause_until
    if _pause_until and datetime.now() >= _pause_until:
        _pause_until = None
    return _pause_until


# ---------- storage: Upstash Redis (REST) with local-file fallback ----------

def _read_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


class Store:
    """Stores seen IDs, settings, config, and topic cache in Upstash Redis (or local JSON)."""

    SEEN_KEY = "unsplashbot:seen"
    SETTINGS_KEY = "unsplashbot:settings"
    CONFIG_KEY = "unsplashbot:config"
    TOPICS_KEY = "unsplashbot:topics"
    SCHED_LOCK_KEY = "unsplashbot:sched_lock"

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

    def acquire_schedule_slot(self, cooldown_seconds: int) -> bool:
        """Prevent two Render instances (or a quick restart) from double-posting."""
        if not self.remote:
            return True
        return (
            self._cmd(
                "SET", self.SCHED_LOCK_KEY, "1", "NX", "EX", max(10, cooldown_seconds)
            )
            == "OK"
        )

    def release_schedule_slot(self) -> None:
        if self.remote:
            try:
                self._cmd("DEL", self.SCHED_LOCK_KEY)
            except Exception:
                pass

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

    def load_all(self) -> tuple[dict | None, dict]:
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
                log.error("Stored config is not valid JSON - using defaults")
                config = {}
        settings = json.loads(raw_settings) if raw_settings else {}
        return config, settings

    def set_config(self, config: dict) -> None:
        text = json.dumps(config, ensure_ascii=False)
        if self.remote:
            self._cmd("SET", self.CONFIG_KEY, text)
        else:
            LOCAL_CONFIG_PATH.write_text(text, encoding="utf-8")

    def get_topics_cache(self) -> dict:
        if self.remote:
            raw = self._cmd("GET", self.TOPICS_KEY)
            return json.loads(raw) if raw else {}
        return _read_json(LOCAL_TOPICS_PATH, {})

    def set_topics_cache(self, cache: dict) -> None:
        text = json.dumps(cache)
        if self.remote:
            self._cmd("SET", self.TOPICS_KEY, text)
        else:
            LOCAL_TOPICS_PATH.write_text(text, encoding="utf-8")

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
  "batch_size": 1,
  "batch_interval_minutes": 15,
  "rate_limit_resume_minute": 1,
  "fetch_multiplier": 15,
  "max_fetch_attempts": 4,
  "track_downloads": false,

  "random": true,
  "topics": ["film", "experimental", "textures-patterns", "arts-culture"],
  "collections": [],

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

  "exclude_featured": true,
  "featured_only": false,
  "max_views": 40000,
  "max_downloads": 500,
  "max_likes": null,
  "min_views": null,
  "min_downloads": null,
  "min_likes": 0,
  "min_width": 1200,
  "min_height": 800,
  "require_exif_words": [],
  "prefer_words": [],

  "exclude_faces": true,
  "face_min_score": 0.55,
  "remember_rejected_faces": true,

  "exclude_words": [
    "person", "people", "man", "men", "woman", "women", "girl", "boy",
    "child", "children", "kid", "baby", "face", "portrait", "selfie",
    "couple", "crowd", "model", "human", "pedestrian", "tourist",
    "walking", "silhouette", "cosplay", "avatar",
    "stock", "stockphoto", "wallpaper", "ai", "midjourney", "render", "3d",
    "meme", "screenshot", "quote", "text", "wedding", "bride", "fashion",
    "hdr", "travel", "instagood", "flat lay", "minimal", "luxury",
    "horror", "creepy", "scary", "uncanny", "skull", "skeleton",
    "gore", "blood", "halloween", "ghost", "zombie", "corpse",
    "grave", "cemetery", "spider"
  ],

  "orientation": "any",
  "content_filter": "high",
  "image_size": "regular",
  "show_credit": true,
  "caption_text": "n e u r o a p a t h y",
  "caption_url": "https://t.me/neuroapathy"
}
"""
)

CHOICES = {
    "orientation": {"any", "landscape", "portrait", "square", "squarish"},
    "content_filter": {"low", "high"},
    "image_size": {"raw", "full", "regular", "small"},
}
RANGES = {
    "batch_size": (1, 10),
    "batch_interval_minutes": (0.5, 1440),
    "rate_limit_resume_minute": (0, 59),
    "fetch_multiplier": (1, 30),
    "max_fetch_attempts": (1, 10),
    "face_min_score": (0, 1),
    "min_width": (0, 10000),
    "min_height": (0, 10000),
}
FLOAT_KEYS = {"batch_interval_minutes", "face_min_score"}
NULLABLE_INT_KEYS = {
    "min_views", "max_views", "min_downloads", "max_downloads", "min_likes", "max_likes"
}


def validate_value(key: str, value, reference):
    if key in NULLABLE_INT_KEYS:
        if value is None or (isinstance(value, str) and value.strip().lower() in ("", "null", "none")):
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
            raise ValueError(f"{key} expects a whole number or null")
        ival = int(value)
        if ival < 0:
            raise ValueError(f"{key} must be >= 0")
        return ival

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
    if key == "caption_url" and value and not value.startswith(("http://", "https://", "tg://")):
        raise ValueError("caption_url must start with http://, https:// or tg://")
    return value


def seed_config() -> dict:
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
    stored, _ = STORE.load_all()
    config = {**DEFAULT_CONFIG, **(stored or seed_config())}
    for key, value in changes.items():
        if key not in DEFAULT_CONFIG:
            raise ValueError(f"Unknown setting '{key}'. /config shows all of them.")
        config[key] = validate_value(key, value, DEFAULT_CONFIG[key])
    STORE.set_config(config)
    return config


def load_config() -> dict:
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
    return max(1, min(int(config.get("batch_size", 1)), 10))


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


# ---------- unsplash ----------

def _is_rate_limit(response: requests.Response) -> bool:
    return response.status_code == 429 or (
        response.status_code == 403 and "rate limit" in response.text.lower()
    )


def resolve_topic_ids(slugs: list[str]) -> list[str]:
    cache = STORE.get_topics_cache()
    missing = [s for s in slugs if s not in cache]
    if missing:
        for page in (1, 2, 3):
            response = requests.get(
                UNSPLASH_TOPICS_URL,
                params={"per_page": 30, "page": page},
                headers=UNSPLASH_HEADERS,
                timeout=15,
            )
            if _is_rate_limit(response):
                raise RateLimited()
            response.raise_for_status()
            topics = response.json()
            for topic in topics:
                cache[topic["slug"]] = topic["id"]
            if not topics or all(s in cache for s in missing):
                break
        for slug in missing:
            cache.setdefault(slug, None)
            if cache[slug] is None:
                log.warning("Unknown Unsplash topic '%s' - ignoring it", slug)
        STORE.set_topics_cache(cache)

    return [cache[s] for s in slugs if cache.get(s)]


def has_people_or_excluded(photo: dict, config: dict) -> bool:
    words = config.get("exclude_words", [])
    if not words:
        return False
    text = " ".join(
        [photo.get("alt_description") or "", photo.get("description") or ""]
        + [tag.get("title", "") for tag in (photo.get("tags") or []) if isinstance(tag, dict)]
    ).lower()
    if not text.strip():
        return False
    return any(re.search(rf"\b{re.escape(w.lower())}\b", text) for w in words)


def _prefer_score(photo: dict, words: list[str]) -> int:
    text = " ".join(
        [photo.get("alt_description") or "", photo.get("description") or ""]
        + [tag.get("title", "") for tag in (photo.get("tags") or []) if isinstance(tag, dict)]
    ).lower()
    return sum(1 for w in words if re.search(rf"\b{re.escape(w.lower())}\b", text))


def reject_reason(photo: dict, config: dict) -> str | None:
    w, h = photo.get("width", 0), photo.get("height", 0)
    if w < (config.get("min_width") or 0):
        return "too narrow"
    if h < (config.get("min_height") or 0):
        return "too short"
    if config.get("exclude_featured") and photo.get("promoted_at"):
        return "featured by Unsplash"
    if config.get("featured_only") and not photo.get("promoted_at"):
        return "not featured"

    for stat in ("likes", "views", "downloads"):
        value = photo.get(stat)
        low, high = config.get(f"min_{stat}"), config.get(f"max_{stat}")
        if value is not None and low is not None and value < low:
            return f"too few {stat}"
        if value is not None and high is not None and value > high:
            return f"too many {stat}"

    words = config.get("require_exif_words") or []
    if words:
        exif = photo.get("exif") or {}
        text = " ".join(str(exif.get(k) or "") for k in ("make", "model", "name")).lower()
        if not any(word.lower() in text for word in words):
            return "camera not in list"

    if has_people_or_excluded(photo, config):
        return "excluded words"
    return None


def _pick_query(config: dict) -> tuple[str | None, str | None]:
    groups = {k: v for k, v in (config.get("query_groups") or {}).items() if v}
    if not groups:
        return None, None
    group_name = random.choice(list(groups))
    return group_name, random.choice(groups[group_name])


def _request_unsplash_random(params: dict, config: dict, label: str) -> list[dict]:
    response = requests.get(
        UNSPLASH_RANDOM_URL, params=params, headers=UNSPLASH_HEADERS, timeout=20
    )
    remaining = response.headers.get("X-Ratelimit-Remaining")
    log.info(
        "Unsplash random (%s) -> %s | requests left this hour: %s",
        label,
        response.status_code,
        remaining,
    )

    if _is_rate_limit(response):
        raise RateLimited()
    if response.status_code == 404:
        return []
    response.raise_for_status()

    if remaining is not None and remaining.isdigit() and int(remaining) == 0:
        resume = pause_until_next_hour(config)
        log.warning("Last request of the hour used - pausing until %s", resume.strftime("%H:%M"))

    photos = response.json()
    return [photos] if isinstance(photos, dict) else photos


def _return_to_buffer(photos: list[dict]) -> None:
    global _candidate_buffer
    _candidate_buffer = (photos + _candidate_buffer)[:40]


def fetch_batch(
    config: dict,
    topic: str | None = None,
    need: int | None = None,
    exclude_ids: set[str] | None = None,
) -> list[dict]:
    global _candidate_buffer
    wanted = need if need is not None else batch_size(config)
    candidate_limit = wanted * 4 if config.get("exclude_faces", True) else wanted
    seen_now: set[str] = set(exclude_ids or ())
    collected: list[dict] = []

    # Reuse leftover filtered candidates before spending an Unsplash request
    if not topic and _candidate_buffer:
        already = STORE.which_seen([p["id"] for p in _candidate_buffer])
        for photo in _candidate_buffer:
            if photo["id"] not in already and photo["id"] not in seen_now:
                seen_now.add(photo["id"])
                collected.append(photo)
        _candidate_buffer = []
        if len(collected) >= candidate_limit:
            log.info("Using %d buffered Unsplash candidates", len(collected))
            return collected[:candidate_limit]

    max_attempts = max(1, min(int(config.get("max_fetch_attempts", 4)), 6))
    count = min(max(wanted * max(1, int(config.get("fetch_multiplier", 15))), 10), 30)

    for _ in range(max_attempts):
        if len(collected) >= candidate_limit:
            break

        params: dict = {"count": count}
        fully_random = bool(config.get("random", True)) and not topic

        if topic:
            slugs = [topic]
            query = None
            group_name = None
        elif fully_random:
            slugs = []
            group_name, query = _pick_query(config)
        else:
            slugs = config.get("topics", [])
            group_name, query = _pick_query(config)

        if slugs:
            topic_ids = resolve_topic_ids(slugs)
            if topic and not topic_ids:
                # If the manual arg isn't an Unsplash topic slug, search it as a query instead
                query = topic
            elif topic_ids:
                params["topics"] = ",".join(topic_ids)

        if config.get("collections") and not fully_random:
            params["collections"] = ",".join(config["collections"])
        if query:
            params["query"] = query

        orientation = config.get("orientation")
        if orientation == "square":
            orientation = "squarish"
        if orientation not in (None, "", "any"):
            params["orientation"] = orientation
        if config.get("content_filter"):
            params["content_filter"] = config["content_filter"]

        label = (
            f"topic={topic}"
            if topic
            else f"{'random' if fully_random else 'pool'}, group={group_name or '-'}, query={query or '-'}"
        )
        photos = _request_unsplash_random(params, config, label)

        # If combining topics/collections + query was too narrow (404), retry query alone
        if not photos and "topics" in params and "query" in params:
            params.pop("topics", None)
            params.pop("collections", None)
            photos = _request_unsplash_random(params, config, f"fallback query={query}")

        already = STORE.which_seen([p["id"] for p in photos])
        fresh = [p for p in photos if p["id"] not in already and p["id"] not in seen_now]
        rejected: Counter = Counter()
        kept = 0
        for photo in fresh:
            reason = reject_reason(photo, config)
            if reason:
                rejected[reason] += 1
            else:
                seen_now.add(photo["id"])
                collected.append(photo)
                kept += 1

        log.info(
            "%d photos returned, %d new, %d kept | rejected: %s",
            len(photos),
            len(fresh),
            kept,
            dict(rejected) or "-",
        )

    random.shuffle(collected)
    prefer = config.get("prefer_words") or []
    if prefer:
        collected.sort(key=lambda p: -_prefer_score(p, prefer))

    if len(collected) > candidate_limit:
        extra = collected[candidate_limit:]
        collected = collected[:candidate_limit]
        if not topic:
            _return_to_buffer(extra)
    return collected


def _download_url(url: str) -> bytes:
    response = requests.get(url, headers=HTTP_HEADERS, timeout=30)
    response.raise_for_status()
    return response.content


def _download_and_check_photo(photo: dict, config: dict) -> tuple[bytes | None, str | None]:
    urls = photo.get("urls") or {}
    preferred = config.get("image_size", "regular")

    # Face check using lightweight 'small' URL first so we don't waste bandwidth on rejected photos
    if HAS_CV2 and config.get("exclude_faces", True):
        check_url = urls.get("small") or urls.get(preferred) or urls.get("regular")
        if check_url:
            preview_bytes = _download_url(check_url)
            reason = visual_face_reject_reason(preview_bytes, config)
            if reason:
                return None, reason
            if preferred == "small" or urls.get(preferred) == check_url:
                if len(preview_bytes) <= MAX_TELEGRAM_PHOTO_BYTES:
                    return preview_bytes, None

    # Download preferred size (fall back down if > 10 MB Telegram photo limit)
    order = [preferred, "regular", "small"]
    tried_urls: set[str] = set()
    last_exc: Exception | None = None
    for size in order:
        url = urls.get(size)
        if not url or url in tried_urls:
            continue
        tried_urls.add(url)
        try:
            data = _download_url(url)
            if len(data) <= MAX_TELEGRAM_PHOTO_BYTES:
                return data, None
            log.info("Unsplash %s (%s) exceeds 10 MB Telegram limit, trying smaller", photo["id"], size)
        except requests.RequestException as exc:
            last_exc = exc

    raise last_exc or requests.RequestException("No downloadable photo within 10 MB")


def trigger_download(photo: dict, config: dict) -> bool:
    try:
        response = requests.get(
            photo["links"]["download_location"], headers=UNSPLASH_HEADERS, timeout=10
        )
    except requests.RequestException:
        log.warning("Could not trigger Unsplash download tracking")
        return True
    if _is_rate_limit(response) or response.headers.get("X-Ratelimit-Remaining") == "0":
        resume = pause_until_next_hour(config)
        log.warning("Hourly limit used up - pausing until %s", resume.strftime("%H:%M"))
        return False
    return True


def build_caption(photos: list[dict], config: dict) -> str | None:
    """Format:
    By: @author_attribution

    n e u r o a p a t h y (hyperlinked)
    """
    parts: list[str] = []

    if config.get("show_credit", True):
        def credit(photo: dict, with_links: bool) -> str:
            user = photo.get("user") or {}
            handle = user.get("username") or user.get("name") or "unsplash"
            label = html.escape(f"@{handle}")
            profile_url = (user.get("links") or {}).get("html")
            if with_links and profile_url:
                sep = "&" if "?" in profile_url else "?"
                href = html.escape(f"{profile_url}{sep}{UTM}", quote=True)
                return f'<a href="{href}">{label}</a>'
            return label

        for with_links in (True, False):
            authors = ", ".join(credit(p, with_links) for p in photos)
            line = f"By: {authors}"
            if len(line) <= CAPTION_LIMIT:
                parts.append(line)
                break

    text = (config.get("caption_text") or "").strip()
    link = (config.get("caption_url") or "").strip()
    if text:
        sig = f"<b>{html.escape(text)}</b>"
        if link:
            sig = f'<a href="{html.escape(link, quote=True)}">{sig}</a>'
        parts.append(sig)

    if not parts:
        return None
    caption = "\n\n".join(parts)
    if len(caption) > CAPTION_LIMIT:
        return parts[-1][:CAPTION_LIMIT]
    return caption


def _caption_kwargs(caption: str | None) -> dict:
    return {"caption": caption, "parse_mode": "HTML"} if caption else {}


# ---------- posting ----------

async def post_batch(bot, chat_id, config: dict, topic_override: str | None = None) -> str:
    async with POST_LOCK:
        return await _post_batch(bot, chat_id, config, topic_override)


async def _post_batch(bot, chat_id, config: dict, topic_override: str | None) -> str:
    resume = paused_until()
    if resume:
        log.info("Rate-limit pause until %s - skipping this batch", resume.strftime("%H:%M"))
        return "paused"

    wanted = batch_size(config)
    downloaded: list[tuple[dict, bytes]] = []
    tried: set[str] = set()
    rejected_face_ids: list[str] = []
    rejected_count = 0

    for _ in range(2):
        if len(downloaded) >= wanted or paused_until():
            break
        try:
            candidates = await asyncio.to_thread(
                fetch_batch, config, topic_override, wanted - len(downloaded), tried
            )
        except RateLimited:
            resume = pause_until_next_hour(config)
            log.warning("Unsplash rate limit reached - pausing until %s", resume.strftime("%H:%M"))
            break

        if not candidates:
            break

        leftover: list[dict] = []
        for idx, photo in enumerate(candidates):
            if len(downloaded) >= wanted:
                leftover = candidates[idx:]
                break
            tried.add(photo["id"])
            try:
                data, reject = await asyncio.to_thread(_download_and_check_photo, photo, config)
            except requests.RequestException:
                log.warning("Failed to download %s, skipping that photo", photo["id"])
                continue

            if reject:
                rejected_count += 1
                if config.get("remember_rejected_faces", True):
                    rejected_face_ids.append(photo["id"])
                log.info("Dropped %s: %s", photo["id"], reject)
                continue

            if data:
                downloaded.append((photo, data))

        if leftover and not topic_override:
            _return_to_buffer(leftover)

    if rejected_face_ids:
        await asyncio.to_thread(STORE.add_seen, rejected_face_ids)

    if not downloaded:
        return "paused" if paused_until() else "empty"

    used_photos = [p for p, _ in downloaded]
    used_ids = [p["id"] for p in used_photos]
    caption = build_caption(used_photos, config)

    try:
        if len(downloaded) == 1:
            await bot.send_photo(
                chat_id=chat_id,
                photo=downloaded[0][1],
                **_caption_kwargs(caption),
                **SEND_TIMEOUTS,
            )
        else:
            media = [
                InputMediaPhoto(media=data, **(_caption_kwargs(caption) if i == 0 else {}))
                for i, (_, data) in enumerate(downloaded)
            ]
            await bot.send_media_group(chat_id=chat_id, media=media, **SEND_TIMEOUTS)
    except TimedOut:
        await asyncio.to_thread(STORE.add_seen, used_ids)
        log.warning("Timed out while sending - marking batch as seen to prevent duplicates")
        return "timeout"

    await asyncio.to_thread(STORE.add_seen, used_ids)
    if config.get("track_downloads", False):
        for photo in used_photos:
            if not await asyncio.to_thread(trigger_download, photo, config):
                break

    log.info(
        "Posted %d photo(s) (dropped %d with faces, topic=%s)",
        len(used_photos),
        rejected_count,
        topic_override or "auto",
    )
    return "ok"


async def notify_owner(bot, text: str, bot_data: dict | None = None, key: str | None = None,
                       cooldown: int = 3600) -> None:
    if bot_data is not None and key:
        if time.time() - bot_data.get(key, 0) < cooldown:
            return
        bot_data[key] = time.time()
    try:
        await bot.send_message(OWNER_ID, text)
    except TelegramError as err:
        log.warning("Could not message the owner: %s", err)


async def scheduled_batch(context: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        config = await asyncio.to_thread(load_config)
        sync_schedule(context.application, config)
        if not config["_enabled"]:
            return
        if not config["_channel_id"]:
            log.info("Posting is on but no channel is connected - skipping")
            return

        cooldown = max(20, int(float(config["batch_interval_minutes"]) * 60 * 0.8))
        got_slot = await asyncio.to_thread(STORE.acquire_schedule_slot, cooldown)
        if not got_slot:
            log.info("Another instance recently posted a scheduled batch - skipping")
            return

        status = await post_batch(context.bot, config["_channel_id"], config)
        if status != "ok":
            await asyncio.to_thread(STORE.release_schedule_slot)
    except NetworkError as err:
        await asyncio.to_thread(STORE.release_schedule_slot)
        log.warning("Network problem while posting (%s) - will retry on the next tick", err)
    except TelegramError as err:
        await asyncio.to_thread(STORE.release_schedule_slot)
        log.error("Telegram error while posting: %s", err)
        await notify_owner(
            context.bot,
            f"Posting to the channel failed: {err}\n"
            "Check that the bot is still an admin with permission to post.",
            context.bot_data,
            "post_error_notice",
        )
    except Exception:
        await asyncio.to_thread(STORE.release_schedule_slot)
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
    minutes = max(0.5, float(config["batch_interval_minutes"]))
    if minutes != _scheduled_interval:
        log.info("Interval changed to %g min - rescheduling", minutes)
        schedule_batch_job(app, minutes, first=minutes * 60)


# ---------- channel connection ----------

async def connect_channel(bot, raw: str | None) -> tuple[bool, str]:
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
    event = update.my_chat_member
    chat, new = event.chat, event.new_chat_member
    if chat.type == ChatType.PRIVATE:
        return

    # Channel direct-messages supergroups cannot be left directly in Telegram Bot API
    if getattr(chat, "is_direct_messages", False):
        if new.status in (ChatMemberStatus.MEMBER, ChatMemberStatus.ADMINISTRATOR):
            by_owner = event.from_user.id == OWNER_ID
            try:
                full_chat = await context.bot.get_chat(chat.id)
                parent = getattr(full_chat, "parent_chat", None)
                allowed = ALLOWED_CHANNEL is None or (parent and parent.id == ALLOWED_CHANNEL)
                if parent and (not by_owner or not allowed):
                    await context.bot.leave_chat(parent.id)
            except TelegramError as err:
                log.warning("Could not handle direct-messages chat %s: %s", chat.id, err)
        return

    if chat.type != ChatType.CHANNEL:
        if new.status in (ChatMemberStatus.MEMBER, ChatMemberStatus.ADMINISTRATOR):
            try:
                await chat.leave()
            except TelegramError as err:
                log.warning("Could not leave chat %s: %s", chat.id, err)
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
        try:
            await chat.leave()
        except TelegramError:
            pass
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
        f"Batch: {batch_size(config)} photo(s) every {config['batch_interval_minutes']:g} min",
        f"Face filter: {faces}",
    ]
    resume = paused_until()
    if resume:
        lines.append(f"Unsplash pause until {resume:%H:%M}")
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
                InlineKeyboardButton(f"{batch_size(config)} photo(s)", callback_data="noop"),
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
    chat_id = config["_channel_id"] or OWNER_ID
    try:
        status = await post_batch(bot, chat_id, config, topic)
    except requests.HTTPError as err:
        return f"Unsplash API error: {err}"
    except TelegramError as err:
        return f"Telegram error: {err.message}"

    if status == "ok":
        return "Batch sent." if config["_channel_id"] else "Batch sent here (no channel connected)."
    resume = paused_until()
    return {
        "paused": (
            f"Unsplash limit reached, resuming at {resume:%H:%M}."
            if resume
            else "Unsplash limit reached, try again later."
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
        f"Posting ON: {batch_size(config)} photo(s) every {config['batch_interval_minutes']:g} min."
    )


async def cmd_stop_posting(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await asyncio.to_thread(STORE.update_settings, enabled=False)
    await update.message.reply_text("Posting paused. /start_posting to resume.")


async def cmd_send_new_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    config = await asyncio.to_thread(load_config)
    topic = " ".join(context.args).strip() if context.args else None
    await update.message.reply_text(await send_now(context.bot, config, topic))


HELP_TEXT = (
    "Panel: /start\n"
    "Channel: /connect, /disconnect\n"
    "Posting: /start_posting, /stop_posting, /send_new_image [topic_or_query]\n\n"
    "Config (stored in Redis, applied on the next batch):\n"
    "/config - download unsplash_config.json. Edit and send back to replace.\n"
    "/set <key> <value> - e.g. /set batch_size 1, /set face_min_score 0.6\n"
    "/add <key> <item> - add to a list, e.g. /add exclude_words selfie\n"
    "/remove <key> <item> - remove from a list\n"
    "Search queries live in groups: /add query_groups.analog_film pinhole camera, "
    "/remove query_groups.sky_light pastel sky\n"
    "/resetconfig confirm - back to the starting config"
)


def _parse_value(raw: str, reference):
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
        filename="unsplash_config.json",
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
        await query.answer()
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
    if not UNSPLASH_ACCESS_KEY:
        raise RuntimeError("Missing API_ACCESS_KEY (or UNSPLASH_ACCESS_KEY) in environment.")

    config = load_config()
    if config.get("exclude_faces", True) and not HAS_CV2:
        log.warning(
            "Visual face filtering is enabled, but OpenCV is not installed. "
            "Run: pip install opencv-python-headless"
        )
    if ALLOWED_CHANNEL is not None:
        log.info("Locked to channel %s and owner %s", ALLOWED_CHANNEL, OWNER_ID)
    else:
        log.info("Locked to owner %s (any channel the owner adds the bot to)", OWNER_ID)

    bot_token = os.environ.get("UNSPLASH_BOT_TOKEN") or os.environ["BOT_TOKEN"]
    app = (
        Application.builder()
        .token(bot_token)
        .connect_timeout(15)
        .read_timeout(30)
        .write_timeout(60)
        .pool_timeout(15)
        .build()
    )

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
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(
        ChatMemberHandler(on_my_chat_member, ChatMemberHandler.MY_CHAT_MEMBER)
    )

    schedule_batch_job(app, float(config["batch_interval_minutes"]))

    _start_health_server()
    log.info("Unsplash bot started (batch every %s min)", config["batch_interval_minutes"])
    app.run_polling(
        allowed_updates=["message", "callback_query", "my_chat_member"],
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()