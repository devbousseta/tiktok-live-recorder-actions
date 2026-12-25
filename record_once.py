import http.cookiejar
import io
import json
import logging
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import requests
from huggingface_hub import HfApi

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("tiktok-live-recorder-multi")

DEFAULT_TIKTOK_USERNAME = os.getenv("TIKTOK_USERNAME", "").strip().lstrip("@")
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_REPO_ID = os.getenv("HF_REPO_ID", "").strip()
HF_FOLDER = os.getenv("HF_FOLDER", "raw_videos").strip().strip("/") or "raw_videos"
TIKTOK_COOKIES = os.getenv("TIKTOK_COOKIES", "")

GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY", "").strip()
GITHUB_RUN_ID = os.getenv("GITHUB_RUN_ID", "").strip()
GITHUB_RUN_NUMBER = os.getenv("GITHUB_RUN_NUMBER", "").strip()
GITHUB_RUN_URL = (
    f"https://github.com/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}"
    if GITHUB_REPOSITORY and GITHUB_RUN_ID
    else None
)

try:
    CHECK_INTERVAL = max(60, int(os.getenv("CHECK_INTERVAL", "120").strip()))
except ValueError:
    CHECK_INTERVAL = 120

try:
    MAX_WATCH_SECONDS = max(0, int(os.getenv("MAX_WATCH_SECONDS", "480").strip()))
except ValueError:
    MAX_WATCH_SECONDS = 480

CONFIG_FILE_IN_REPO = "config.json"
COOKIES_FILE_IN_REPO = "cookies.txt"
STATUS_FILE_IN_REPO = "status.json"
CONTROL_POLL_SECONDS = 15
STATUS_HEARTBEAT_SECONDS = 45
MAX_JOB_MINUTES = 350
SOFT_JOB_LIMIT_SECONDS = 335 * 60  # stop & upload 15 min before GitHub's 350-min hard kill
MAX_CONCURRENT_RECORDINGS = 3
MIN_FREE_DISK_MB = 1500
JOB_START_MONOTONIC = time.monotonic()

COOKIES_PATH = Path("/tmp/cookies.txt")
RECORDINGS_DIR = Path("/tmp/recordings")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

stop_event = threading.Event()
status_lock = threading.Lock()
status_upload_lock = threading.Lock()
procs_lock = threading.Lock()
active_processes: dict[str, subprocess.Popen] = {}
recording_threads: dict[str, threading.Thread] = {}
manual_stop_accounts: set[str] = set()
interrupted = False
last_force_check_seen: Optional[str] = None
last_cookies_updated_seen: Optional[str] = None

hf_api: Optional[HfApi] = HfApi(token=HF_TOKEN) if HF_TOKEN else None

run_status = {
    "state": "starting",
    "username": DEFAULT_TIKTOK_USERNAME,
    "monitored_accounts": [],
    "active_recordings_count": 0,
    "accounts": {},
    "repo_id": HF_REPO_ID,
    "folder": HF_FOLDER,
    "check_interval": CHECK_INTERVAL,
    "max_watch_seconds": MAX_WATCH_SECONDS,
    "max_job_minutes": MAX_JOB_MINUTES,
    "supports_graceful_stop": True,
    "run_id": GITHUB_RUN_ID or None,
    "run_number": GITHUB_RUN_NUMBER or None,
    "run_url": GITHUB_RUN_URL,
    "run_started_at": datetime.now(timezone.utc).isoformat(),
    "updated_at": None,
    "check_count": 0,
    "last_check_at": None,
    "next_check_at": None,
    "status_detail": "initializing",
    "is_live": False,
    "recording_started_at": None,
    "current_file": None,
    "elapsed_seconds": 0,
    "file_size_bytes": 0,
    "file_size_mb": 0.0,
    "bitrate_mb_per_min": 0.0,
    "last_uploaded_file": None,
    "last_upload_at": None,
    "last_recording_duration_s": None,
    "last_recording_size_mb": None,
    "last_error": None,
    "cookies_source": None,
    "cookies_count": 0,
    "sessionid_expires_at": None,
    "sessionid_days_left": None,
}


def sanitize_username(raw: str) -> str:
    cleaned = raw.strip().lstrip("@")
    cleaned = re.sub(r"[^a-zA-Z0-9._]", "", cleaned)
    return cleaned


def default_account_entry(username: str, enabled: bool = True) -> dict:
    return {
        "username": username,
        "enabled": enabled,
        "state": "idle" if enabled else "paused",
        "is_live": False,
        "last_check_at": None,
        "next_check_at": None,
        "status_detail": "pending" if enabled else "paused",
        "recording_started_at": None,
        "current_file": None,
        "elapsed_seconds": 0,
        "file_size_bytes": 0,
        "file_size_mb": 0.0,
        "bitrate_mb_per_min": 0.0,
        "last_uploaded_file": None,
        "last_upload_at": None,
        "last_recording_duration_s": None,
        "last_recording_size_mb": None,
        "last_error": None,
    }


def load_previous_status() -> None:
    """Seed previous account history & last upload metadata from status.json if present."""
    if not HF_TOKEN or not HF_REPO_ID:
        return
    try:
        url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{STATUS_FILE_IN_REPO}?t={int(time.time())}"
        resp = requests.get(url, headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=15)
        if resp.status_code != 200:
            return
        prev = resp.json()
        with status_lock:
            for key in (
                "last_uploaded_file",
                "last_upload_at",
                "last_recording_duration_s",
                "last_recording_size_mb",
            ):
                if prev.get(key) is not None:
                    run_status[key] = prev[key]

            prev_accounts = prev.get("accounts")
            if isinstance(prev_accounts, dict):
                for uname, info in prev_accounts.items():
                    if not isinstance(info, dict):
                        continue
                    entry = default_account_entry(uname, bool(info.get("enabled", True)))
                    for field in (
                        "last_uploaded_file",
                        "last_upload_at",
                        "last_recording_duration_s",
                        "last_recording_size_mb",
                    ):
                        if info.get(field) is not None:
                            entry[field] = info[field]
                    run_status["accounts"][uname] = entry
    except Exception as exc:
        logger.debug("Could not load previous status.json (%s)", exc)


def fetch_config_raw() -> Optional[dict]:
    """Fetch full config.json dict from HF Dataset (accounts, stop_requests, force_check_at)."""
    if not HF_TOKEN or not HF_REPO_ID:
        return None
    try:
        url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{CONFIG_FILE_IN_REPO}?t={time.time()}"
        resp = requests.get(url, headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                return data
    except Exception as exc:
        logger.debug("Could not fetch config.json (%s)", exc)
    return None


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        normalized = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def should_stop_recording(cfg: Optional[dict], username: str, started_dt: datetime) -> bool:
    """Return True if user requested graceful stop for this account or globally after recording started."""
    if not cfg:
        return False
    stop_all_dt = parse_iso_dt(cfg.get("stop_all_at"))
    if stop_all_dt and stop_all_dt >= started_dt:
        return True
    stop_map = cfg.get("stop_requests")
    if isinstance(stop_map, dict):
        for k, val in stop_map.items():
            if k.lower() == username.lower():
                req_dt = parse_iso_dt(val)
                if req_dt and req_dt >= started_dt:
                    return True
    return False


def load_tracked_accounts(cfg: Optional[dict] = None) -> list[dict]:
    """Read enabled/disabled accounts from HF Dataset config.json; fallback to TIKTOK_USERNAME."""
    fallback = []
    if DEFAULT_TIKTOK_USERNAME:
        for part in DEFAULT_TIKTOK_USERNAME.split(","):
            u = sanitize_username(part)
            if u:
                fallback.append({"username": u, "enabled": True})

    data = cfg if cfg is not None else fetch_config_raw()
    if data:
        raw_list = data.get("accounts", [])
        parsed = []
        seen = set()
        for item in raw_list:
            if isinstance(item, str):
                u = sanitize_username(item)
                enabled = True
            elif isinstance(item, dict):
                u = sanitize_username(str(item.get("username", "")))
                enabled = bool(item.get("enabled", True))
            else:
                continue
            key = u.lower()
            if u and key not in seen:
                seen.add(key)
                parsed.append({"username": u, "enabled": enabled})
        if parsed:
            return parsed

    return fallback


def recompute_summary_locked() -> None:
    """Refresh top-level backward-compatible summary fields from per-account states."""
    accounts = run_status["accounts"]
    recording = [a for a in accounts.values() if a.get("state") == "recording"]
    uploading = [a for a in accounts.values() if a.get("state") == "uploading"]
    monitoring = [a for a in accounts.values() if a.get("state") == "monitoring"]
    rate_limited = [a for a in accounts.values() if a.get("state") == "rate_limited"]

    run_status["active_recordings_count"] = len(recording)
    run_status["monitored_accounts"] = [
        u for u, a in accounts.items() if a.get("enabled", True)
    ]

    if recording:
        primary = recording[0]
        run_status["state"] = "recording"
        run_status["is_live"] = True
        run_status["username"] = primary["username"]
        run_status["recording_started_at"] = primary.get("recording_started_at")
        run_status["current_file"] = primary.get("current_file")
        run_status["elapsed_seconds"] = primary.get("elapsed_seconds", 0)
        run_status["file_size_bytes"] = primary.get("file_size_bytes", 0)
        run_status["file_size_mb"] = primary.get("file_size_mb", 0.0)
        run_status["bitrate_mb_per_min"] = primary.get("bitrate_mb_per_min", 0.0)
        run_status["status_detail"] = (
            f"recording {len(recording)} stream(s)"
            if len(recording) > 1
            else f"recording @{primary['username']}"
        )
    elif uploading:
        primary = uploading[0]
        run_status["state"] = "uploading"
        run_status["is_live"] = False
        run_status["username"] = primary["username"]
        run_status["current_file"] = primary.get("current_file")
        run_status["elapsed_seconds"] = primary.get("elapsed_seconds", 0)
        run_status["file_size_bytes"] = primary.get("file_size_bytes", 0)
        run_status["file_size_mb"] = primary.get("file_size_mb", 0.0)
        run_status["status_detail"] = f"uploading @{primary['username']}"
    elif monitoring:
        run_status["state"] = "monitoring"
        run_status["is_live"] = False
        run_status["recording_started_at"] = None
        run_status["current_file"] = None
        run_status["elapsed_seconds"] = 0
        run_status["file_size_bytes"] = 0
        run_status["file_size_mb"] = 0.0
        run_status["bitrate_mb_per_min"] = 0.0
        run_status["status_detail"] = f"monitoring {len(monitoring)} account(s)"
    elif rate_limited:
        run_status["state"] = "rate_limited"
        run_status["is_live"] = False
        run_status["status_detail"] = rate_limited[0].get("status_detail", "rate_limited")
    else:
        run_status["state"] = "idle"
        run_status["is_live"] = False
        run_status["recording_started_at"] = None
        run_status["current_file"] = None
        run_status["elapsed_seconds"] = 0
        run_status["file_size_bytes"] = 0
        run_status["file_size_mb"] = 0.0
        run_status["bitrate_mb_per_min"] = 0.0


def publish_status(account: Optional[str] = None, account_updates: Optional[dict] = None, **top_updates) -> None:
    """Update status state safely and upload status.json to HF Dataset (serialized, best-effort)."""
    if hf_api is None or not HF_REPO_ID:
        return

    with status_lock:
        if account:
            entry = run_status["accounts"].setdefault(account, default_account_entry(account))
            if account_updates:
                entry.update(account_updates)
        if top_updates:
            run_status.update(top_updates)
        recompute_summary_locked()
        run_status["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(run_status, ensure_ascii=False, indent=2).encode("utf-8")

    with status_upload_lock:
        try:
            hf_api.upload_file(
                path_or_fileobj=io.BytesIO(payload),
                path_in_repo=STATUS_FILE_IN_REPO,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"Status update: {run_status.get('state')} ({run_status.get('active_recordings_count')} active)",
            )
        except Exception as exc:
            logger.warning("Failed to publish status.json (non-fatal): %s", exc)


def handle_signal(signum, _frame):
    global interrupted
    interrupted = True
    stop_event.set()
    logger.warning("Received signal %s; stopping all active recordings gracefully for upload.", signum)
    with procs_lock:
        for uname, proc in list(active_processes.items()):
            if proc.poll() is None:
                logger.info("Sending SIGTERM to recorder for @%s", uname)
                try:
                    proc.terminate()
                except OSError:
                    pass


signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGINT, handle_signal)


def fetch_hf_cookies_text() -> Optional[str]:
    """Fetch cookies.txt from private HF Dataset if uploaded from the dashboard."""
    if not HF_TOKEN or not HF_REPO_ID:
        return None
    try:
        url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{COOKIES_FILE_IN_REPO}?t={time.time()}"
        resp = requests.get(url, headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=15)
        if resp.status_code == 200 and resp.text.strip():
            return resp.text
    except Exception as exc:
        logger.debug("Could not fetch cookies.txt from HF Dataset (%s)", exc)
    return None


def parse_cookies_metadata(raw_text: str) -> dict:
    """Extract ONLY non-sensitive metadata (count & sessionid expiry) from Netscape cookies."""
    count = 0
    session_exp_ts = None
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("\t")
        count += 1
        if len(parts) >= 7 and parts[5] in ("sessionid", "sessionid_ss"):
            try:
                ts = int(parts[4])
                if ts > 0:
                    session_exp_ts = ts
            except ValueError:
                pass
    expires_at = None
    days_left = None
    if session_exp_ts:
        dt = datetime.fromtimestamp(session_exp_ts, tz=timezone.utc)
        expires_at = dt.isoformat()
        days_left = (dt - datetime.now(timezone.utc)).days
    return {
        "cookies_count": count,
        "sessionid_expires_at": expires_at,
        "sessionid_days_left": days_left,
    }


def write_cookies_file() -> int:
    """Load cookies from private HF Dataset cookies.txt (preferred) or TIKTOK_COOKIES secret."""
    hf_raw = fetch_hf_cookies_text()
    if hf_raw:
        raw = hf_raw.strip()
        source = "hf_dataset"
    else:
        raw = TIKTOK_COOKIES.strip()
        source = "github_secret" if raw else "none"

    if not raw:
        logger.warning("No TikTok cookies found in HF Dataset or TIKTOK_COOKIES secret.")
        with status_lock:
            run_status["cookies_source"] = "none"
            run_status["cookies_count"] = 0
            run_status["sessionid_expires_at"] = None
            run_status["sessionid_days_left"] = None
        return 0

    if "\\n" in raw and "\n" not in raw:
        raw = raw.replace("\\n", "\n")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")

    if not raw.startswith("# Netscape HTTP Cookie File"):
        raw = "# Netscape HTTP Cookie File\n" + raw

    COOKIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    COOKIES_PATH.write_text(raw + "\n", encoding="utf-8")

    meta = parse_cookies_metadata(raw)
    with status_lock:
        run_status["cookies_source"] = source
        run_status["cookies_count"] = meta["cookies_count"]
        run_status["sessionid_expires_at"] = meta["sessionid_expires_at"]
        run_status["sessionid_days_left"] = meta["sessionid_days_left"]

    logger.info(
        "Saved %d cookies to %s (source=%s, sessionid_days_left=%s)",
        meta["cookies_count"],
        COOKIES_PATH,
        source,
        meta["sessionid_days_left"],
    )
    return meta["cookies_count"]


def build_requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.tiktok.com/",
            "Upgrade-Insecure-Requests": "1",
        }
    )

    if COOKIES_PATH.exists():
        try:
            jar = http.cookiejar.MozillaCookieJar(str(COOKIES_PATH))
            jar.load(ignore_discard=True, ignore_expires=True)
            session.cookies = jar
        except Exception as exc:
            logger.warning("Cookie jar load warning (%s); falling back to manual parser.", exc)
            for line in COOKIES_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 7:
                    domain, _, path, secure, _, name, value = parts[:7]
                    session.cookies.set(
                        name,
                        value,
                        domain=domain,
                        path=path,
                        secure=secure.upper() == "TRUE",
                    )
    return session


def extract_live_status(html: str) -> tuple[bool, str]:
    script_patterns = [
        r'<script[^>]+id="SIGI_STATE"[^>]*>(.*?)</script>',
        r'<script[^>]+id="__UNIVERSAL_DATA_FOR_REHYDRATION__"[^>]*>(.*?)</script>',
    ]
    for pattern in script_patterns:
        match = re.search(pattern, html, re.DOTALL)
        if not match:
            continue
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue

        live_room = (
            data.get("LiveRoom", {})
            .get("liveRoomUserInfo", {})
            .get("liveRoom", {})
        )
        if isinstance(live_room, dict) and "status" in live_room:
            room_status = live_room.get("status")
            return room_status == 2, f"SIGI_STATE liveRoom.status={room_status}"

        scope = data.get("__DEFAULT_SCOPE__", {})
        for key in ("webapp.live-detail", "webapp.user-detail"):
            sub = scope.get(key, {})
            if isinstance(sub, dict):
                room_info = sub.get("liveRoom", {}) or sub.get("roomInfo", {})
                if isinstance(room_info, dict) and "status" in room_info:
                    room_status = room_info.get("status")
                    return room_status == 2, f"{key}.status={room_status}"

    room_match = re.search(r'"liveRoom"\s*:\s*\{[^{}]{0,400}?"status"\s*:\s*(\d+)', html)
    if room_match:
        room_status = int(room_match.group(1))
        return room_status == 2, f"liveRoom.status={room_status}"

    if re.search(r'"status"\s*:\s*2\b', html):
        return True, 'found "status":2 in HTML'

    lowered = html.lower()
    if any(marker in lowered for marker in ("verify to continue", "captcha", "security check")):
        return False, "challenge_page_detected"

    return False, "offline"


def pick_best_stream_url(live_room: dict) -> Optional[str]:
    """Select the highest-quality video+audio stream URL (skipping audio-only 'ao') from api-live JSON."""
    sd_raw = (
        live_room.get("streamData", {})
        .get("pull_data", {})
        .get("stream_data")
    )
    if not sd_raw:
        return None
    try:
        parsed = json.loads(sd_raw)
    except (json.JSONDecodeError, TypeError):
        return None

    data_map = parsed.get("data", {})
    if not isinstance(data_map, dict) or not data_map:
        return None

    # Preferred quality order (highest video quality first; ignore audio-only 'ao')
    priority = ["origin", "uhd", "hd", "sd", "ld"]
    candidates = [q for q in priority if q in data_map]
    # Add any other non-audio-only quality keys
    for q in data_map.keys():
        if q != "ao" and q not in candidates:
            candidates.append(q)

    for q in candidates:
        main = data_map.get(q, {}).get("main", {})
        # Prefer FLV (reliable continuous stream for TikTok Live) then HLS
        for key in ("flv", "hls"):
            url = main.get(key)
            if url:
                return url
    return None


def check_is_live(session: requests.Session, username: str) -> tuple[bool, str, bool, Optional[str], Optional[str]]:
    """
    Check live status via TikTok's official JSON API first (api-live/user/room),
    falling back to the HTML /live page if needed.
    Returns (is_live, reason, should_backoff, direct_stream_url, room_id).
    """
    api_url = f"https://www.tiktok.com/api-live/user/room/?aid=1988&sourceType=54&uniqueId={username}"
    try:
        api_resp = session.get(
            api_url,
            timeout=25,
            headers={
                "Accept": "application/json, text/plain, */*",
                "Referer": f"https://www.tiktok.com/@{username}/live",
            },
        )
        if api_resp.status_code in (403, 429):
            return False, f"rate_limited_or_blocked (HTTP {api_resp.status_code})", True, None, None
        if api_resp.status_code == 200 and api_resp.text.strip().startswith("{"):
            payload = api_resp.json()
            data = payload.get("data") or {}
            live_room = data.get("liveRoom") or {}
            user_info = data.get("user") or {}
            room_status = live_room.get("status")
            if room_status is None:
                room_status = user_info.get("status")
            if room_status is not None:
                is_live = int(room_status) == 2
                stream_url = pick_best_stream_url(live_room) if is_live else None
                room_id = str(user_info.get("roomId") or live_room.get("roomId") or "").strip() or None
                reason = f"api_live status={room_status}" + (f" room={room_id}" if is_live and room_id else "")
                return is_live, reason, False, stream_url, (room_id if is_live else None)
    except Exception as exc:
        logger.warning("[@%s] api-live check failed (%s); falling back to HTML check.", username, exc)

    live_url = f"https://www.tiktok.com/@{username}/live"
    resp = session.get(live_url, timeout=30, allow_redirects=True)
    if resp.status_code in (403, 429):
        return False, f"rate_limited_or_blocked (HTTP {resp.status_code})", True, None, None
    resp.raise_for_status()
    if "SlardarWAF" in resp.text and "SIGI_STATE" not in resp.text:
        return False, "waf_challenge_on_html", False, None, None
    is_live, reason = extract_live_status(resp.text)
    if reason == "challenge_page_detected":
        return False, reason, True, None, None
    return is_live, reason, False, None, None


def remux_to_mp4_copy(source_path: Path, target_path: Path) -> Path:
    if source_path == target_path:
        return source_path
    cmd = [
        "ffmpeg", "-y",
        "-i", str(source_path),
        "-c", "copy",
        "-movflags", "+faststart",
        str(target_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode == 0 and target_path.exists() and target_path.stat().st_size > 0:
        source_path.unlink(missing_ok=True)
        return target_path
    logger.warning("ffmpeg remux failed (%s); keeping %s", res.stderr[-300:], source_path.name)
    return source_path


def current_recording_size_bytes(prefix: str) -> int:
    if not RECORDINGS_DIR.exists():
        return 0
    sizes = [
        p.stat().st_size
        for p in RECORDINGS_DIR.glob(f"{prefix}*")
        if p.is_file()
    ]
    return max(sizes) if sizes else 0


def find_recorded_file(prefix: str, expected_path: Path) -> Optional[Path]:
    if expected_path.exists() and expected_path.stat().st_size > 0:
        return expected_path

    candidates = [
        p for p in RECORDINGS_DIR.glob(f"{prefix}*")
        if p.is_file() and p.stat().st_size > 0
    ]
    if not candidates:
        return None
    largest = max(candidates, key=lambda p: p.stat().st_size)
    if largest.suffix.lower() != ".mp4":
        return remux_to_mp4_copy(largest, expected_path)
    return largest


def free_disk_mb() -> float:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(str(RECORDINGS_DIR)).free / (1024 * 1024)


def resolve_room_folder_and_part(username: str, date_folder: str, room_id: Optional[str]) -> tuple[str, int]:
    """
    Find the target subfolder in HF Dataset and next sequential part number for the same live room_id.
    Uses raw_videos/{username}/{YYYY-MM-DD}/live_{room_id}/ so split clips from one live stay together.
    """
    if not room_id:
        return f"{HF_FOLDER}/{username}/{date_folder}", 1

    clean_room = re.sub(r"[^0-9a-zA-Z_-]", "", str(room_id))
    folder_prefix = f"{HF_FOLDER}/{username}/{date_folder}/live_{clean_room}"
    if not HF_TOKEN or not HF_REPO_ID:
        return folder_prefix, 1

    try:
        # Check if this room_id already started on an earlier date folder (e.g., crossed midnight UTC)
        url = f"https://huggingface.co/api/datasets/{HF_REPO_ID}/tree/main/{HF_FOLDER}/{username}?recursive=true&t={time.time()}"
        resp = requests.get(url, headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=15)
        if resp.status_code == 200:
            items = resp.json()
            matching = [
                it.get("path", "") for it in (items if isinstance(items, list) else [])
                if it.get("type") == "file" and f"/live_{clean_room}/" in it.get("path", "")
            ]
            if matching:
                # Reuse existing room folder (keeps midnight-crossing parts in the same live folder!)
                existing_folder = "/".join(matching[0].split("/")[:-1])
                max_part = 0
                for p in matching:
                    m = re.search(r"_part(\d+)\.", p)
                    if m:
                        max_part = max(max_part, int(m.group(1)))
                next_part = max(max_part, len(matching)) + 1
                return existing_folder, next_part
    except Exception as exc:
        logger.debug("[@%s] Could not inspect existing room folder (%s)", username, exc)

    return folder_prefix, 1


def upload_and_cleanup(
    username: str,
    file_path: Path,
    duration_s: int,
    target_folder: Optional[str] = None,
) -> bool:
    if hf_api is None or not HF_REPO_ID:
        logger.error("HF_TOKEN or HF_REPO_ID is missing; cannot upload %s", file_path.name)
        publish_status(
            account=username,
            account_updates={"state": "error", "last_error": "Missing HF_TOKEN or HF_REPO_ID"},
        )
        return False

    folder = target_folder or f"{HF_FOLDER}/{username}/{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    path_in_repo = f"{folder}/{file_path.name}"
    size_bytes = file_path.stat().st_size
    size_mb = round(size_bytes / (1024 * 1024), 2)

    publish_status(
        account=username,
        account_updates={
            "state": "uploading",
            "current_file": file_path.name,
            "elapsed_seconds": duration_s,
            "file_size_bytes": size_bytes,
            "file_size_mb": size_mb,
            "status_detail": f"uploading {file_path.name}",
        },
    )

    for attempt in range(1, 4):
        try:
            logger.info(
                "[@%s] Uploading %s (%.2f MB) to %s/%s (attempt %d/3)...",
                username, file_path.name, size_mb, HF_REPO_ID, path_in_repo, attempt,
            )
            hf_api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=path_in_repo,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"Upload TikTok live recording: {file_path.name}",
            )
            logger.info("[@%s] Upload succeeded: %s/%s", username, HF_REPO_ID, path_in_repo)
            file_path.unlink(missing_ok=True)
            now_iso = datetime.now(timezone.utc).isoformat()
            publish_status(
                account=username,
                account_updates={
                    "state": "idle",
                    "is_live": False,
                    "recording_started_at": None,
                    "current_file": None,
                    "elapsed_seconds": 0,
                    "file_size_bytes": 0,
                    "file_size_mb": 0.0,
                    "bitrate_mb_per_min": 0.0,
                    "last_uploaded_file": path_in_repo,
                    "last_upload_at": now_iso,
                    "last_recording_duration_s": duration_s,
                    "last_recording_size_mb": size_mb,
                    "status_detail": "upload_completed",
                    "last_error": None,
                },
                last_uploaded_file=path_in_repo,
                last_upload_at=now_iso,
                last_recording_duration_s=duration_s,
                last_recording_size_mb=size_mb,
            )
            return True
        except Exception as exc:
            logger.exception("[@%s] Upload attempt %d failed: %s", username, attempt, exc)
            publish_status(
                account=username,
                account_updates={"last_error": f"Upload attempt {attempt}/3 failed: {exc}"},
            )
            if attempt < 3:
                time.sleep(10 * attempt)

    publish_status(
        account=username,
        account_updates={"state": "error", "status_detail": "upload_failed"},
    )
    return False


def record_and_upload_worker(
    username: str,
    direct_stream_url: Optional[str] = None,
    room_id: Optional[str] = None,
) -> None:
    """Thread worker: record one account's live stream, publish heartbeats, then upload & delete."""
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    started_dt = datetime.now(timezone.utc)
    started_mono = time.monotonic()
    timestamp = started_dt.strftime("%Y%m%d_%H%M%S")
    date_folder = started_dt.strftime("%Y-%m-%d")
    target_folder, part_num = resolve_room_folder_and_part(username, date_folder, room_id)
    part_suffix = f"_part{part_num:02d}" if room_id else ""
    prefix = f"{username}_{timestamp}{part_suffix}"
    output_path = RECORDINGS_DIR / f"{prefix}.mp4"
    live_url = f"https://www.tiktok.com/@{username}/live"

    # Build recording commands: prefer yt-dlp on direct stream URL (fast, immune to HTML WAF),
    # or yt-dlp on live page URL, with ffmpeg stream-copy fallback.
    primary_target = direct_stream_url or live_url
    ytdlp_cmd = [
        "yt-dlp",
        "-f", "best",
        "--remux-video", "mp4",
        "--no-part",
        "--no-check-certificates",
        "--socket-timeout", "60",
        "--retries", "15",
        "--fragment-retries", "15",
        "--retry-sleep", "2",
    ]
    if COOKIES_PATH.exists():
        ytdlp_cmd.extend(["--cookies", str(COOKIES_PATH)])
    ytdlp_cmd.extend(["-o", str(output_path), primary_target])

    publish_status(
        account=username,
        account_updates={
            "state": "recording",
            "is_live": True,
            "recording_started_at": started_dt.isoformat(),
            "current_file": output_path.name,
            "elapsed_seconds": 0,
            "file_size_bytes": 0,
            "file_size_mb": 0.0,
            "bitrate_mb_per_min": 0.0,
            "next_check_at": None,
            "status_detail": "recording_in_progress",
            "last_error": None,
        },
    )

    hb_stop = threading.Event()

    def terminate_this_recording():
        manual_stop_accounts.add(username)
        with procs_lock:
            p = active_processes.get(username)
        if p is not None and p.poll() is None:
            logger.info("[@%s] Graceful stop requested via dashboard — finalizing file for upload...", username)
            publish_status(
                account=username,
                account_updates={"status_detail": "stopping_and_saving"},
            )
            try:
                p.terminate()
            except OSError:
                pass
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                logger.warning("[@%s] Process did not exit after SIGTERM; sending SIGKILL.", username)
                try:
                    p.kill()
                except OSError:
                    pass

    def heartbeat():
        last_hb = time.monotonic()
        while not hb_stop.wait(CONTROL_POLL_SECONDS):
            # Proactively stop & upload before GitHub's 350-min hard limit kills the runner
            if time.monotonic() - JOB_START_MONOTONIC >= SOFT_JOB_LIMIT_SECONDS:
                logger.warning("[@%s] Approaching GitHub Actions 350-min limit; stopping gracefully to upload!", username)
                terminate_this_recording()
                return

            cfg = fetch_config_raw()
            if should_stop_recording(cfg, username, started_dt):
                terminate_this_recording()
                return

            if time.monotonic() - last_hb >= STATUS_HEARTBEAT_SECONDS:
                last_hb = time.monotonic()
                elapsed = max(1, int(time.monotonic() - started_mono))
                size_b = current_recording_size_bytes(prefix)
                size_mb = round(size_b / (1024 * 1024), 2)
                rate = round(size_mb / (elapsed / 60.0), 2) if elapsed >= 15 and size_mb > 0 else 0.0
                publish_status(
                    account=username,
                    account_updates={
                        "state": "recording",
                        "elapsed_seconds": elapsed,
                        "file_size_bytes": size_b,
                        "file_size_mb": size_mb,
                        "bitrate_mb_per_min": rate,
                    },
                )

    hb_thread = threading.Thread(target=heartbeat, name=f"hb-{username}", daemon=True)
    hb_thread.start()

    def run_cmd(cmd: list[str], label: str) -> int:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with procs_lock:
            active_processes[username] = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                cleaned = line.strip()
                if cleaned:
                    logger.info("[%s @%s] %s", label, username, cleaned)
            return proc.wait()
        finally:
            with procs_lock:
                active_processes.pop(username, None)

    logger.info(
        "[@%s] Starting recording (%s) -> %s",
        username,
        "direct stream" if direct_stream_url else "live page",
        output_path,
    )
    try:
        exit_code = run_cmd(ytdlp_cmd, "yt-dlp")
        logger.info("[@%s] yt-dlp exited with code %s (interrupted=%s)", username, exit_code, interrupted)

        # Fallback: direct ffmpeg stream-copy if yt-dlp produced no file and we have a stream URL
        was_stopped = interrupted or (username in manual_stop_accounts)
        if not was_stopped and direct_stream_url and find_recorded_file(prefix, output_path) is None:
            logger.warning("[@%s] yt-dlp produced no file; falling back to ffmpeg stream copy.", username)
            raw_ext = ".flv" if ".flv" in direct_stream_url.lower() else ".mp4"
            raw_out = RECORDINGS_DIR / f"{prefix}_raw{raw_ext}"
            ff_cmd = [
                "ffmpeg", "-y",
                "-reconnect", "1",
                "-reconnect_streamed", "1",
                "-reconnect_delay_max", "5",
                "-rw_timeout", "60000000",
                "-headers", f"User-Agent: {USER_AGENT}\r\nReferer: https://www.tiktok.com/\r\n",
                "-i", direct_stream_url,
                "-c", "copy",
                str(raw_out),
            ]
            ff_code = run_cmd(ff_cmd, "ffmpeg")
            logger.info("[@%s] ffmpeg exited with code %s", username, ff_code)
    except Exception as exc:
        logger.exception("[@%s] Recording error: %s", username, exc)
        publish_status(account=username, account_updates={"last_error": f"Recording error: {exc}"})
    finally:
        hb_stop.set()
        hb_thread.join(timeout=5)

    duration_s = max(1, int(time.monotonic() - started_mono))
    recorded_file = find_recorded_file(prefix, output_path)
    if recorded_file is None:
        logger.warning("[@%s] No recording file produced.", username)
        publish_status(
            account=username,
            account_updates={
                "state": "idle",
                "is_live": False,
                "recording_started_at": None,
                "current_file": None,
                "elapsed_seconds": 0,
                "file_size_bytes": 0,
                "file_size_mb": 0.0,
                "bitrate_mb_per_min": 0.0,
                "status_detail": "no_file_created",
            },
        )
        return

    size_mb = recorded_file.stat().st_size / (1024 * 1024)
    logger.info("[@%s] Recording complete: %s (%.2f MB, %ds)", username, recorded_file.name, size_mb, duration_s)
    upload_and_cleanup(username, recorded_file, duration_s, target_folder=target_folder)
    was_manual_stop = username in manual_stop_accounts
    manual_stop_accounts.discard(username)

    # If the stream dropped on its own (not manually stopped), watch up to 60s
    # so brief streamer internet disconnects resume recording immediately.
    if not was_manual_stop and not interrupted and not stop_event.is_set():
        logger.info("[@%s] Checking for up to 60s (fast backoff) in case streamer reconnects...", username)
        reconnect_session = build_requests_session()
        re_deadline = time.monotonic() + 60
        probe_delays = [2, 3, 3, 4, 5, 5, 6, 8, 8, 8, 8]
        probe_idx = 0
        while time.monotonic() < re_deadline and not stop_event.is_set():
            delay = probe_delays[min(probe_idx, len(probe_delays) - 1)]
            probe_idx += 1
            stop_event.wait(delay)
            if stop_event.is_set():
                break
            cfg = fetch_config_raw()
            accs = load_tracked_accounts(cfg)
            still_enabled = any(a["username"].lower() == username.lower() and a["enabled"] for a in accs)
            if not still_enabled or should_stop_recording(cfg, username, started_dt):
                break
            try:
                is_live_again, reason, should_backoff, next_url, next_room_id = check_is_live(reconnect_session, username)
                logger.info("[@%s] Reconnect probe -> live=%s (%s)", username, is_live_again, reason)
                if should_backoff:
                    break
                if is_live_again:
                    logger.info("[@%s] Streamer reconnected within 60s! Resuming recording...", username)
                    record_and_upload_worker(username, next_url, next_room_id or room_id)
                    return
            except Exception as exc:
                logger.debug("[@%s] Reconnect probe failed: %s", username, exc)


def active_recording_count() -> int:
    alive = [u for u, t in list(recording_threads.items()) if t.is_alive()]
    for u in list(recording_threads.keys()):
        if u not in alive:
            recording_threads.pop(u, None)
    return len(alive)


def main() -> int:
    global last_force_check_seen, last_cookies_updated_seen
    logger.info(
        "Starting multi-account monitor | interval=~%ds | window=%ds | max_concurrent=%d | target=%s/%s",
        CHECK_INTERVAL,
        MAX_WATCH_SECONDS,
        MAX_CONCURRENT_RECORDINGS,
        HF_REPO_ID,
        HF_FOLDER,
    )

    try:
        load_previous_status()
        write_cookies_file()
        session = build_requests_session()
        start_time = time.monotonic()
        check_round = 0

        while not stop_event.is_set():
            check_round += 1
            cfg_raw = fetch_config_raw()
            if cfg_raw:
                if cfg_raw.get("force_check_at"):
                    last_force_check_seen = cfg_raw.get("force_check_at")
                c_upd = cfg_raw.get("cookies_updated_at")
                if c_upd and c_upd != last_cookies_updated_seen:
                    if last_cookies_updated_seen is not None:
                        logger.info("New cookies_updated_at detected (%s); reloading cookies...", c_upd)
                        write_cookies_file()
                        session = build_requests_session()
                    last_cookies_updated_seen = c_upd
            accounts_cfg = load_tracked_accounts(cfg_raw)
            if not accounts_cfg:
                logger.error("No TikTok accounts configured (config.json empty and TIKTOK_USERNAME unset).")
                publish_status(state="error", status_detail="no_accounts_configured", last_error="No accounts configured")
                return 1

            # Sync configured accounts into run_status
            configured_names = {a["username"] for a in accounts_cfg}
            with status_lock:
                for uname in list(run_status["accounts"].keys()):
                    if uname not in configured_names and uname not in recording_threads:
                        run_status["accounts"].pop(uname, None)
                for cfg in accounts_cfg:
                    uname = cfg["username"]
                    entry = run_status["accounts"].setdefault(uname, default_account_entry(uname, cfg["enabled"]))
                    entry["enabled"] = cfg["enabled"]
                    if not cfg["enabled"] and uname not in recording_threads:
                        entry["state"] = "paused"
                        entry["status_detail"] = "paused"
                        entry["next_check_at"] = None

            enabled_accounts = [a["username"] for a in accounts_cfg if a["enabled"]]
            logger.info("Round #%d | enabled accounts: %s", check_round, enabled_accounts)

            rate_limited_hit = False
            for idx, uname in enumerate(enabled_accounts):
                if stop_event.is_set():
                    break
                if uname in recording_threads and recording_threads[uname].is_alive():
                    logger.info("[@%s] Already recording; skipping check.", uname)
                    continue

                if idx > 0:
                    stop_event.wait(random.uniform(3, 6))

                now_dt = datetime.now(timezone.utc)
                try:
                    is_live, reason, should_backoff, direct_stream_url, live_room_id = check_is_live(session, uname)
                except Exception as exc:
                    logger.error("[@%s] Round #%d check error: %s", uname, check_round, exc)
                    publish_status(
                        account=uname,
                        account_updates={
                            "state": "monitoring",
                            "last_check_at": now_dt.isoformat(),
                            "status_detail": f"check_error: {exc}",
                            "last_error": str(exc),
                        },
                        check_count=check_round,
                        last_check_at=now_dt.isoformat(),
                    )
                    continue

                logger.info("[@%s] Round #%d -> is_live=%s (%s)", uname, check_round, is_live, reason)

                if should_backoff:
                    logger.warning("[@%s] Backing off immediately (%s).", uname, reason)
                    publish_status(
                        account=uname,
                        account_updates={
                            "state": "rate_limited",
                            "last_check_at": now_dt.isoformat(),
                            "next_check_at": None,
                            "is_live": False,
                            "status_detail": reason,
                            "last_error": reason,
                        },
                        check_count=check_round,
                        last_check_at=now_dt.isoformat(),
                    )
                    rate_limited_hit = True
                    break

                if is_live:
                    if active_recording_count() >= MAX_CONCURRENT_RECORDINGS:
                        logger.warning("[@%s] Live detected but max concurrent recordings (%d) reached.", uname, MAX_CONCURRENT_RECORDINGS)
                        publish_status(
                            account=uname,
                            account_updates={
                                "state": "monitoring",
                                "is_live": True,
                                "last_check_at": now_dt.isoformat(),
                                "status_detail": "live_waiting_slot",
                            },
                        )
                        continue
                    if free_disk_mb() < MIN_FREE_DISK_MB:
                        logger.warning("[@%s] Low disk space (<%d MB); deferring new recording.", uname, MIN_FREE_DISK_MB)
                        publish_status(
                            account=uname,
                            account_updates={
                                "state": "monitoring",
                                "is_live": True,
                                "last_check_at": now_dt.isoformat(),
                                "status_detail": "low_disk_space",
                            },
                        )
                        continue

                    t = threading.Thread(
                        target=record_and_upload_worker,
                        args=(uname, direct_stream_url, live_room_id),
                        name=f"rec-{uname}",
                        daemon=True,
                    )
                    recording_threads[uname] = t
                    t.start()
                    continue

                publish_status(
                    account=uname,
                    account_updates={
                        "state": "monitoring",
                        "is_live": False,
                        "last_check_at": now_dt.isoformat(),
                        "status_detail": reason,
                        "last_error": None,
                    },
                    check_count=check_round,
                    last_check_at=now_dt.isoformat(),
                )

            # Decide whether to keep polling or wait for active recordings
            elapsed = time.monotonic() - start_time
            ongoing = active_recording_count()

            if rate_limited_hit and ongoing == 0:
                return 0

            if ongoing > 0 and elapsed + CHECK_INTERVAL > MAX_WATCH_SECONDS:
                logger.info("Monitoring window ended, waiting for %d active recording(s) to finish & upload...", ongoing)
                with status_lock:
                    for uname, entry in run_status["accounts"].items():
                        if entry.get("state") == "monitoring":
                            entry["state"] = "idle"
                            entry["next_check_at"] = None
                publish_status(next_check_at=None)
                for uname, t in list(recording_threads.items()):
                    t.join()
                return 0

            if (MAX_WATCH_SECONDS <= 0 or elapsed + CHECK_INTERVAL > MAX_WATCH_SECONDS) and ongoing == 0:
                logger.info("Window finished after %d round(s) (%.0fs). Exiting cleanly.", check_round, elapsed)
                with status_lock:
                    for uname, entry in run_status["accounts"].items():
                        if entry.get("state") == "monitoring":
                            entry["state"] = "idle"
                            entry["next_check_at"] = None
                publish_status(next_check_at=None)
                return 0

            wait_s = max(60, CHECK_INTERVAL + random.uniform(-10, 15))
            next_dt = datetime.now(timezone.utc) + timedelta(seconds=wait_s)
            with status_lock:
                for uname, entry in run_status["accounts"].items():
                    if entry.get("enabled", True) and uname not in recording_threads and entry.get("state") == "monitoring":
                        entry["next_check_at"] = next_dt.isoformat()
            publish_status(next_check_at=next_dt.isoformat())
            logger.info("Sleeping %.0fs before next check round (%d active recording(s))...", wait_s, ongoing)

            # Sleep in short chunks so dashboard "Check Now" wakes us up within ~15s
            sleep_deadline = time.monotonic() + wait_s
            while not stop_event.is_set() and time.monotonic() < sleep_deadline:
                remaining = sleep_deadline - time.monotonic()
                stop_event.wait(min(CONTROL_POLL_SECONDS, max(1.0, remaining)))
                if stop_event.is_set():
                    break
                poll_cfg = fetch_config_raw()
                force_ts = poll_cfg.get("force_check_at") if poll_cfg else None
                if force_ts and force_ts != last_force_check_seen:
                    force_dt = parse_iso_dt(force_ts)
                    run_start_dt = parse_iso_dt(run_status.get("run_started_at"))
                    if force_dt and (run_start_dt is None or force_dt >= run_start_dt):
                        logger.info("Manual 'Check Now' signal received (%s) — checking immediately!", force_ts)
                        last_force_check_seen = force_ts
                        break

        # Wait for graceful upload of any interrupted recordings
        for uname, t in list(recording_threads.items()):
            logger.info("Waiting for @%s recording thread to complete upload...", uname)
            t.join(timeout=180)
        return 0
    finally:
        COOKIES_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
