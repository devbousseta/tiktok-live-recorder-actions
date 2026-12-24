import http.cookiejar
import io
import json
import logging
import os
import random
import re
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
logger = logging.getLogger("tiktok-live-recorder-once")

TIKTOK_USERNAME = os.getenv("TIKTOK_USERNAME", "").strip().lstrip("@")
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

STATUS_FILE_IN_REPO = "status.json"
STATUS_HEARTBEAT_SECONDS = 45
MAX_JOB_MINUTES = 350

COOKIES_PATH = Path("/tmp/cookies.txt")
RECORDINGS_DIR = Path("/tmp/recordings")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# Gracefully handle SIGTERM/SIGINT (e.g., before GitHub Actions job timeout)
active_process: Optional[subprocess.Popen] = None
stop_event = threading.Event()
status_lock = threading.Lock()
interrupted = False

hf_api: Optional[HfApi] = HfApi(token=HF_TOKEN) if HF_TOKEN else None

# Persistent status fields carried across updates inside a single run
run_status = {
    "state": "starting",
    "username": TIKTOK_USERNAME,
    "repo_id": HF_REPO_ID,
    "folder": HF_FOLDER,
    "check_interval": CHECK_INTERVAL,
    "max_watch_seconds": MAX_WATCH_SECONDS,
    "max_job_minutes": MAX_JOB_MINUTES,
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
}


def load_previous_status() -> None:
    """Seed last upload metadata from existing status.json in HF Dataset if present."""
    if not HF_TOKEN or not HF_REPO_ID:
        return
    try:
        url = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main/{STATUS_FILE_IN_REPO}"
        resp = requests.get(url, headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=15)
        if resp.status_code == 200:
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
    except Exception as exc:
        logger.debug("Could not load previous status.json (%s)", exc)


def publish_status(**updates) -> None:
    """Merge updates into run_status and upload status.json to HF Dataset (best-effort)."""
    if hf_api is None or not HF_REPO_ID:
        return
    with status_lock:
        run_status.update(updates)
        run_status["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(run_status, ensure_ascii=False, indent=2).encode("utf-8")

    try:
        hf_api.upload_file(
            path_or_fileobj=io.BytesIO(payload),
            path_in_repo=STATUS_FILE_IN_REPO,
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message=f"Status update: {run_status.get('state')}",
        )
    except Exception as exc:
        logger.warning("Failed to publish status.json (non-fatal): %s", exc)


def handle_signal(signum, _frame):
    global interrupted
    interrupted = True
    stop_event.set()
    logger.warning("Received signal %s; stopping gracefully so any recording can be uploaded.", signum)
    if active_process is not None and active_process.poll() is None:
        try:
            active_process.terminate()
        except OSError:
            pass


signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGINT, handle_signal)


def write_cookies_file() -> int:
    """Write Netscape-format TIKTOK_COOKIES env var to /tmp/cookies.txt."""
    raw = TIKTOK_COOKIES.strip()
    if not raw:
        logger.warning("TIKTOK_COOKIES is empty; proceeding without authentication cookies.")
        return 0

    if "\\n" in raw and "\n" not in raw:
        raw = raw.replace("\\n", "\n")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")

    if not raw.startswith("# Netscape HTTP Cookie File"):
        raw = "# Netscape HTTP Cookie File\n" + raw

    COOKIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    COOKIES_PATH.write_text(raw + "\n", encoding="utf-8")

    count = sum(
        1 for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    logger.info("Saved %d cookies to %s", count, COOKIES_PATH)
    return count


def build_requests_session() -> requests.Session:
    """Build a requests.Session configured with browser headers and TikTok cookies."""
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
    """Inspect TikTok live HTML to determine if live status is active (status == 2)."""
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


def check_is_live(session: requests.Session, username: str) -> tuple[bool, str, bool]:
    """Request the user's TikTok live page. Returns (is_live, reason, should_backoff)."""
    live_url = f"https://www.tiktok.com/@{username}/live"
    resp = session.get(live_url, timeout=30, allow_redirects=True)
    if resp.status_code in (403, 429):
        return False, f"rate_limited_or_blocked (HTTP {resp.status_code})", True
    resp.raise_for_status()
    is_live, reason = extract_live_status(resp.text)
    if reason == "challenge_page_detected":
        return False, reason, True
    return is_live, reason, False


def remux_to_mp4_copy(source_path: Path, target_path: Path) -> Path:
    """Remux recorded media into .mp4 without re-encoding."""
    if source_path == target_path:
        return source_path
    cmd = [
        "ffmpeg",
        "-y",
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
    """Sum/find the current growing file size for the active recording prefix."""
    if not RECORDINGS_DIR.exists():
        return 0
    sizes = [
        p.stat().st_size
        for p in RECORDINGS_DIR.glob(f"{prefix}*")
        if p.is_file()
    ]
    return max(sizes) if sizes else 0


def find_recorded_file(prefix: str, expected_path: Path) -> Optional[Path]:
    """Locate the output video file after yt-dlp finishes."""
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


def record_live(username: str) -> tuple[Optional[Path], int]:
    """Record the active TikTok live stream via yt-dlp without re-encoding. Returns (file_path, duration_s)."""
    global active_process
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    started_dt = datetime.now(timezone.utc)
    started_mono = time.monotonic()
    timestamp = started_dt.strftime("%Y%m%d_%H%M%S")
    prefix = f"{username}_{timestamp}"
    output_path = RECORDINGS_DIR / f"{prefix}.mp4"
    live_url = f"https://www.tiktok.com/@{username}/live"

    cmd = [
        "yt-dlp",
        "-f", "best",
        "--remux-video", "mp4",
        "--no-part",
        "--no-check-certificates",
    ]
    if COOKIES_PATH.exists():
        cmd.extend(["--cookies", str(COOKIES_PATH)])
    cmd.extend(["-o", str(output_path), live_url])

    publish_status(
        state="recording",
        is_live=True,
        recording_started_at=started_dt.isoformat(),
        current_file=output_path.name,
        elapsed_seconds=0,
        file_size_bytes=0,
        file_size_mb=0.0,
        bitrate_mb_per_min=0.0,
        next_check_at=None,
        status_detail="recording_in_progress",
        last_error=None,
    )

    hb_stop = threading.Event()

    def heartbeat_loop():
        while not hb_stop.wait(STATUS_HEARTBEAT_SECONDS):
            elapsed = max(1, int(time.monotonic() - started_mono))
            size_b = current_recording_size_bytes(prefix)
            size_mb = round(size_b / (1024 * 1024), 2)
            rate = round(size_mb / (elapsed / 60.0), 2) if elapsed >= 15 and size_mb > 0 else 0.0
            publish_status(
                state="recording",
                elapsed_seconds=elapsed,
                file_size_bytes=size_b,
                file_size_mb=size_mb,
                bitrate_mb_per_min=rate,
            )

    hb_thread = threading.Thread(target=heartbeat_loop, name="status-heartbeat", daemon=True)
    hb_thread.start()

    logger.info("Starting recording for @%s -> %s", username, output_path)
    try:
        active_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert active_process.stdout is not None
        for line in active_process.stdout:
            cleaned = line.strip()
            if cleaned:
                logger.info("[yt-dlp] %s", cleaned)
        exit_code = active_process.wait()
        logger.info("yt-dlp exited with code %s (interrupted=%s)", exit_code, interrupted)
    finally:
        active_process = None
        hb_stop.set()
        hb_thread.join(timeout=5)

    duration_s = max(1, int(time.monotonic() - started_mono))
    return find_recorded_file(prefix, output_path), duration_s


def upload_and_cleanup(file_path: Path, duration_s: int) -> bool:
    """Upload the recorded file to Hugging Face Dataset and delete local file on success."""
    if hf_api is None or not HF_REPO_ID:
        logger.error("HF_TOKEN or HF_REPO_ID is missing; cannot upload %s", file_path.name)
        publish_status(state="error", last_error="Missing HF_TOKEN or HF_REPO_ID")
        return False

    path_in_repo = f"{HF_FOLDER}/{file_path.name}"
    size_bytes = file_path.stat().st_size
    size_mb = round(size_bytes / (1024 * 1024), 2)

    publish_status(
        state="uploading",
        current_file=file_path.name,
        elapsed_seconds=duration_s,
        file_size_bytes=size_bytes,
        file_size_mb=size_mb,
        status_detail=f"uploading {file_path.name}",
    )

    for attempt in range(1, 4):
        try:
            logger.info(
                "Uploading %s (%.2f MB) to %s/%s (attempt %d/3)...",
                file_path.name,
                size_mb,
                HF_REPO_ID,
                path_in_repo,
                attempt,
            )
            hf_api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=path_in_repo,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"Upload TikTok live recording: {file_path.name}",
            )
            logger.info("Upload succeeded: https://huggingface.co/datasets/%s/blob/main/%s", HF_REPO_ID, path_in_repo)
            file_path.unlink(missing_ok=True)
            logger.info("Deleted local file: %s", file_path)

            publish_status(
                state="idle",
                is_live=False,
                recording_started_at=None,
                current_file=None,
                elapsed_seconds=0,
                file_size_bytes=0,
                file_size_mb=0.0,
                bitrate_mb_per_min=0.0,
                last_uploaded_file=path_in_repo,
                last_upload_at=datetime.now(timezone.utc).isoformat(),
                last_recording_duration_s=duration_s,
                last_recording_size_mb=size_mb,
                status_detail="upload_completed",
                last_error=None,
            )
            return True
        except Exception as exc:
            logger.exception("Upload attempt %d failed: %s", attempt, exc)
            publish_status(last_error=f"Upload attempt {attempt}/3 failed: {exc}")
            if attempt < 3:
                time.sleep(10 * attempt)

    publish_status(state="error", status_detail="upload_failed")
    return False


def main() -> int:
    if not TIKTOK_USERNAME:
        logger.error("TIKTOK_USERNAME environment variable is required.")
        return 1

    logger.info(
        "Starting monitor for @%s | interval=~%ds | window=%ds | target=%s/%s",
        TIKTOK_USERNAME,
        CHECK_INTERVAL,
        MAX_WATCH_SECONDS,
        HF_REPO_ID,
        HF_FOLDER,
    )

    try:
        load_previous_status()
        write_cookies_file()
        session = build_requests_session()
        start_time = time.monotonic()
        check_num = 0

        while not stop_event.is_set():
            check_num += 1
            now_dt = datetime.now(timezone.utc)
            try:
                is_live, reason, should_backoff = check_is_live(session, TIKTOK_USERNAME)
            except Exception as exc:
                logger.error("Check #%d failed for @%s: %s", check_num, TIKTOK_USERNAME, exc)
                elapsed = time.monotonic() - start_time
                publish_status(
                    state="monitoring",
                    check_count=check_num,
                    last_check_at=now_dt.isoformat(),
                    status_detail=f"check_error: {exc}",
                    last_error=str(exc),
                )
                if elapsed + CHECK_INTERVAL > MAX_WATCH_SECONDS:
                    publish_status(state="idle", next_check_at=None)
                    return 1
                wait_s = max(60, CHECK_INTERVAL + random.uniform(-10, 15))
                next_dt = datetime.now(timezone.utc) + timedelta(seconds=wait_s)
                publish_status(next_check_at=next_dt.isoformat())
                logger.info("Waiting %.0fs before retry...", wait_s)
                stop_event.wait(wait_s)
                continue

            logger.info("Check #%d for @%s: is_live=%s (%s)", check_num, TIKTOK_USERNAME, is_live, reason)

            if should_backoff:
                logger.warning("Backing off immediately (%s) to avoid triggering blocks/limits.", reason)
                publish_status(
                    state="rate_limited",
                    check_count=check_num,
                    last_check_at=now_dt.isoformat(),
                    next_check_at=None,
                    is_live=False,
                    status_detail=reason,
                    last_error=reason,
                )
                return 0

            if is_live:
                recorded_file, duration_s = record_live(TIKTOK_USERNAME)
                if recorded_file is None:
                    logger.warning("No recording file was created (stream ended immediately or yt-dlp failed).")
                    publish_status(
                        state="idle",
                        is_live=False,
                        recording_started_at=None,
                        current_file=None,
                        elapsed_seconds=0,
                        file_size_bytes=0,
                        file_size_mb=0.0,
                        bitrate_mb_per_min=0.0,
                        status_detail="no_file_created",
                    )
                    return 0

                size_mb = recorded_file.stat().st_size / (1024 * 1024)
                logger.info("Recording complete: %s (%.2f MB, %ds)", recorded_file.name, size_mb, duration_s)

                uploaded = upload_and_cleanup(recorded_file, duration_s)
                if not uploaded:
                    logger.error("Failed to upload %s to Hugging Face Dataset.", recorded_file.name)
                    return 1
                return 0

            elapsed = time.monotonic() - start_time
            if MAX_WATCH_SECONDS <= 0 or elapsed + CHECK_INTERVAL > MAX_WATCH_SECONDS:
                logger.info(
                    "@%s is still offline after %d check(s) (%.0fs elapsed). Exiting cleanly until next run.",
                    TIKTOK_USERNAME,
                    check_num,
                    elapsed,
                )
                publish_status(
                    state="idle",
                    check_count=check_num,
                    last_check_at=now_dt.isoformat(),
                    next_check_at=None,
                    is_live=False,
                    status_detail=reason,
                    last_error=None,
                )
                return 0

            wait_s = max(60, CHECK_INTERVAL + random.uniform(-10, 15))
            next_dt = datetime.now(timezone.utc) + timedelta(seconds=wait_s)
            publish_status(
                state="monitoring",
                check_count=check_num,
                last_check_at=now_dt.isoformat(),
                next_check_at=next_dt.isoformat(),
                is_live=False,
                status_detail=reason,
                last_error=None,
            )
            logger.info("Offline. Next check in %.0fs...", wait_s)
            stop_event.wait(wait_s)

        return 0
    finally:
        COOKIES_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
