import http.cookiejar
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
from datetime import datetime, timezone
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

try:
    CHECK_INTERVAL = max(60, int(os.getenv("CHECK_INTERVAL", "120").strip()))
except ValueError:
    CHECK_INTERVAL = 120

try:
    MAX_WATCH_SECONDS = max(0, int(os.getenv("MAX_WATCH_SECONDS", "480").strip()))
except ValueError:
    MAX_WATCH_SECONDS = 480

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
interrupted = False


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


def record_live(username: str) -> Optional[Path]:
    """Record the active TikTok live stream via yt-dlp without re-encoding."""
    global active_process
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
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

    return find_recorded_file(prefix, output_path)


def upload_and_cleanup(file_path: Path) -> bool:
    """Upload the recorded file to Hugging Face Dataset and delete local file on success."""
    if not HF_TOKEN or not HF_REPO_ID:
        logger.error("HF_TOKEN or HF_REPO_ID is missing; cannot upload %s", file_path.name)
        return False

    api = HfApi(token=HF_TOKEN)
    path_in_repo = f"{HF_FOLDER}/{file_path.name}"
    size_mb = file_path.stat().st_size / (1024 * 1024)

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
            api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=path_in_repo,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"Upload TikTok live recording: {file_path.name}",
            )
            logger.info("Upload succeeded: https://huggingface.co/datasets/%s/blob/main/%s", HF_REPO_ID, path_in_repo)
            file_path.unlink(missing_ok=True)
            logger.info("Deleted local file: %s", file_path)
            return True
        except Exception as exc:
            logger.exception("Upload attempt %d failed: %s", attempt, exc)
            if attempt < 3:
                time.sleep(10 * attempt)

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
        write_cookies_file()
        session = build_requests_session()
        start_time = time.monotonic()
        check_num = 0

        while not stop_event.is_set():
            check_num += 1
            try:
                is_live, reason, should_backoff = check_is_live(session, TIKTOK_USERNAME)
            except Exception as exc:
                logger.error("Check #%d failed for @%s: %s", check_num, TIKTOK_USERNAME, exc)
                elapsed = time.monotonic() - start_time
                if elapsed + CHECK_INTERVAL > MAX_WATCH_SECONDS:
                    return 1
                wait_s = CHECK_INTERVAL + random.uniform(-10, 15)
                logger.info("Waiting %.0fs before retry...", wait_s)
                stop_event.wait(max(60, wait_s))
                continue

            logger.info("Check #%d for @%s: is_live=%s (%s)", check_num, TIKTOK_USERNAME, is_live, reason)

            if should_backoff:
                logger.warning("Backing off immediately (%s) to avoid triggering blocks/limits.", reason)
                return 0

            if is_live:
                recorded_file = record_live(TIKTOK_USERNAME)
                if recorded_file is None:
                    logger.warning("No recording file was created (stream ended immediately or yt-dlp failed).")
                    return 0

                size_mb = recorded_file.stat().st_size / (1024 * 1024)
                logger.info("Recording complete: %s (%.2f MB)", recorded_file.name, size_mb)

                uploaded = upload_and_cleanup(recorded_file)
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
                return 0

            wait_s = max(60, CHECK_INTERVAL + random.uniform(-10, 15))
            logger.info("Offline. Next check in %.0fs...", wait_s)
            stop_event.wait(wait_s)

        return 0
    finally:
        COOKIES_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
