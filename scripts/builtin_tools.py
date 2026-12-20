# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Built-In Local Utility Tools Suite & Background Timer Manager (Stage 25.3).

Provides zero-arbitrary-shell allowlisted utilities registered into `ToolRegistry`:
- Background countdown timers & wall-clock alarms (`TimerManager`) with gentle
  synthesized chime (`synthesize_timer_expiry_chime`) and idle-listening expiry alerts.
- Side-effect macOS actions (`SIDE_EFFECT`, explicit confirmation-gated):
  - `open_macos_app`       : Open an allowlisted macOS desktop application (`/usr/bin/open -a`).
  - `open_web_url`         : Open a validated `https://` or `http://` URL in default browser.
  - `add_macos_reminder`   : Create an Apple Reminder safely using `osascript` `on run argv` (no string interpolation).
"""

from __future__ import annotations

import argparse
import ast
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Literal
from urllib.parse import urlparse

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

from local_tools import RiskTier, ToolParamSpec, ToolRegistry, ToolSpec


DEFAULT_CLIPBOARD_MAX_CHARS = 1500
DEFAULT_NOTES_LIMIT = 5
MAX_NOTE_FILE_BYTES = 512 * 1024
ALLOWED_NOTE_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst", ".org"})
SKIP_DIR_NAMES = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "models",
    "external",
    "recordings",
    "transcripts",
    "logs",
    "local-data",
    ".mypy_cache",
    ".pytest_cache",
})

PRIVATE_NOTE_NAMES = frozenset({
    "project_handoff_prompt.md", "todo.md", "specifics.md", "commit_commands.txt",
})

TIME_12H_PATTERN = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm)\s*$", re.IGNORECASE)
TIME_24H_PATTERN = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?\s*$")

ALLOWED_MACOS_APPS: dict[str, str] = {
    "safari": "Safari",
    "notes": "Notes",
    "reminders": "Reminders",
    "calendar": "Calendar",
    "calculator": "Calculator",
    "finder": "Finder",
    "music": "Music",
    "apple music": "Music",
    "messages": "Messages",
    "mail": "Mail",
    "preview": "Preview",
    "settings": "System Settings",
    "system settings": "System Settings",
    "clock": "Clock",
    "weather": "Weather",
    "maps": "Maps",
    "activity monitor": "Activity Monitor",
}

ADD_REMINDER_APPLESCRIPT = """
on run argv
    set remTitle to item 1 of argv
    set remNotes to item 2 of argv
    tell application "Reminders"
        if remNotes is not "" then
            make new reminder with properties {name:remTitle, body:remNotes}
        else
            make new reminder with properties {name:remTitle}
        end if
    end tell
end run
""".strip()


def _run_readonly_cmd(argv: list[str], timeout_sec: float = 2.0) -> tuple[int, str, str]:
    """Execute a fixed argument-array macOS utility command without invoking a shell."""
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            shell=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError as err:
        return 127, "", str(err)
    except subprocess.TimeoutExpired:
        return 124, "", f"Command timed out after {timeout_sec:.1f}s"
    except Exception as err:
        return 1, "", str(err)


def _format_duration_human(total_seconds: float) -> str:
    """Format a non-negative duration in seconds into crisp spoken phrasing."""
    secs = max(0, round(total_seconds))
    hours, rem = divmod(secs, 3600)
    minutes, seconds = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("" if hours == 1 else "s"))
    if minutes:
        parts.append(f"{minutes} minute" + ("" if minutes == 1 else "s"))
    if seconds or not parts:
        parts.append(f"{seconds} second" + ("" if seconds == 1 else "s"))
    return " and ".join(parts) if len(parts) == 2 else ", ".join(parts)


def synthesize_timer_expiry_chime(sample_rate: int = 22050) -> np.ndarray:
    """Synthesize a gentle click-free 3-note ascending chime (~480 ms) for timer alerts."""
    freqs = (523.25, 659.25, 783.99)  # C5 -> E5 -> G5 soft harmonic triad
    note_samples = max(1, round(sample_rate * 0.14))
    gap_samples = max(1, round(sample_rate * 0.02))
    gap = np.zeros(gap_samples, dtype=np.float32)

    segments: list[np.ndarray] = []
    for idx, freq in enumerate(freqs):
        t = np.arange(note_samples, dtype=np.float32) / float(sample_rate)
        env = np.hanning(note_samples).astype(np.float32)
        tone = 0.14 * np.sin(2.0 * np.pi * freq * t).astype(np.float32) * env
        segments.append(tone)
        if idx < len(freqs) - 1:
            segments.append(gap)
    return np.concatenate(segments).astype(np.float32)


@dataclass
class TimerEntry:
    """Single scheduled countdown timer or wall-clock alarm."""

    timer_id: int
    kind: Literal["timer", "alarm"]
    label: str
    duration_sec: float
    fire_monotonic: float
    target_iso: str
    target_spoken: str
    created_monotonic: float
    fired: bool = False
    cancelled: bool = False

    def remaining_seconds(self, now_monotonic: float | None = None) -> float:
        """Return non-negative remaining seconds until expiry."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return max(0.0, self.fire_monotonic - now)

    def format_expiry_notice(self) -> str:
        """Format natural spoken alert phrase for Piper TTS announcement."""
        if self.kind == "alarm":
            if self.label and self.label.lower() != "alarm":
                return f"Your {self.target_spoken} alarm for {self.label} is going off."
            return f"Your {self.target_spoken} alarm is going off."

        dur_text = _format_duration_human(self.duration_sec)
        if self.label and self.label.lower() != "timer":
            return f"Time is up for your {dur_text} {self.label} timer."
        return f"Your {dur_text} timer is up."


class TimerManager:
    """Thread-safe in-process scheduler for background countdown timers and alarms."""

    def __init__(
        self,
        *,
        on_expire: Callable[[TimerEntry], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._entries: dict[int, TimerEntry] = {}
        self._handles: dict[int, threading.Timer] = {}
        self._expired_queue: list[TimerEntry] = []
        self.due_event = threading.Event()
        self._on_expire = on_expire
        self._closed = False

    def schedule_timer(self, duration_sec: float, *, label: str = "timer") -> TimerEntry:
        """Schedule a countdown timer firing after `duration_sec` seconds."""
        return self._schedule_entry(kind="timer", duration_sec=duration_sec, label=label)

    def schedule_alarm(self, target_dt: datetime, *, label: str = "alarm") -> TimerEntry:
        """Schedule a wall-clock alarm targeting local datetime `target_dt`."""
        now_dt = datetime.now().astimezone()
        target_local = target_dt if target_dt.tzinfo is not None else target_dt.replace(tzinfo=now_dt.tzinfo)
        delta_sec = max(0.05, (target_local - now_dt).total_seconds())
        return self._schedule_entry(
            kind="alarm",
            duration_sec=delta_sec,
            label=label,
            target_dt_override=target_local,
        )

    def _schedule_entry(
        self,
        *,
        kind: Literal["timer", "alarm"],
        duration_sec: float,
        label: str,
        target_dt_override: datetime | None = None,
    ) -> TimerEntry:
        if not math.isfinite(duration_sec) or not 0 < duration_sec <= threading.TIMEOUT_MAX:
            raise ValueError("Invalid timer duration")
        clean_label = (label or kind).strip() or kind
        now_mono = time.monotonic()
        target_dt = (
            target_dt_override
            if target_dt_override is not None
            else datetime.now().astimezone() + timedelta(seconds=duration_sec)
        )
        spoken_clock = target_dt.strftime("%I:%M %p").lstrip("0")

        with self._lock:
            if self._closed:
                raise RuntimeError("TimerManager is closed.")
            tid = self._next_id
            self._next_id += 1
            entry = TimerEntry(
                timer_id=tid,
                kind=kind,
                label=clean_label,
                duration_sec=float(duration_sec),
                fire_monotonic=now_mono + float(duration_sec),
                target_iso=target_dt.isoformat(timespec="seconds"),
                target_spoken=spoken_clock,
                created_monotonic=now_mono,
            )
            handle = threading.Timer(float(duration_sec), self._handle_fire, args=(tid,))
            handle.daemon = True
            self._entries[tid] = entry
            self._handles[tid] = handle
            try:
                handle.start()
            except BaseException:
                self._handles.pop(tid)
                self._entries.pop(tid)
                raise
            return entry

    def _handle_fire(self, timer_id: int) -> None:
        callback = self._on_expire
        fired_entry: TimerEntry | None = None
        with self._lock:
            entry = self._entries.pop(timer_id, None)
            self._handles.pop(timer_id, None)
            if entry is None or entry.cancelled or entry.fired or self._closed:
                return
            entry.fired = True
            self._expired_queue.append(entry)
            self.due_event.set()
            fired_entry = entry

        if callback is not None and fired_entry is not None:
            try:
                callback(fired_entry)
            except Exception:
                pass

    def list_active(self) -> list[dict[str, Any]]:
        """Return snapshot dicts for all pending non-cancelled timers and alarms."""
        now_mono = time.monotonic()
        with self._lock:
            pending = [
                e for e in self._entries.values() if not e.fired and not e.cancelled
            ]
            pending.sort(key=lambda item: item.fire_monotonic)
            return [
                {
                    "id": e.timer_id,
                    "kind": e.kind,
                    "label": e.label,
                    "remaining_sec": round(e.remaining_seconds(now_mono), 1),
                    "remaining_human": _format_duration_human(e.remaining_seconds(now_mono)),
                    "target_time": e.target_spoken,
                    "target_iso": e.target_iso,
                }
                for e in pending
            ]

    def cancel(self, *, timer_id: int = 0, label: str = "") -> tuple[list[TimerEntry], str]:
        """Cancel active timer(s) by numeric id, label substring, or sole active entry."""
        clean_label = label.strip().lower()
        with self._lock:
            active = [e for e in self._entries.values() if not e.fired and not e.cancelled]
            if not active:
                return [], "No active timers or alarms to cancel."

            matches: list[TimerEntry]
            if timer_id > 0:
                matches = [e for e in active if e.timer_id == timer_id]
            elif clean_label:
                matches = [e for e in active if clean_label in e.label.lower() or clean_label == e.kind]
            elif len(active) == 1:
                matches = active
            else:
                labels = ", ".join(f"{e.label} (#{e.timer_id})" for e in active)
                return [], f"Multiple timers are active ({labels}). Specify a label or ID."

            if not matches:
                return [], "No matching active timer or alarm found."

            for entry in matches:
                entry.cancelled = True
                self._entries.pop(entry.timer_id)
                handle = self._handles.pop(entry.timer_id, None)
                if handle is not None:
                    handle.cancel()

            desc = ", ".join(f"{e.kind} '{e.label}' (#{e.timer_id})" for e in matches)
            return matches, f"Cancelled {desc}."

    def has_pending_expired(self) -> bool:
        """Return True if at least one expired timer waits for spoken notice."""
        with self._lock:
            return bool(self._expired_queue)

    def pop_expired(self) -> list[TimerEntry]:
        """Drain and return all expired entries waiting to be announced."""
        with self._lock:
            if not self._expired_queue:
                self.due_event.clear()
                return []
            items = list(self._expired_queue)
            self._expired_queue.clear()
            self.due_event.clear()
            return items

    def shutdown(self) -> None:
        """Cancel all outstanding background timer handles on session exit."""
        with self._lock:
            self._closed = True
            for handle in self._handles.values():
                handle.cancel()
            self._handles.clear()
            for entry in self._entries.values():
                entry.cancelled = True
            self._entries.clear()
            self._expired_queue.clear()
            self.due_event.clear()


def _parse_local_alarm_time(time_str: str, *, now: datetime | None = None) -> datetime:
    """Parse local 12h/24h time string into the next future local datetime."""
    now_dt = (now or datetime.now().astimezone())
    text = time_str.strip()

    m12 = TIME_12H_PATTERN.fullmatch(text)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2) or 0)
        second = int(m12.group(3) or 0)
        ampm = m12.group(4).lower()
        if not (1 <= hour <= 12 and 0 <= minute <= 59 and 0 <= second <= 59):
            raise ValueError(f"Invalid 12-hour clock time: {time_str!r}")
        if ampm == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    else:
        m24 = TIME_24H_PATTERN.fullmatch(text)
        if not m24:
            raise ValueError(
                f"Unsupported alarm time {time_str!r}; use HH:MM (e.g. '07:30' or '7:30 PM')."
            )
        hour = int(m24.group(1))
        minute = int(m24.group(2))
        second = int(m24.group(3) or 0)

    candidate = now_dt.replace(hour=hour, minute=minute, second=second, microsecond=0)
    if candidate <= now_dt:
        candidate += timedelta(days=1)
    return candidate


def _format_bytes_binary(num_bytes: int) -> tuple[float, str]:
    """Return (gigabytes_decimal_or_gib, human_string) using binary GiB."""
    gib = num_bytes / float(1024**3)
    if gib >= 1.0:
        return round(gib, 1), f"{gib:.1f} GB"
    mib = num_bytes / float(1024**2)
    return round(gib, 3), f"{mib:.0f} MB"


def _detect_wifi_interface() -> str:
    """Resolve primary macOS Wi-Fi BSD device name (typically 'en0')."""
    rc, stdout, _ = _run_readonly_cmd(["/usr/sbin/networksetup", "-listallhardwareports"], timeout_sec=1.5)
    if rc == 0 and stdout:
        lines = stdout.splitlines()
        for idx, line in enumerate(lines):
            if "wi-fi" in line.lower() or "airport" in line.lower():
                for probe in lines[idx + 1 : idx + 4]:
                    if probe.strip().lower().startswith("device:"):
                        dev = probe.split(":", 1)[1].strip()
                        if re.fullmatch(r"en\d{1,2}", dev):
                            return dev
    return "en0"


def _search_workspace_files(
    roots: Sequence[Path],
    query: str,
    limit: int,
) -> dict[str, Any]:
    """Search allowlisted directories for readable markdown/text files matching `query`."""
    clean_query = query.strip()
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9_.-]+", clean_query)]

    resolved_roots: list[Path] = []
    for r in roots:
        try:
            rr = r.resolve()
            if rr.is_dir() and rr not in resolved_roots:
                resolved_roots.append(rr)
        except OSError:
            continue

    candidates: list[Path] = []
    for root in resolved_roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d.casefold() not in SKIP_DIR_NAMES and not d.startswith("."))
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fname.startswith(".") or fname.casefold() in PRIVATE_NOTE_NAMES or fpath.is_symlink():
                    continue
                if fpath.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
                    continue
                try:
                    resolved_file = fpath.resolve()
                    if not resolved_file.is_relative_to(root) or not resolved_file.is_file():
                        continue
                    if resolved_file.stat().st_size > MAX_NOTE_FILE_BYTES:
                        continue
                except OSError:
                    continue
                candidates.append(resolved_file)

    matches: list[dict[str, Any]] = []
    for fpath in candidates:
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel_display = fpath.name
        for root in resolved_roots:
            if fpath.is_relative_to(root):
                rel_display = str(fpath.relative_to(root))
                break

        lines = text.splitlines()
        if not tokens:
            heading = next((ln.lstrip("# ").strip() for ln in lines if ln.strip()), rel_display)
            matches.append({
                "file": rel_display,
                "score": 1,
                "line": 1,
                "snippet": heading[:140],
            })
            continue

        lower_name = rel_display.lower()
        name_score = sum(2 for t in tokens if t in lower_name)
        best_score = name_score
        best_line_num = 1
        best_line_text = next((ln.strip() for ln in lines if ln.strip()), "")

        for idx, line in enumerate(lines, start=1):
            lower_line = line.lower()
            line_score = sum(1 for t in tokens if t in lower_line)
            if clean_query.lower() in lower_line:
                line_score += 2
            total = line_score + name_score
            if line_score > 0 and total > best_score:
                best_score = total
                best_line_num = idx
                best_line_text = line.strip()

        if best_score > 0:
            matches.append({
                "file": rel_display,
                "score": best_score,
                "line": best_line_num,
                "snippet": best_line_text[:180],
            })

    matches.sort(key=lambda item: (-int(item["score"]), str(item["file"])))
    top = matches[:limit]
    if not top:
        summary = (
            f"No workspace or notes files matched '{clean_query}'."
            if clean_query
            else "No readable workspace or notes files were found."
        )
    elif not clean_query:
        names = ", ".join(m["file"] for m in top)
        summary = f"Found {len(matches)} note files; top {len(top)}: {names}."
    else:
        top_desc = "; ".join(f"{m['file']} line {m['line']}: {m['snippet']}" for m in top[:2])
        summary = f"Found {len(matches)} match(es) for '{clean_query}'. Top result: {top_desc}"

    return {
        "query": clean_query,
        "total_files_scanned": len(candidates),
        "total_matches": len(matches),
        "results": top,
        "summary": summary,
    }


def create_builtin_tool_registry(
    *,
    timer_manager: TimerManager | None = None,
    workspace_root: Path | None = None,
    extra_notes_dirs: Sequence[Path] = (),
    now_provider: Callable[[], datetime] | None = None,
    platform_name: str | None = None,
    command_runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
) -> tuple[ToolRegistry, TimerManager]:
    """Build an allowlisted `ToolRegistry` wired with all Stage 25.3-25.4 local utility tools."""
    tm = timer_manager if timer_manager is not None else TimerManager()
    ws_root = (workspace_root if workspace_root is not None else Path(__file__).resolve().parent.parent).resolve()
    search_roots = [ws_root, *extra_notes_dirs]
    exec_cmd = command_runner if command_runner is not None else (lambda argv: _run_readonly_cmd(argv, timeout_sec=3.0))
    registry = ToolRegistry()

    def _get_current_datetime() -> dict[str, Any]:
        now = now_provider() if now_provider is not None else datetime.now().astimezone()
        spoken_time = now.strftime("%I:%M %p").lstrip("0")
        spoken_date = now.strftime("%A, %B %d, %Y").replace(" 0", " ")
        tz_name = now.tzname() or "local time"
        return {
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%Y-%m-%d"),
            "time_12h": spoken_time,
            "time_24h": now.strftime("%H:%M:%S"),
            "timezone": tz_name,
            "summary": f"It is {spoken_date} at {spoken_time} {tz_name}.",
        }

    def _get_battery_status() -> dict[str, Any]:
        rc, out, err = _run_readonly_cmd(["/usr/bin/pmset", "-g", "batt"], timeout_sec=2.0)
        if rc != 0:
            raise RuntimeError(f"Failed to read battery status: {err or 'pmset unavailable'}")
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        power_source = "AC Power" if lines and "ac power" in lines[0].lower() else "Battery Power"
        pct_match = re.search(r"(\d{1,3})%", out)
        if not pct_match:
            return {
                "power_source": power_source,
                "has_battery": False,
                "summary": f"Running on {power_source}; no internal battery reported.",
            }
        percent = int(pct_match.group(1))
        state = "unknown"
        for candidate in ("discharging", "not charging", "charging", "charged", "finishing charge"):
            if candidate in out.lower():
                state = candidate
                break
        rem_match = re.search(r"(\d+:\d+)\s+remaining", out.lower())
        remaining = rem_match.group(1) if rem_match else None
        rem_phrase = f" with {remaining} remaining" if remaining else ""
        return {
            "has_battery": True,
            "percent": percent,
            "power_source": power_source,
            "state": state,
            "remaining": remaining,
            "summary": f"Battery is at {percent}% ({state}) on {power_source}{rem_phrase}.",
        }

    def _get_wifi_status() -> dict[str, Any]:
        iface = _detect_wifi_interface()
        rc_sum, out_sum, _ = _run_readonly_cmd(["/usr/sbin/ipconfig", "getsummary", iface], timeout_sec=2.0)
        ssid: str | None = None
        ssid_redacted = False
        link_active = False

        if rc_sum == 0 and out_sum:
            for line in out_sum.splitlines():
                if ":" not in line:
                    continue
                k, v = [part.strip() for part in line.split(":", 1)]
                if k == "LinkStatusActive":
                    link_active = v.upper() == "TRUE"
                elif k == "SSID":
                    if v == "<redacted>":
                        ssid_redacted = True
                    elif v:
                        ssid = v

        if not ssid and not ssid_redacted:
            rc_net, out_net, _ = _run_readonly_cmd(["/usr/sbin/networksetup", "-getairportnetwork", iface], timeout_sec=1.5)
            if rc_net == 0 and "Current Wi-Fi Network:" in out_net:
                ssid = out_net.split(":", 1)[1].strip()
                link_active = True

        rc_ip, out_ip, _ = _run_readonly_cmd(["/usr/sbin/ipconfig", "getifaddr", iface], timeout_sec=1.5)
        ip_addr = out_ip.strip() if rc_ip == 0 and out_ip.strip() else None
        connected = bool(link_active or ip_addr is not None or ssid)

        if not connected:
            summary = f"Wi-Fi interface {iface} is currently disconnected."
        elif ssid:
            ip_part = f" with IP {ip_addr}" if ip_addr else ""
            summary = f"Connected to Wi-Fi network {ssid} on {iface}{ip_part}."
        else:
            ip_part = f" (IP {ip_addr})" if ip_addr else ""
            summary = (
                f"Wi-Fi is connected on {iface}{ip_part}; "
                "macOS redacts the network SSID for location privacy."
            )

        return {
            "interface": iface,
            "connected": connected,
            "ssid": ssid,
            "ssid_redacted": ssid_redacted,
            "ip_address": ip_addr,
            "summary": summary,
        }

    def _get_disk_space(scope: str = "system") -> dict[str, Any]:
        target_path = ws_root if scope == "workspace" else Path("/System/Volumes/Data")
        if not target_path.exists():
            target_path = Path("/")
        usage = shutil.disk_usage(target_path)
        total_gb, total_h = _format_bytes_binary(usage.total)
        used_gb, used_h = _format_bytes_binary(usage.used)
        free_gb, free_h = _format_bytes_binary(usage.free)
        used_pct = round((usage.used / usage.total) * 100.0, 1) if usage.total > 0 else 0.0
        return {
            "path": str(target_path),
            "total_gb": total_gb,
            "used_gb": used_gb,
            "free_gb": free_gb,
            "used_percent": used_pct,
            "summary": f"Disk has {free_h} free out of {total_h} ({used_pct}% used, {used_h} in use).",
        }

    def _read_clipboard(max_chars: int = DEFAULT_CLIPBOARD_MAX_CHARS) -> dict[str, Any]:
        rc, out, err = _run_readonly_cmd(["/usr/bin/pbpaste"], timeout_sec=2.0)
        if rc != 0:
            raise RuntimeError(f"Failed to read clipboard: {err or 'pbpaste unavailable'}")
        cleaned = out.replace("\x00", "")
        if not cleaned.strip():
            return {
                "empty": True,
                "char_count": 0,
                "line_count": 0,
                "truncated": False,
                "text": "",
                "summary": "The clipboard is currently empty.",
            }
        truncated = len(cleaned) > max_chars
        excerpt = cleaned[:max_chars]
        return {
            "empty": False,
            "char_count": len(cleaned),
            "line_count": len(cleaned.splitlines()),
            "truncated": truncated,
            "text": excerpt,
            "summary": f"Clipboard contains {len(cleaned)} characters: {excerpt}",
        }

    def _search_notes(query: str = "", limit: int = DEFAULT_NOTES_LIMIT) -> dict[str, Any]:
        return _search_workspace_files(search_roots, query, limit)

    def _set_timer(duration: float, unit: str = "minutes", label: str = "timer") -> dict[str, Any]:
        multipliers = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0}
        duration_sec = float(duration) * multipliers[unit]
        if duration_sec < 0.5 or duration_sec > 86400.0:
            raise ValueError("Timer duration must resolve between 0.5 seconds and 24 hours.")
        entry = tm.schedule_timer(duration_sec, label=label)
        dur_human = _format_duration_human(entry.duration_sec)
        prefix = f"Timer '{entry.label}'" if entry.label.lower() != "timer" else "Timer"
        return {
            "timer_id": entry.timer_id,
            "kind": entry.kind,
            "label": entry.label,
            "duration_sec": round(entry.duration_sec, 1),
            "target_time": entry.target_spoken,
            "target_iso": entry.target_iso,
            "summary": f"{prefix} set for {dur_human} (fires at {entry.target_spoken}).",
        }

    def _set_alarm(time_str: str, label: str = "alarm") -> dict[str, Any]:
        now = now_provider() if now_provider is not None else datetime.now().astimezone()
        target_dt = _parse_local_alarm_time(time_str, now=now)
        entry = tm.schedule_alarm(target_dt, label=label)
        rem_human = _format_duration_human(entry.duration_sec)
        prefix = f"Alarm '{entry.label}'" if entry.label.lower() != "alarm" else "Alarm"
        return {
            "timer_id": entry.timer_id,
            "kind": entry.kind,
            "label": entry.label,
            "duration_sec": round(entry.duration_sec, 1),
            "target_time": entry.target_spoken,
            "target_iso": entry.target_iso,
            "summary": f"{prefix} set for {entry.target_spoken} (in {rem_human}).",
        }

    def _list_timers() -> dict[str, Any]:
        active = tm.list_active()
        if not active:
            return {"count": 0, "timers": [], "summary": "You have no active timers or alarms."}
        desc = "; ".join(
            f"#{t['id']} {t['kind']} '{t['label']}' ({t['remaining_human']} left)" for t in active
        )
        return {"count": len(active), "timers": active, "summary": f"{len(active)} active: {desc}."}

    def _cancel_timer(label: str = "", timer_id: int = 0) -> dict[str, Any]:
        cancelled, summary = tm.cancel(timer_id=timer_id, label=label)
        return {
            "cancelled_count": len(cancelled),
            "cancelled_ids": [e.timer_id for e in cancelled],
            "summary": summary,
        }

    def _open_macos_app(app_name: str) -> dict[str, Any]:
        key = " ".join(app_name.strip().lower().split())
        resolved = ALLOWED_MACOS_APPS.get(key)
        if resolved is None:
            supported = ", ".join(sorted(set(ALLOWED_MACOS_APPS.values())))
            raise ValueError(
                f"Application '{app_name}' is not in the safe allowlist. Allowed apps: {supported}."
            )
        rc, _out, err = exec_cmd(["/usr/bin/open", "-a", resolved])
        if rc != 0:
            raise RuntimeError(f"Failed to launch {resolved}: {err or 'open failed'}")
        return {
            "app_name": resolved,
            "summary": f"Opened {resolved}.",
        }

    def _open_web_url(url: str) -> dict[str, Any]:
        raw = url.strip()
        if any(ch.isspace() for ch in raw):
            raise ValueError("URL cannot contain whitespace.")
        parsed = urlparse(raw)
        if parsed.scheme.lower() not in ("https", "http") or not parsed.netloc:
            raise ValueError("Only valid http:// or https:// URLs with a hostname are permitted.")
        safe_url = parsed.geturl()
        rc, _out, err = exec_cmd(["/usr/bin/open", safe_url])
        if rc != 0:
            raise RuntimeError(f"Failed to open URL: {err or 'open failed'}")
        return {
            "url": safe_url,
            "host": parsed.netloc,
            "summary": f"Opened {parsed.netloc} in your browser.",
        }

    def _add_macos_reminder(title: str, notes: str = "") -> dict[str, Any]:
        clean_title = " ".join(title.strip().split())
        if not clean_title:
            raise ValueError("Reminder title cannot be empty.")
        clean_notes = notes.strip()
        rc, _out, err = exec_cmd(
            ["/usr/bin/osascript", "-e", ADD_REMINDER_APPLESCRIPT, "--", clean_title, clean_notes]
        )
        if rc != 0:
            raise RuntimeError(f"Failed to add reminder: {err or 'Reminders unavailable'}")
        return {
            "title": clean_title,
            "notes": clean_notes,
            "summary": f"Added reminder '{clean_title}'.",
        }

    specs = (
        ToolSpec(
            name="get_current_datetime",
            description="Get the current local date, day of week, clock time, and timezone.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_get_current_datetime,
        ),
        ToolSpec(
            name="get_battery_status",
            description="Get current Mac battery charge percentage, power source, and charging state.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_get_battery_status,
        ),
        ToolSpec(
            name="get_wifi_status",
            description="Get current macOS Wi-Fi connection status, IPv4 address, and SSID if permitted.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_get_wifi_status,
        ),
        ToolSpec(
            name="get_disk_space",
            description="Check free and used local disk space in GB.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_get_disk_space,
            params=(
                ToolParamSpec(
                    name="scope",
                    param_type="string",
                    description="Check main system volume ('system') or workspace volume ('workspace').",
                    required=False,
                    default="system",
                    enum=("system", "workspace"),
                ),
            ),
        ),
        ToolSpec(
            name="read_clipboard",
            description="Read the current macOS clipboard text (pbpaste) so you can quote or summarize it.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_read_clipboard,
            params=(
                ToolParamSpec(
                    name="max_chars",
                    param_type="integer",
                    description="Maximum characters to read from clipboard (50 to 4000).",
                    required=False,
                    default=DEFAULT_CLIPBOARD_MAX_CHARS,
                    min_value=50,
                    max_value=4000,
                ),
            ),
        ),
        ToolSpec(
            name="search_workspace_notes",
            description="Search local workspace markdown/text docs and notes by keyword.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_search_notes,
            params=(
                ToolParamSpec(
                    name="query",
                    param_type="string",
                    description="Keyword or short phrase to search; omit or leave empty to list notes.",
                    required=False,
                    default="",
                    max_length=120,
                ),
                ToolParamSpec(
                    name="limit",
                    param_type="integer",
                    description="Maximum matching results to return (1 to 10).",
                    required=False,
                    default=DEFAULT_NOTES_LIMIT,
                    min_value=1,
                    max_value=10,
                ),
            ),
        ),
        ToolSpec(
            name="set_timer",
            description="Start a background countdown timer that chimes when finished.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_set_timer,
            params=(
                ToolParamSpec(
                    name="duration",
                    param_type="number",
                    description="Numeric length of the countdown timer.",
                    required=True,
                    min_value=0.1,
                    max_value=86400.0,
                ),
                ToolParamSpec(
                    name="unit",
                    param_type="string",
                    description="Time unit for duration.",
                    required=False,
                    default="minutes",
                    enum=("seconds", "minutes", "hours"),
                ),
                ToolParamSpec(
                    name="label",
                    param_type="string",
                    description="Short label for the timer (e.g., 'tea', 'laundry').",
                    required=False,
                    default="timer",
                    max_length=40,
                    pattern=r"[A-Za-z0-9 _-]+",
                ),
            ),
        ),
        ToolSpec(
            name="set_alarm",
            description="Set a background alarm for a local clock time such as '7:30 AM' or '19:45'.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_set_alarm,
            params=(
                ToolParamSpec(
                    name="time_str",
                    param_type="string",
                    description="Target local time such as '7:30 AM' or '19:45'.",
                    required=True,
                    min_length=3,
                    max_length=16,
                ),
                ToolParamSpec(
                    name="label",
                    param_type="string",
                    description="Short alarm label.",
                    required=False,
                    default="alarm",
                    max_length=40,
                    pattern=r"[A-Za-z0-9 _-]+",
                ),
            ),
        ),
        ToolSpec(
            name="list_timers",
            description="List all active countdown timers and alarms with remaining time.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_list_timers,
        ),
        ToolSpec(
            name="cancel_timer",
            description="Cancel an active timer or alarm by label or ID.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_cancel_timer,
            params=(
                ToolParamSpec(
                    name="label",
                    param_type="string",
                    description="Optional timer/alarm label substring to cancel.",
                    required=False,
                    default="",
                    max_length=40,
                ),
                ToolParamSpec(
                    name="timer_id",
                    param_type="integer",
                    description="Optional numeric timer ID to cancel (0 = match by label or sole timer).",
                    required=False,
                    default=0,
                    min_value=0,
                    max_value=100000,
                ),
            ),
        ),
        ToolSpec(
            name="open_macos_app",
            description="Launch an allowlisted macOS application (Safari, Notes, Reminders, Calendar, Calculator, Finder, Music, Settings).",
            risk_tier=RiskTier.SIDE_EFFECT,
            handler=_open_macos_app,
            params=(
                ToolParamSpec(
                    name="app_name",
                    param_type="string",
                    description="Allowlisted macOS app name (e.g., 'Safari', 'Notes', 'Calculator').",
                    required=True,
                    min_length=2,
                    max_length=32,
                    pattern=r"[A-Za-z0-9 ]+",
                ),
            ),
        ),
        ToolSpec(
            name="open_web_url",
            description="Open a safe http:// or https:// website URL in the default browser.",
            risk_tier=RiskTier.SIDE_EFFECT,
            handler=_open_web_url,
            params=(
                ToolParamSpec(
                    name="url",
                    param_type="string",
                    description="Full http:// or https:// URL to open.",
                    required=True,
                    min_length=10,
                    max_length=512,
                ),
            ),
        ),
        ToolSpec(
            name="add_macos_reminder",
            description="Create a new reminder in Apple Reminders.",
            risk_tier=RiskTier.SIDE_EFFECT,
            handler=_add_macos_reminder,
            params=(
                ToolParamSpec(
                    name="title",
                    param_type="string",
                    description="Short title of the reminder.",
                    required=True,
                    min_length=1,
                    max_length=120,
                ),
                ToolParamSpec(
                    name="notes",
                    param_type="string",
                    description="Optional reminder body/notes.",
                    required=False,
                    default="",
                    max_length=240,
                ),
            ),
        ),
    )

    # Even URL opening uses the macOS "open" executable in this registry.
    mac_only = {
        "get_battery_status", "get_wifi_status", "read_clipboard",
        "open_macos_app", "open_web_url", "add_macos_reminder",
    }
    for spec in specs:
        if (platform_name or sys.platform) == "darwin" or spec.name not in mac_only:
            registry.register(spec)

    return registry, tm


def run_self_tests() -> bool:
    """Verify all Stage 25.3 local utility tools, background timers, notes lookup & AST safety."""
    import tempfile

    print("=" * 72)
    print(" Stage 25.3: Built-In Local Utility Tools & Background Timer Battery")
    print("=" * 72)

    with tempfile.TemporaryDirectory(prefix="va_stage25_3_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        (notes_dir / "meeting.md").write_text(
            "# Q4 Roadmap\nAction item: enable low-latency voice timers and Wi-Fi diagnostics.\n",
            encoding="utf-8",
        )
        outside_secret = tmp_path / "outside_secret.md"
        outside_secret.write_text("SECRET_TOKEN_DO_NOT_LEAK\n", encoding="utf-8")
        symlink_escape = notes_dir / "escape.md"
        try:
            symlink_escape.symlink_to(outside_secret)
        except OSError:
            pass

        recorded_cmds: list[list[str]] = []

        def _fake_runner(argv: list[str]) -> tuple[int, str, str]:
            recorded_cmds.append(list(argv))
            return 0, "", ""

        registry, tm = create_builtin_tool_registry(workspace_root=notes_dir, platform_name="darwin", command_runner=_fake_runner)
        try:
            # Test 1: All 13 tools export valid Ollama schemas
            schemas = registry.ollama_tools()
            assert len(schemas) == 13
            expected_names = {
                "get_current_datetime",
                "get_battery_status",
                "get_wifi_status",
                "get_disk_space",
                "read_clipboard",
                "search_workspace_notes",
                "set_timer",
                "set_alarm",
                "list_timers",
                "cancel_timer",
                "open_macos_app",
                "open_web_url",
                "add_macos_reminder",
            }
            assert {s["function"]["name"] for s in schemas} == expected_names
            print("  [Pass 1/7] All 13 built-in local tools export valid Ollama schemas.")

            # Test 2: Date/time, battery, Wi-Fi, disk space & clipboard READ_ONLY execution
            dt_res = registry.execute("get_current_datetime")
            assert dt_res.ok and dt_res.output["iso"] and dt_res.output["timezone"]

            from unittest.mock import patch
            with patch.dict(globals(), {"_run_readonly_cmd": lambda *a, **kw: (0, "AC Power", "")}):
                batt_res = registry.execute("get_battery_status")
                wifi_res = registry.execute("get_wifi_status")
            assert batt_res.ok and batt_res.output["power_source"] in ("AC Power", "Battery Power")

            assert wifi_res.ok and "connected" in wifi_res.output and wifi_res.output["interface"]

            disk_res = registry.execute("get_disk_space", {"scope": "system"})
            assert disk_res.ok and disk_res.output["total_gb"] > 0 and disk_res.output["free_gb"] >= 0

            with patch.dict(globals(), {"_run_readonly_cmd": lambda *a, **kw: (0, "fixture", "")}):
                clip_res = registry.execute("read_clipboard", {"max_chars": 200})
            assert clip_res.ok and clip_res.output["text"] == "fixture"
            print(
                f"  [Pass 2/7] Simulated Mac tools and disk check OK: "
                f"disk={disk_res.output['free_gb']}GB free, wifi_conn={wifi_res.output['connected']}, "
                f"batt={batt_res.output.get('percent', 'n/a')}%"
            )

            # Test 3: Notes search finds matches and blocks outside symlink traversal
            hit = registry.execute("search_workspace_notes", {"query": "voice timers", "limit": 3})
            assert hit.ok and hit.output["total_matches"] == 1
            assert hit.output["results"][0]["file"] == "meeting.md"
            leak = registry.execute("search_workspace_notes", {"query": "SECRET_TOKEN_DO_NOT_LEAK"})
            assert leak.ok and leak.output["total_matches"] == 0
            print("  [Pass 3/7] Workspace/notes search verified (symlink outside root blocked cleanly).")

            # Test 4: Fast background countdown timer expiry + chime synthesis + list/cancel
            t_res = registry.execute(
                "set_timer",
                {"duration": 0.6, "unit": "seconds", "label": "tea"},
            )
            assert t_res.ok and t_res.output["timer_id"] == 1
            listed = registry.execute("list_timers")
            assert listed.ok and listed.output["count"] == 1
            assert tm.due_event.wait(timeout=2.0), "Background countdown timer failed to fire within 2s"
            expired = tm.pop_expired()
            assert len(expired) == 1 and "tea timer" in expired[0].format_expiry_notice()
            assert not tm.due_event.is_set()

            chime = synthesize_timer_expiry_chime(22050)
            assert chime.dtype == np.float32 and 9500 <= len(chime) <= 11500
            assert abs(float(chime[0])) < 1e-4 and abs(float(chime[-1])) < 1e-4
            print("  [Pass 4/7] Background timer expiry event, spoken notice & click-free chime verified.")

            # Test 5: Wall-clock alarm scheduling & label cancellation
            now_local = datetime.now().astimezone()
            parsed_future = _parse_local_alarm_time(
                (now_local + timedelta(minutes=20)).strftime("%I:%M %p").lstrip("0"),
                now=now_local,
            )
            assert 1100 <= (parsed_future - now_local).total_seconds() <= 1300
            a_res = registry.execute("set_alarm", {"time_str": "11:59 PM", "label": "night"})
            assert a_res.ok and a_res.output["kind"] == "alarm"
            c_res = registry.execute("cancel_timer", {"label": "night"})
            assert c_res.ok and c_res.output["cancelled_count"] == 1
            assert registry.execute("list_timers").output["count"] == 0
            print("  [Pass 5/7] Wall-clock alarm parsing, scheduling & cancellation verified cleanly.")

            # Test 6: SIDE_EFFECT macOS actions confirmation-gated & injection-safe
            unconfirmed_app = registry.execute("open_macos_app", {"app_name": "Safari"}, confirmed=False)
            assert not unconfirmed_app.ok and unconfirmed_app.confirmation_required
            assert not recorded_cmds

            bad_app = registry.execute("open_macos_app", {"app_name": "Terminal"}, confirmed=True)
            assert not bad_app.ok and "allowlist" in bad_app.error
            bad_url = registry.execute("open_web_url", {"url": "javascript:alert(1)"}, confirmed=True)
            assert not bad_url.ok and "http" in bad_url.error

            ok_app = registry.execute("open_macos_app", {"app_name": "safari"}, confirmed=True)
            ok_url = registry.execute("open_web_url", {"url": "https://example.com"}, confirmed=True)
            ok_rem = registry.execute(
                "add_macos_reminder",
                {"title": 'Buy "milk" & tea', "notes": "from store"},
                confirmed=True,
            )
            assert ok_app.ok and ok_url.ok and ok_rem.ok
            assert recorded_cmds[0] == ["/usr/bin/open", "-a", "Safari"]
            assert recorded_cmds[1] == ["/usr/bin/open", "https://example.com"]
            assert recorded_cmds[2][:3] == ["/usr/bin/osascript", "-e", ADD_REMINDER_APPLESCRIPT]
            assert recorded_cmds[2][3:] == ["--", 'Buy "milk" & tea', "from store"]
            print("  [Pass 6/7] SIDE_EFFECT macOS actions confirmation-gated & argv-safe.")

            # Test 7: AST-verified zero arbitrary shell execution / no eval / no exec
            tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                        raise AssertionError(f"Disallowed builtin call: {node.func.id}")
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "system":
                        raise AssertionError("Disallowed system() call")
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            raise AssertionError("Disallowed subprocess call with shell=True")
            print("  [Pass 7/7] AST-verified zero-arbitrary-shell / no-eval contract passed.")
        finally:
            tm.shutdown()

    print("=" * 72)
    print("  >>> ALL 7 STAGE 25.3-25.4 LOCAL UTILITY & SAFETY TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 25.3 built-in local utility tools suite.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="run automated Stage 25.3 utility tool, timer expiry & safety tests",
    )
    args = parser.parse_args()
    if args.test:
        sys.exit(0 if run_self_tests() else 1)
    parser.print_help()


if __name__ == "__main__":
    main()
