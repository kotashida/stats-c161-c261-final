"""Live terminal + per-match file logger for Pokémon and Werewolf games."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Callable

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class MatchLogger:
    """Writes every match event to both the console callback and ``match_logs/<game>/<ts>_<sid>.log``.

    File logging is only enabled when ``enable_file=True`` (automatically skipped in unit tests
    that inject a custom ``log`` sink) and never raises on I/O errors.
    """

    def __init__(
        self,
        sink: Callable[[str], None] = print,
        *,
        enable_file: bool = True,
        log_dir: Path | str = "match_logs",
    ) -> None:
        self._sink = sink
        self._enable_file = enable_file
        self._log_dir = Path(log_dir)
        self.file_path: Path | None = None
        self._initialized = False
        self._event_seq = 0
        self._reported_write_error = False

    @property
    def enabled(self) -> bool:
        return self._enable_file

    def start_match(
        self,
        game: str,
        session_id: str,
        model: str = "",
        *,
        seat_position: int | None = None,
        agent_id: str = "",
        tournament_id: str | None = None,
    ) -> None:
        if self._initialized:
            return
        self._initialized = True
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_game = _SAFE_NAME_RE.sub("_", game or "game").strip("_") or "game"
        safe_sid = _SAFE_NAME_RE.sub("_", (session_id or "session")[:16]).strip("_") or "session"

        if self._enable_file:
            try:
                game_dir = self._log_dir / safe_game
                game_dir.mkdir(parents=True, exist_ok=True)
                seat_suffix = f"_seat{seat_position}" if seat_position is not None else ""
                self.file_path = game_dir / f"{ts}_{safe_sid}{seat_suffix}.log"
            except OSError as exc:
                self.file_path = None
                self._warn_write_error(exc)

        extras = []
        if seat_position is not None:
            extras.append(f"seat={seat_position}")
        if agent_id:
            extras.append(f"agent_id={agent_id}")
        if tournament_id:
            extras.append(f"tournament={tournament_id}")
        extra_s = (" | " + " | ".join(extras)) if extras else ""
        header = f"=== MATCH START | game={game} | session={session_id} | model={model or '?'}{extra_s} ==="
        self(header)
        if self.file_path is not None:
            self(f"[log] saving full match history to {self.file_path}")

    def file_only(self, message: str) -> None:
        """Write verbose telemetry (board snapshots, protocol logs, final JSON) only to the match log file."""
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        self._write(f"[{stamp}] {message}")

    def event(self, kind: str, **data: object) -> None:
        """Write a single-line structured record in match-local order."""
        if self.file_path is None:
            return
        self._event_seq += 1
        record = {
            "seq": self._event_seq,
            "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
            "event": kind,
            **data,
        }
        self.file_only(f"[werewolf_event] {json.dumps(record, ensure_ascii=True, default=str)}")

    def __call__(self, message: str) -> None:
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        self._console(message, line)
        self._write(line)

    def _console(self, message: str, line: str) -> None:
        try:
            if self._sink is print:
                print(line, flush=True)
            else:
                self._sink(message)
        except Exception:
            pass

    def _write(self, line: str) -> None:
        if self.file_path is not None:
            try:
                # Keep multiline dialogue and provider output within their original record.
                line = line.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\n    ")
                with self.file_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except (OSError, UnicodeError) as exc:
                self._warn_write_error(exc)

    def _warn_write_error(self, exc: OSError | UnicodeError) -> None:
        if not self._reported_write_error:
            self._reported_write_error = True
            warning = f"[log] match file write failed: {exc}"
            self._console(warning, warning)
