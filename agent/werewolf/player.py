"""Stateful Werewolf player tuned for 14-player tournament play (10V/1S/3W; supports 7-16p)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from typing import Any, Callable

from altruagent import (
    TERMINATE_MESSAGING,
    WAIT,
    DecisionContext,
    GameState,
    LegalAction,
    SendMessage,
    WithReasoning,
)

from agent.llm import (
    LLMProvider,
    ProviderError,
    TransientProviderError,
    build_schema,
    call_provider_structured,
)

from .memory import WerewolfMemory, _normalize_chat, find_abstain_action, pack_relation_targets
from .prompts import WEREWOLF_SYSTEM_PROMPT, build_action_prompt, build_message_prompt

MAX_MESSAGES_PER_DAY = 3  # was 5: fewer, spaced-out messages so the agent doesn't dominate the table
MAX_MESSAGE_WORDS = 50
MAX_ATTEMPTS = 2
MIN_MESSAGING_SECONDS_TO_SPEAK = 8.0
ACTION_TIMEOUT_SECONDS = 20.0  # was 30.0: tournaments may set a 30s turn limit; timing out means an auto-abstain
MESSAGE_MAX_TIMEOUT_SECONDS = 18.0
MESSAGE_MIN_TIMEOUT_SECONDS = 3.0
DISCUSSION_RECONSIDER_SECONDS = 20.0  # was 8.0: wait longer for replies before speaking again
URGENT_REPLY_COOLDOWN_SECONDS = 12.0  # min gap between replies to 'urgent' chat (claims, pile-ons)


def _env_effort(var_name: str, default: str) -> str:
    raw = (os.environ.get(var_name) or "").strip().lower()
    if raw in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        return raw
    return default


def _env_timeout(var_name: str, default: float) -> float:
    raw = (os.environ.get(var_name) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) and val >= MESSAGE_MIN_TIMEOUT_SECONDS else default
    except ValueError:
        return default

# Catch explicit pack disclosures sent outside a teammate DM.
_WOLF_PACK_DISCLOSURE_RE = re.compile(
    r"\b(i(?:'m| am)\s+(?:(?:a|the|one\s+of\s+the)\s+)?(?:were)?wol(?:f|ves)|"
    r"(?:were)?wol(?:f|ves)\s+(?:team\s+)?(?:here|reporting|checking\s+in)|"
    r"as\s+a\s+(?:were)?wolf\s*,?\s*(?:i|we)\b|(?:i'm|i am|we're|we are)\s+on\s+(?:the\s+)?(?:were)?wolf\s+team|"
    r"(?:my|our)\s+(?:(?:fellow\s+)?(?:were)?wol(?:f|ves)|pack(?:mates?)?)|"
    r"(?:^|[.!;]\s*|\b(?:we (?:should|will)|let's)\s+)kill\s+(?:player|p)\d+\s+tonight|"
    r"tonight\s+we\s+kill|let's\s+night\s*kill|fellow\s+(?:were)?wolves\s*:|"
    r"(?:player|p)\d+\s+(?:is|was)\s+(?:my|our)\s+(?:wolf|(?:wolf\s+)?partner)|"
    r"we(?:(?:'re| are)\s+(?:the\s+)?|\s+)(?:wolves|werewolves)|"
    r"we\s+(?:night[- ]killed|killed\s+(?:player|p)\d+\s+last\s+night))\b",
    re.IGNORECASE,
)
_SEER_SOLICITATION_RE = re.compile(
    r"\b(?:seer\s*,\s*(?:if you|please|share|claim|can you)|(?:does|did) anyone have (?:the )?seer's? (?:result|check)|"
    r"(?:the\s+)?seer\s+(?:should|must|needs to)\s+(?:claim|reveal|share)|please\s+claim\s+if\s+you\s+have\s+one)\b",
    re.IGNORECASE,
)
_DAY_REFERENCE_RE = re.compile(r"\b(?:day\s+|d)(\d+)\b", re.IGNORECASE)
_DIRECT_ADDRESS_RE = re.compile(r"(?:^|(?<=[.!?]))\s*(?:player|p)(\d+)\s*,\s*([^.!?]*\?)", re.I)
_BALLOT_ASSERTION_RE = re.compile(
    r"\b(?:Player|P)(\d+)\s+(?:voted(?:\s+(?:for|out))?|cast\s+(?:their|his|her|a)\s+(?:vote|ballot)\s+(?:for|on))"
    r"\s+(?:Player|P)(\d+)\b", re.IGNORECASE,
)
_LONE_VOTE_RE = re.compile(
    r"\b(?:Player|P)(\d+)\s+(?:from|for|based on|because of)\s+(?:day\s+|d)\d+'s\s+(?:lone|single|only)\s+vote"
    r",?\s+(?:(?:but|and)\s+)?(?:Player|P)(\d+)\s+(?:cast|submitted|made)\s+that\s+vote\b", re.IGNORECASE,
)


class WerewolfValidationError(ValueError):
    """Raised when the LLM returns an illegal or leaky Werewolf action or message."""


class WerewolfPlayer:
    """Per-match stateful player for ``werewolf``."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        log: Callable[[str], None] = print,
        max_messages_per_day: int = MAX_MESSAGES_PER_DAY,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._provider = provider
        self._log = log
        self._clock = clock
        self._sleep = sleep
        self._max_messages_per_day = min(MAX_MESSAGES_PER_DAY, max(1, max_messages_per_day))
        self.memory = WerewolfMemory()
        self._logged_config = False
        self._logged_chat_seqs: set[int] = set()
        self._logged_role_key: tuple[str, tuple[int, ...]] | None = None
        self._logged_dead_count: int = 0
        self._logged_checks: set[int] = set()
        self._decision_id = 0
        self._sent_messages: dict[int, set[tuple[str, tuple[int, ...]]]] = {}
        self._waiting_since: tuple[int, int, float] | None = None
        self._last_send_seconds: tuple[int, float] | None = None
        # Wolf checks this Seer has already announced publicly (recorded at send time, not parsed from chat).
        self._announced_wolves: set[int] = set()
        self._last_send_clock: tuple[int, float] | None = None  # (day, local clock) of our last send
        self._final_word_day: int | None = None  # day we used our one message after everyone else ended
        self.action_calls = 0
        self.message_calls = 0
        self.fallbacks = 0
        self.validation_retries = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_create_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_llm_seconds = 0.0

    def _file_log(self, msg: str) -> None:
        fn = getattr(self._log, "file_only", None)
        if callable(fn):
            fn(msg)

    def _decision_event(self, event: str, **data: Any) -> None:
        fn = getattr(self._log, "event", None)
        if callable(fn):
            fn(event, decision_id=self._decision_id, day=self.memory.day, sub_phase=self.memory.sub_phase, **data)

    def _log_startup_config(self) -> None:
        if self._logged_config:
            return
        self._logged_config = True
        cfg = {
            "model": getattr(self._provider, "model", "?"),
            "action_effort": _env_effort("WEREWOLF_ACTION_EFFORT", "medium"),
            "message_effort": _env_effort("WEREWOLF_MESSAGE_EFFORT", "low"),
            "action_timeout_s": _env_timeout("WEREWOLF_ACTION_TIMEOUT_SECONDS", ACTION_TIMEOUT_SECONDS),
            "message_timeout_s": _env_timeout("WEREWOLF_MESSAGE_TIMEOUT_SECONDS", MESSAGE_MAX_TIMEOUT_SECONDS),
            "max_messages_per_day": self._max_messages_per_day,
            "max_message_words": MAX_MESSAGE_WORDS,
        }
        self._file_log(f"[werewolf_config] {json.dumps(cfg, ensure_ascii=True)}")
        self._file_log(f"[system_prompt] {WEREWOLF_SYSTEM_PROMPT}")

    def _log_decision_state(self, kind: str, state: GameState) -> None:
        self._decision_id += 1
        raw = state.raw if isinstance(state.raw, dict) else {}
        record = {
            "kind": kind,
            "decision_id": self._decision_id,
            "phase": state.phase,
            "day": self.memory.day,
            "sub_phase": self.memory.sub_phase,
            "state_version": state.state_version,
            "messaging_seconds_left": raw.get("messaging_seconds_left"),
            "game_state": raw.get("game_state"),
            "observation": raw.get("observation") if raw.get("observation") is not None else state.observation,
            "new_messages_count": len(state.new_messages),
            "legal_actions": [
                {"action_id": a.action_id, "label": a.label, "input": a.input} for a in state.legal_actions
            ],
        }
        self._decision_event("decision_start", decision_kind=kind, state_version=state.state_version)
        self._file_log(f"[werewolf] DECISION STATE {json.dumps(record, ensure_ascii=True, default=str)}")

    def llm_usage_summary(self) -> dict[str, Any]:
        """Return cumulative match LLM token, cache, retry, and latency totals for post-match analysis."""
        return {
            "action_calls": self.action_calls,
            "message_calls": self.message_calls,
            "llm_calls": self.action_calls + self.message_calls,
            "fallbacks": self.fallbacks,
            "validation_retries": self.validation_retries,
            "total_llm_seconds": round(self.total_llm_seconds, 3),
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "cache_read_tokens": self.total_cache_read_tokens,
            "cache_create_tokens": self.total_cache_create_tokens,
            "reasoning_tokens": self.total_reasoning_tokens,
        }

    def _record_and_log_llm_meta(
        self,
        schema_name: str,
        attempt: int,
        timeout_s: float,
        remaining_s: float,
        elapsed_s: float,
        effort: str,
        raw_parsed: Any = None,
        error: str | None = None,
    ) -> None:
        self.total_llm_seconds += max(0.0, elapsed_s)
        pmeta = getattr(self._provider, "last_call_meta", None)
        meta: dict[str, Any] = dict(pmeta) if isinstance(pmeta, dict) else {}
        usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
        if usage:
            in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            cache_read = int(
                usage.get("cache_read_input_tokens")
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or 0
            )
            cache_create = int(usage.get("cache_creation_input_tokens") or 0)
            reason_tok = int(
                usage.get("reasoning_tokens")
                or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                or (usage.get("output_tokens_details") or {}).get("thinking_tokens")
                or 0
            )
            self.total_input_tokens += in_tok
            self.total_output_tokens += out_tok
            self.total_cache_read_tokens += cache_read
            self.total_cache_create_tokens += cache_create
            self.total_reasoning_tokens += reason_tok

        thinking = meta.pop("thinking", None)
        raw_text = meta.pop("raw_text", None)
        record = {
            "schema": schema_name,
            "decision_id": self._decision_id,
            "day": self.memory.day,
            "sub_phase": self.memory.sub_phase,
            "attempt": attempt,
            "timeout_s": round(timeout_s, 2),
            "remaining_before_s": round(remaining_s, 2),
            "elapsed_s": round(elapsed_s, 3),
            "effort": effort,
            **{k: v for k, v in meta.items() if v is not None},
        }
        if error:
            record["error"] = error
        self._file_log(f"[llm_meta] {json.dumps(record, ensure_ascii=True, default=str)}")
        self._decision_event(
            "llm_response", metadata=record, parsed=raw_parsed, raw_text=raw_text, provider_thinking=thinking,
        )
        if thinking:
            self._file_log(f"[llm_thinking] ({schema_name} D{self.memory.day} #{attempt})\n{thinking}")
        if raw_parsed is not None:
            self._file_log(f"[llm_raw] ({schema_name} D{self.memory.day} #{attempt}) {json.dumps(raw_parsed, ensure_ascii=True, default=str)}")
        elif raw_text:
            self._file_log(f"[llm_raw_text] ({schema_name} D{self.memory.day} #{attempt}) {raw_text}")

    def _log_new_state_events(self) -> None:
        """Emit newly observed role, Seer checks, deaths, and incoming chat/DMs to terminal + match log."""
        role_key = (self.memory.role, tuple(sorted(self.memory.wolf_teammates)))
        if role_key != self._logged_role_key and self.memory.your_position is not None:
            self._logged_role_key = role_key
            extra = ""
            if self.memory.role == "werewolf":
                extra = f" | allies={sorted(self.memory.wolf_teammates)} | alpha=P{self.memory.alpha_wolf_seat()}"
            self._log(
                f"[werewolf] YOU=P{self.memory.your_position} | ROLE={self.memory.role.upper()} "
                f"| TABLE={self.memory.total_players}p{extra}"
            )

        for seat, res in sorted(self.memory.seer_checks.items()):
            if seat not in self._logged_checks:
                self._logged_checks.add(seat)
                self._log(f"[werewolf] PRIVATE SEER CHECK: P{seat}={res.upper()}")

        if len(self.memory.dead) > self._logged_dead_count:
            self._logged_dead_count = len(self.memory.dead)
            self._log(f"[werewolf] DEAD (D{self.memory.day}): {self.memory.compact_dead_summary()}")

        for rec in self.memory.chat_log:
            if rec.seq in self._logged_chat_seqs:
                continue
            self._logged_chat_seqs.add(rec.seq)
            ch = f"DM->P{rec.recipients[0]}" if rec.is_dm else "ALL"
            self._log(f"[werewolf] [D{rec.day} P{rec.sender} {ch}]: {rec.content}")

    def choose_action(self, state: GameState, context: DecisionContext) -> WithReasoning:
        self._log_startup_config()
        self.memory.update(state, context)
        self._log_new_state_events()
        self._log_decision_state("action", state)
        if not state.legal_actions:
            raise WerewolfValidationError("choose_action called with no legal actions.")

        fallback = self._tactical_action_fallback(state)
        options = self._tactical_options(state)
        by_id = {a.action_id: a for a in options}
        schema = build_schema(
            {
                "action_id": {"type": "string", "enum": list(by_id.keys())},
                "reasoning_summary": {"type": "string"},
            }
        )
        prompt = build_action_prompt(self.memory, state, options)
        self._file_log(f"[memory_state] {json.dumps(self.memory.debug_snapshot(), ensure_ascii=True, default=str)}")
        self._file_log(f"[action_context]\n{prompt}")

        def validate(answer: dict[str, Any]) -> LegalAction:
            aid = answer.get("action_id")
            if not isinstance(aid, str) or aid not in by_id:
                raise WerewolfValidationError(f"action_id {aid!r} is not in legal options {list(by_id.keys())}")
            return by_id[aid]

        action_timeout = _env_timeout("WEREWOLF_ACTION_TIMEOUT_SECONDS", ACTION_TIMEOUT_SECONDS)
        action_effort = _env_effort("WEREWOLF_ACTION_EFFORT", "medium")
        t0 = self._clock()
        value, raw = self._ask_with_retry(
            "werewolf_action",
            prompt,
            schema,
            validate,
            is_message=False,
            timeout=action_timeout,
            reasoning_effort=action_effort,
        )
        elapsed = self._clock() - t0
        phase_lbl = (self.memory.sub_phase or "action").upper()
        self._decision_event(
            "action_decision", source="llm" if value is not None else "fallback",
            chosen_action_id=(value if value is not None else fallback).action_id,
            fallback_action_id=fallback.action_id, eligible_action_ids=list(by_id), elapsed_s=elapsed,
        )
        if value is not None:
            summary = "Selected using the available game evidence."
            raw_summary = " ".join(str((raw or {}).get("reasoning_summary") or "").split()).strip()
            if raw_summary:
                self._file_log(f"[reasoning_sanitized] model rationale retained locally: {raw_summary!r}")
            susp = self.memory.suspicion_scores()
            chosen_seat = int(value.action_id) if value.action_id.isdigit() else None
            self._file_log(
                f"[action_eval] {json.dumps({'day': self.memory.day, 'sub_phase': self.memory.sub_phase, 'chosen': value.action_id, 'label': value.label, 'chosen_suspicion': round(susp[chosen_seat], 3) if chosen_seat in susp else None, 'fallback_choice': fallback.action_id, 'matches_fallback': value.action_id == fallback.action_id}, ensure_ascii=True)}"
            )
            self._log(
                f"[werewolf] D{self.memory.day} {phase_lbl} -> {value.action_id} ({value.label}) "
                f"({elapsed:.2f}s) | {summary}"
            )
            return WithReasoning(value, summary)

        self.fallbacks += 1
        self._log(f"[werewolf] D{self.memory.day} {phase_lbl} FALLBACK -> {fallback.action_id} ({fallback.label}) ({elapsed:.2f}s)")
        return WithReasoning(fallback, "Selected using the available game evidence.")

    def choose_message(self, state: GameState, context: DecisionContext) -> SendMessage | object:
        started = self._clock()
        self._log_startup_config()
        self.memory.update(state, context)
        self._log_new_state_events()
        self._log_decision_state("message", state)

        sent = self.memory.sent_in_window(state)
        secs_left = state.raw.get("messaging_seconds_left")
        if not isinstance(secs_left, (int, float)) or not math.isfinite(secs_left):
            secs_left = None

        def finish(value: SendMessage | object, reason: str) -> SendMessage | object:
            if value is TERMINATE_MESSAGING:
                self.memory.mark_window_ended(state)
            self._decision_event(
                "message_decision", reason=reason,
                decision="wait" if value is WAIT else "end" if value is TERMINATE_MESSAGING else "send",
                content=value.content if isinstance(value, SendMessage) else None,
                recipients=value.recipients if isinstance(value, SendMessage) else None,
                messages_used=self.memory.sent_in_window(state),
                seconds_left_at_start=secs_left, elapsed_s=self._clock() - started,
            )
            return value

        if self.memory.is_window_ended(state):
            return finish(TERMINATE_MESSAGING, "already_ended")
        if sent >= self._max_messages_per_day:
            return finish(TERMINATE_MESSAGING, "message_quota")
        msgs_left = self._max_messages_per_day - sent
        listen_possible = not self.memory.all_other_players_done()
        wait_reason = self._listen_reason(secs_left, msgs_left) if listen_possible else None
        if wait_reason:
            return finish(WAIT, wait_reason)
        self._waiting_since = None
        valid_recipients = [s for s in self.memory.alive_seats if s != self.memory.your_position]
        pack_recipients = set(self.memory.living_wolf_teammates())
        sent_messages = self._sent_messages.setdefault(self.memory.day, set())

        def finish_send(value: SendMessage, reason: str, elapsed: float) -> SendMessage | object:
            if secs_left is not None and self._clock() - started >= secs_left - 1:
                return finish(TERMINATE_MESSAGING, "discussion_timer_after_llm")
            self.memory.record_sent(state)
            if secs_left is not None:
                self._last_send_seconds = (self.memory.day, secs_left - (self._clock() - started))
            self.memory.pending_own_message = (self.memory.day, value.content, tuple(value.recipients))
            self._record_announced_wolves(value)
            self._last_send_clock = (self.memory.day, self._clock())
            if not listen_possible:
                self._final_word_day = self.memory.day
            sent_messages.add(_message_key(value.content, value.recipients))
            target = f"DM->P{value.recipients[0]}" if value.recipients else "ALL"
            self._file_log(
                f"[message_eval] {json.dumps({'day': self.memory.day, 'decision': 'send', 'channel': target, 'words': len(value.content.split()), 'msgs_left_after': msgs_left - 1, 'secs_left': secs_left}, ensure_ascii=True)}"
            )
            self._log(f"[werewolf] D{self.memory.day} SEND -> {target} ({elapsed:.2f}s, {msgs_left - 1} left): {value.content}")
            return finish(value, reason)

        if not listen_possible:
            # Everyone else has ended discussion: no one will reply, so don't post a closing monologue.
            reveal = self._seer_reveal_fallback()
            if reveal is not None and _message_key(reveal.content, reveal.recipients) not in sent_messages:
                return finish_send(reveal, "seer_reveal_before_ending", 0)
            if self._final_word_day == self.memory.day:
                self._log(f"[werewolf] D{self.memory.day} END DISCUSSION (all other players have ended)")
                return finish(TERMINATE_MESSAGING, "other_players_ended")
            # Otherwise let the model decide whether one final message is worth sending (they still read it before voting).

        if secs_left is not None and secs_left < MIN_MESSAGING_SECONDS_TO_SPEAK:
            if secs_left - (self._clock() - started) >= 3:
                reveal = self._seer_reveal_fallback()
                if reveal is not None and _message_key(reveal.content, reveal.recipients) not in sent_messages:
                    return finish_send(reveal, "seer_reveal_before_deadline", 0)
            return finish(TERMINATE_MESSAGING, "discussion_timer")

        schema = build_schema(
            {
                "decision": {"type": "string", "enum": ["send", "wait", "end"]},
                "message": {"type": "string"},
                "recipient": {"type": ["integer", "null"]},
                "reasoning_summary": {"type": "string"},
            }
        )
        prompt = build_message_prompt(self.memory, state, msgs_left)
        self._file_log(f"[memory_state] {json.dumps(self.memory.debug_snapshot(), ensure_ascii=True, default=str)}")
        self._file_log(f"[message_context]\n{prompt}")

        def validate(answer: dict[str, Any]):
            decision = answer.get("decision")
            if decision == "end":
                if listen_possible and secs_left is not None and secs_left > 25:
                    return WAIT
                return TERMINATE_MESSAGING
            if decision == "wait":
                return WAIT if listen_possible and secs_left is not None and secs_left > 12 else TERMINATE_MESSAGING
            if decision != "send":
                raise WerewolfValidationError("decision must be 'send', 'wait', or 'end'")
            message = answer.get("message")
            if not isinstance(message, str):
                raise WerewolfValidationError("message must be a string")
            text = " ".join(message.split())
            if len(text.split()) > MAX_MESSAGE_WORDS:
                raise WerewolfValidationError(
                    "Message exceeds 50 words. Rewrite it to at most 50 words and preserve the proposed vote or question."
                )
            if not text:
                raise WerewolfValidationError("decision='send' requires a non-empty message")
            recipient = answer.get("recipient")
            if recipient is not None and (
                isinstance(recipient, bool) or not isinstance(recipient, int) or recipient not in valid_recipients
            ):
                raise WerewolfValidationError(f"recipient must be null or one seat from {valid_recipients}")
            if _message_key(text, [] if recipient is None else [recipient]) in sent_messages:
                raise WerewolfValidationError("You already sent this message to that audience today. Add new evidence or end.")
            if self.memory.role == "werewolf" and recipient not in pack_recipients:
                normalized = _normalize_chat(text)
                actual_teammate_named = bool(pack_relation_targets(normalized) & self.memory.wolf_teammates)
                if actual_teammate_named or _WOLF_PACK_DISCLOSURE_RE.search(normalized):
                    raise WerewolfValidationError(
                        "Message contains pack information. Rewrite it for this audience or send it to a living wolf teammate."
                    )
            self._validate_chat_facts(text)
            return SendMessage(text, [] if recipient is None else [recipient])

        msg_cap = _env_timeout("WEREWOLF_MESSAGE_TIMEOUT_SECONDS", MESSAGE_MAX_TIMEOUT_SECONDS)
        msg_timeout = msg_cap
        if isinstance(secs_left, (int, float)):
            msg_timeout = min(msg_cap, secs_left - (self._clock() - started) - 5.0)
            if msg_timeout < MESSAGE_MIN_TIMEOUT_SECONDS:
                return finish(TERMINATE_MESSAGING, "insufficient_model_time")
        msg_effort = _env_effort("WEREWOLF_MESSAGE_EFFORT", "low")

        t0 = self._clock()
        value, raw = self._ask_with_retry(
            "werewolf_message",
            prompt,
            schema,
            validate,
            is_message=True,
            timeout=msg_timeout,
            reasoning_effort=msg_effort,
        )
        elapsed = self._clock() - t0
        reason = "llm"
        if value is None:
            self.fallbacks += 1
            value = self._seer_reveal_fallback()
            if value is None or _message_key(value.content, value.recipients) in sent_messages:
                if listen_possible and secs_left is not None and secs_left - (self._clock() - started) > 25:
                    self._waiting_since = (self.memory.day, self.memory.last_chat_seq, self._clock())
                    return finish(WAIT, "llm_failed")
                self._log(f"[werewolf] D{self.memory.day} message FALLBACK -> TERMINATE_MESSAGING ({elapsed:.2f}s)")
                return finish(TERMINATE_MESSAGING, "llm_failed")
            reason = "seer_reveal_fallback"
            self._file_log("[message_eval] fallback posted a confirmed living wolf")

        if value is WAIT:
            if secs_left is not None and secs_left - (self._clock() - started) > 8:
                self._waiting_since = (self.memory.day, self.memory.last_chat_seq, self._clock())
                self._file_log(f"[message_eval] D{self.memory.day} waiting for discussion")
                return finish(WAIT, "deferred_llm_end" if (raw or {}).get("decision") == "end" else reason)
            value = TERMINATE_MESSAGING
            reason = "discussion_timer_after_llm"
        if value is TERMINATE_MESSAGING:
            reveal = self._seer_reveal_fallback()
            if reveal is not None and _message_key(reveal.content, reveal.recipients) not in sent_messages:
                return finish_send(reveal, "seer_reveal_before_ending", elapsed)
            if (raw or {}).get("decision") == "wait" and reason == "llm":
                reason = "discussion_timer" if listen_possible else "other_players_ended"
            self._file_log(f"[message_eval] {json.dumps({'day': self.memory.day, 'decision': 'end', 'msgs_left': msgs_left, 'secs_left': secs_left}, ensure_ascii=True)}")
            self._log(f"[werewolf] D{self.memory.day} END DISCUSSION ({elapsed:.2f}s)")
            return finish(TERMINATE_MESSAGING, reason)

        return finish_send(value, reason, elapsed)

    # -- Helpers & fallbacks -------------------------------------------------------------------

    def _validate_chat_facts(self, text: str) -> None:
        """Retry clear misstatements of public facts while preserving ordinary in-game bluffs."""
        text = _normalize_chat(text)
        if self.memory.real_seer_is_dead() and _SEER_SOLICITATION_RE.search(text):
            raise WerewolfValidationError("The sole Seer is already dead. Do not ask them to reveal a new result.")
        for seat, _ in _DIRECT_ADDRESS_RE.findall(text):
            if int(seat) not in self.memory.alive_seats or int(seat) in self.memory.finished_discussion_seats():
                raise WerewolfValidationError(f"P{seat} cannot reply. Address a living seat that can still respond.")
        for sentence in re.split(r"(?<=[.!?;])\s+", text):
            days = {int(day) for day in _DAY_REFERENCE_RE.findall(sentence)}
            if not days and re.search(r"\byesterday\b", sentence, re.I):
                days.add(self.memory.day - 1)
            if (len(days) != 1 or sentence.endswith("?")
                    or re.search(r"\b(?:if|suppose|claimed?|said|allegedly|did)\b|\"", sentence, re.I)):
                continue
            day = next(iter(days))
            votes = self.memory.vote_history.get(day, {})
            assertions = [(int(voter), int(target)) for voter, target in _BALLOT_ASSERTION_RE.findall(sentence)]
            assertions.extend((int(voter), int(target)) for target, voter in _LONE_VOTE_RE.findall(sentence))
            for voter, target in assertions:
                if voter in votes and votes[voter] != target:
                    actual = f"voted P{votes[voter]}" if votes[voter] is not None else "abstained"
                    raise WerewolfValidationError(f"Resolved Day {day} ballot: P{voter} {actual}. Revise the vote attribution.")

    def _record_announced_wolves(self, value: SendMessage) -> None:
        if self.memory.role != "seer" or value.recipients:
            return
        text = value.content.lower()
        if "wolf" not in text:
            return
        for seat in self.memory.proven_wolves():
            if re.search(rf"\b(?:p|player)\s?{seat}\b", text):
                self._announced_wolves.add(seat)

    def _has_unannounced_wolf(self) -> bool:
        mem = self.memory
        claim = mem.seer_claims.get(mem.your_position)
        return any(
            seat not in self._announced_wolves and (claim is None or claim.checks.get(seat) != "wolf")
            for seat in mem.proven_wolves()
        )

    def _seer_reveal_fallback(self) -> SendMessage | None:
        mem = self.memory
        if mem.role != "seer":
            return None
        wolves = sorted(mem.proven_wolves())
        if not wolves or not self._has_unannounced_wolf():
            return None
        checks = mem.compact_private_checks(uppercase=False)
        return SendMessage(f"Seer here. My checks: {checks}. Vote P{wolves[0]}.")

    def _listen_reason(self, secs_left: float | None, msgs_left: int) -> str | None:
        mem = self.memory
        if secs_left is None or secs_left <= 12:
            return None
        if mem.role == "seer" and self._has_unannounced_wolf():
            return None
        urgent = mem.has_urgent_trigger(reserve=True)
        if self._waiting_since and not urgent:
            day, last_seq, last_time = self._waiting_since
            if day == mem.day and mem.last_chat_seq <= last_seq and self._clock() - last_time < DISCUSSION_RECONSIDER_SECONDS:
                return "awaiting_new_chat"
        if urgent:
            # In a pile-on or a burst of repeated claims, every new line looks urgent. Answer once,
            # then give the table time to react instead of spending every message in a few seconds.
            # Timed with our own clock: the server's countdown is whole seconds and can't measure short gaps.
            if self._last_send_clock is not None and secs_left > 20:
                day, sent_at = self._last_send_clock
                if day == mem.day and self._clock() - sent_at < URGENT_REPLY_COOLDOWN_SECONDS:
                    return "urgent_cooldown"
            return None
        if self._last_send_clock is not None and secs_left > 35 and mem.pending_own_message is None:
            day, sent_at = self._last_send_clock
            if day == mem.day and self._clock() - sent_at < DISCUSSION_RECONSIDER_SECONDS:
                return "allowing_time_for_replies"
        if mem.role == "villager" and mem.day == 1 and secs_left > 105 and not mem.new_messages_since_last_send():
            return "opening_without_evidence"
        if (msgs_left < self._max_messages_per_day and mem.pending_own_message is None
                and secs_left > 25 and not mem.new_messages_since_last_send()):
            return "no_new_dialogue_since_send"
        # Preserve one or two opportunities to answer new evidence later in the window.
        if msgs_left <= 2 and secs_left > (65 if msgs_left == 2 else 35):
            if not (mem.role == "werewolf" and mem.is_alpha_wolf() and mem.living_wolf_teammates()
                    and mem.pack_kill_plan is None and mem.seer_claims):
                return "reserving_late_messages"
        return None

    def _ask_with_retry(
        self,
        schema_name: str,
        user_prompt: str,
        schema: dict[str, Any],
        validate: Callable[[dict[str, Any]], Any],
        *,
        is_message: bool,
        timeout: float,
        reasoning_effort: str,
    ) -> tuple[Any, dict[str, Any] | None]:
        messages = [
            {"role": "system", "content": WEREWOLF_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        deadline = self._clock() + max(MESSAGE_MIN_TIMEOUT_SECONDS, timeout)

        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if attempt > 1 and remaining < MESSAGE_MIN_TIMEOUT_SECONDS:
                break
            call_timeout = max(MESSAGE_MIN_TIMEOUT_SECONDS, remaining)
            if is_message:
                self.message_calls += 1
            else:
                self.action_calls += 1
            self._decision_event(
                "llm_request", schema_name=schema_name, attempt=attempt, messages=messages, schema=schema,
                timeout_s=call_timeout, reasoning_effort=reasoning_effort,
            )
            call_t0 = self._clock()
            raw: Any = None
            try:
                raw = call_provider_structured(
                    self._provider,
                    messages,
                    schema_name,
                    schema,
                    timeout=call_timeout,
                    reasoning_effort=reasoning_effort,
                )
                if not isinstance(raw, dict):
                    raise WerewolfValidationError("Expected a JSON object")
                if self._clock() >= deadline:
                    self._record_and_log_llm_meta(
                        schema_name, attempt, call_timeout, remaining, self._clock() - call_t0, reasoning_effort,
                        raw_parsed=raw, error="exceeded decision budget",
                    )
                    break
                validated = validate(raw)
                self._record_and_log_llm_meta(
                    schema_name, attempt, call_timeout, remaining, self._clock() - call_t0, reasoning_effort,
                    raw_parsed=raw,
                )
                return validated, raw
            except TransientProviderError as exc:
                self._record_and_log_llm_meta(
                    schema_name, attempt, call_timeout, remaining, self._clock() - call_t0, reasoning_effort,
                    error=f"transient: {exc}",
                )
                self._log(f"[werewolf] {schema_name} transient error (attempt {attempt}/{MAX_ATTEMPTS}): {exc}")
                if attempt < MAX_ATTEMPTS and (deadline - self._clock()) > 3.5:
                    self._sleep(0.5)
            except (ProviderError, WerewolfValidationError) as exc:
                self.validation_retries += 1
                self._record_and_log_llm_meta(
                    schema_name, attempt, call_timeout, remaining, self._clock() - call_t0, reasoning_effort,
                    raw_parsed=raw, error=f"invalid: {exc}",
                )
                self._log(f"[werewolf] {schema_name} invalid (attempt {attempt}/{MAX_ATTEMPTS}): {exc}")
                messages.append(
                    {
                        "role": "user",
                        "content": f"Invalid output: {exc}. Return valid JSON strictly following the rules.",
                    }
                )
        return None, None

    def _tactical_options(self, state: GameState) -> list[LegalAction]:
        """Filter abstention and redundant choices when a useful legal choice exists."""
        actions = state.legal_actions
        abstain = find_abstain_action(actions)
        non_abstain = [a for a in actions if a is not abstain] or list(actions)
        if self.memory.role == "seer":
            if self.memory.sub_phase == "night_seer":
                return [a for a in non_abstain if _seat_of(a) not in self.memory.seer_checks] or non_abstain
            if self.memory.sub_phase == "day_vote":
                uncertain = [a for a in non_abstain if self.memory.seer_checks.get(_seat_of(a)) != "villager"]
                return uncertain or non_abstain
        if self.memory.role == "werewolf" and self.memory.sub_phase == "day_vote":
            leaders = self.memory.declared_vote_leaders(None)
            tied_packmate = len(leaders) > 1 and bool(set(leaders) & self.memory.proven_wolves())
            if tied_packmate or self.memory.no_elimination_can_win_today() or self.memory.wolf_wins_with_next_kill():
                return list(actions)
        return non_abstain

    def _tactical_action_fallback(self, state: GameState) -> LegalAction:
        options = self._tactical_options(state)
        abstain = find_abstain_action(options)
        by_seat = {seat: a for a in options if (seat := _seat_of(a)) is not None and a is not abstain}
        mem = self.memory
        sub = mem.sub_phase
        support = mem.weighted_declared_support()

        if sub == "night_seer":
            probs = mem.wolf_posteriors()
            return max(options, key=lambda action: (
                probs.get(_seat_of(action), 0.0) * (1 - probs.get(_seat_of(action), 0.0)),
                support.get(_seat_of(action), 0),
                hashlib.blake2s(
                    f"{state.session_id}:{mem.your_position}:{mem.day}:{action.action_id}".encode(), digest_size=4
                ).digest(),
            ))

        if sub == "night_wolf":
            claims = mem.verify_claims()
            agreed = mem.coordinated_kill_target()
            return max(options, key=lambda action: (
                int(_seat_of(action) == agreed and agreed is not None),
                int(_seat_of(action) in claims and claims[_seat_of(action)][0] != "FALSE_CLAIM"),
                len(mem.seer_claims[_seat_of(action)].checks) if _seat_of(action) in claims else 0,
                int(_seat_of(action) == mem.pack_kill_plan),
                -support.get(_seat_of(action), 0),
            ))

        if mem.role == "werewolf":
            allies = set(mem.living_wolf_teammates())
            safe = [action for seat, action in by_seat.items() if seat not in allies]
            abstainers = mem.explicit_abstentions_by_day.get(mem.day, set()) & (
                set(mem.alive_seats) - {mem.your_position}
            )
            if (mem.no_elimination_can_win_today() or mem.wolf_wins_with_next_kill()) and (
                sum(support.values()) + len(abstainers) >= (len(mem.alive_seats) - 1) / 3
            ):
                if abstain is not None and len(abstainers) == len(mem.alive_seats) - 1:
                    return abstain
                for action in [*safe, *[a for a in options if a not in safe]]:
                    leaders = mem.declared_vote_leaders(None if action is abstain else _seat_of(action))
                    if len(leaders) >= 2:
                        return action
            paths = mem.wolf_vote_paths()
            return max(safe or options, key=lambda action: (
                paths.get(_seat_of(action), (-len(mem.alive_seats),) * 4)[0],
                support.get(_seat_of(action), 0),
            ))

        scores = mem.suspicion_scores()
        proven = mem.proven_wolves()
        return max(options, key=lambda action: (
            int(_seat_of(action) in proven),
            scores.get(_seat_of(action), 0.0) + min(0.07, 0.025 * support.get(_seat_of(action), 0))
        ))


def _seat_of(action: LegalAction) -> int | None:
    return int(action.action_id) if action.action_id.isdecimal() else None


def _message_key(text: str, recipients: list[int]) -> tuple[str, tuple[int, ...]]:
    normalized = re.findall(r"\w+(?:'\w+)*", _normalize_chat(text).casefold())
    return (" ".join(normalized), tuple(recipients))


