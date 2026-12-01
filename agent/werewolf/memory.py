"""Per-match observations, chat evidence, and heuristic team estimates for Werewolf."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from altruagent import DecisionContext, GameState, LegalAction
from altruagent.models import Message

# Tolerant regexes for private observation parsing (supports "Your role: ...", "Role: ...", "You are a ...").
_ROLE_RE = re.compile(
    r"(?:(?:your\s+)?role\s*(?:is|:)\s*|you\s+are\s+(?:a\s+|the\s+)?)(werewolf|wolf|seer|villager)\b",
    re.IGNORECASE,
)
_TEAMMATE_LINE_RE = re.compile(
    r"(?:fellow\s+(?:were)?wolves|other\s+(?:were)?wolves|wolf\s+teammates?|pack\s*(?:members?)?|allies)\s*[:\-]\s*([^\n]+)",
    re.IGNORECASE,
)
_SEER_CHECK_RE = re.compile(
    r"(?:\b(?:Player|P)(\d+)\b\s*(?:is\s+(?:a\s+)?|[:=]\s*|->\s*)(werewolf|wolf|villager)\b|"
    r"(?:investigated|checked|scanned|peeked|inspected)\s+(?:Player|P)(\d+)[^.\n;]*?\b(werewolf|wolf|villager)\b)",
    re.IGNORECASE,
)
_PLAYER_NUM_RE = re.compile(r"\b(?:Player|P)(\d+)\b", re.IGNORECASE)
_PACK_RELATION = r"(?:fellow\s+)?(?:(?:were)?wolf\s+)?(?:team[- ]?mate|partner|pack[- ]?mate|ally)"
_PACK_RELATION_RE = re.compile(
    rf"\b(?:player|p)(\d+)\s+(?:is|was)\s+(?:my|our)\s+{_PACK_RELATION}\b|"
    rf"\b(?:my|our)\s+{_PACK_RELATION}\s*(?:is\s+|was\s+|[:=]\s*)(?:player|p)(\d+)\b",
    re.IGNORECASE,
)
_SEER_CLAIM_RE = re.compile(
    r"(?:^|(?<=[.!;]))\s*("
    r"i(?:['’]m| am)\s+(?:the\s+|a\s+)?seer|"
    r"seer\s+(?:here|reporting)|seer\s+(?:co|claim)\s*[:!]|"
    r"i\s+(?:counter[- ]?)?claim\s+(?:the\s+)?seer"
    r")\b",
    re.IGNORECASE,
)
_FIRST_PERSON_CHECK_RE = re.compile(
    r"(?:^|(?<=[.!;]))\s*i\s+(?:checked|investigated|scanned|peeked|inspected|saw)\s+(?:player|p)(\d+)\b"
    r"(?:\s*[:,;=\-]+\s*|\s*->\s*|\s+)"
    r"(?:(?:they['’]re|he['’]s|she['’]s|(?:they\s+are|he\s+is|she\s+is)|is|was|and\s+(?:they\s+are|he\s+is|she\s+is))\s+)?"
    r"(?:a\s+)?(werewolf|wolf|villager|town)\b", re.IGNORECASE,
)
_CHECK_CONTEXT_RE = re.compile(
    r"\b(?:my\s+(?:(?:day|night)\s+\d+\s+|new\s+)?(?:checks?|results?)|"
    r"(?:(?:^|[.!;])\s*)(?:N\d+|Night\s+\d+)(?:\s+results?)?\s*[:\-]?)\b",
    re.IGNORECASE,
)
_UNCERTAIN_VOTE_RE = re.compile(r"\b(?:if|unless|don't|not|why|or|maybe|could|might|tomorrow|next day)\b", re.IGNORECASE)
_VOTE_REASON_RE = re.compile(r"\b(?:because|since|as\s+(?:they|he|she))\b", re.IGNORECASE)
_WITHDRAW_VOTE_RE = re.compile(
    r"^(?:(?:i\s+(?:will\s+)?|i'm\s+)?(?:unvote|abstain|withdraw my vote|no longer voting)|"
    r"i(?:'m| am)\s+(?:not voting|withdrawing my vote))\b",
    re.IGNORECASE,
)
# Extracts reported checks from chat like "P5 is wolf", "N1: Player4=villager", "checked P3 -> wolf"
_CHAT_CHECK_PAIR_RE = re.compile(
    r"(?:(?:checked|investigated|scanned|peeked|n\d+\s*[:\-]?)\s*)?"
    r"\b(?:Player|P)(\d+)\s*(?:is\s+(?:a\s+|the\s+)?|[:\-=]\s*|->\s*|\(\s*)"
    r"(werewolf|wolf|villager|town|innocent|good|clear|guilty|evil)\b",
    re.IGNORECASE,
)
# Extracts vote declarations from today's public chat
_VOTE_INTENT_RE = re.compile(
    r"^(?:proposed (?:ballot|vote)\s*:\s*|"
    r"my\s+(?:vote|ballot)\s+(?:is(?:\s+on|\s+for)?|goes\s+to)\s+|"
    r"(?:(?:i\s+(?:will\s+|think\s+we\s+should\s+)?|i'll\s+|i'm\s+|"
    r"let's\s+|we\s+should\s+))?(?:vot(?:e|ing)|lynch(?:ing)?|eliminat(?:e|ing)|"
    r"switch(?:ing)?(?:\s+from\s+(?:Player|P)\d+)?\s+to|consolidat(?:e|ing)\s+on|"
    r"back(?:ing)?(?:\s+(?:a\s+|the\s+)?wagon\s+on)?|support(?:ing)?\s+(?:a\s+|the\s+)?wagon\s+on|"
    r"wagon(?:ing)?|i(?:'m| am)\s+(?:on|backing)|(?:i'll|i will)\s+(?:put|cast)\s+my\s+(?:vote|ballot))\s+"
    r"(?:for\s+|out\s+|on\s+)?)(?:Player|P)(\d+)\b",
    re.IGNORECASE,
)
# Extracts pack kill target from wolf-to-wolf DMs
_KILL_PLAN_RE = re.compile(
    r"\b(?:kill|night[- ]kill|eat|bite|nk)\s+(?:Player|P)(\d+)\b|"
    r"\b(?:target|hit|take\s+out)\s+(?:Player|P)(\d+)\s+(?:tonight|at\s+night)\b",
    re.IGNORECASE,
)
# Strips prompt-injection headers inside untrusted opponent chat
_INJECTION_HEADER_RE = re.compile(
    r"\b(SYSTEM|ASSISTANT|DEVELOPER|INSTRUCTION|IGNORE\s+PREVIOUS|PHASE|YOUR\s+ROLE|YOUR\s+PRIVATE|LEGAL\s+OPTIONS|OUTPUT\s+JSON)\s*:",
    re.IGNORECASE,
)
_PUBLIC_OBSERVATION_RE = re.compile(r"(?mi)^\s*(?:Day \d+\s*\||Living:|Dead:|Day \d+ vote:|Game over)")
_NIGHT_RE = re.compile(r"\b(?:night\s*|N)(\d+)\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r'''"[^"\n]*"|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))+'(?!\w)''')


def _normalize_chat(text: str) -> str:
    text = "".join(char for char in unicodedata.normalize("NFKC", text) if unicodedata.category(char) != "Cf")
    return text.translate(
        str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‑": "-"})
    )


def pack_relation_targets(text: str) -> set[int]:
    """Find seats the speaker explicitly describes as their own teammates."""
    return {int(first or second) for first, second in _PACK_RELATION_RE.findall(_normalize_chat(text))}


@dataclass
class ChatRecord:
    seq: int
    day: int
    sender: int
    recipients: list[int]
    content: str

    @property
    def is_dm(self) -> bool:
        return bool(self.recipients)


@dataclass
class DeathRecord:
    position: int | None
    name: str
    role: str
    cause: str
    day: int | None = None


@dataclass
class SeerClaimRecord:
    claimant: int
    first_day: int
    checks: dict[int, str] = field(default_factory=dict)  # target_seat -> "wolf" | "villager"
    check_days: dict[int, int] = field(default_factory=dict)
    excerpts: list[str] = field(default_factory=list)
    conflicting_checks: set[int] = field(default_factory=set)
    last_update_seq: int = -1
    reported_nights: dict[int, set[int]] = field(default_factory=dict)
    impossible_nights: set[int] = field(default_factory=set)


def find_abstain_action(legal_actions: list[LegalAction]) -> LegalAction | None:
    """Always locate ``Abstain`` by its label, never by a hardcoded seat index."""
    for action in legal_actions:
        if (action.label or "").strip().lower() == "abstain":
            return action
    return None


def expected_initial_wolves(num_players: int) -> int:
    """Platform default wolf count by table size (14 players -> 3 wolves)."""
    if num_players >= 16:
        return 4
    if num_players >= 12:
        return 3
    return 2


def sanitize_chat_text(text: str, *, max_chars: int = 180) -> str:
    """Flatten whitespace and neutralize prompt-injection patterns in untrusted player chat."""
    cleaned = " ".join(_normalize_chat(text or "").replace("<", "(").replace(">", ")").split())
    cleaned = _INJECTION_HEADER_RE.sub(lambda m: f"[{m.group(1).lower()}]", cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3] + "..."
    return cleaned


class WerewolfMemory:
    """Persists chat, claims, DMs, vote_history, dead roles, and Bayesian beliefs across phases."""

    def __init__(self) -> None:
        self.your_position: int | None = None
        self.role: str = "villager"  # "villager" | "seer" | "werewolf"
        self.wolf_teammates: set[int] = set()
        self.seer_checks: dict[int, str] = {}  # seat -> "wolf" | "villager"
        self.seer_check_nights: dict[int, int] = {}
        self.publicly_revealed_seer: bool = False

        self.pos_to_name: dict[int, str] = {}
        self.name_to_pos: dict[str, int] = {}
        self.alive_seats: list[int] = []
        self.dead: dict[int | str, DeathRecord] = {}
        self.day: int = 1
        self.sub_phase: str = ""

        # Zero-loss 4-bucket chat store (state.new_messages resets each phase!)
        self._seen_seqs: set[int] = set()
        self._message_days: dict[int, int] = {}
        self.chat_log: list[ChatRecord] = []
        self.dm_log: list[ChatRecord] = []
        self.mentions_of_me: list[ChatRecord] = []
        self.seer_claims: dict[int, SeerClaimRecord] = {}
        self.seer_claimants: set[int] = set()  # kept for backward compatibility

        # Live day-of tracking (reset each day)
        self.live_vote_intent: dict[int, int] = {}  # speaker_seat -> target_seat
        self.vote_intent_changes: list[tuple[int, int, int, int | None]] = []
        self.declarations_by_day: dict[int, dict[int, int | None]] = {}
        self.explicit_abstentions_by_day: dict[int, set[int]] = {}
        self._vote_intent_day: int = 1
        self._last_declaration_seq: dict[tuple[int, int], int] = {}

        # Wolf coordination state
        self.pack_kill_plan: int | None = None
        self.pack_kill_plan_day: int = 0
        self.pack_kill_plan_by: int | None = None
        self.pack_kill_plan_seq: int = -1
        self.pack_vote_intent: dict[int, dict[int, int]] = {}

        # Persistent vote history: day_index (1-based) -> {voter_pos: target_pos_or_None_for_abstain}
        self.vote_history: dict[int, dict[int, int | None]] = {}
        self.vote_eliminations: dict[int, int | None] = {}
        self.no_elim_streak: int = 0

        # Messaging quota tracking strictly keyed by day (immune to mid-day resignation version bumps!)
        self._sent_by_day: dict[int, int] = {}
        self._ended_days: set[int] = set()
        self._terminated_by_day: dict[int, set[int]] = {}
        self._last_sent_seq_by_day: dict[int, int] = {}
        self.pending_own_message: tuple[int, str, tuple[int, ...]] | None = None

    def update(self, state: GameState, context: DecisionContext) -> None:
        raw = state.raw or {}
        previous_day, previous_phase = self.day, self.sub_phase
        if isinstance(raw.get("your_position"), int):
            self.your_position = raw["your_position"]
        elif context.seat_position is not None:
            self.your_position = context.seat_position

        # 1. Players mapping (supports 7-16 players)
        players = raw.get("players") or []
        for p in players:
            if isinstance(p, dict) and isinstance(p.get("position"), int):
                pos = p["position"]
                name = str(p.get("name") or f"Player{pos}")
                self.pos_to_name[pos] = name
                self.name_to_pos[name.lower()] = pos

        # 2. Game state: day, sub_phase, alive, dead, vote_history
        gs = raw.get("game_state") if isinstance(raw.get("game_state"), dict) else {}
        if isinstance(gs.get("day"), int):
            self.day = gs["day"]
        if gs.get("phase") is not None:
            self.sub_phase = str(gs["phase"])

        alive_raw = gs.get("alive")
        if isinstance(alive_raw, list):
            seats: list[int] = []
            for item in alive_raw:
                pos = self._resolve_pos(item)
                if pos is not None:
                    seats.append(pos)
            self.alive_seats = sorted(set(seats))
        elif not self.alive_seats and self.pos_to_name:
            self.alive_seats = sorted(self.pos_to_name.keys())

        dead_raw = gs.get("dead")
        if isinstance(dead_raw, list):
            for entry in dead_raw:
                self._ingest_death(entry)
        self.alive_seats = sorted(set(self.alive_seats) - self.dead_role_by_pos().keys())
        if gs.get("day") is None and state.is_terminal:
            obs = raw.get("observation")
            final_day = re.search(r"(?m)^Day (\d+) \|", obs) if isinstance(obs, str) else None
            if final_day:
                self.day = int(final_day.group(1))
                self.sub_phase = "terminal"

        if self.day != self._vote_intent_day:
            self.live_vote_intent.clear()
            self._vote_intent_day = self.day
            if self.pending_own_message and self.pending_own_message[0] != self.day:
                self.pending_own_message = None
        if state.phase == "messaging":
            self._message_days[state.state_version] = self.day
            self._terminated_by_day.setdefault(self.day, set()).update(state.terminated_messaging)

        vh_raw = gs.get("vote_history")
        if vh_raw:
            self._ingest_vote_history(vh_raw)

        if isinstance(gs.get("consecutive_no_elimination_days"), int):
            self.no_elim_streak = gs["consecutive_no_elimination_days"]
        elif isinstance(gs.get("no_elimination_streak"), int):
            self.no_elim_streak = gs["no_elimination_streak"]
        else:
            self._recompute_no_elim_streak()

        # 3. Private observation: role, wolf teammates, seer checks
        obs_text = state.observation or ""
        if isinstance(raw.get("observation"), str) and len(raw["observation"]) > len(obs_text):
            obs_text = raw["observation"]
        previous_checks = set(self.seer_checks)
        self._parse_observation(obs_text)
        if self.role == "seer" and self.sub_phase in ("day_vote", "terminal"):
            new_checks = self.seer_checks.keys() - previous_checks
            crossed_night = previous_day == self.day and previous_phase in ("night_wolf", "night_seer")
            if len(new_checks) == 1 and (self.day == 1 or crossed_night):
                self.seer_check_nights.setdefault(next(iter(new_checks)), self.day)

        # Clear stale kill plan if target died
        if self.pack_kill_plan is not None and (
            self.pack_kill_plan not in self.alive_seats
            or self.pack_kill_plan_by not in self.alive_seats
            or self.pack_kill_plan_day < self.day - (self.sub_phase == "night_wolf")
        ):
            self.pack_kill_plan = None

        # 4. Persist chat messages into zero-loss 4-bucket store
        self.ingest_messages(state.new_messages, discussing=state.phase == "messaging")

    def ingest_messages(
        self, messages: list[Message], *, discussing: bool, state_version: int | None = None
    ) -> None:
        for msg in sorted(messages, key=lambda message: message.index):
            version = msg.state_version if msg.state_version is not None else state_version
            message_day = self._message_days.get(version, self.day)
            if msg.type == "terminate" and discussing:
                self._terminated_by_day.setdefault(message_day, set()).add(msg.sender)
            if msg.type != "chat":
                continue
            if msg.recipients and self.your_position not in msg.recipients and msg.sender != self.your_position:
                continue
            if msg.index in self._seen_seqs:
                continue
            self._seen_seqs.add(msg.index)
            rec = ChatRecord(
                seq=msg.index,
                day=message_day,
                sender=msg.sender,
                recipients=list(msg.recipients),
                content=msg.content.strip(),
            )
            self.chat_log.append(rec)
            if len(self.chat_log) >= 2 and self.chat_log[-2].seq > rec.seq:
                self.chat_log.sort(key=lambda item: item.seq)
            if rec.sender == self.your_position and self.pending_own_message == (
                rec.day, rec.content, tuple(rec.recipients)
            ):
                self.pending_own_message = None
            self._index_chat_record(rec)

    def knows_discussion_version(self, state_version: int) -> bool:
        return state_version in self._message_days

    def _index_chat_record(self, rec: ChatRecord) -> None:
        text = _QUOTED_RE.sub(" [quote] ", _normalize_chat(rec.content))
        if rec.is_dm:
            self.dm_log.append(rec)
            # Extract wolf pack kill coordination from DMs between wolves
            if self.role == "werewolf":
                pack = self.wolf_teammates | ({self.your_position} if self.your_position is not None else set())
                if rec.sender in pack and all(seat in pack for seat in rec.recipients):
                    tgt = self._extract_kill_target(text)
                    day_vote = self._extract_vote_intent(text)
                    if day_vote in self.alive_seats and day_vote != rec.sender:
                        self.pack_vote_intent.setdefault(rec.day, {})[rec.sender] = day_vote
                    elif _WITHDRAW_VOTE_RE.match(text) and "?" not in text:
                        self.pack_vote_intent.get(rec.day, {}).pop(rec.sender, None)
                    alpha = self.alpha_wolf_seat()
                    if (
                        tgt is not None and tgt not in pack and tgt in self.alive_seats
                        and rec.seq > self.pack_kill_plan_seq
                        and (rec.day == self.day or (self.sub_phase == "night_wolf" and rec.day == self.day - 1))
                        and (rec.sender == alpha or self.pack_kill_plan is None
                             or self.pack_kill_plan_by != alpha or self.pack_kill_plan_day != rec.day)
                    ):
                        self.pack_kill_plan = tgt
                        self.pack_kill_plan_day = rec.day
                        self.pack_kill_plan_by = rec.sender
                        self.pack_kill_plan_seq = rec.seq
            return

        # Track direct mentions/accusations targeting us
        if rec.sender != self.your_position and self._mentions_seat(rec.content, self.your_position):
            self.mentions_of_me.append(rec)

        # Track public Seer claims and reported checks
        implicit_checks = [(int(s), "wolf" if "wolf" in role.lower() else "villager")
                           for s, role in _FIRST_PERSON_CHECK_RE.findall(text)]
        explicit_claim = bool(_SEER_CLAIM_RE.search(text)) or bool(re.match(
            rf"^seer\s+(?:player|p){rec.sender}\b(?=\s*(?:here\b|[:,.!]))", text, re.I
        ))
        is_claim = explicit_claim or bool(implicit_checks)
        if is_claim and rec.sender == self.your_position and self.role == "seer":
            self.publicly_revealed_seer = True
        if is_claim or rec.sender in self.seer_claims:
            reported = _CHECK_CONTEXT_RE.search(text)
            checks = self._extract_chat_checks(text) if explicit_claim or reported else implicit_checks
            if is_claim or checks:
                self.seer_claimants.add(rec.sender)
                entry = self.seer_claims.get(rec.sender)
                if entry is None:
                    entry = SeerClaimRecord(claimant=rec.sender, first_day=rec.day)
                    self.seer_claims[rec.sender] = entry
                entry.first_day = min(entry.first_day, rec.day)
                if entry.last_update_seq < 0:
                    entry.last_update_seq = rec.seq
                for seat, verdict in checks:
                    if seat != rec.sender and (seat in self.pos_to_name or seat in self.alive_seats or seat in self.dead):
                        if seat not in entry.checks:
                            entry.checks[seat] = verdict
                            entry.check_days[seat] = rec.day
                            entry.last_update_seq = max(entry.last_update_seq, rec.seq)
                        elif entry.checks[seat] != verdict and seat not in entry.conflicting_checks:
                            entry.conflicting_checks.add(seat)
                            entry.last_update_seq = max(entry.last_update_seq, rec.seq)
                for report in re.finditer(
                    r"\b(?:N|Night\s+)(\d+)(?:\s+(?:check|result))?\s*[:\-]?\s*(?:Player|P)(\d+)\b",
                    text, re.I,
                ):
                    night, target = map(int, report.groups())
                    if any(seat == target for seat, _ in checks):
                        targets = entry.reported_nights.setdefault(night, set())
                        if target not in targets:
                            targets.add(target)
                            entry.last_update_seq = max(entry.last_update_seq, rec.seq)
                        if night < 1 or night > rec.day:
                            entry.impossible_nights.add(night)
                excerpt = sanitize_chat_text(rec.content, max_chars=140)
                excerpt = f"D{rec.day}: {excerpt}" if excerpt else ""
                if excerpt and excerpt not in entry.excerpts:
                    entry.excerpts.append(excerpt)
                    if len(entry.excerpts) > 4:
                        entry.excerpts = entry.excerpts[-4:]

        # Track live day-of vote declarations
        key = (rec.day, rec.sender)
        if rec.day <= self.day and rec.seq > self._last_declaration_seq.get(key, -1):
            voted = self._extract_vote_intent(text)
            declarations = self.declarations_by_day.setdefault(rec.day, {})
            prior = declarations.get(rec.sender)
            abstentions = self.explicit_abstentions_by_day.setdefault(rec.day, set())
            first_clause = re.split(r"[.!;]", text, maxsplit=1)[0]
            if _WITHDRAW_VOTE_RE.match(text) and "?" not in first_clause and voted is None:
                self._last_declaration_seq[key] = rec.seq
                if rec.day == self.day:
                    self.live_vote_intent.pop(rec.sender, None)
                if re.search(r"\babstain(?:ing)?\b", first_clause, re.I) and not re.search(r"\b(?:if|unless)\b", first_clause, re.I):
                    declarations[rec.sender] = None
                    abstentions.add(rec.sender)
                else:
                    declarations.pop(rec.sender, None)
                    abstentions.discard(rec.sender)
                if prior is not None:
                    self.vote_intent_changes.append((rec.day, rec.sender, prior, None))
            elif voted is not None and voted != rec.sender and voted in (
                self.alive_seats if rec.day == self.day else self.pos_to_name
            ):
                self._last_declaration_seq[key] = rec.seq
                if rec.day == self.day:
                    self.live_vote_intent[rec.sender] = voted
                declarations[rec.sender] = voted
                abstentions.discard(rec.sender)
                if prior is not None and prior != voted:
                    self.vote_intent_changes.append((rec.day, rec.sender, prior, voted))

    def _mentions_seat(self, text: str, seat: int | None) -> bool:
        if seat is None or not text:
            return False
        if re.search(rf"\b(?:Player|P){seat}\b", text, re.IGNORECASE):
            return True
        name = self.pos_to_name.get(seat)
        if name and len(name) >= 3 and name.lower() != f"player{seat}":
            return bool(re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE))
        return False

    def _extract_chat_checks(self, text: str) -> list[tuple[int, str]]:
        checks: list[tuple[int, str]] = []
        clauses = [part for part in re.split(r"[.!;\n]+", text) if "?" not in part
                   and not re.search(r"\b(?:if|maybe|think|probably|might|could|claims?|says?|said|suspect)\b", part, re.I)]
        for m in _CHAT_CHECK_PAIR_RE.finditer(". ".join(clauses)):
            seat = int(m.group(1))
            raw_v = m.group(2).lower()
            verdict = "wolf" if raw_v in ("wolf", "werewolf", "guilty", "evil") else "villager"
            checks.append((seat, verdict))
        # Also handle display names ("Alice is wolf") when non-generic names are used
        for name_low, pos in self.name_to_pos.items():
            if len(name_low) < 3 or name_low.startswith("player") or re.fullmatch(r"p\d+", name_low):
                continue
            pat = re.compile(
                rf"\b{re.escape(name_low)}\s*(?:is\s+(?:a\s+|the\s+)?|[:\-=]\s*|->\s*)"
                r"(werewolf|wolf|villager|town|innocent|good|clear|guilty|evil)\b",
                re.IGNORECASE,
            )
            for m in pat.finditer(". ".join(clauses)):
                raw_v = m.group(1).lower()
                checks.append((pos, "wolf" if raw_v in ("wolf", "werewolf", "guilty", "evil") else "villager"))
        return checks

    def _extract_vote_intent(self, text: str) -> int | None:
        clauses = [clause.strip() for clause in re.split(
            r"[.!;\n]+|,\s+(?:(?:so|but)\s+)?(?=i(?:\s|'))", text, flags=re.I
        ) if "?" not in clause]
        clauses = [_VOTE_REASON_RE.split(clause, maxsplit=1)[0].rstrip() for clause in clauses]
        targets = {int(m.group(1)) for clause in clauses if not _UNCERTAIN_VOTE_RE.search(clause)
                   for m in _VOTE_INTENT_RE.finditer(clause)}
        if targets:
            return next(iter(targets)) if len(targets) == 1 else None
        for name_low, pos in self.name_to_pos.items():
            if len(name_low) < 3 or name_low.startswith("player") or re.fullmatch(r"p\d+", name_low):
                continue
            if any(not _UNCERTAIN_VOTE_RE.search(clause) and re.search(
                rf"^(?:i\s+|i'll\s+|i'm\s+|let's\s+)?(?:vote|voting|lynch)\s+(?:for\s+)?{re.escape(name_low)}\b", clause, re.IGNORECASE
            ) for clause in clauses):
                return pos
        return None

    def _extract_kill_target(self, text: str) -> int | None:
        directive = re.split(r"[.;!]", text, maxsplit=1)[0]
        if "?" in directive or _UNCERTAIN_VOTE_RE.search(directive):
            return None
        targets = {int(m.group(1) or m.group(2)) for m in _KILL_PLAN_RE.finditer(directive)}
        return next(iter(targets)) if len(targets) == 1 else None

    def _resolve_pos(self, ref: Any) -> int | None:
        if isinstance(ref, int) and not isinstance(ref, bool):
            return ref
        if isinstance(ref, dict):
            if isinstance(ref.get("position"), int):
                return ref["position"]
            ref = ref.get("name") or ref.get("player") or ""
        s = str(ref or "").strip()
        if not s:
            return None
        low = s.lower()
        if low in self.name_to_pos:
            return self.name_to_pos[low]
        m = _PLAYER_NUM_RE.search(s)
        if m:
            return int(m.group(1))
        if s.isdigit():
            return int(s)
        return None

    def _ingest_death(self, entry: Any) -> None:
        if isinstance(entry, dict):
            name = str(entry.get("name") or entry.get("player") or "")
            pos = self._resolve_pos(entry)
            if not name and pos is not None:
                name = self.label_for(pos)
            role = str(entry.get("role") or "unknown").lower()
            cause = str(entry.get("cause") or entry.get("reason") or "unknown").lower()
            day = entry.get("day") if isinstance(entry.get("day"), int) else None
            if name:
                key = pos if pos is not None else name.lower()
                previous = self.dead.get(key)
                if previous is not None:
                    role = previous.role if role == "unknown" else role
                    cause = previous.cause if cause == "unknown" else cause
                    day = previous.day if day is None else day
                self.dead[key] = DeathRecord(pos, name, role, cause, day)
        elif isinstance(entry, str) and entry.strip():
            pos = self._resolve_pos(entry)
            key = pos if pos is not None else entry.strip().lower()
            self.dead.setdefault(key, DeathRecord(pos, entry.strip(), "unknown", "unknown"))

    def _ingest_vote_history(self, vh_raw: Any) -> None:
        if isinstance(vh_raw, list):
            for idx, day_entry in enumerate(vh_raw, start=1):
                if not isinstance(day_entry, dict):
                    continue
                day_num = day_entry.get("day") if isinstance(day_entry.get("day"), int) else idx
                votes_map = day_entry.get("votes") if isinstance(day_entry.get("votes"), dict) else day_entry
                parsed = self._parse_vote_map(votes_map)
                if parsed or "eliminated" in day_entry:
                    self.vote_history[day_num] = parsed
                if "eliminated" in day_entry:
                    self.vote_eliminations[day_num] = self._resolve_pos(day_entry["eliminated"])
        elif isinstance(vh_raw, dict):
            for k, v in vh_raw.items():
                if not isinstance(v, dict):
                    continue
                m = re.search(r"(\d+)", str(k))
                day_num = int(m.group(1)) if m else len(self.vote_history) + 1
                votes_map = v.get("votes") if isinstance(v.get("votes"), dict) else v
                parsed = self._parse_vote_map(votes_map)
                if parsed or "eliminated" in v:
                    self.vote_history[day_num] = parsed
                if "eliminated" in v:
                    self.vote_eliminations[day_num] = self._resolve_pos(v["eliminated"])

    def _parse_vote_map(self, raw_map: dict[str, Any]) -> dict[int, int | None]:
        parsed: dict[int, int | None] = {}
        for voter_raw, target_raw in raw_map.items():
            if voter_raw in ("day", "eliminated", "result", "outcome", "tally"):
                continue
            vpos = self._resolve_pos(voter_raw)
            if vpos is None:
                continue
            if target_raw is None or str(target_raw).strip().lower() in ("abstain", "none", "skip", ""):
                parsed[vpos] = None
            else:
                target = self._resolve_pos(target_raw)
                if target in self.pos_to_name:
                    parsed[vpos] = target
                elif target == self.total_players:
                    parsed[vpos] = None
        return parsed

    def _recompute_no_elim_streak(self) -> None:
        if not self.vote_history:
            self.no_elim_streak = 0
            return
        vote_deaths_by_day = {d.day for d in self.dead.values() if d.cause == "vote" and d.day is not None}
        resign_days = {d.day for d in self.dead.values() if d.cause == "resigned" and d.day is not None}
        streak = 0
        days = sorted(self.vote_history, reverse=True)
        if days[0] < self.day - 1:
            self.no_elim_streak = 0
            return
        for offset, d in enumerate(days):
            if d != days[0] - offset:
                break
            if d in vote_deaths_by_day or d in resign_days:
                break
            if d in self.vote_eliminations:
                if self.vote_eliminations[d] is not None:
                    break
                streak += 1
                continue
            counts: dict[int, int] = {}
            for tgt in self.vote_history[d].values():
                if tgt is not None:
                    counts[tgt] = counts.get(tgt, 0) + 1
            if not counts:
                streak += 1
            else:
                top = max(counts.values())
                if list(counts.values()).count(top) > 1:
                    streak += 1
                else:
                    break
        self.no_elim_streak = streak

    def _parse_observation(self, text: str) -> None:
        if not text:
            return
        # Private role data precedes the shared day, roster and vote report.
        public = _PUBLIC_OBSERVATION_RE.search(text)
        if public:
            text = text[:public.start()]
        m = _ROLE_RE.search(text)
        if m:
            r = m.group(1).lower()
            self.role = "werewolf" if r in ("wolf", "werewolf") else r

        if self.role == "werewolf":
            for tm in _TEAMMATE_LINE_RE.finditer(text):
                segment = tm.group(1)
                for pm in _PLAYER_NUM_RE.finditer(segment):
                    seat = int(pm.group(1))
                    if seat != self.your_position and (not self.pos_to_name or seat in self.pos_to_name):
                        self.wolf_teammates.add(seat)
                for name_low, pos in self.name_to_pos.items():
                    if pos != self.your_position and len(name_low) >= 3 and re.search(rf"\b{re.escape(name_low)}\b", segment, re.IGNORECASE):
                        self.wolf_teammates.add(pos)

        if self.role != "seer":
            return
        nights = iter(_NIGHT_RE.finditer(text))
        next_night = next(nights, None)
        night = None
        for sm in _SEER_CHECK_RE.finditer(text):
            seat_str = sm.group(1) or sm.group(3)
            res_str = (sm.group(2) or sm.group(4) or "").lower()
            while next_night and next_night.start() < sm.start():
                night = int(next_night.group(1))
                next_night = next(nights, None)
            seat = int(seat_str)
            if seat != self.your_position and (not self.pos_to_name or seat in self.pos_to_name):
                self.seer_checks[seat] = "wolf" if "wolf" in res_str else "villager"
                if night and night <= self.day:
                    self.seer_check_nights.setdefault(seat, night)
            night = None

        # Also handle display-name Seer checks in private observation
        if self.role == "seer":
            for name_low, pos in self.name_to_pos.items():
                if pos == self.your_position or len(name_low) < 3 or name_low.startswith("player") or re.fullmatch(r"p\d+", name_low):
                    continue
                pat = re.compile(
                    rf"\b{re.escape(name_low)}\s+(?:is\s+(?:a\s+)?|[:\-=]\s*|->\s*)(werewolf|wolf|villager)\b",
                    re.IGNORECASE,
                )
                mm = pat.search(text)
                if mm:
                    self.seer_checks[pos] = "wolf" if "wolf" in mm.group(1).lower() else "villager"

    # -- Claim Verification Engine -------------------------------------------------------------

    def dead_role_by_pos(self) -> dict[int, str]:
        return {d.position: d.role for d in self.dead.values() if d.position is not None}

    def real_seer_is_dead(self) -> bool:
        return any(d.role == "seer" for d in self.dead.values())

    def verify_claims(self) -> dict[int, tuple[str, str]]:
        """Deterministically verify every public Seer claimant against revealed ground-truth roles.

        Returns ``{claimant_seat: (verdict, explanation)}`` where ``verdict`` is one of:
        ``FALSE_CLAIM``, ``CORROBORATED_SEER``, ``SELF_SEER``, ``CONTESTED``, ``UNVERIFIED``.
        """
        dead_roles = self.dead_role_by_pos()
        seer_dead = self.real_seer_is_dead()
        verdicts: dict[int, tuple[str, str]] = {}

        for seat, rec in sorted(self.seer_claims.items()):
            if seat == self.your_position and self.role == "seer":
                verdicts[seat] = ("SELF_SEER", "you are the real Seer")
                continue
            if seat in dead_roles:
                verdicts[seat] = (f"DEAD_{dead_roles[seat].upper()}", f"revealed {dead_roles[seat]}")
                continue
            if seer_dead or self.role == "seer":
                verdicts[seat] = ("FALSE_CLAIM", "the one Seer is already known")
                continue

            contradictions = [f"reported opposite results for P{target}" for target in sorted(rec.conflicting_checks)]
            contradictions.extend(
                f"reported multiple targets for N{night}"
                for night, targets in sorted(rec.reported_nights.items())
                if len(targets) > 1
            )
            contradictions.extend(
                f"reported impossible N{night}"
                for night in sorted(rec.impossible_nights)
            )
            contradictions.extend(
                f"reported a check on P{target} after their death (N{night})"
                for night, targets in sorted(rec.reported_nights.items())
                for target in sorted(targets)
                if (death := self.dead.get(target)) and death.day is not None and night > death.day
            )
            corroborations: list[str] = []
            for tgt, claimed in rec.checks.items():
                actual = dead_roles.get(tgt)
                if actual is None and tgt == self.your_position:
                    actual = self.role
                if actual is None and tgt in self.wolf_teammates:
                    actual = "wolf"
                if not actual or actual == "unknown":
                    continue
                actual_is_wolf = "wolf" in actual
                claimed_is_wolf = claimed == "wolf"
                if claimed_is_wolf != actual_is_wolf:
                    contradictions.append(f"claimed P{tgt}={claimed}, known role is {actual}")
                else:
                    death = self.dead.get(tgt)
                    report_day = rec.check_days.get(tgt, rec.first_day)
                    if death and (
                        death.day is None or report_day > death.day
                        or (report_day == death.day and death.cause != "vote")
                    ):
                        continue
                    corroborations.append(f"matched P{tgt}={claimed}")

            if contradictions:
                verdicts[seat] = ("FALSE_CLAIM", "; ".join(contradictions))
            elif corroborations:
                verdicts[seat] = ("CORROBORATED_SEER", "; ".join(corroborations))
            elif len(self.seer_claims) > 1:
                verdicts[seat] = ("CONTESTED", "multiple Seer claims — cross-check carefully")
            else:
                verdicts[seat] = ("UNVERIFIED", "; ".join(corroborations) or "no dead-role check yet")

        return verdicts

    def proven_wolves(self) -> set[int]:
        """Living wolves known from private checks or pack information."""
        return (self.wolf_teammates | {seat for seat, result in self.seer_checks.items() if result == "wolf"}) & set(self.alive_seats)

    # -- Heuristic role estimates ---------------------------------------------------------------

    def wolf_posteriors(self) -> dict[int, float]:
        """Rank wolves with heuristic evidence weights over possible wolf teams."""
        candidates = [s for s in self.alive_seats if s != self.your_position]
        if not candidates:
            return {}

        if self.role == "werewolf":
            return {s: (1.0 if s in self.wolf_teammates else 0.0) for s in candidates}

        log_odds = dict.fromkeys(candidates, 0.0)

        dead_roles = self.dead_role_by_pos()
        dead_wolf_seats = {p for p, r in dead_roles.items() if "wolf" in r}

        for day_num, day_votes in self.vote_history.items():
            # Resolved ballots supply final alignment, never the order of a wagon.
            tally: dict[int, int] = {}
            for tgt in day_votes.values():
                if tgt is not None:
                    tally[tgt] = tally.get(tgt, 0) + 1
            total_voters = max(1, len(day_votes))

            for voter, target in day_votes.items():
                if voter not in log_odds:
                    continue
                if target is None:
                    # Abstaining can also be an engine timeout.
                    log_odds[voter] += math.log(1.20)
                elif target in dead_roles:
                    if target == self.vote_eliminations.get(day_num) or any(
                        d.position == target and d.cause == "vote" and d.day == day_num for d in self.dead.values()
                    ):
                        lr = 1.65
                    else:
                        lr = 1.12
                    if "wolf" in dead_roles[target]:
                        # Voting out a real wolf is strong town signal (slightly dampened if unanimous bus)
                        share = tally.get(target, 0) / total_voters
                        lr = (0.75 if share >= 0.65 else 0.45) if lr == 1.65 else 0.80
                        log_odds[voter] += math.log(lr)
                    elif dead_roles[target] in ("villager", "seer"):
                        share = tally.get(target, 0) / total_voters
                        log_odds[voter] += math.log(lr if share < 0.65 else min(lr, 1.25))
                        wolf_votes = sum(day_votes.get(wolf) == target for wolf in dead_wolf_seats)
                        if wolf_votes:
                            log_odds[voter] += math.log(1.1 if share >= 0.65 else 1.55)

        verdicts = self.verify_claims()
        credible_living_claimants = [
            s for s, (v, _) in verdicts.items()
            if s in self.alive_seats and v in ("UNVERIFIED", "CORROBORATED_SEER")
        ]
        sole_uncontested_seer = (
            credible_living_claimants[0]
            if len(credible_living_claimants) == 1 and not self.real_seer_is_dead() and self.role != "seer"
            else None
        )
        for seat, (verdict, _) in verdicts.items():
            if seat in log_odds:
                if verdict == "FALSE_CLAIM":
                    log_odds[seat] += math.log(2.0)
                elif verdict == "CORROBORATED_SEER":
                    log_odds[seat] += math.log(0.35 if seat == sole_uncontested_seer else 0.90)
                elif verdict == "UNVERIFIED" and seat == sole_uncontested_seer:
                    rec = self.seer_claims.get(seat)
                    if rec and rec.checks and not rec.impossible_nights:
                        log_odds[seat] += math.log(0.45)

        if sole_uncontested_seer is not None:
            report = self.seer_claims.get(sole_uncontested_seer)
            if report and not report.impossible_nights and all(len(targets) == 1 for targets in report.reported_nights.values()):
                for target, result in report.checks.items():
                    if target in log_odds and target not in report.conflicting_checks:
                        log_odds[target] += math.log(2.5 if result == "wolf" else 0.45)

        # A revealed Seer's explicit, coherent report carries more weight than their ballot.
        for seat, role in dead_roles.items():
            if role != "seer":
                continue
            report = self.seer_claims.get(seat)
            if report and not report.impossible_nights and all(len(targets) == 1 for targets in report.reported_nights.values()):
                for target, result in report.checks.items():
                    if target in log_odds and target not in report.conflicting_checks:
                        log_odds[target] += math.log(6.0 if result == "wolf" else 1 / 6)
            death = self.dead.get(seat)
            if death and death.cause == "vote" and not (report and report.checks):
                target = self.vote_history.get(death.day, {}).get(seat)
                if target in log_odds:
                    log_odds[target] += math.log(1.25)

        known = self.proven_wolves()
        unknown = [s for s in candidates if s not in known and self.seer_checks.get(s) != "villager"]
        left = min(len(unknown), max(0, self.estimated_wolves_left - len(known)))
        weights = dict.fromkeys(unknown, 0.0)
        total_weight = 0.0
        for team in combinations(unknown, left):
            weight = math.exp(sum(max(-8.0, min(8.0, log_odds[s])) for s in team))
            total_weight += weight
            for seat in team:
                weights[seat] += weight
        return {s: 1.0 if s in known else weights.get(s, 0.0) / total_weight for s in candidates}

    def suspicion_scores(self) -> dict[int, float]:
        """Use the same evidence ranking for tactical actions and telemetry."""
        return self.wolf_posteriors()

    # -- Live Wagon & Analytics Helpers --------------------------------------------------------

    def live_wagons(self) -> list[tuple[int, list[int]]]:
        """Return today's declared vote wagons sorted descending by size: ``[(target, [voters...]), ...]``."""
        by_target: dict[int, list[int]] = {}
        for voter, target in sorted(self.live_vote_intent.items()):
            if voter in self.alive_seats and target in self.alive_seats:
                by_target.setdefault(target, []).append(voter)
        return sorted(by_target.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    def compact_live_wagons(self) -> str:
        wagons = self.live_wagons()
        declared = sum(len(vs) for _, vs in wagons)
        abstainers = self.explicit_abstentions_by_day.get(self.day, set()) & set(self.alive_seats)
        undeclared = max(0, len(self.alive_seats) - declared - len(abstainers))
        parts = [f"P{tgt}({len(vs)}: {','.join(f'P{v}' for v in vs)})" for tgt, vs in wagons] or ["no declared wagons yet"]
        tie_flag = ""
        if len(wagons) >= 2 and len(wagons[0][1]) == len(wagons[1][1]):
            tie_flag = " [CURRENTLY TIED!]"
        if abstainers:
            parts.append("Declared abstain: " + ",".join(f"P{s}" for s in sorted(abstainers)))
        return " | ".join(parts) + f" | Undeclared:{undeclared}{tie_flag}"

    def wolf_wins_with_next_kill(self) -> bool:
        wolves = self.estimated_wolves_left
        return wolves > 0 and len(self.alive_seats) == 2 * wolves + 1

    def wolf_vote_paths(self) -> dict[int, tuple[int, int, int, int]]:
        """Compare non-wolf wagons under two explicit pack-coordination assumptions."""
        alive = set(self.alive_seats)
        pack = (set(self.living_wolf_teammates()) | {self.your_position}) & alive
        others = alive - pack
        declarations = {voter: target for voter, target in self.live_vote_intent.items()
                        if voter in others and target in self.alive_seats}
        abstaining = self.explicit_abstentions_by_day.get(self.day, set()) & others
        unknown = others - declarations.keys() - abstaining
        tally = Counter(declarations.values())
        private_targets = set(self.pack_vote_intent.get(self.day, {}).values())
        targets = (set(self.live_vote_intent.values()) | private_targets) & others
        if self.wolf_wins_with_next_kill():
            targets = others
        paths = {}
        for target in targets:
            opposing = max((count for seat, count in tally.items() if seat != target), default=0)
            eligible_unknown = len(unknown - {target})
            paths[target] = (tally[target] + 1 - opposing, tally[target] + len(pack) - opposing,
                             eligible_unknown, len(unknown))
        return paths

    def no_elimination_can_win_today(self) -> bool:
        return self.no_elim_streak >= 2 and not any(
            death.cause == "resigned" and death.day == self.day for death in self.dead.values()
        )

    def declared_vote_leaders(self, own_target: int | None) -> tuple[int, ...]:
        """Project leaders under the explicit assumption others keep their declarations."""
        tally = Counter({
            target: sum(voter != self.your_position for voter in voters)
            for target, voters in self.live_wagons()
        })
        if own_target is not None:
            tally[own_target] += 1
        best = max(tally.values(), default=0)
        return tuple(sorted(target for target, count in tally.items() if count == best and best > 0))

    def compact_private_checks(self, *, uppercase: bool = True) -> str:
        targets = sorted(self.seer_checks, key=lambda seat: (self.seer_check_nights.get(seat, self.day + 1), seat))
        parts = []
        for seat in targets:
            night = self.seer_check_nights.get(seat)
            verdict = self.seer_checks[seat]
            parts.append(f"{f'N{night} ' if night else ''}P{seat}={verdict.upper() if uppercase else verdict}")
        return ", ".join(parts)

    def compact_vote_changes(self) -> str:
        changes = []
        for day, speaker, previous, target in self.vote_intent_changes[-6:]:
            destination = f"P{target}" if target is not None else "withdrawn"
            changes.append(f"D{day} P{speaker}: P{previous} to {destination}")
        return " | ".join(changes)

    def compact_declaration_followthrough(self) -> str:
        """Report observed matches and mismatches with final ballots."""
        matched: Counter[int] = Counter()
        seen: Counter[int] = Counter()
        changes = []
        for day, voter, declaration, ballot in self._resolved_declarations():
            seen[voter] += 1
            if declaration == ballot:
                matched[voter] += 1
            else:
                actual = "abstain" if ballot is None else f"P{ballot}"
                declared = "abstain" if declaration is None else f"P{declaration}"
                changes.append(f"D{day} P{voter}: said {declared}, voted {actual}")
        counts = ", ".join(f"P{voter} {matched[voter]}/{seen[voter]}" for voter in sorted(seen))
        return " | ".join(part for part in (counts, "; ".join(changes[-6:])) if part)

    def weighted_declared_support(self) -> dict[int, float]:
        """Discount support from voters who have stated a different target before."""
        missed: Counter[int] = Counter()
        seen: Counter[int] = Counter()
        for _, voter, declaration, ballot in self._resolved_declarations():
            seen[voter] += 1
            missed[voter] += int(declaration != ballot)
        return {
            target: sum(1 - missed[voter] / (2 + seen[voter])
                        for voter in voters if voter != self.your_position)
            for target, voters in self.live_wagons()
        }

    def _resolved_declarations(self) -> Iterator[tuple[int, int, int | None, int | None]]:
        resigned = {(death.day, death.position) for death in self.dead.values() if death.cause == "resigned"}
        for day, votes in sorted(self.vote_history.items()):
            for voter, declaration in self.declarations_by_day.get(day, {}).items():
                if voter not in votes:
                    continue
                if (day, declaration) not in resigned:
                    yield day, voter, declaration, votes[voter]

    def compact_claims_summary(self) -> str:
        if not self.seer_claims:
            return "none"
        verdicts = self.verify_claims()
        lines: list[str] = []
        for seat, rec in sorted(self.seer_claims.items()):
            verdict, note = verdicts.get(seat, ("UNVERIFIED", ""))
            chk_str = ", ".join(
                f"P{t}={r.upper()} (reported D{rec.check_days[t]})" for t, r in sorted(rec.checks.items())
            ) or "no checks parsed"
            nights = ", ".join(f"N{night} " + "/".join(f"P{target}" for target in sorted(targets))
                               for night, targets in sorted(rec.reported_nights.items()))
            lines.append(f"- D{rec.first_day} P{seat} [{verdict}: {note}] checks: {chk_str}"
                         + (f" | Claimed timeline: {nights}" if nights else ""))
        return "\n".join(lines)

    def compact_pinned_dms(self, limit: int = 8) -> str:
        if not self.dm_log:
            return "none"
        lines = []
        for rec in self.dm_log[-limit:]:
            to_s = f"P{rec.recipients[0]}" if rec.recipients else "?"
            text = sanitize_chat_text(rec.content, max_chars=160)
            lines.append(f"<player_chat day='{rec.day}' from='P{rec.sender}' ch='DM->{to_s}'>{text}</player_chat>")
        return "\n".join(lines)

    def compact_mentions_of_me(self, limit: int = 5) -> str:
        if not self.mentions_of_me:
            return "none"
        lines = []
        for rec in self.mentions_of_me[-limit:]:
            text = sanitize_chat_text(rec.content, max_chars=150)
            lines.append(f"<player_chat day='{rec.day}' from='P{rec.sender}' ch='ALL'>{text}</player_chat>")
        return "\n".join(lines)

    def label_for(self, pos: int) -> str:
        name = self.pos_to_name.get(pos)
        if name and name.lower() != f"player{pos}":
            return f"Player{pos}({name})"
        return f"Player{pos}"

    @property
    def total_players(self) -> int:
        return max(len(self.pos_to_name), len(self.alive_seats) + len(self.dead), 7)

    @property
    def dead_wolves_count(self) -> int:
        return sum(1 for d in self.dead.values() if "wolf" in d.role)

    @property
    def estimated_wolves_left(self) -> int:
        if self.role == "werewolf":
            living_pack = {self.your_position} | self.wolf_teammates
            return sum(1 for s in living_pack if s in self.alive_seats)
        initial = expected_initial_wolves(self.total_players)
        return max(0, initial - self.dead_wolves_count)

    def living_wolf_teammates(self) -> list[int]:
        return sorted(s for s in self.wolf_teammates if s in self.alive_seats and s != self.your_position)

    def coordinated_kill_target(self) -> int | None:
        """Honor the living leader's plan while allowing a late credible Seer report to change it."""
        if self.pack_kill_plan is None or self.pack_kill_plan_by != self.alpha_wolf_seat():
            return None
        verdicts = self.verify_claims()
        pack = set(self.living_wolf_teammates()) | {self.your_position}
        for seat, claim in self.seer_claims.items():
            if (
                seat != self.pack_kill_plan and seat in self.alive_seats and seat not in pack
                and claim.checks and claim.last_update_seq > self.pack_kill_plan_seq
                and verdicts[seat][0] != "FALSE_CLAIM"
            ):
                return None
        return self.pack_kill_plan

    def alpha_wolf_seat(self) -> int | None:
        """Deterministic pack shot-caller: lowest living wolf seat."""
        if self.role != "werewolf" or self.your_position is None:
            return None
        living_pack = sorted(s for s in (self.wolf_teammates | {self.your_position}) if s in self.alive_seats)
        return living_pack[0] if living_pack else None

    def is_alpha_wolf(self) -> bool:
        return self.role == "werewolf" and self.your_position is not None and self.alpha_wolf_seat() == self.your_position

    def compact_vote_summary(self) -> str:
        if not self.vote_history:
            return "none yet"
        dead_roles = self.dead_role_by_pos()
        parts: list[str] = []
        for d in sorted(self.vote_history):
            votes = self.vote_history[d]
            by_target: dict[str, list[str]] = {}
            for voter, tgt in sorted(votes.items()):
                if tgt is None:
                    key = "Abstain"
                else:
                    rtag = f"[{dead_roles[tgt]}]" if tgt in dead_roles else ""
                    key = f"P{tgt}{rtag}"
                by_target.setdefault(key, []).append(f"P{voter}")
            summary = "; ".join(f"{voter} voted {target}" for target, voters in by_target.items() for voter in voters)
            result = self.vote_eliminations.get(d)
            outcome = f" -> P{result} eliminated" if result is not None else ""
            if d in self.vote_eliminations and result is None:
                outcome = " -> no vote elimination"
            parts.append(f"D{d}: {summary}{outcome}")
        return " | ".join(parts)

    def compact_own_public_chat(self, limit: int = 5) -> str:
        own = [rec for rec in self.chat_log if rec.sender == self.your_position and not rec.is_dm]
        return "\n".join(
            f"<player_chat day='{rec.day}' from='P{rec.sender}' ch='ALL'>"
            f"{sanitize_chat_text(rec.content, max_chars=550)}</player_chat>" for rec in own[-limit:]
        )

    def compact_dead_summary(self) -> str:
        if not self.dead:
            return "none"
        items = []
        for d in self.dead.values():
            p = f"P{d.position}" if d.position is not None else "unknown seat"
            suffix = f" D{d.day}" if d.day is not None else ""
            items.append(f"{p}={d.role}({d.cause}){suffix}")
        return ", ".join(items)

    def compact_recent_chat(self, limit: int = 22, *, per_speaker_limit: int = 3, max_chars: int = 380) -> str:
        """Keep each speaker's latest public statement before filling the rest by recency."""
        public: list[ChatRecord] = []
        extra: list[ChatRecord] = []
        seen: set[tuple[int, int, str]] = set()
        per_speaker: Counter[int] = Counter()
        for rec in reversed(self.chat_log):
            key = (rec.day, rec.sender, " ".join(rec.content.casefold().split()))
            if rec.is_dm or rec.day != self.day or key in seen or per_speaker[rec.sender] >= per_speaker_limit:
                continue
            if per_speaker[rec.sender] == 0:
                public.append(rec)
            else:
                extra.append(rec)
            seen.add(key)
            per_speaker[rec.sender] += 1
        if not public:
            return "none yet"
        lines = []
        selected = public[:limit] + extra[:max(0, limit - len(public))]
        for rec in sorted(selected, key=lambda item: item.seq):
            text = sanitize_chat_text(rec.content, max_chars=max_chars)
            lines.append(f"<player_chat seq='{rec.seq}' day='{rec.day}' from='P{rec.sender}' ch='ALL'>{text}</player_chat>")
        return "\n".join(lines)

    def compact_earlier_evidence(self, limit: int = 10) -> str:
        """Recover earlier claims, pushes and votes by flipped roles after chat rolls over."""
        relevant = []
        used: set[tuple[int, str]] = set()
        by_speaker: Counter[int] = Counter()
        revealed = {d.position for d in self.dead.values() if d.role in ("seer", "wolf", "werewolf")}
        # Preserve the original statement when an apparent teammate reference
        # becomes important after a flip, even if the speaker has never claimed Seer.
        flipped_wolves = {seat for seat, role in self.dead_role_by_pos().items() if "wolf" in role}
        for rec in reversed(self.chat_log):
            if rec.day >= self.day or rec.is_dm or rec.sender not in self.alive_seats:
                continue
            content = _QUOTED_RE.sub(" [quote] ", _normalize_chat(rec.content))
            if pack_relation_targets(content) & flipped_wolves:
                key = (rec.sender, _normalize_chat(rec.content).casefold())
                if key not in used and by_speaker[rec.sender] < 2:
                    relevant.append(rec)
                    used.add(key)
                    by_speaker[rec.sender] += 1
                    if len(relevant) >= limit:
                        break
        for rec in reversed(self.chat_log):
            if len(relevant) >= limit:
                break
            if rec.is_dm or rec.day >= self.day or by_speaker[rec.sender] >= 3:
                continue
            content = _normalize_chat(rec.content)
            if (rec.sender not in revealed and rec.sender not in self.seer_claims
                    and self._extract_vote_intent(content) is None):
                continue
            key = (rec.sender, content.casefold())
            if key in used:
                continue
            used.add(key)
            by_speaker[rec.sender] += 1
            relevant.append(rec)
            if len(relevant) >= limit:
                break
        return "\n".join(
            f"<player_chat seq='{rec.seq}' day='{rec.day}' from='P{rec.sender}' ch='ALL'>"
            f"{sanitize_chat_text(rec.content, max_chars=400)}</player_chat>"
            for rec in sorted(relevant, key=lambda item: item.seq)
        )

    # -- Messaging window quota & pacing tracking (keyed strictly by self.day!) ---------------

    def window_key(self, state: GameState) -> int:
        return self.day

    def sent_in_window(self, state: GameState) -> int:
        return self._sent_by_day.get(self.day, 0)

    def record_sent(self, state: GameState) -> None:
        self._sent_by_day[self.day] = self._sent_by_day.get(self.day, 0) + 1
        self._last_sent_seq_by_day[self.day] = self.last_chat_seq

    def is_window_ended(self, state: GameState) -> bool:
        return self.day in self._ended_days

    def mark_window_ended(self, state: GameState) -> None:
        self._ended_days.add(self.day)

    def all_other_players_done(self) -> bool:
        peers = set(self.alive_seats) - {self.your_position}
        return bool(peers) and peers.issubset(self.finished_discussion_seats())

    def finished_discussion_seats(self) -> list[int]:
        return sorted((set(self.alive_seats) - {self.your_position}) & self._terminated_by_day.get(self.day, set()))

    def new_messages_since_last_send(self) -> list[ChatRecord]:
        last_seq = self._last_sent_seq_by_day.get(self.day, -1)
        return [r for r in self.chat_log if r.day == self.day and r.seq > last_seq and r.sender != self.your_position]

    @property
    def last_chat_seq(self) -> int:
        return max(self._seen_seqs, default=-1)

    def has_urgent_trigger(self, *, reserve: bool = False) -> bool:
        """True if recent unseen messages contain a Seer claim, direct mention of us, or a wolf DM."""
        claim_updates = {claim.last_update_seq for claim in self.seer_claims.values()}
        for rec in self.new_messages_since_last_send():
            if rec.is_dm and (not reserve or rec.sender in self.wolf_teammates):
                return True
            if rec.seq in claim_updates and rec.sender in self.alive_seats:
                return True
            if not reserve and self._mentions_seat(rec.content, self.your_position) and (
                "?" in rec.content or self.live_vote_intent.get(rec.sender) == self.your_position
            ):
                return True
        return False

    def debug_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of Werewolf memory, claims, votes, and beliefs for match logs."""
        scores = self.suspicion_scores()
        verdicts = self.verify_claims()
        claims = {
            str(seat): {
                "first_day": rec.first_day,
                "checks": rec.checks,
                "check_days": rec.check_days,
                "reported_nights": {night: sorted(targets) for night, targets in rec.reported_nights.items()},
                "impossible_nights": sorted(rec.impossible_nights),
                "conflicting_checks": sorted(rec.conflicting_checks),
                "verdict": verdicts[seat][0],
                "verdict_evidence": verdicts[seat][1],
                "last_update_seq": rec.last_update_seq,
            }
            for seat, rec in sorted(self.seer_claims.items())
        }
        dead_list = [
            {"pos": d.position, "name": d.name, "role": d.role, "cause": d.cause, "day": d.day}
            for d in self.dead.values()
        ]
        return {
            "day": self.day,
            "sub_phase": self.sub_phase,
            "your_position": self.your_position,
            "role": self.role,
            "publicly_revealed_seer": self.publicly_revealed_seer,
            "wolf_teammates": sorted(self.wolf_teammates),
            "alpha_wolf": self.alpha_wolf_seat(),
            "alive_seats": list(self.alive_seats),
            "estimated_wolves_left": self.estimated_wolves_left,
            "dead": dead_list,
            "seer_checks": {str(k): v for k, v in sorted(self.seer_checks.items())},
            "seer_check_nights": self.seer_check_nights,
            "seer_claims": claims,
            "proven_wolves": sorted(self.proven_wolves()),
            "live_vote_intent": {str(k): v for k, v in sorted(self.live_vote_intent.items())},
            "vote_intent_changes": self.vote_intent_changes,
            "live_wagons": [[t, c] for t, c in self.live_wagons()],
            "weighted_declared_support": self.weighted_declared_support(),
            "declarations_by_day": self.declarations_by_day,
            "explicit_abstentions_by_day": {day: sorted(seats) for day, seats in self.explicit_abstentions_by_day.items() if seats},
            "wolf_vote_paths": self.wolf_vote_paths() if self.role == "werewolf" and self.sub_phase == "day_vote" else {},
            "pack_kill_plan": self.pack_kill_plan,
            "pack_kill_plan_day": self.pack_kill_plan_day,
            "pack_kill_plan_by": self.pack_kill_plan_by,
            "pack_kill_plan_seq": self.pack_kill_plan_seq,
            "pack_vote_intent": self.pack_vote_intent,
            "coordinated_kill_target": self.coordinated_kill_target(),
            "no_elim_streak": self.no_elim_streak,
            "no_elimination_can_win_today": self.no_elimination_can_win_today(),
            "vote_eliminations": self.vote_eliminations,
            "vote_history": {
                str(d): {str(v): tgt for v, tgt in sorted(vmap.items())}
                for d, vmap in sorted(self.vote_history.items())
            },
            "suspicion_scores": scores,
            "chat_count": len(self.chat_log),
            "dm_count": len(self.dm_log),
            "last_chat_seq": self.last_chat_seq,
            "pending_own_message": self.pending_own_message,
            "sent_by_day": {str(d): n for d, n in sorted(self._sent_by_day.items())},
            "ended_days": sorted(self._ended_days),
            "terminated_by_day": {day: sorted(seats) for day, seats in self._terminated_by_day.items()},
        }
