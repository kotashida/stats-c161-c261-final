"""Persistent per-match memory for Pokémon VGC Doubles Draft (Open-Sheet Draft Cache + Protocol + Turn State)."""

from __future__ import annotations

from typing import Any

from altruagent import GameState

from .type_chart import normalize_id

PROTECT_MOVES_IDS = frozenset({
    "protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
    "silktrap", "burningbulwark", "wideguard", "quickguard",
})

_PERSONAL_PROTECT_IDS = PROTECT_MOVES_IDS - {"wideguard", "quickguard"}
_CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})
_UNKNOWN_ITEM_SENTINELS = frozenset({"unknownitem", "unknown", "none", "null"})
_UNKNOWN_ABILITY_SENTINELS = frozenset({"unknownability", "unknown", "none", "null"})
_STATIC_OTS_KEYS = (
    "card_id", "id", "species", "name", "types", "type",
    "ability", "item", "moves", "evs", "ivs", "nature", "level",
    "base_stats", "stats", "tera_type",
)


def _merge_move_lists(cached_moves: Any, live_moves: Any) -> list[Any]:
    """Preserve all known Open-Team-Sheet moves while adding any newly revealed live moves."""
    merged: list[Any] = []
    seen: set[str] = set()
    for source in (cached_moves, live_moves):
        if not isinstance(source, list):
            continue
        for m in source:
            if isinstance(m, dict):
                mid = normalize_id(m.get("move_id") or m.get("id") or m.get("name"))
            else:
                mid = normalize_id(str(m))
            if mid and mid not in seen:
                seen.add(mid)
                merged.append(m)
    return merged[:4]


def protocol_delta(raw: Any, previous_tail: list[str]) -> tuple[list[str], list[str]]:
    """Read new Showdown lines from cumulative logs or overlapping windows."""
    if isinstance(raw, str):
        raw = raw.splitlines()
    if not isinstance(raw, list):
        return [], previous_tail
    lines = [line.strip() for line in raw if isinstance(line, str) and line.strip()]
    if not lines:
        return [], previous_tail
    size = len(previous_tail)
    if size:
        for start in range(len(lines) - size, -1, -1):
            if lines[start:start + size] == previous_tail:
                return lines[start + size:], lines[-48:]
        for overlap in range(min(size, len(lines)), 0, -1):
            if lines[:overlap] == previous_tail[-overlap:]:
                return lines[overlap:], lines[-48:]
    return lines, lines[-48:]


class PokemonBattleMemory:
    """Stores everything learned from Draft -> Team Preview -> Battle across turns."""

    def __init__(self) -> None:
        # Open Team Sheet cache from shared 18-card Snake Draft pool!
        self.pool_cards_by_id: dict[str, dict[str, Any]] = {}
        self.pool_cards_by_species: dict[str, dict[str, Any]] = {}
        self.my_draft_roster: list[dict[str, Any]] = []
        self.opp_draft_roster: list[dict[str, Any]] = []

        # Team Preview plan
        self.win_condition: str = ""
        self.my_brought: list[str] = []

        # Battle tracking (keyed by normalized species identity, NOT slot index!)
        self.turn_number: int = 0
        self.my_prev_active: set[str] = set()
        self.opp_prev_active: set[str] = set()
        self.my_current_active: set[str] = set()
        self.opp_current_active: set[str] = set()
        self.seen_opp_species: set[str] = set()
        self.fainted_my_species: set[str] = set()
        self.fainted_opp_species: set[str] = set()

        # Protocol-derived tactical telemetry
        self._my_side_id: str | None = None  # "p1" or "p2"
        self._protocol_tail: list[str] = []
        self._proto_turn: int = 0
        self._slot_species: dict[str, str] = {}  # e.g. "p2a" -> "incineroar"
        self._last_mover: tuple[bool, str, str] | None = None  # (is_mine, species, move_id)
        self.opp_last_move: dict[str, str] = {}
        self.opp_choice_locked: dict[str, str] = {}
        self.opp_protect_streak: dict[str, int] = {}
        self.opp_taunted: set[str] = set()
        self.revealed_opp_items: dict[str, str] = {}
        self.revealed_opp_moves: dict[str, list[str]] = {}
        self.consumed_items: set[tuple[bool, str]] = set()
        self.paradox_active: set[tuple[bool, str]] = set()
        self._entry_turns: dict[tuple[bool, str], int] = {}
        self._own_resolved_protect: dict[str, tuple[int, int]] = {}

        # Consecutive Protect streak per species
        self.consecutive_protects: dict[str, int] = {}
        self._last_turn_seen: int = -1
        self._last_state_version: int | None = None
        self._protect_before_decision: dict[str, int] = {}
        self._action_turn: int | None = None
        self._action_active: set[str] = set()

    # -- Phase 1: Draft caching ---------------------------------------------------------------

    def record_draft_state(
        self,
        cards_by_id: dict[str, dict[str, Any]],
        my_roster: list[dict[str, Any]],
        opp_roster: list[dict[str, Any]],
    ) -> None:
        for cid, card in cards_by_id.items():
            self.pool_cards_by_id[cid] = dict(card)
            sp = card.get("species") or card.get("name")
            if sp:
                self.pool_cards_by_species[normalize_id(str(sp))] = dict(card)

        if my_roster:
            self.my_draft_roster = [self.enrich_mon(m, is_opponent=False) for m in my_roster]
        if opp_roster:
            self.opp_draft_roster = [self.enrich_mon(m, is_opponent=True) for m in opp_roster]

    def enrich_mon(
        self,
        mon: dict[str, Any] | str | None,
        species_fallback: str | None = None,
        *,
        is_opponent: bool | None = None,
    ) -> dict[str, Any]:
        """Merge live battle/preview dict with full Draft Open-Team-Sheet details without clobbering OTS data."""
        if isinstance(mon, str):
            by_card = self.pool_cards_by_id.get(mon)
            if by_card is not None:
                merged = dict(by_card)
                if is_opponent is True:
                    merged["_is_opponent"] = True
                return merged
            base: dict[str, Any] = {"species": mon}
        elif isinstance(mon, dict):
            base = dict(mon)
        else:
            base = {"species": species_fallback} if species_fallback else {}

        opp_flag = bool(base.get("_is_opponent")) if is_opponent is None else is_opponent

        card_id = base.get("card_id") or base.get("id")
        cached = self.pool_cards_by_id.get(str(card_id)) if card_id else None
        if cached is None:
            sp = base.get("species") or base.get("name") or species_fallback
            if sp:
                cached = self.pool_cards_by_id.get(str(sp)) or self.pool_cards_by_species.get(normalize_id(str(sp)))

        merged = dict(cached) if cached else {}
        unrevealed_hp = (
            isinstance(base.get("max_hp"), (int, float))
            and base.get("max_hp") == 0
            and not base.get("fainted")
        )

        for k, v in base.items():
            # Do not clobber cached real species name with a raw card_id placeholder
            if k == "species" and card_id and str(v) == str(card_id) and merged.get("species"):
                continue
            # Never store Team Preview unrevealed HP placeholders (0/0)
            if unrevealed_hp and k in ("current_hp", "max_hp", "current_hp_fraction", "hp", "maxhp", "hp_fraction"):
                continue
            if k == "item":
                if v == "":
                    # Explicit empty string in live battle means item was consumed or Knocked Off!
                    merged["item"] = ""
                elif isinstance(v, str) and normalize_id(v) not in _UNKNOWN_ITEM_SENTINELS:
                    merged["item"] = v
                continue
            if k == "ability":
                if isinstance(v, str) and normalize_id(v) not in _UNKNOWN_ABILITY_SENTINELS:
                    merged["ability"] = v
                continue
            if k == "moves":
                if isinstance(v, list) and v:
                    merged["moves"] = _merge_move_lists(merged.get("moves"), v)
                continue
            if k in ("evs", "ivs", "base_stats", "stats"):
                if isinstance(v, dict) and v:
                    merged[k] = v
                continue
            if v is not None and v != "" and v != []:
                merged[k] = v

        sp_nid = normalize_id(merged.get("species") or merged.get("name") or species_fallback)
        if opp_flag:
            merged["_is_opponent"] = True
            if sp_nid:
                if sp_nid in self.revealed_opp_moves:
                    merged["moves"] = _merge_move_lists(merged.get("moves"), self.revealed_opp_moves[sp_nid])
                if ("item" not in base or (base["item"] != "" and
                        normalize_id(base["item"]) in _UNKNOWN_ITEM_SENTINELS)) and sp_nid in self.revealed_opp_items:
                    merged["item"] = self.revealed_opp_items[sp_nid]
                if (False, sp_nid) in self.consumed_items:
                    merged["item"] = ""
                if (False, sp_nid) in self.paradox_active:
                    merged["_paradox_active"] = True
        elif sp_nid:
            if (True, sp_nid) in self.consumed_items:
                merged["item"] = ""
            if (True, sp_nid) in self.paradox_active:
                merged["_paradox_active"] = True

        return merged

    def cached_card(self, species: str | None) -> dict[str, Any] | None:
        if not species:
            return None
        return self.pool_cards_by_species.get(normalize_id(species))

    # -- Phase 2: Team Preview ----------------------------------------------------------------

    def record_preview(self, own: list[dict[str, Any]], foes: list[dict[str, Any]]) -> None:
        """Refresh all six cards once both sides finish drafting without polluting OTS cache with dynamic HP."""
        if own:
            self.my_draft_roster = [self.enrich_mon(mon, is_opponent=False) for mon in own]
        if foes:
            self.opp_draft_roster = [self.enrich_mon(mon, is_opponent=True) for mon in foes]
        for mon in self.my_draft_roster + self.opp_draft_roster:
            species = normalize_id(mon.get("species") or mon.get("name"))
            if not species:
                continue
            # Preserve only static Open-Team-Sheet metadata in pool cache
            static = {k: mon[k] for k in _STATIC_OTS_KEYS if k in mon and mon[k] not in (None, "", [], {})}
            if static.get("item") and normalize_id(str(static["item"])) in _UNKNOWN_ITEM_SENTINELS:
                static.pop("item", None)
            existing = dict(self.pool_cards_by_species.get(species) or {})
            for k, v in static.items():
                if k == "moves":
                    existing["moves"] = _merge_move_lists(existing.get("moves"), v)
                else:
                    existing[k] = v
            self.pool_cards_by_species[species] = existing

    def record_lineup(self, bring: list[str], win_condition: str = "") -> None:
        self.my_brought = list(bring)
        self.win_condition = win_condition.strip()[:200]

    # -- Phase 3: Battle Turn & Protocol Tracking ---------------------------------------------

    def _detect_my_side(self, obs: dict[str, Any], my_actives: list[dict[str, Any]]) -> None:
        if self._my_side_id is not None:
            return
        team = obs.get("team")
        if isinstance(team, dict):
            for key in team:
                ks = str(key).strip().lower()
                if ks.startswith("p1:"):
                    self._my_side_id = "p1"
                    return
                if ks.startswith("p2:"):
                    self._my_side_id = "p2"
                    return
        opp_team = obs.get("opponent_team")
        if isinstance(opp_team, dict):
            for key in opp_team:
                ks = str(key).strip().lower()
                if ks.startswith("p1:"):
                    self._my_side_id = "p2"
                    return
                if ks.startswith("p2:"):
                    self._my_side_id = "p1"
                    return

    @staticmethod
    def _parse_slot_token(token: str) -> tuple[str, str, str]:
        """Parse ``'p2a: Iron Hands'`` into ``('p2', 'p2a', 'ironhands')``."""
        raw = token.strip()
        if ":" not in raw:
            return "", "", ""
        slot_part, name_part = raw.split(":", 1)
        slot_key = slot_part.strip().lower()
        side = slot_key[:2] if len(slot_key) >= 2 and slot_key[:2] in ("p1", "p2") else ""
        return side, slot_key, normalize_id(name_part)

    def _parse_protocol_log(self, obs: dict[str, Any], my_actives: list[dict[str, Any]]) -> None:
        self._detect_my_side(obs, my_actives)
        proto = obs.get("protocol_log") or obs.get("protocol_log_tail")
        if isinstance(proto, str):
            lines = [ln.strip() for ln in proto.splitlines() if ln.strip()]
        elif isinstance(proto, list):
            lines = [str(ln).strip() for ln in proto if str(ln).strip()]
        else:
            return

        # Fallback side detection from initial |switch| lines if team dict wasn't keyed by p1:/p2:
        if self._my_side_id is None and my_actives:
            my_ids = {normalize_id(m.get("species") or m.get("name")) for m in my_actives if isinstance(m, dict)}
            my_ids.discard("")
            for line in lines:
                if line.startswith("|switch|"):
                    parts = line.split("|")
                    if len(parts) >= 4:
                        side, _, _ = self._parse_slot_token(parts[2])
                        sp = normalize_id(parts[3].split(",", 1)[0])
                        if side and sp in my_ids:
                            self._my_side_id = side
                            break

        if self._my_side_id is None:
            return

        new_lines, self._protocol_tail = protocol_delta(lines, self._protocol_tail)
        for line in new_lines:
            if not line.startswith("|"):
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            tag = parts[1]

            if tag == "turn" and len(parts) >= 3:
                try:
                    self._proto_turn = int(parts[2])
                except ValueError:
                    pass
                self._last_mover = None
                continue

            if tag in ("switch", "drag", "replace") and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = normalize_id(parts[3].split(",", 1)[0]) or nick_id
                if not side or not sp:
                    continue
                is_mine = side == self._my_side_id
                prev_sp = self._slot_species.get(slot_key)
                if prev_sp and prev_sp != sp:
                    self.paradox_active.discard((is_mine, prev_sp))
                    if not is_mine:
                        self.opp_last_move.pop(prev_sp, None)
                        self.opp_choice_locked.pop(prev_sp, None)
                        self.opp_protect_streak.pop(prev_sp, None)
                        self.opp_taunted.discard(prev_sp)
                self._slot_species[slot_key] = sp
                if tag != "replace":
                    self._entry_turns[is_mine, sp] = self._proto_turn
                    if is_mine:
                        self._own_resolved_protect[sp] = self._proto_turn, 0
                if not is_mine:
                    self.seen_opp_species.add(sp)
                    self.opp_last_move.pop(sp, None)
                    self.opp_choice_locked.pop(sp, None)
                    self.opp_protect_streak.pop(sp, None)
                    self.opp_taunted.discard(sp)
                continue

            if tag == "move" and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                move_name = parts[3].strip()
                mid = normalize_id(move_name)
                if not side or not sp or not mid:
                    continue
                is_mine = side == self._my_side_id
                self._last_mover = (is_mine, sp, mid)
                if is_mine:
                    _, streak = self._own_resolved_protect.get(sp, (0, 0))
                    self._own_resolved_protect[sp] = self._proto_turn, streak + 1 if mid in _PERSONAL_PROTECT_IDS else 0
                else:
                    self.seen_opp_species.add(sp)
                    rev = self.revealed_opp_moves.setdefault(sp, [])
                    if mid not in {normalize_id(x) for x in rev}:
                        rev.append(move_name)
                    self.opp_last_move[sp] = mid
                    # Track Choice-lock if opponent currently holds a Choice item (not consumed/Knocked Off)
                    if (False, sp) not in self.consumed_items:
                        cached_item = self.revealed_opp_items.get(sp) or (self.pool_cards_by_species.get(sp) or {}).get("item")
                        if normalize_id(cached_item) in _CHOICE_ITEMS:
                            self.opp_choice_locked[sp] = mid
                    if mid in _PERSONAL_PROTECT_IDS:
                        self.opp_protect_streak[sp] = self.opp_protect_streak.get(sp, 0) + 1
                    else:
                        self.opp_protect_streak[sp] = 0
                continue

            if tag in {"-fail", "cant"} and len(parts) >= 3:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                is_mine = side == self._my_side_id
                if side and sp and (tag == "cant" or (
                    self._last_mover and self._last_mover[:2] == (is_mine, sp)
                    and self._last_mover[2] in _PERSONAL_PROTECT_IDS
                )):
                    if is_mine:
                        self._own_resolved_protect[sp] = self._proto_turn, 0
                    else:
                        self.opp_protect_streak[sp] = 0
                continue

            if tag == "faint" and len(parts) >= 3:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                if not side or not sp:
                    continue
                is_mine = side == self._my_side_id
                self.paradox_active.discard((is_mine, sp))
                if is_mine:
                    self.fainted_my_species.add(sp)
                else:
                    self.seen_opp_species.add(sp)
                    self.fainted_opp_species.add(sp)
                    self.opp_last_move.pop(sp, None)
                    self.opp_choice_locked.pop(sp, None)
                    self.opp_protect_streak.pop(sp, None)
                    self.opp_taunted.discard(sp)
                continue

            if tag == "-enditem" and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                if side and sp:
                    is_mine = side == self._my_side_id
                    self.consumed_items.add((is_mine, sp))
                    if not is_mine:
                        self.opp_choice_locked.pop(sp, None)
                continue

            if tag == "-item" and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                item_name = parts[3].strip()
                if side and sp and item_name:
                    is_mine = side == self._my_side_id
                    self.consumed_items.discard((is_mine, sp))
                    if not is_mine:
                        self.revealed_opp_items[sp] = item_name
                        if normalize_id(item_name) not in _CHOICE_ITEMS:
                            self.opp_choice_locked.pop(sp, None)
                continue

            if tag == "-activate" and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                effect = normalize_id(parts[3])
                if side and sp and ("protosynthesis" in effect or "quarkdrive" in effect):
                    self.paradox_active.add((side == self._my_side_id, sp))
                continue

            if tag == "-end" and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                effect = normalize_id(parts[3])
                if side and sp:
                    is_mine = side == self._my_side_id
                    if "protosynthesis" in effect or "quarkdrive" in effect:
                        self.paradox_active.discard((is_mine, sp))
                    if not is_mine and "taunt" in effect:
                        self.opp_taunted.discard(sp)
                continue

            if tag == "-start" and len(parts) >= 4:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                effect = normalize_id(parts[3])
                if side and sp and side != self._my_side_id and "taunt" in effect:
                    self.opp_taunted.add(sp)
                continue

            # Detect revealed opponent items from [from] item: X (e.g. Life Orb, Leftovers, Rocky Helmet)
            if len(parts) >= 4 and "[from] item:" in line:
                side, slot_key, nick_id = self._parse_slot_token(parts[2])
                sp = self._slot_species.get(slot_key) or nick_id
                if side and sp and side != self._my_side_id and (False, sp) not in self.consumed_items:
                    for part in parts[3:]:
                        if "[from] item:" in part:
                            item_name = part.split("[from] item:", 1)[1].strip()
                            if item_name:
                                self.revealed_opp_items[sp] = item_name
                            break

    def update_battle_turn(
        self,
        state: GameState,
        my_actives: list[dict[str, Any]],
        opp_actives: list[dict[str, Any]],
    ) -> None:
        obs = state.raw.get("observation") if isinstance(state.raw.get("observation"), dict) else {}
        self._parse_protocol_log(obs, my_actives)

        # Also harvest fainted mons from team / opponent_team dicts if present
        for side_key, fainted_set in (("team", self.fainted_my_species), ("opponent_team", self.fainted_opp_species)):
            raw_team = obs.get(side_key)
            mons = list(raw_team.values()) if isinstance(raw_team, dict) else (raw_team if isinstance(raw_team, list) else [])
            for m in mons:
                if isinstance(m, dict) and m.get("fainted"):
                    nid = normalize_id(m.get("species") or m.get("name"))
                    if nid:
                        fainted_set.add(nid)
                        if side_key == "opponent_team":
                            self.seen_opp_species.add(nid)

        turn = obs.get("turn")
        if not isinstance(turn, int):
            turn = self.turn_number + int(state.state_version != self._last_state_version)
        self._last_state_version = state.state_version

        my_now = {normalize_id(m.get("species") or m.get("name")) for m in my_actives if isinstance(m, dict)}
        opp_now = {normalize_id(m.get("species") or m.get("name")) for m in opp_actives if isinstance(m, dict)}
        my_now.discard("")
        opp_now.discard("")

        for sp in opp_now:
            self.seen_opp_species.add(sp)

        if turn != self._last_turn_seen:
            self.my_prev_active = (
                self._action_active if self._action_turn == self._last_turn_seen else self.my_current_active
            )
            self.opp_prev_active = self.opp_current_active
            self.turn_number = turn
            self._last_turn_seen = turn
        for sp in self.my_current_active - my_now:
            self.consecutive_protects.pop(sp, None)
        self.my_current_active = my_now
        self.opp_current_active = opp_now

    def entered_this_turn(self, species: str | None, *, is_mine: bool = True) -> bool:
        """True if ``species`` was NOT already active on the previous turn (i.e., Fake Out legal!)."""
        nid = normalize_id(species)
        if not nid:
            return False
        entry = self._entry_turns.get((is_mine, nid))
        if entry is not None and self._proto_turn == self.turn_number:
            return entry == self.turn_number - 1
        prev = self.my_prev_active if is_mine else self.opp_prev_active
        return nid not in prev

    def protect_streak(self, species: str | None) -> int:
        nid = normalize_id(species)
        resolved = self._own_resolved_protect.get(nid)
        if resolved and resolved[0] == self.turn_number - 1:
            return resolved[1]
        streaks = self._protect_before_decision if self._action_turn == self.turn_number else self.consecutive_protects
        return streaks.get(nid, 0)

    def opp_protect_count(self, species: str | None) -> int:
        nid = normalize_id(species)
        return self.opp_protect_streak.get(nid, 0) if nid else 0

    def opp_previous_move(self, species: str | None) -> str:
        nid = normalize_id(species)
        return self.opp_last_move.get(nid, "") if nid else ""

    def opp_locked_move(self, species: str | None) -> str:
        """Return the move an active Choice-item opponent is locked into, or ''."""
        nid = normalize_id(species)
        return self.opp_choice_locked.get(nid, "") if nid else ""

    def record_turn_action(
        self,
        turn_payload: dict[str, Any],
        slot_species: tuple[str, str],
        *,
        is_forced_switch: bool = False,
    ) -> None:
        """Update species-keyed Protect streaks after submitting a doubles turn."""
        if is_forced_switch or (
            not any(turn_payload[k].get("type") == "move" for k in ("slot_0", "slot_1"))
            and any(turn_payload[k].get("type") == "pass" for k in ("slot_0", "slot_1"))
        ):
            # Forced replacements occur inside the previous battle turn.
            return
        if self._action_turn != self.turn_number:
            self._protect_before_decision = self.consecutive_protects.copy()
            self._action_active = self.my_current_active.copy()
            self._action_turn = self.turn_number
        for idx, slot_key in enumerate(("slot_0", "slot_1")):
            sp = normalize_id(slot_species[idx])
            if not sp:
                continue
            act = turn_payload.get(slot_key) or {}
            # Do not reset Protect streak on a mid-turn forced-switch PASS.
            if act.get("type") == "pass":
                continue
            if act.get("type") == "move" and normalize_id(act.get("move_id")) in _PERSONAL_PROTECT_IDS:
                self.consecutive_protects[sp] = self._protect_before_decision.get(sp, 0) + 1
            else:
                self.consecutive_protects[sp] = 0

    def unseen_opp_bench_candidates(self) -> list[str]:
        """Return opponent's drafted species that could still be in the back (empty once all 4 brought are seen!)."""
        if len(self.seen_opp_species) >= 4:
            return []
        unseen: list[str] = []
        for m in self.opp_draft_roster:
            sp = str(m.get("species") or m.get("name") or "")
            if sp and normalize_id(sp) not in self.seen_opp_species:
                unseen.append(sp)
        return unseen

    def opp_unrevealed_count(self) -> int:
        return max(0, 4 - len(self.seen_opp_species))

    def opp_alive_count(self) -> int:
        return max(len(self.opp_current_active), 4 - len(self.fainted_opp_species))

    def my_alive_count(self) -> int:
        return max(len(self.my_current_active), 4 - len(self.fainted_my_species))

    def debug_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of internal battle memory for comprehensive match logs."""
        return {
            "turn": self.turn_number,
            "my_side": self._my_side_id,
            "my_alive": self.my_alive_count(),
            "opp_alive": self.opp_alive_count(),
            "my_prev_active": sorted(self.my_prev_active),
            "my_current_active": sorted(self.my_current_active),
            "opp_prev_active": sorted(self.opp_prev_active),
            "opp_current_active": sorted(self.opp_current_active),
            "seen_opp": sorted(self.seen_opp_species),
            "fainted_my": sorted(self.fainted_my_species),
            "fainted_opp": sorted(self.fainted_opp_species),
            "protect_streaks": {k: v for k, v in sorted(self.consecutive_protects.items()) if v},
            "opp_protect_streaks": {k: v for k, v in sorted(self.opp_protect_streak.items()) if v},
            "opp_last_move": dict(sorted(self.opp_last_move.items())),
            "opp_choice_locked": dict(sorted(self.opp_choice_locked.items())),
            "opp_taunted": sorted(self.opp_taunted),
            "consumed_items": [f"{'my' if mine else 'opp'}:{sp}" for mine, sp in sorted(self.consumed_items)],
            "paradox_active": [f"{'my' if mine else 'opp'}:{sp}" for mine, sp in sorted(self.paradox_active)],
            "revealed_opp_items": dict(sorted(self.revealed_opp_items.items())),
            "revealed_opp_moves": {k: list(v) for k, v in sorted(self.revealed_opp_moves.items())},
        }
