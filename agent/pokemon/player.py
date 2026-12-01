"""Stateful Pokémon VGC Doubles Draft player with Open-Sheet memory, ISO clocks, and tactical fallback."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import time
from typing import Any, Callable

from altruagent import DecisionContext, GameState, LegalAction, WithReasoning

from agent.llm import (
    LLMProvider,
    ProviderError,
    TransientProviderError,
    build_schema,
    call_provider_structured,
    sleep_brief,
)

from .analyzer import (
    HEAL_ALLY_MOVES,
    SCREEN_MOVES,
    _extract_battle_sides,
    _extract_draft_cards,
    _extract_draft_rosters,
    _extract_my_roster_details,
    _extract_opponent_preview_roster,
    _find_mon_info,
    _rank_lineups,
    _resolve_target_options,
    build_doubles_prompt,
    build_draft_prompt,
    build_lineup_prompt,
    rank_joint_doubles_lines,
    score_draft_action,
)
from .damage_calc import BENEFICIAL_ABSORB_ABILITIES, move_profile
from .memory import PokemonBattleMemory, protocol_delta
from .type_chart import normalize_id

# Clock budgets (seconds):
# - Draft: 15s server clock -> 10s total LLM cap (also clamped by ISO decision_deadline_at!)
# - Team Preview: 90s server clock -> 25s total LLM cap
# - Doubles Turn: 55s turn / 420s total bank -> 22s total LLM cap
DRAFT_LLM_CAP_SECONDS = 10.0
LINEUP_LLM_CAP_SECONDS = 25.0
TURN_LLM_CAP_SECONDS = 22.0
MIN_ATTEMPT_SECONDS = 2.5
MAX_ATTEMPTS = 2
REASONING_CHAR_LIMIT = 240

_POKEMON_SYSTEM_PROMPT = (
    "You are an elite tournament Pokémon VGC Doubles AI. Follow the listed options strictly. "
    "Use estimated damage, speed order, priority brackets (Fake Out +3 > Extreme Speed/First Impression +2 > Grassy Glide/Sucker Punch/Aqua Jet +1 > normal 0), "
    "stat boosts, status, abilities (Stamina/Rough Skin/Defiant/Competitive/Magic Bounce/Armor Tail/Steam Engine/Thermal Exchange), "
    "items (Focus Sash only works at 100% HP; Assault Vest/Mental Herb/Clear Amulet/Rocky Helmet), and active field turn counts. "
    "Fake Out works ONLY on the first action after entry; never repeat active Tailwind/Screens; avoid feeding weak/multi-hit attacks into Stamina or contact recoil unless KOing. "
    "Compare the payoff after both sides act. Check whether faster foes can stop either move, whether an opposing attack hits both slots, and which replacement survives the current field. "
    "The ranked lines approximate attack outcomes. Consider opposing Protect, switches and redirection before committing both attacks to one target. "
    "Distinguish damaging moves from status moves when using immunities. "
    "NEVER target your ALLY with damaging or hostile status moves unless it is a support move or beneficial ally-absorb ability proc, "
    "and avoid ally-hitting spread moves unless your ally is immune or uses Protect. "
    "Return ONLY valid JSON matching the schema. Keep reasoning_summary to 1 short public sentence."
)


def _env_effort(var_name: str, default: str) -> str:
    raw = (os.environ.get(var_name) or "").strip().lower()
    if raw in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        return raw
    return default


def _env_cap(var_name: str, default: float) -> float:
    raw = (os.environ.get(var_name) or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) and val >= MIN_ATTEMPT_SECONDS else default
    except ValueError:
        return default


class ValidationError(ValueError):
    """Raised when the LLM returns an illegal or malformed Pokémon decision."""


def _parse_iso_deadline_seconds(deadline_val: Any, *, now_utc: Callable[[], dt.datetime] | None = None) -> float | None:
    """Parse an ISO-8601 timestamp (e.g. ``decision_deadline_at``) into remaining seconds."""
    if not isinstance(deadline_val, str) or not deadline_val.strip():
        return None
    raw = deadline_val.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        target = dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=dt.timezone.utc)
    now = now_utc() if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    return (target - now).total_seconds()


class PokemonPlayer:
    """Per-match stateful player for ``pokemon_vgc_doubles_draft``."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        utc_now: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._provider = provider
        self._log = log
        self._clock = clock
        self._utc_now = utc_now
        self._turn_count = 0
        self._protocol_tail: list[str] = []
        self._logged_config = False
        self._logged_draft_pool = False
        self.memory = PokemonBattleMemory()
        self.llm_calls = 0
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

    def _log_startup_config(self) -> None:
        if self._logged_config:
            return
        self._logged_config = True
        cfg = {
            "model": getattr(self._provider, "model", "?"),
            "draft_effort": _env_effort("POKEMON_DRAFT_EFFORT", "low"),
            "preview_effort": _env_effort("POKEMON_PREVIEW_EFFORT", "medium"),
            "turn_effort": _env_effort("POKEMON_TURN_EFFORT", "low"),
            "draft_cap_s": _env_cap("POKEMON_DRAFT_CAP_SECONDS", DRAFT_LLM_CAP_SECONDS),
            "preview_cap_s": _env_cap("POKEMON_PREVIEW_CAP_SECONDS", LINEUP_LLM_CAP_SECONDS),
            "turn_cap_s": _env_cap("POKEMON_TURN_CAP_SECONDS", TURN_LLM_CAP_SECONDS),
        }
        self._file_log(f"[pokemon_config] {json.dumps(cfg, ensure_ascii=True)}")
        self._file_log(f"[system_prompt] {_POKEMON_SYSTEM_PROMPT}")

    def llm_usage_summary(self) -> dict[str, Any]:
        """Return cumulative match LLM token, cache, retry, and latency totals for post-match analysis."""
        return {
            "llm_calls": self.llm_calls,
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
        budget_s: float,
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
                or (usage.get("output_tokens_details") or {}).get("thinking_tokens")
                or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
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
            "attempt": attempt,
            "budget_s": round(budget_s, 2),
            "remaining_before_s": round(remaining_s, 2),
            "elapsed_s": round(elapsed_s, 3),
            "effort": effort,
            **{k: v for k, v in meta.items() if v is not None},
        }
        if error:
            record["error"] = error
        self._file_log(f"[llm_meta] {json.dumps(record, ensure_ascii=True, default=str)}")
        if thinking:
            self._file_log(f"[llm_thinking] ({schema_name} #{attempt})\n{thinking}")
        if raw_parsed is not None:
            self._file_log(f"[llm_raw] ({schema_name} #{attempt}) {json.dumps(raw_parsed, ensure_ascii=True, default=str)}")
        elif raw_text:
            self._file_log(f"[llm_raw_text] ({schema_name} #{attempt}) {raw_text}")

    def log_protocol_delta(self, state: GameState) -> None:
        """Write any new Showdown protocol_log lines from ``state`` to the match log file."""
        obs = state.raw.get("observation")
        if not isinstance(obs, dict):
            return
        lines, self._protocol_tail = protocol_delta(obs.get("protocol_log") or obs.get("protocol_log_tail"), self._protocol_tail)
        for line in lines:
            self._file_log(f"[protocol] {line}")

    def _log_decision_state(self, phase: str, state: GameState) -> None:
        obs = state.raw.get("observation")
        if not isinstance(obs, dict):
            return
        snapshot = {key: value for key, value in obs.items() if key != "protocol_log"}
        protocol = obs.get("protocol_log")
        if isinstance(protocol, list):
            snapshot["protocol_log_tail"] = protocol[-24:]
        record = {
            "phase": phase, "state_version": state.state_version, "observation": snapshot,
            "legal_actions": [
                {"action_id": a.action_id, "label": a.label, "input": a.input} for a in state.legal_actions
            ],
        }
        self._file_log(f"[pokemon] DECISION STATE {json.dumps(record, ensure_ascii=True, default=str)}")

    @staticmethod
    def _fmt_slot_play(species: str, payload: dict[str, Any]) -> str:
        sp = species or "?"
        ptype = payload.get("type")
        if ptype == "pass":
            return f"{sp}:PASS"
        if ptype == "switch":
            return f"{sp}:SWITCH->{payload.get('species')}"
        mv = payload.get("move_id")
        tgt = payload.get("target")
        return f"{sp}:{mv}({tgt})" if tgt is not None else f"{sp}:{mv}"

    def choose_action(self, state: GameState, context: DecisionContext) -> WithReasoning:
        if not state.legal_actions:
            raise ValidationError("choose_action called with no legal actions.")
        self._log_startup_config()

        first = state.legal_actions[0]
        template = first.input.get("action") if isinstance(first.input, dict) else None
        is_template = isinstance(template, dict) and (
            template.get("type") == first.action_id or "instructions" in template
        )

        if is_template and template.get("type") == "select_lineup":
            return self._play_lineup(template, state)
        if is_template and template.get("type") == "doubles_turn":
            return self._play_doubles_turn(template, state)
        return self._play_draft(state, context)

    # -- Phase 1: Draft (15s clock -> 9s cap, low effort for guaranteed speed) ----------------

    def _play_draft(self, state: GameState, context: DecisionContext) -> WithReasoning:
        self._log_decision_state("draft", state)
        by_id = {a.action_id: a for a in state.legal_actions}
        schema = build_schema(
            {
                "action_id": {"type": "string", "enum": list(by_id.keys())},
                "reasoning_summary": {"type": "string"},
            }
        )
        prompt = build_draft_prompt(state, context.seat_position, memory=self.memory)
        if not self._logged_draft_pool and self.memory.pool_cards_by_id:
            self._logged_draft_pool = True
            pool_lines = [
                f"{cid}:{c.get('species') or '?'}({c.get('ability') or '?'}|{c.get('item') or '?'}|{'/'.join(str(m) for m in (c.get('moves') or [])[:4])})"
                for cid, c in sorted(self.memory.pool_cards_by_id.items())
            ]
            self._file_log(f"[draft_pool] {'; '.join(pool_lines)}")
        self._file_log(
            f"[draft_state] my={[m.get('species') for m in self.memory.my_draft_roster]} | "
            f"opp={[m.get('species') for m in self.memory.opp_draft_roster]}"
        )
        self._file_log(f"[draft_context]\n{prompt}")

        cards_by_id = _extract_draft_cards(state)
        my_roster_s, opp_roster_s = _extract_draft_rosters(state, context.seat_position)
        my_roster_s = self.memory.my_draft_roster or my_roster_s
        opp_roster_s = self.memory.opp_draft_roster or opp_roster_s
        draft_ranked = sorted(
            ((score_draft_action(a, cards_by_id, my_roster_s, opp_roster_s), a) for a in state.legal_actions),
            key=lambda x: -x[0],
        )
        self._file_log(
            "[draft_ranking] " + ", ".join(f"#{i}:{a.action_id.split(':', 1)[-1]}({sc:+.2f})" for i, (sc, a) in enumerate(draft_ranked, 1))
        )

        def validate(answer: dict[str, Any]) -> LegalAction:
            aid = answer.get("action_id")
            if not isinstance(aid, str) or aid not in by_id:
                raise ValidationError(f"action_id {aid!r} not in legal options {list(by_id.keys())}")
            return by_id[aid]

        budget = self._effective_budget(_env_cap("POKEMON_DRAFT_CAP_SECONDS", DRAFT_LLM_CAP_SECONDS), state, safety_margin=3.5)
        t0 = self._clock()
        value, raw = self._ask_with_retry(
            "pokemon_draft", prompt, schema, validate, budget,
            reasoning_effort=_env_effort("POKEMON_DRAFT_EFFORT", "low"),
        )
        elapsed = self._clock() - t0
        pick_num = len(self.memory.my_draft_roster) + 1
        if value is not None:
            chosen_rank = next((i for i, (_, a) in enumerate(draft_ranked, 1) if a.action_id == value.action_id), None)
            chosen_sc = next((sc for sc, a in draft_ranked if a.action_id == value.action_id), None)
            top_sc = draft_ranked[0][0] if draft_ranked else None
            self._file_log(
                f"[draft_eval] pick={pick_num}/6 chosen={value.action_id} rank={chosen_rank}/{len(draft_ranked)} "
                f"score={chosen_sc:+.2f} top1={top_sc:+.2f} delta={(chosen_sc - top_sc):+.2f}"
                if chosen_sc is not None and top_sc is not None else f"[draft_eval] pick={pick_num}/6 chosen={value.action_id}"
            )
            summary = self._trim_reasoning(
                raw.get("reasoning_summary") if raw else None,
                f"Drafted {value.label or value.action_id}.",
            )
            self._log(
                f"[pokemon] DRAFT #{pick_num}/6 -> {value.label or value.action_id} "
                f"({elapsed:.2f}s / cap {budget:.1f}s) | {summary}"
            )
            return WithReasoning(value, summary)

        # Smart tactical draft fallback
        self.fallbacks += 1
        best = draft_ranked[0][1] if draft_ranked else state.legal_actions[0]
        self._log(f"[pokemon] DRAFT #{pick_num}/6 FALLBACK -> {best.label or best.action_id} ({elapsed:.2f}s)")
        return WithReasoning(best, f"Fallback draft pick: {best.label or best.action_id} for VGC synergy.")

    # -- Phase 2: Team Preview (90s clock -> 25s cap, medium effort + win_condition) ----------

    def _play_lineup(self, template: dict[str, Any], state: GameState) -> WithReasoning:
        self._log_decision_state("team_preview", state)
        roster = self._validate_lineup_template(template)
        species_array = {"type": "array", "items": {"type": "string", "enum": roster}}
        schema = build_schema(
            {
                "bring": species_array,
                "leads": species_array,
                "win_condition": {"type": "string"},
                "reasoning_summary": {"type": "string"},
            },
            required=["bring", "leads", "win_condition", "reasoning_summary"],
        )
        details = _extract_my_roster_details(state, self.memory)
        opp_preview = _extract_opponent_preview_roster(state, self.memory)
        self.memory.record_preview(
            [details.get(normalize_id(species)) or self.memory.enrich_mon(species) for species in roster],
            opp_preview,
        )
        lineup_ranked = _rank_lineups(roster, details, opp_preview)
        prompt = build_lineup_prompt(roster, state, memory=self.memory, ranked=lineup_ranked)
        self._file_log(f"[preview_context]\n{prompt}")
        self._file_log(
            "[preview_ranking] " + " | ".join(
                f"#{i}:bring={list(sq)},leads={list(ld)}({sc:+.2f})"
                for i, (sc, sq, ld) in enumerate(lineup_ranked[:6], 1)
            )
        )

        def validate(answer: dict[str, Any]) -> dict[str, Any]:
            bring = answer.get("bring")
            leads = answer.get("leads")
            if (
                not isinstance(bring, list)
                or len(bring) != 4
                or not all(isinstance(sp, str) for sp in bring)
                or len(set(bring)) != 4
                or not set(bring) <= set(roster)
            ):
                raise ValidationError(f"bring must be 4 distinct species from {roster}, got {bring!r}")
            if (
                not isinstance(leads, list)
                or len(leads) != 2
                or not all(isinstance(sp, str) for sp in leads)
                or len(set(leads)) != 2
                or not set(leads) <= set(bring)
            ):
                raise ValidationError(f"leads must be 2 distinct species from bring {bring}, got {leads!r}")
            return {"type": "select_lineup", "bring": list(bring), "leads": list(leads)}

        budget = self._effective_budget(_env_cap("POKEMON_PREVIEW_CAP_SECONDS", LINEUP_LLM_CAP_SECONDS), state, safety_margin=5.0)
        t0 = self._clock()
        value, raw = self._ask_with_retry(
            "select_lineup", prompt, schema, validate, budget,
            reasoning_effort=_env_effort("POKEMON_PREVIEW_EFFORT", "medium"),
        )
        elapsed = self._clock() - t0
        if value is not None:
            bring_set = set(value["bring"])
            chosen_lr = next(((i, sc, leads) for i, (sc, sq, leads) in enumerate(lineup_ranked, 1)
                              if set(sq) == bring_set), (None, None, ()))
            top_lsc = lineup_ranked[0][0] if lineup_ranked else None
            self._file_log(
                f"[preview_eval] chosen_bring={value['bring']} leads={value['leads']} "
                f"squad_rank={chosen_lr[0]}/{len(lineup_ranked)} score={chosen_lr[1]:+.2f} top1={top_lsc:+.2f} "
                f"ranked_leads={list(chosen_lr[2])}"
                if chosen_lr[1] is not None and top_lsc is not None
                else f"[preview_eval] chosen_bring={value['bring']} leads={value['leads']}"
            )
            win_con = self._trim_reasoning((raw or {}).get("win_condition"), "")
            self.memory.record_lineup(value["bring"], win_condition=win_con)
            summary = self._trim_reasoning(
                (raw or {}).get("reasoning_summary"),
                f"Leading {value['leads'][0]} and {value['leads'][1]}.",
            )
            wc_note = f" | win_con: {win_con}" if win_con else ""
            self._log(
                f"[pokemon] TEAM PREVIEW -> bring={value['bring']} leads={value['leads']} "
                f"({elapsed:.2f}s){wc_note} | {summary}"
            )
            return WithReasoning(value, summary)

        self.fallbacks += 1
        _, bring, leads = lineup_ranked[0]
        fb = {"type": "select_lineup", "bring": list(bring), "leads": list(leads)}
        self.memory.record_lineup(fb["bring"])
        self._log(f"[pokemon] TEAM PREVIEW FALLBACK -> bring={fb['bring']} leads={fb['leads']} ({elapsed:.2f}s)")
        return WithReasoning(fb, f"Fallback lineup: leading {fb['leads'][0]} and {fb['leads'][1]} for matchups.")

    # -- Phase 3: Doubles Turn (55s turn / 420s bank -> 18s cap, low effort for fast bank) ----

    def _play_doubles_turn(self, template: dict[str, Any], state: GameState) -> WithReasoning:
        self._log_decision_state("doubles_turn", state)
        slots = self._validate_doubles_template(template)
        slot_schema = build_schema(
            {
                "option": {"type": "integer"},
                "target": {"type": ["integer", "null"]},
            },
            required=["option", "target"],
        )
        schema = build_schema(
            {
                "slot_0": slot_schema,
                "slot_1": slot_schema,
                "reasoning_summary": {"type": "string"},
            }
        )
        self.log_protocol_delta(state)
        ranked = rank_joint_doubles_lines(template, state, memory=self.memory)
        if not ranked:
            raise ValidationError("No legal joint doubles action was offered by the server")
        prompt = build_doubles_prompt(template, state, memory=self.memory, ranked=ranked)
        my_actives, _, foes, field = _extract_battle_sides(state, self.memory, template=template)
        self._file_log(f"[memory_state] {json.dumps(self.memory.debug_snapshot(), ensure_ascii=True, default=str)}")
        self._file_log(f"[turn_context]\n{prompt}")
        self._file_log(
            "[turn_ranking_top10] " + " | ".join(
                f"#{i}:{desc}({sc:+.0f})" for i, (sc, _, _, desc) in enumerate(ranked[:10], 1)
            )
        )

        all_pass_only = all(
            all(opt.get("type") == "pass" for opt in slot["options"]) for slot in slots
        )
        slot_species = (
            str((slots[0].get("active") or {}).get("species") or ""),
            str((slots[1].get("active") or {}).get("species") or ""),
        )

        def build_slot(num: int, ans: Any) -> dict[str, Any]:
            if not isinstance(ans, dict):
                raise ValidationError(f"slot_{num} must be an object with 'option' and 'target'")
            idx = ans.get("option")
            target = ans.get("target")
            opts = slots[num]["options"]
            if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < len(opts)):
                raise ValidationError(f"slot_{num}.option must be integer 0..{len(opts) - 1}, got {idx!r}")
            opt = opts[idx]
            otype = opt["type"]
            if otype == "pass":
                return {"type": "pass"}
            if otype == "switch":
                return {"type": "switch", "species": opt["species"]}
            choice: dict[str, Any] = {"type": "move", "move_id": opt["move_id"]}
            legal_targets = opt.get("targets") or []
            if legal_targets:
                # Auto-normalize null -> 0 for field/self moves whose only legal target is [0]
                if target is None and legal_targets == [0]:
                    target = 0
                if type(target) is not int or target not in legal_targets:
                    raise ValidationError(
                        f"slot_{num}: target {target!r} is illegal for {opt['move_id']}; legal targets are {legal_targets}"
                    )
                choice["target"] = target
            return choice

        def validate(answer: dict[str, Any]) -> dict[str, Any]:
            s0 = build_slot(0, answer.get("slot_0"))
            s1 = build_slot(1, answer.get("slot_1"))
            if s0["type"] == "switch" and s1["type"] == "switch" and normalize_id(s0["species"]) == normalize_id(s1["species"]):
                raise ValidationError(f"duplicate switch: both slots cannot switch into {s0['species']}")
            if s0["type"] == "pass" and s1["type"] == "pass" and not all_pass_only:
                raise ValidationError("illegal double-pass: cannot pass both slots while a move or switch is available")
            for num, play in enumerate((s0, s1)):
                if play["type"] != "move":
                    continue
                opts = slots[num]["options"]
                option = opts[answer[f"slot_{num}"]["option"]]
                target = next(
                    (entry for entry in _resolve_target_options(option, num, slots, foes)
                     if entry["target"] == play.get("target")), None,
                )
                move = normalize_id(play["move_id"])
                issue = None
                my_conds = field.get("my_conds") or ()
                weather_id = normalize_id(field.get("weather"))
                if target and target["empty"]:
                    issue = "targets an empty position"
                elif target and target["side"] == "ally" and move not in HEAL_ALLY_MOVES:
                    ally_sp = str(target.get("species") or slot_species[1 - num] or "")
                    ally_mon = _find_mon_info(ally_sp, my_actives) or (self.memory.enrich_mon(ally_sp, is_opponent=False) if ally_sp else {})
                    ally_ab = normalize_id(ally_mon.get("ability")) if isinstance(ally_mon, dict) else ""
                    mtype, _, bp, _ = move_profile(option)
                    is_beneficial_absorb = bool(bp and mtype and mtype in BENEFICIAL_ABSORB_ABILITIES.get(ally_ab, frozenset()))
                    if not is_beneficial_absorb:
                        issue = f"{move} targets your own ALLY ({ally_sp or 'partner'}) instead of an opponent"
                elif move == "tailwind" and field["my_tailwind"]:
                    issue = "Tailwind is already active"
                elif move in SCREEN_MOVES and move in my_conds:
                    issue = f"{move} is already active"
                elif move == "auroraveil" and "snow" not in weather_id and "hail" not in weather_id:
                    issue = "Aurora Veil fails outside Snow/Hail"
                elif move in {"fakeout", "firstimpression"} and not self.memory.entered_this_turn(slot_species[num]):
                    issue = f"{move} only works on the first action after entry"
                if issue and any(line[num + 1] != play for line in ranked):
                    raise ValidationError(f"slot_{num}: {issue}; choose another offered play")
            return {"type": "doubles_turn", "slot_0": s0, "slot_1": s1}

        budget = self._effective_budget(_env_cap("POKEMON_TURN_CAP_SECONDS", TURN_LLM_CAP_SECONDS), state, safety_margin=5.0)
        t0 = self._clock()
        value, raw = self._ask_with_retry(
            "doubles_turn", prompt, schema, validate, budget,
            reasoning_effort=_env_effort("POKEMON_TURN_EFFORT", "low"),
        )
        elapsed = self._clock() - t0
        self._turn_count += 1
        turn_lbl = self.memory.turn_number or self._turn_count
        is_forced_switch = any(bool(s.get("force_switch")) for s in slots)

        if value is not None:
            chosen_idx = next(
                (i for i, (_, p0, p1, _) in enumerate(ranked, 1) if p0 == value["slot_0"] and p1 == value["slot_1"]),
                None,
            )
            if chosen_idx is not None:
                c_sc, _, _, c_desc = ranked[chosen_idx - 1]
                t_sc = ranked[0][0]
                self._file_log(
                    f"[turn_eval] turn={turn_lbl} chosen_rank={chosen_idx}/{len(ranked)} "
                    f"score={c_sc:+.1f} top1={t_sc:+.1f} delta={(c_sc - t_sc):+.1f} | {c_desc}"
                )
            else:
                self._file_log(
                    f"[turn_eval] turn={turn_lbl} chosen_rank=unranked/{len(ranked)} "
                    f"slot_0={value['slot_0']} slot_1={value['slot_1']}"
                )
            self.memory.record_turn_action(value, slot_species, is_forced_switch=is_forced_switch)
            summary = self._trim_reasoning(
                (raw or {}).get("reasoning_summary"),
                "Executing coordinated doubles turn.",
            )
            p0_s = self._fmt_slot_play(slot_species[0], value["slot_0"])
            p1_s = self._fmt_slot_play(slot_species[1], value["slot_1"])
            self._log(f"[pokemon] TURN {turn_lbl} -> {p0_s} | {p1_s} ({elapsed:.2f}s) | {summary}")
            return WithReasoning(value, summary)

        self.fallbacks += 1
        _, left, right, _ = ranked[0]
        fb = {"type": "doubles_turn", "slot_0": left, "slot_1": right}
        self.memory.record_turn_action(fb, slot_species, is_forced_switch=is_forced_switch)
        p0_s = self._fmt_slot_play(slot_species[0], fb["slot_0"])
        p1_s = self._fmt_slot_play(slot_species[1], fb["slot_1"])
        self._log(f"[pokemon] TURN {turn_lbl} FALLBACK -> {p0_s} | {p1_s} ({elapsed:.2f}s)")
        return WithReasoning(fb, "Fallback tactical doubles play based on KO and speed analysis.")

    # -- Helpers -------------------------------------------------------------------------------

    def _effective_budget(self, base_cap: float, state: GameState, *, safety_margin: float = 5.0) -> float:
        """Tighten the LLM cap using numeric timers, nested ``clock``, and ISO ``decision_deadline_at``."""
        budget = base_cap
        obs = state.raw.get("observation")
        if isinstance(obs, dict):
            timer_sources: list[dict[str, Any]] = [obs]
            clock_obj = obs.get("clock")
            if isinstance(clock_obj, dict):
                timer_sources.append(clock_obj)
            elif isinstance(clock_obj, (int, float)) and not isinstance(clock_obj, bool):
                budget = min(budget, max(0.0, float(clock_obj) - safety_margin))

            for src in timer_sources:
                for key in (
                    "bank_seconds_left",
                    "timer_bank_seconds",
                    "turn_seconds_left",
                    "seconds_left",
                    "remaining_seconds",
                    "decision_seconds_left",
                ):
                    val = src.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        budget = min(budget, max(0.0, float(val) - safety_margin))

                iso_rem = _parse_iso_deadline_seconds(src.get("decision_deadline_at"), now_utc=self._utc_now)
                if iso_rem is not None:
                    budget = min(budget, max(0.0, iso_rem - safety_margin))
        return budget

    def _ask_with_retry(
        self,
        schema_name: str,
        user_prompt: str,
        schema: dict[str, Any],
        validate: Callable[[dict[str, Any]], Any],
        budget_seconds: float,
        *,
        reasoning_effort: str = "low",
    ) -> tuple[Any, dict[str, Any] | None]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _POKEMON_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        deadline = self._clock() + budget_seconds

        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - self._clock()
            if remaining < MIN_ATTEMPT_SECONDS - 1e-6:
                self._log(f"[pokemon] {schema_name}: out of time ({remaining:.1f}s left)")
                break
            self.llm_calls += 1
            call_t0 = self._clock()
            raw: Any = None
            try:
                raw = call_provider_structured(
                    self._provider,
                    messages,
                    schema_name,
                    schema,
                    timeout=remaining,
                    reasoning_effort=reasoning_effort,
                )
                call_elapsed = self._clock() - call_t0
                if self._clock() >= deadline:
                    self._record_and_log_llm_meta(
                        schema_name, attempt, budget_seconds, remaining, call_elapsed, reasoning_effort,
                        raw_parsed=raw, error="exceeded_deadline",
                    )
                    break
                if not isinstance(raw, dict):
                    raise ValidationError("response must be a JSON object")
                validated = validate(raw)
                self._record_and_log_llm_meta(
                    schema_name, attempt, budget_seconds, remaining, call_elapsed, reasoning_effort,
                    raw_parsed=raw,
                )
                return validated, raw
            except TransientProviderError as exc:
                self._record_and_log_llm_meta(
                    schema_name, attempt, budget_seconds, remaining, self._clock() - call_t0, reasoning_effort,
                    error=f"transient: {exc}",
                )
                self._log(f"[pokemon] {schema_name} transient error (attempt {attempt}/{MAX_ATTEMPTS}): {exc}")
                if attempt < MAX_ATTEMPTS and (deadline - self._clock()) > MIN_ATTEMPT_SECONDS + 0.6:
                    sleep_brief(0.4)
            except (ProviderError, ValidationError) as exc:
                self.validation_retries += 1
                self._record_and_log_llm_meta(
                    schema_name, attempt, budget_seconds, remaining, self._clock() - call_t0, reasoning_effort,
                    raw_parsed=raw, error=f"invalid: {exc}",
                )
                self._log(f"[pokemon] {schema_name} invalid (attempt {attempt}/{MAX_ATTEMPTS}): {exc}")
                messages.append(
                    {
                        "role": "user",
                        "content": f"Invalid choice: {exc}. Fix it and return valid JSON using ONLY the listed options.",
                    }
                )
        return None, None

    @staticmethod
    def _trim_reasoning(text: Any, default: str) -> str:
        cleaned = " ".join(str(text or "").split()).strip()
        return (cleaned or default)[:REASONING_CHAR_LIMIT]

    @staticmethod
    def _validate_lineup_template(template: dict[str, Any]) -> list[str]:
        roster = template.get("roster")
        if (
            not isinstance(roster, list)
            or len(roster) < 4
            or not all(isinstance(sp, str) and sp for sp in roster)
        ):
            raise ValidationError(f"select_lineup template has invalid roster: {roster!r}")
        deduped = list(dict.fromkeys(roster))
        if len(deduped) < 4:
            raise ValidationError(f"select_lineup template needs >=4 distinct species, got {roster!r}")
        return deduped

    @staticmethod
    def _validate_doubles_template(template: dict[str, Any]) -> list[dict[str, Any]]:
        slots = template.get("slots")
        if not isinstance(slots, list) or len(slots) != 2:
            raise ValidationError(f"doubles_turn template needs exactly 2 slots, got {slots!r}")
        ordered = sorted(slots, key=lambda s: s.get("slot", 0) if isinstance(s, dict) else 0)
        for i, slot in enumerate(ordered):
            if not isinstance(slot, dict) or slot.get("slot", i) != i or not isinstance(slot.get("options"), list) or not slot["options"]:
                raise ValidationError(f"doubles_turn slot {i} has invalid options: {slot!r}")
        return ordered
