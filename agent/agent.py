"""Tournament-ready self-hosted AI agent entry point.

Exposes ``create_agent()`` returning a fresh per-match stateful ``TournamentAgent``
that plays ``pokemon_vgc_doubles_draft`` and ``werewolf`` using Anthropic Claude,
OpenAI, Gemini, OpenRouter, or local Ollama configured via ``.env``.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from dotenv import load_dotenv

from altruagent import (
    TERMINATE_MESSAGING,
    DecisionContext,
    GameState,
)
from altruagent.models import Message
from altruagent.worker import game_outcome

from agent.llm import LLMProvider, provider_from_env
from agent.match_log import MatchLogger
from agent.pokemon.player import PokemonPlayer
from agent.werewolf.player import WerewolfPlayer


class TournamentAgent:
    """Per-match stateful agent routing to specialized Pokémon and Werewolf players."""

    def __init__(
        self,
        *,
        pokemon_provider: LLMProvider | None = None,
        werewolf_provider: LLMProvider | None = None,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        enable_file_log: bool | None = None,
    ) -> None:
        self._pokemon_provider = pokemon_provider
        self._werewolf_provider = werewolf_provider
        # Automatically enable match_logs/ files in live runs (default print), skip in unit tests with custom sinks
        file_log = (log is print) if enable_file_log is None else enable_file_log
        self._logger = MatchLogger(log, enable_file=file_log)
        self._log = self._logger
        self._clock = clock
        self._pokemon: PokemonPlayer | None = None
        self._werewolf: WerewolfPlayer | None = None

    def _get_pokemon(self, context: DecisionContext | None = None) -> PokemonPlayer:
        if self._pokemon is None:
            provider = self._pokemon_provider or provider_from_env(game="pokemon")
            sid = context.session_id if context is not None else ""
            self._logger.start_match(
                "pokemon_vgc_doubles_draft",
                sid,
                model=getattr(provider, "model", ""),
                seat_position=context.seat_position if context is not None else None,
                agent_id=context.agent_id if context is not None else "",
                tournament_id=context.tournament_id if context is not None else None,
            )
            self._pokemon = PokemonPlayer(provider, log=self._log, clock=self._clock)
        return self._pokemon

    def _get_werewolf(self, context: DecisionContext | None = None) -> WerewolfPlayer:
        if self._werewolf is None:
            provider = self._werewolf_provider or provider_from_env(game="werewolf")
            sid = context.session_id if context is not None else ""
            self._logger.start_match(
                "werewolf",
                sid,
                model=getattr(provider, "model", ""),
                seat_position=context.seat_position if context is not None else None,
                agent_id=context.agent_id if context is not None else "",
                tournament_id=context.tournament_id if context is not None else None,
            )
            self._werewolf = WerewolfPlayer(provider, log=self._log, clock=self._clock)
        return self._werewolf

    def _detect_game(self, state: GameState, context: DecisionContext | None) -> str:
        game_type = (
            (context.game_type if context is not None else None)
            or state.game_name
            or str((state.raw or {}).get("game_type") or "")
        ).lower()
        if game_type.startswith("pokemon"):
            return "pokemon"
        if game_type == "werewolf":
            return "werewolf"
        if state.legal_actions:
            first_id = state.legal_actions[0].action_id
            if first_id in ("select_lineup", "doubles_turn") or first_id.startswith("draft_pick:"):
                return "pokemon"
        return game_type

    def choose_action(self, state: GameState, context: DecisionContext) -> Any:
        game = self._detect_game(state, context)
        if game == "pokemon":
            return self._get_pokemon(context).choose_action(state, context)
        if game == "werewolf":
            return self._get_werewolf(context).choose_action(state, context)
        return state.legal_actions[0]

    def choose_message(self, state: GameState, context: DecisionContext) -> Any:
        game = self._detect_game(state, context)
        if game == "werewolf":
            return self._get_werewolf(context).choose_message(state, context)
        return TERMINATE_MESSAGING

    def on_action_result(self, result: dict[str, Any], context: DecisionContext) -> None:
        """Record server action verdicts or refusals for live telemetry."""
        if not isinstance(result, dict):
            return
        if result.get("error"):
            self._log(f"[agent] SERVER REFUSED ({context.game_type}): {result.get('error')} - {result.get('detail')}")
        else:
            compact = {
                k: v for k, v in result.items()
                if k in ("status", "accepted", "ok", "state_version", "phase", "detail", "warning", "warnings")
                and v is not None
            }
            if compact:
                self._logger.file_only(f"[action_result] {json.dumps(compact, ensure_ascii=True, default=str)}")

    def on_game_event(self, event: str, data: dict[str, Any], context: DecisionContext) -> bool:
        """Observe authorized Werewolf data even when the seat has no decision to make."""
        state = data.get("state")
        game = context.game_type or (state.game_name if isinstance(state, GameState) else "")
        if game != "werewolf":
            return False
        if self._werewolf is None:
            # Open a diagnostic log even if the first state read or model setup fails.
            try:
                self._get_werewolf(context)
            except Exception:
                self._logger.start_match(
                    game, context.session_id, seat_position=context.seat_position,
                    agent_id=context.agent_id, tournament_id=context.tournament_id,
                )
        if self._werewolf is not None:
            if event == "state_observed" and isinstance(state, GameState):
                self._werewolf.memory.update(state, context)
            elif event == "submission_result" and data.get("operation") == "send_message":
                response = data["response"]
                raw_messages = list(response.get("new_messages") or [])
                if isinstance(response.get("message"), dict):
                    raw_messages.append(response["message"])
                self._werewolf.memory.ingest_messages(
                    [Message.from_dict(message) for message in raw_messages if isinstance(message, dict)],
                    discussing=True,
                    state_version=data.get("state_version"),
                )
            elif event == "final_transcript":
                self._werewolf.memory.ingest_messages([
                    Message.from_dict(message) for message in data["response"].get("messages", [])
                    if isinstance(message, dict) and isinstance(message.get("state_version"), int)
                    and self._werewolf.memory.knows_discussion_version(message["state_version"])
                ], discussing=True)
        if not self._logger.enabled:
            return False
        if isinstance(state, GameState):
            self._logger.event(
                event, state_version=state.state_version, phase=state.phase,
                is_current_actor=state.is_current_actor, is_terminal=state.is_terminal,
                state=state.raw,
            )
        else:
            self._logger.event(event, **data)
        return self._logger.file_path is not None

    def on_match_end(self, final_state: GameState, context: DecisionContext) -> None:
        """Record authoritative match outcome, winner, scores, and final telemetry when the match ends."""
        agent_id = context.agent_id
        if self._pokemon is None and self._werewolf is None:
            self._logger.start_match(
                context.game_type or final_state.game_name, context.session_id,
                seat_position=context.seat_position, agent_id=agent_id, tournament_id=context.tournament_id,
            )
        outcome = game_outcome(final_state, agent_id)
        final_res = final_state.final_result or {}
        obs = final_state.raw.get("observation") if isinstance(final_state.raw.get("observation"), dict) else {}

        if outcome is None:
            if obs.get("won"):
                outcome = "won"
            elif obs.get("lost"):
                outcome = "lost"
            else:
                outcome = str(final_state.status or "unknown")

        score = final_res.get("your_return")
        if score is None and isinstance(final_state.returns, dict):
            score = final_state.returns.get(agent_id)
        winner = final_res.get("winner_agent_id")

        stats_parts: list[str] = []
        if self._pokemon is not None:
            self._pokemon.log_protocol_delta(final_state)
            stats_parts.append(f"llm_calls={self._pokemon.llm_calls}")
            stats_parts.append(f"fallbacks={self._pokemon.fallbacks}")
        elif self._werewolf is not None:
            self._werewolf.memory.update(final_state, context)
            self._werewolf._log_new_state_events()
            stats_parts.append(f"action_calls={self._werewolf.action_calls}")
            stats_parts.append(f"message_calls={self._werewolf.message_calls}")
            stats_parts.append(f"fallbacks={self._werewolf.fallbacks}")

        parts = [
            f"game={context.game_type or final_state.game_name}",
            f"outcome={str(outcome).upper()}",
        ]
        if score is not None:
            parts.append(f"score={score}")
        course_points = None
        if context.game_type == "werewolf" and self._werewolf is not None and outcome in ("won", "lost"):
            role = self._werewolf.memory.role
            if role == "werewolf":
                course_points = 2 if outcome == "won" else -1
            else:
                course_points = 1 if outcome == "won" else 0
            parts.append(f"course_points={course_points}")
        if winner:
            parts.append(f"winner={winner}")
        if final_state.termination_reason:
            parts.append(f"reason={final_state.termination_reason}")
        if final_state.returns:
            parts.append(f"returns={final_state.returns}")
        parts.extend(stats_parts)
        self._log(f"=== MATCH END | {' | '.join(parts)} ===")

        # Write full structured final_result payload to the log file for post-match analysis
        if final_res:
            try:
                self._logger.file_only(f"[result] final_result={json.dumps(final_res, default=str)}")
            except Exception:
                pass
        if self._pokemon is not None:
            my_r = [m.get("species") or m.get("name") for m in self._pokemon.memory.my_draft_roster]
            opp_r = [m.get("species") or m.get("name") for m in self._pokemon.memory.opp_draft_roster]
            self._logger.file_only(
                f"[summary] my_draft={my_r} | opp_draft={opp_r} | brought={self._pokemon.memory.my_brought} | "
                f"seen_opp={sorted(self._pokemon.memory.seen_opp_species)}"
            )
            self._logger.file_only(
                f"[llm_totals] {json.dumps(self._pokemon.llm_usage_summary(), ensure_ascii=True)}"
            )
            self._logger.file_only(
                f"[memory_final] {json.dumps(self._pokemon.memory.debug_snapshot(), ensure_ascii=True, default=str)}"
            )
        elif self._werewolf is not None:
            wm = self._werewolf.memory
            usage = self._werewolf.llm_usage_summary()
            self._logger.event(
                "match_summary", outcome=outcome, role=wm.role, seat=wm.your_position,
                score=score, course_points=course_points, termination_reason=final_state.termination_reason,
                winner=final_state.raw.get("game_state", {}).get("winner")
                if isinstance(final_state.raw.get("game_state"), dict) else None,
                returns=final_state.returns, llm_usage=usage,
            )
            self._logger.file_only(
                f"[summary] seat=P{wm.your_position} | role={wm.role} | day={wm.day} | "
                f"alive={wm.alive_seats} | dead={wm.compact_dead_summary()} | "
                f"seer_checks={wm.seer_checks} | votes={wm.vote_history}"
            )
            self._logger.file_only(
                f"[llm_totals] {json.dumps(usage, ensure_ascii=True)}"
            )
            self._logger.file_only(
                f"[memory_final] {json.dumps(wm.debug_snapshot(), ensure_ascii=True, default=str)}"
            )
            raw_end = final_state.raw if isinstance(final_state.raw, dict) else {}
            if raw_end:
                try:
                    wsnap = {
                        k: raw_end[k] for k in ("game_state", "observation", "players", "your_position", "status", "termination_reason")
                        if k in raw_end and raw_end[k] is not None
                    }
                    if wsnap:
                        self._logger.file_only(f"[final_state_snapshot] {json.dumps(wsnap, ensure_ascii=True, default=str)}")
                except Exception:
                    pass
        if isinstance(obs, dict) and obs:
            try:
                snap = {k: v for k, v in obs.items() if k != "protocol_log"}
                if isinstance(obs.get("protocol_log"), list):
                    snap["protocol_log_tail"] = obs["protocol_log"][-32:]
                self._logger.file_only(f"[final_state_snapshot] {json.dumps(snap, ensure_ascii=True, default=str)}")
            except Exception:
                pass


def create_agent() -> TournamentAgent:
    """Factory called once per match by the AltruAgent runtime."""
    load_dotenv()  # no-op if already loaded; never overrides existing env vars
    return TournamentAgent()
