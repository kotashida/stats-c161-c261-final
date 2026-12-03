"""High-signal state extraction, Draft synergy, 6x6 Preview, Gen-9 Damage/Speed, and 1-ply Joint Evaluator."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from altruagent import GameState, LegalAction

from .damage_calc import (
    ALL_ADJACENT_SPREAD,
    ALWAYS_CRIT_MOVES,
    BENEFICIAL_ABSORB_ABILITIES,
    DRAIN_MOVES,
    FOE_ONLY_SPREAD,
    RECOIL_FRACTIONS,
    SELF_STAT_DROP_MOVES,
    SPREAD_MOVES,
    STAT_DROP_IMMUNE_ABILITIES,
    TYPE_BOOST_ITEMS,
    UNSEEN_BYPASS_PROTECT,
    ate_converted_type,
    check_move_immunity,
    effective_speed,
    estimate_damage_pct,
    extract_boosts,
    extract_mon_stats,
    hp_percent,
    is_contact_move,
    is_grounded,
    move_priority,
    move_profile,
    multi_hit_bp_label,
    multi_hit_expected_count,
    stage_multiplier,
)
from .memory import PokemonBattleMemory
from .type_chart import (
    TYPES,
    effectiveness_tag,
    infer_species_types,
    matchup_score,
    normalize_id,
    normalize_type,
    type_effectiveness,
)

# High-value VGC utility moves for compact prompt tags and tactical scoring.
PROTECT_MOVES = frozenset({
    "protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
    "silktrap", "burningbulwark", "wideguard", "quickguard",
})
SPEED_CONTROL_MOVES = frozenset({"tailwind", "trickroom", "icywind", "electroweb", "thunderwave", "stringshot"})
REDIRECTION_MOVES = frozenset({"followme", "ragepowder", "allyswitch"})
PIVOT_MOVES = frozenset({"partingshot", "uturn", "voltswitch", "flipturn", "chillyreception"})
PRIORITY_MOVES = frozenset({
    "fakeout", "extremespeed", "grassyglide", "suckerpunch", "aquajet", "jetpunch",
    "iceshard", "bulletpunch", "machpunch", "shadowsneak", "quickattack", "accelerock",
    "vacuumwave", "thunderclap", "upperhand",
})
SETUP_MOVES = frozenset({
    "swordsdance", "nastyplot", "calmmind", "dragondance", "bulkup", "irondefense",
    "quiverdance", "shellsmash", "tailwind", "trickroom", "helpinghand", "coaching", "howl", "bellydrum",
})
SCREEN_MOVES = frozenset({"lightscreen", "reflect", "auroraveil"})
RECOVERY_MOVES = frozenset({
    "recover", "roost", "slackoff", "softboiled", "moonlight", "morningsun",
    "synthesis", "shoreup", "milkdrink", "strengthsap", "lifedew",
})
STATUS_MOVES = frozenset({"spore", "sleeppowder", "willowisp", "thunderwave", "taunt", "encore", "yawn", "darkvoid", "hypnosis", "glare", "leechseed", "toxic"})
HEAL_ALLY_MOVES = frozenset({"pollenpuff", "healpulse", "floralhealing", "lifedew", "coaching", "helpinghand", "decorate", "acupressure", "afteryou", "instruct"})

HIGH_VALUE_TAUNT_TARGETS = frozenset({
    "trickroom", "spore", "sleeppowder", "followme", "ragepowder", "tailwind",
    "leechseed", "willowisp", "thunderwave", "lightscreen", "reflect", "auroraveil",
    "recover", "roost", "slackoff", "swordsdance", "nastyplot", "calmmind",
    "dragondance", "quiverdance", "shellsmash", "bellydrum", "encore", "taunt", "yawn", "partingshot",
})

INTIMIDATE_LIKELY_SPECIES = frozenset({
    "incineroar", "arcanine", "arcaninehisui", "gyarados", "landorustherian",
    "salamence", "hitmontop", "scrafty", "overqwil",
})

PREMIUM_VGC_SPECIES = frozenset({
    "incineroar", "rillaboom", "urshifu", "urshifurapidstrike", "urshifusinglestrike",
    "amoonguss", "tornadus", "fluttermane", "chienpao", "chiyu", "ragingbolt", "ironhands",
    "ironbundle", "thundurus", "landorus", "landorustherian", "gholdengo", "kingambit",
    "archaludon", "farigiraf", "whimsicott", "ogerponhearthflame", "ogerponwellspring",
    "ogerponcornerstone", "calyrexshadow", "calyrexice", "miraidon", "koraidon", "kyogre",
    "groudon", "zacian", "zamazenta", "terapagos", "lunala", "pelipper", "ursalunabloodmoon",
    "dondozo", "tatsugiri", "indeedeef", "torkoal", "hatterene", "porygon2", "ironcrown",
    "sneasler", "dragonite", "baxcalibur", "basculegion", "tyranitar", "grimmsnarl",
    "wochien", "tinglu", "annihilape", "roaringmoon", "gougingfire", "walkingwake",
    "arcanine", "arcaninehisui", "gyarados", "volcarona", "garchomp", "heatran",
    "cresselia", "sinistcha", "ninetalesalola", "excadrill", "greattusk", "ironvaliant",
    "ironmoth", "zapdos", "milotic", "primarina",
})

# High-value VGC core synergy pairs (species_a, species_b, label)
VGC_SYNERGY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("pelipper", "archaludon", "Rain+ElectroShot"),
    ("pelipper", "basculegion", "Rain+SwiftSwim"),
    ("pelipper", "urshifurapidstrike", "Rain+Surging"),
    ("kyogre", "tornadus", "Rain+Tailwind"),
    ("torkoal", "lilliganthisui", "Sun+AfterYou"),
    ("torkoal", "fluttermane", "Sun+Protosynth"),
    ("torkoal", "walkingwake", "Sun+HydroSteam"),
    ("groudon", "fluttermane", "Sun+Protosynth"),
    ("indeedeef", "hatterene", "PsyTerrain+Expanding"),
    ("indeedeef", "armarouge", "PsyTerrain+Expanding"),
    ("indeedeef", "ironcrown", "PsyTerrain+Expanding"),
    ("dondozo", "tatsugiri", "CommanderCombo"),
    ("farigiraf", "ursalunabloodmoon", "TR+Bloodmoon"),
    ("cresselia", "ursaluna", "TR+Ursaluna"),
    ("porygon2", "ursalunabloodmoon", "TR+Bloodmoon"),
    ("calyrexice", "amoonguss", "TR+SporeRedir"),
    ("chienpao", "dragonite", "SwordOfRuin+ESpeed"),
    ("chienpao", "baxcalibur", "SwordOfRuin+Ice"),
    ("chiyu", "fluttermane", "BeadsOfRuin+Fairy"),
    ("incineroar", "rillaboom", "FakeOut+IntimidateCore"),
    ("ninetalesalola", "baxcalibur", "Snow+Veil+Ice"),
    ("tyranitar", "excadrill", "Sand+SandRush"),
)


def _obs_dict(state: GameState) -> dict[str, Any]:
    obs = state.raw.get("observation")
    return obs if isinstance(obs, dict) else {}


def _mon_types(mon: dict[str, Any] | None, species_fallback: str | None = None) -> tuple[str, ...]:
    if isinstance(mon, dict):
        tera = mon.get("tera_type") if (mon.get("terastallized") or mon.get("is_terastallized")) else None
        if tera:
            nt = normalize_type(tera)
            if nt:
                return (nt,)
        explicit = mon.get("types") or mon.get("type")
        if isinstance(explicit, str):
            explicit = [explicit]
        species = mon.get("species") or mon.get("name") or species_fallback
        return infer_species_types(species, explicit)
    return infer_species_types(species_fallback)


def _format_types(types: tuple[str, ...]) -> str:
    return "/".join(t.capitalize() for t in types) if types else "?"


def _card_move_names(card: dict[str, Any]) -> list[str]:
    raw = card.get("moves") or []
    names: list[str] = []
    for m in raw:
        if isinstance(m, dict):
            names.append(str(m.get("name") or m.get("move_id") or m.get("id") or ""))
        else:
            names.append(str(m))
    return [n for n in names if n][:4]


def _move_tags(move_id: str) -> list[str]:
    mid = normalize_id(move_id)
    tags: list[str] = []
    if mid in PROTECT_MOVES:
        tags.append("PROTECT")
    if mid == "fakeout":
        tags.append("FAKEOUT")
    elif mid in PRIORITY_MOVES:
        tags.append("PRIO")
    if mid in SPEED_CONTROL_MOVES:
        tags.append("SPEED")
    if mid in REDIRECTION_MOVES:
        tags.append("REDIR")
    if mid in PIVOT_MOVES:
        tags.append("PIVOT")
    if mid in SCREEN_MOVES:
        tags.append("SCREEN")
    if mid in ALL_ADJACENT_SPREAD:
        tags.append("SPREAD-HITS-ALLY!")
    elif mid in FOE_ONLY_SPREAD:
        tags.append("SPREAD")
    if mid in STATUS_MOVES:
        tags.append("STATUS")
    if mid in HEAL_ALLY_MOVES:
        tags.append("ALLY-SUP")
    return tags


def _mon_offense_profile(mon: dict[str, Any]) -> str:
    """Classify a Pokémon as ``'physical'``, ``'special'``, ``'mixed'``, or ``'support'``."""
    phys_n = 0
    spec_n = 0
    for m in mon.get("moves") or []:
        _, cat, bp, _ = move_profile(m)
        mid = normalize_id(m if isinstance(m, str) else m.get("move_id") or m.get("id") or m.get("name"))
        if bp >= 50 and mid not in ("fakeout", "snarl", "icywind", "electroweb", "foulplay"):
            if cat.startswith("phys"):
                phys_n += 1
            elif cat.startswith("spec"):
                spec_n += 1
    if phys_n >= 1 and spec_n == 0:
        return "physical"
    if spec_n >= 1 and phys_n == 0:
        return "special"
    if phys_n >= 1 and spec_n >= 1:
        return "mixed"
    stats = extract_mon_stats(mon)
    if max(stats["atk"], stats["spa"]) < 105:
        return "support"
    return "physical" if stats["atk"] >= stats["spa"] else "special"


def _roster_offense_counts(roster: list[dict[str, Any]]) -> tuple[int, int]:
    phys = 0
    spec = 0
    for m in roster:
        prof = _mon_offense_profile(m)
        if prof == "physical":
            phys += 1
        elif prof == "special":
            spec += 1
        elif prof == "mixed":
            phys += 1
            spec += 1
    return phys, spec


def _roster_has_intimidate(roster: list[dict[str, Any]]) -> bool:
    for m in roster:
        if normalize_id(m.get("ability")) == "intimidate":
            return True
        if not m.get("ability") and normalize_id(m.get("species") or m.get("name")) in INTIMIDATE_LIKELY_SPECIES:
            return True
    return False


# -- Phase 1: Draft analysis -----------------------------------------------------------------


def _extract_draft_cards(state: GameState) -> dict[str, dict[str, Any]]:
    obs = _obs_dict(state)
    by_id: dict[str, dict[str, Any]] = {}
    for key in ("available_cards", "pool", "cards", "draft_pool"):
        cards = obs.get(key)
        if isinstance(cards, list):
            for c in cards:
                if isinstance(c, dict):
                    cid = str(c.get("card_id") or c.get("id") or "")
                    if cid:
                        by_id[cid] = c
    return by_id


def _normalize_roster_items(raw_items: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        return []
    out: list[dict[str, Any]] = []
    for x in raw_items:
        if isinstance(x, dict):
            out.append(x)
        elif isinstance(x, str) and x:
            out.append({"card_id": x, "species": x})
    return out


def _extract_draft_rosters(state: GameState, seat: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    obs = _obs_dict(state)
    mine: list[dict[str, Any]] = []
    opp: list[dict[str, Any]] = []

    for my_key in ("my_roster", "your_roster"):
        if isinstance(obs.get(my_key), list):
            mine = _normalize_roster_items(obs[my_key])
            break
    if isinstance(obs.get("opponent_roster"), list):
        opp = _normalize_roster_items(obs["opponent_roster"])

    rosters = obs.get("rosters")
    if isinstance(rosters, dict) and not mine and not opp:
        keys = list(rosters.keys())

        current_actor = state.raw.get("current_actor") if isinstance(state.raw.get("current_actor"), dict) else {}
        actor_id = current_actor.get("agent_id")
        eff_seat = seat if seat is not None else state.raw.get("your_position")
        cur_seat = obs.get("current_seat")

        my_match_key: Any = None
        for candidate in (obs.get("your_seat"), cur_seat, actor_id):
            if candidate is None:
                continue
            cand_s = str(candidate)
            for k in keys:
                if k == candidate or str(k) == cand_s:
                    my_match_key = k
                    break
            if my_match_key is not None:
                break

        if my_match_key is None and eff_seat is not None:
            s_str = str(eff_seat)
            lower_map = {str(k).lower(): k for k in keys}
            if isinstance(eff_seat, int) and "p1" in lower_map and "p2" in lower_map:
                my_match_key = lower_map.get(f"p{eff_seat + 1}")
            if my_match_key is None:
                for candidate_s in (s_str, f"seat_{s_str}", f"seat{s_str}", f"player_{s_str}", f"player{s_str}"):
                    if candidate_s.lower() in lower_map:
                        my_match_key = lower_map[candidate_s.lower()]
                        break
            if my_match_key is None:
                for k in keys:
                    ks = str(k).lower()
                    if ks in ("self", "me", "you", "my") or ks == s_str:
                        my_match_key = k
                        break

        if my_match_key is None:
            for k in keys:
                if str(k).lower() in ("self", "me", "you", "my"):
                    my_match_key = k
                    break

        if my_match_key is not None:
            mine = _normalize_roster_items(rosters.get(my_match_key))
            for k in keys:
                if k != my_match_key:
                    opp = _normalize_roster_items(rosters.get(k))
                    break
    elif isinstance(rosters, list) and len(rosters) >= 2 and not mine and not opp:
        idx = obs.get("current_seat")
        if not isinstance(idx, int):
            idx = seat if isinstance(seat, int) else state.raw.get("your_position")
        if isinstance(idx, int) and idx in (0, 1):
            mine = _normalize_roster_items(rosters[idx])
            opp = _normalize_roster_items(rosters[1 - idx])
    return mine, opp


def _roster_role_flags(roster: list[dict[str, Any]]) -> dict[str, bool]:
    has_speed = False
    has_fakeout = False
    has_intimidate = False
    has_redir = False
    for m in roster:
        ab = normalize_id(m.get("ability"))
        if ab == "intimidate":
            has_intimidate = True
        mvs = {normalize_id(x) for x in _card_move_names(m)}
        if "fakeout" in mvs:
            has_fakeout = True
        if mvs & SPEED_CONTROL_MOVES:
            has_speed = True
        if mvs & REDIRECTION_MOVES:
            has_redir = True
    return {
        "SpeedCtrl": has_speed,
        "FakeOut": has_fakeout,
        "Intimidate": has_intimidate,
        "Redir": has_redir,
    }


def _roster_weakness_counts(roster: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for atk_t in TYPES:
        weak_n = sum(1 for m in roster if type_effectiveness(atk_t, _mon_types(m)) >= 2.0)
        if weak_n >= 2:
            counts[atk_t] = weak_n
    return counts


def _synergy_and_denial_tags(
    sp_id: str,
    my_roster: list[dict[str, Any]],
    opp_roster: list[dict[str, Any]],
) -> tuple[float, list[str]]:
    my_ids = {normalize_id(m.get("species") or m.get("name")) for m in my_roster}
    opp_ids = {normalize_id(m.get("species") or m.get("name")) for m in opp_roster}
    bonus = 0.0
    tags: list[str] = []
    for a, b, label in VGC_SYNERGY_PAIRS:
        if sp_id == a and b in my_ids:
            bonus += 2.2
            tags.append(f"SYN:{label}")
        elif sp_id == b and a in my_ids:
            bonus += 2.2
            tags.append(f"SYN:{label}")
        if sp_id == a and b in opp_ids:
            bonus += 1.4
            tags.append(f"DENY:{label}")
        elif sp_id == b and a in opp_ids:
            bonus += 1.4
            tags.append(f"DENY:{label}")
    return bonus, tags


def _weather_room_bonus(card: dict[str, Any], partners: list[dict[str, Any]]) -> float:
    """Recognize fixed-set Trick Room and weather cores in any draft pool."""
    moves = {normalize_id(move) for move in _card_move_names(card)}
    ability = normalize_id(card.get("ability"))
    speed = effective_speed(card)
    bonus = 0.0
    for partner in partners:
        partner_moves = {normalize_id(move) for move in _card_move_names(partner)}
        partner_ability = normalize_id(partner.get("ability"))
        card_sets_room = "trickroom" in moves
        partner_sets_room = "trickroom" in partner_moves
        if (card_sets_room and not partner_sets_room and effective_speed(partner) <= 78
                or partner_sets_room and not card_sets_room and speed <= 78):
            bonus += 0.8
        if {ability, partner_ability} == {"drought", "protosynthesis"}:
            bonus += 1.0
    return min(2.4, bonus)


def _has_4x_weakness_to_opp(cand: dict[str, Any], cand_types: tuple[str, ...], opp_roster: list[dict[str, Any]]) -> list[str]:
    threats: list[str] = []
    if not cand_types:
        return threats
    for om in opp_roster:
        osp = str(om.get("species") or om.get("name") or "")
        move_types: set[str] = set()
        for mv in om.get("moves") or []:
            mt, _, bp, _ = move_profile(mv)
            mt = ate_converted_type(mv if isinstance(mv, str) else "", mt, om) or mt
            if bp > 0 and mt:
                move_types.add(mt)
        if not move_types:
            move_types = set(_mon_types(om, osp))
        for mt in move_types:
            if type_effectiveness(mt, cand_types) >= 4.0:
                threats.append(osp or mt)
                break
        else:
            # Freeze-Dry is 4x vs Water/Grass, Water/Flying, Water/Dragon, Water/Ground!
            omvs = {normalize_id(m) for m in _card_move_names(om)}
            if "freezedry" in omvs and "water" in cand_types:
                if type_effectiveness("ice", set(cand_types) - {"water"}) >= 2.0:
                    threats.append(osp or "Freeze-Dry")
    return threats


def score_draft_action(
    action: LegalAction,
    cards_by_id: dict[str, dict[str, Any]],
    my_roster: list[dict[str, Any]],
    opp_roster: list[dict[str, Any]],
) -> float:
    """Heuristic draft score combining stats, roles, Phys/Spec balance, synergies, weaknesses, and counters."""
    card_id = action.action_id.split(":", 1)[-1]
    card = cards_by_id.get(card_id) or {}
    species = str(card.get("species") or action.label or card_id)
    sp_id = normalize_id(species)
    types = _mon_types(card, species)
    roles = _roster_role_flags(my_roster)
    phys_cnt, spec_cnt = _roster_offense_counts(my_roster)
    cand_off = _mon_offense_profile(card or {"species": species})
    opp_has_intim = _roster_has_intimidate(opp_roster)

    score = 0.0
    if sp_id in PREMIUM_VGC_SPECIES:
        score += 2.6

    # Generalizable stat & speed quality (works for any species in any pool)
    stats = extract_mon_stats(card or {"species": species}, species_fallback=species)
    best_off = max(stats["atk"], stats["spa"])
    bulk = stats["hp"] * (stats["def"] + stats["spd"]) / 20000.0
    score += max(0.0, (best_off - 120) / 35.0) + min(1.5, bulk * 0.4)

    spe = effective_speed(card or {"species": species}, species_fallback=species)
    has_fast = any(effective_speed(m) >= 150 for m in my_roster)
    if spe >= 150 and not has_fast and len(my_roster) >= 1:
        score += 1.3

    ability = normalize_id(card.get("ability"))
    item = normalize_id(card.get("item"))
    opp_has_defiant_comp = any(normalize_id(m.get("ability")) in ("defiant", "competitive") for m in opp_roster)
    if ability == "intimidate":
        if opp_has_defiant_comp:
            score += 0.2 if not roles["Intimidate"] else -0.8
        else:
            score += 2.8 if not roles["Intimidate"] else 0.4
    elif ability in ("defiant", "competitive"):
        score += 1.8 + (2.2 if opp_has_intim else 0.0)
    elif ability in {
        "prankster", "grassysurge", "psychicsurge", "electricsurge", "mistysurge",
        "drizzle", "drought", "sandstream", "snowwarning", "protosynthesis", "quarkdrive",
        "swordofruin", "beadsofruin", "tabletsofruin", "vesselofruin", "unseenfist",
        "goodasgold", "regenerator", "armortail", "commander", "magicbounce",
        "thermalexchange", "adaptability", "sheerforce", "multiscale", "galewings",
    }:
        score += 2.0
    if item == "clearamulet" and opp_has_intim:
        score += 1.2

    moves = [normalize_id(m) for m in _card_move_names(card)]
    if "fakeout" in moves:
        score += 2.2 if not roles["FakeOut"] else 0.7
    if any(m in SPEED_CONTROL_MOVES for m in moves):
        score += 2.2 if not roles["SpeedCtrl"] else 0.6
    if any(m in REDIRECTION_MOVES for m in moves):
        score += 1.8 if not roles["Redir"] else 0.6
    if any(m in PROTECT_MOVES for m in moves):
        score += 0.5

    # Physical / Special offense balance (critical against Intimidate, Tablets of Ruin, Screens)
    if len(my_roster) >= 2:
        if phys_cnt >= 2 and spec_cnt == 0:
            if cand_off in ("special", "mixed"):
                score += 2.4
            elif cand_off == "physical":
                score -= 2.6 if phys_cnt >= 3 else 1.4
        elif spec_cnt >= 2 and phys_cnt == 0:
            if cand_off in ("physical", "mixed"):
                score += 2.4
            elif cand_off == "special":
                score -= 2.6 if spec_cnt >= 3 else 1.4

    syn_bonus, _ = _synergy_and_denial_tags(sp_id, my_roster, opp_roster)
    score += syn_bonus + _weather_room_bonus(card, my_roster) + 0.65 * _weather_room_bonus(card, opp_roster)

    # Type diversity & weakness balance
    type_counts: dict[str, int] = {}
    for m in my_roster:
        for t in _mon_types(m):
            type_counts[t] = type_counts.get(t, 0) + 1
    existing_types = set(type_counts.keys())
    weak_counts = _roster_weakness_counts(my_roster)
    if types:
        new_types = [t for t in types if t not in existing_types]
        score += 1.0 * len(new_types)
        if not new_types:
            score -= 1.0
        for t in types:
            if type_counts.get(t, 0) >= 2:
                score -= 1.8
        for wt, cnt in weak_counts.items():
            mult = type_effectiveness(wt, types)
            if mult <= 0.5:
                score += 0.9
            elif mult >= 2.0 and cnt >= 2:
                score -= 2.5 if cnt >= 3 else 1.5

    # Counter-matchup value against opponent's already-drafted mons
    if opp_roster and types:
        four_x = _has_4x_weakness_to_opp(card or {"species": species}, types, opp_roster)
        if four_x:
            score -= 2.0 * len(four_x)
        opp_scores = [_card_matchup(card or {"species": species}, om) for om in opp_roster]
        score += sum(opp_scores) / len(opp_scores)
        if my_roster:
            gain = 0.0
            for opponent, matchup in zip(opp_roster, opp_scores):
                prior = max(_card_matchup(own, opponent) for own in my_roster)
                gain += max(0.0, matchup - max(0.0, prior))
            score += 1.6 * gain / len(opp_roster)

    return score


def build_draft_prompt(
    state: GameState,
    seat: int | None,
    memory: PokemonBattleMemory | None = None,
) -> str:
    """Build a compact high-signal VGC draft prompt showing movesets, Phys/Spec balance, synergies, and item locks."""
    cards_by_id = _extract_draft_cards(state)
    my_roster, opp_roster = _extract_draft_rosters(state, seat)
    if memory is not None:
        memory.record_draft_state(cards_by_id, my_roster, opp_roster)
        my_roster = memory.my_draft_roster or my_roster
        opp_roster = memory.opp_draft_roster or opp_roster
    else:
        def _resolve_card(m: dict[str, Any]) -> dict[str, Any]:
            cid = str(m.get("card_id") or m.get("id") or m.get("species") or "")
            return dict(cards_by_id[cid]) if cid in cards_by_id else m
        my_roster = [_resolve_card(m) for m in my_roster]
        opp_roster = [_resolve_card(m) for m in opp_roster]

    def _fmt_roster(roster: list[dict[str, Any]]) -> str:
        if not roster:
            return "none"
        parts = []
        for m in roster:
            sp = m.get("species") or m.get("name") or "?"
            ts = _format_types(_mon_types(m, str(sp)))
            item = m.get("item")
            details = [ts, str(m.get("ability") or ""), str(item or ""), "/".join(_card_move_names(m))]
            parts.append(f"{sp}({','.join(x for x in details if x)})")
        return ", ".join(parts)

    roles = _roster_role_flags(my_roster)
    opp_has_defiant_comp = any(normalize_id(m.get("ability")) in ("defiant", "competitive") for m in opp_roster)
    missing_roles = [
        ("Intimidate(CAUTION:OPP-DEFIANT)" if k == "Intimidate" and opp_has_defiant_comp else k)
        for k, v in roles.items()
        if not v
    ]
    phys_cnt, spec_cnt = _roster_offense_counts(my_roster)
    offense_note = f"Phys:{phys_cnt}/Spec:{spec_cnt}"
    if phys_cnt >= 2 and spec_cnt == 0:
        offense_note += "(NEED SPECIAL!)"
    elif spec_cnt >= 2 and phys_cnt == 0:
        offense_note += "(NEED PHYSICAL!)"
    opp_has_intim = _roster_has_intimidate(opp_roster)

    weak_counts = _roster_weakness_counts(my_roster)
    weak_str = ", ".join(f"{t.capitalize()}({n})" for t, n in sorted(weak_counts.items(), key=lambda kv: -kv[1])[:3])
    my_items = [str(m.get("item")) for m in my_roster if m.get("item")]

    pool_item_counts: dict[str, int] = {}
    for a in state.legal_actions:
        cid = a.action_id.split(":", 1)[-1]
        it = str((cards_by_id.get(cid) or {}).get("item") or "")
        if it:
            pool_item_counts[it] = pool_item_counts.get(it, 0) + 1

    lines = [
        "Draft for balanced bring-four cores: mix Physical+Special offense, speed tiers, and real counters to OPP.",
        "Give each pick a role in a specific lead-plus-back core. Check which drafted four can answer the opponent's strongest pair.",
        "Value denial of a credible weather or speed-control core. Check fixed moves, damage and actual speed before calling a card a counter.",
        "Avoid stacking Intimidate into Defiant/Competitive or 4x weaknesses to OPP's picks.",
        f"VGC SNAKE DRAFT (Pick {len(my_roster) + 1}/6, Item Clause) | YOU: {_fmt_roster(my_roster)}",
        f"OPP({len(opp_roster)}/6): {_fmt_roster(opp_roster)}",
        f"NEEDS: {', '.join(missing_roles) or 'balanced'} | OFFENSE: {offense_note}"
        + (f" | STACKED WEAKNESSES: {weak_str}" if weak_str else "")
        + (f" | LOCKED ITEMS: {', '.join(my_items)}" if my_items else ""),
        "AVAILABLE POOL (sorted by synergy/value; ALL legal options shown):",
    ]

    type_counts: dict[str, int] = {}
    for m in my_roster:
        for t in _mon_types(m):
            type_counts[t] = type_counts.get(t, 0) + 1

    scored_actions = sorted(
        state.legal_actions,
        key=lambda a: score_draft_action(a, cards_by_id, my_roster, opp_roster),
        reverse=True,
    )
    for a in scored_actions:
        cid = a.action_id.split(":", 1)[-1]
        card = cards_by_id.get(cid) or {}
        sp = str(card.get("species") or a.label or cid)
        sp_id = normalize_id(sp)
        cand_types = _mon_types(card, sp)
        ts = _format_types(cand_types)
        item = str(card.get("item") or "")
        ability = str(card.get("ability") or "")
        moves = _card_move_names(card)
        spe = effective_speed(card, species_fallback=sp)

        _, syn_tags = _synergy_and_denial_tags(sp_id, my_roster, opp_roster)
        ab_id = normalize_id(ability)
        if ab_id in ("defiant", "competitive") and opp_has_intim:
            syn_tags.append("PUNISHES-INTIM!")
        cand_off = _mon_offense_profile(card or {"species": sp})
        off_label = {"physical": "Phys", "special": "Spec", "mixed": "Mix", "support": "Supp"}.get(cand_off, "Mix")
        if phys_cnt >= 2 and spec_cnt == 0 and cand_off in ("special", "mixed"):
            syn_tags.append("SPEC-ATK")
        elif spec_cnt >= 2 and phys_cnt == 0 and cand_off in ("physical", "mixed"):
            syn_tags.append("PHYS-ATK")
        if opp_roster:
            beats = [
                str(om.get("species") or om.get("name") or "")
                for om in opp_roster
                if _card_matchup(card or {"species": sp}, om) >= 1.2
            ]
            beats = [b for b in beats if b]
            if beats:
                syn_tags.append("FAVORABLE-1V1:" + ",".join(beats[:3]))
        if item and pool_item_counts.get(item, 0) >= 2:
            syn_tags.append(f"SHARED-ITEM:{item}")
        for t in cand_types:
            if type_counts.get(t, 0) >= 2:
                syn_tags.append(f"{type_counts[t] + 1}RD-{t.upper()}!")
        four_x = _has_4x_weakness_to_opp(card or {"species": sp}, cand_types, opp_roster)
        if four_x:
            syn_tags.append("4X-WEAK-VS:" + ",".join(four_x[:2]))
        if weak_counts and cand_types:
            resists = [wt.capitalize() for wt in weak_counts if type_effectiveness(wt, cand_types) <= 0.5]
            adds_w = [wt.capitalize() for wt in weak_counts if type_effectiveness(wt, cand_types) >= 2.0]
            if resists:
                syn_tags.append("RESISTS:" + "/".join(resists[:2]))
            if adds_w:
                syn_tags.append("ADDS-WEAK:" + "/".join(adds_w[:2]))

        meta = [ts, off_label, f"Spe~{spe}"]
        if ability:
            meta.append(ability)
        if item:
            meta.append(item)
        if moves:
            meta.append("Moves:" + "/".join(moves))
        tag_s = f" [{', '.join(syn_tags)}]" if syn_tags else ""
        lines.append(f"- {a.action_id} = {sp} ({' | '.join(meta)}){tag_s}")

    lines.append('Return JSON: {"action_id":"<exact id>","reasoning_summary":"<1 short sentence>"}')
    return "\n".join(lines)


# -- Phase 2: Team Preview (select_lineup) analysis ------------------------------------------


def _extract_opponent_preview_roster(state: GameState, memory: PokemonBattleMemory | None = None) -> list[dict[str, Any]]:
    obs = _obs_dict(state)
    raw_list: list[dict[str, Any]] = []
    for key in ("opponent_roster", "opponent_team", "opp_roster", "enemy_roster"):
        val = obs.get(key)
        if isinstance(val, list) and val:
            raw_list = [x if isinstance(x, dict) else {"species": str(x)} for x in val]
            break
    if not raw_list:
        opp = obs.get("opponent")
        if isinstance(opp, dict):
            for key in ("roster", "team", "pokemon"):
                val = opp.get(key)
                if isinstance(val, list) and val:
                    raw_list = [x if isinstance(x, dict) else {"species": str(x)} for x in val]
                    break
    if not raw_list and memory is not None and memory.opp_draft_roster:
        return [dict(m, _is_opponent=True) for m in memory.opp_draft_roster]
    if memory is not None:
        return [memory.enrich_mon(m, is_opponent=True) for m in raw_list]
    return [dict(m, _is_opponent=True) for m in raw_list]


def _extract_my_roster_details(state: GameState, memory: PokemonBattleMemory | None = None) -> dict[str, dict[str, Any]]:
    obs = _obs_dict(state)
    details: dict[str, dict[str, Any]] = {}
    if memory is not None:
        for m in memory.my_draft_roster:
            sp = m.get("species") or m.get("name")
            if sp:
                details[normalize_id(str(sp))] = dict(m)

    candidates = []
    for key in ("your_roster", "my_roster", "your_team", "my_team", "roster", "team", "pokemon"):
        val = obs.get(key)
        if isinstance(val, list):
            candidates.extend(val)
    me = obs.get("self") or obs.get("me") or obs.get("player")
    if isinstance(me, dict):
        for key in ("roster", "team", "pokemon"):
            val = me.get(key)
            if isinstance(val, list):
                candidates.extend(val)
    for item in candidates:
        if isinstance(item, dict):
            sp = item.get("species") or item.get("name")
            if sp:
                nid = normalize_id(str(sp))
                details[nid] = memory.enrich_mon(item, str(sp), is_opponent=False) if memory is not None else item
    return details


def _card_pressure(
    attacker: dict[str, Any],
    defender: dict[str, Any],
    weather: str = "",
    terrain: str = "",
    *,
    defender_side_conditions: tuple[str, ...] | list[str] = (),
    defender_active_count: int = 2,
    all_field_abilities: tuple[str, ...] | list[str] = (),
    locked_move: str = "",
) -> float | None:
    """Estimate reliable damage using public card moves (with STAB fallback if moves are unrevealed)."""
    hits: list[float] = []
    field_abs = list(all_field_abilities) or [
        str(m.get("ability") or "") for m in (attacker, defender) if isinstance(m, dict) and m.get("ability")
    ]
    raw_moves = attacker.get("moves") or []
    locked_id = normalize_id(locked_move)
    if locked_id:
        # Choice-locked attacker can only use its locked move unless it switches out!
        matched = [
            m for m in raw_moves
            if normalize_id(m if isinstance(m, str) else (m.get("move_id") or m.get("id") or m.get("name"))) == locked_id
        ]
        raw_moves = matched or [locked_id]
    for move in raw_moves:
        if not isinstance(move, (dict, str)):
            continue
        mtype, category, bp, accuracy = move_profile(move)
        mid = normalize_id(move if isinstance(move, str) else move.get("move_id") or move.get("id") or move.get("name"))
        if not bp or mid == "fakeout":
            continue
        spread = mid in SPREAD_MOVES
        if mid == "expandingforce":
            spread = "psychic" in normalize_id(terrain) and is_grounded(attacker, _mon_types(attacker))
        low, high, _ = estimate_damage_pct(
            move_id=mid, base_power=bp, move_type=mtype, category=category,
            attacker=attacker, attacker_types=_mon_types(attacker),
            defender=defender, defender_types=_mon_types(defender),
            weather=weather, terrain=terrain, all_field_abilities=field_abs,
            defender_side_conditions=defender_side_conditions,
            defender_active_count=defender_active_count,
            is_spread=spread and defender_active_count > 1,
        )
        rain = "rain" in normalize_id(weather) or "drizzle" in normalize_id(weather)
        if mid in {"hurricane", "thunder", "bleakwindstorm", "wildboltstorm", "sandsearstorm"} and rain:
            accuracy = 1.0
        if mid == "electroshot" and not rain and normalize_id(attacker.get("item")) != "powerherb":
            accuracy *= 0.55
        hits.append(min(100.0, (low + high) / 2.0) * accuracy)

    # Fallback for unrevealed opponent moves (e.g., opponent's Draft Pick #1 before they act):
    # estimate 95 BP STAB of each of the attacker's types using its stronger offensive stat.
    if not hits and not raw_moves:
        atk_types = _mon_types(attacker)
        if atk_types:
            stats = extract_mon_stats(attacker)
            cat = "physical" if stats["atk"] >= stats["spa"] else "special"
            for stype in atk_types:
                low, high, _ = estimate_damage_pct(
                    move_id=f"stab_{stype}", base_power=95, move_type=stype, category=cat,
                    attacker=attacker, attacker_types=atk_types,
                    defender=defender, defender_types=_mon_types(defender),
                    weather=weather, terrain=terrain, all_field_abilities=field_abs,
                    defender_side_conditions=defender_side_conditions,
                    defender_active_count=defender_active_count,
                )
                if high > 0:
                    hits.append(min(100.0, (low + high) / 2.0))

    return max(hits, default=None)


def _pair_weather_terrain(*mons: dict[str, Any]) -> tuple[str, str]:
    abs_set = {normalize_id(m.get("ability")) for m in mons}
    weather = ""
    if "drizzle" in abs_set:
        weather = "rain"
    elif "drought" in abs_set:
        weather = "sun"
    elif "sandstream" in abs_set:
        weather = "sand"
    elif "snowwarning" in abs_set:
        weather = "snow"
    terrain = ""
    if "grassysurge" in abs_set:
        terrain = "grassyterrain"
    elif "psychicsurge" in abs_set:
        terrain = "psychicterrain"
    elif "electricsurge" in abs_set or "hadronengine" in abs_set:
        terrain = "electricterrain"
    elif "mistysurge" in abs_set:
        terrain = "mistyterrain"
    return weather, terrain


def _card_matchup(own: dict[str, Any], foe: dict[str, Any]) -> float:
    type_score = matchup_score(_mon_types(own), _mon_types(foe))
    weather, terrain = _pair_weather_terrain(own, foe)
    dealt = _card_pressure(own, foe, weather, terrain)
    taken = _card_pressure(foe, own, weather, terrain)
    if dealt is None and taken is None:
        return type_score
    d_val = dealt if dealt is not None else 38.0
    t_val = taken if taken is not None else 38.0
    score = 0.30 * type_score + (d_val - t_val) / 25.0
    # Speed-order tiebreaker: moving first with KO / 2HKO pressure is huge in VGC
    own_spe = effective_speed(own, weather=weather, terrain=terrain)
    foe_spe = effective_speed(foe, weather=weather, terrain=terrain)
    if own_spe > foe_spe:
        if d_val >= 95.0:
            score += 0.70
        elif d_val >= 50.0:
            score += 0.30
    elif foe_spe > own_spe:
        if t_val >= 95.0:
            score -= 0.70
        elif t_val >= 50.0:
            score -= 0.30
    return score


def _rank_lineups(
    roster: list[str], my_details: dict[str, dict[str, Any]], opp_mons: list[dict[str, Any]],
) -> list[tuple[float, tuple[str, ...], tuple[str, str]]]:
    own = {sp: my_details.get(normalize_id(sp)) or {"species": sp} for sp in roster}
    matchups = {sp: [_card_matchup(own[sp], foe) for foe in opp_mons] for sp in roster}
    opp_has_defiant_comp = any(normalize_id(om.get("ability")) in ("defiant", "competitive") for om in opp_mons)
    roster_phys, roster_spec = _roster_offense_counts(list(own.values()))
    foe_pairs = list(combinations(opp_mons, 2))
    reserve_pressure = {}
    for sp, mon in own.items():
        for pair_idx, foes in enumerate(foe_pairs):
            weather, terrain = _pair_weather_terrain(mon, *foes)
            reserve_pressure[sp, pair_idx] = max(
                _card_pressure(foe, mon, weather, terrain) or 0.0 for foe in foes
            )

    def lead_pressure(a: dict[str, Any], b: dict[str, Any], foes: tuple[dict[str, Any], ...]) -> float:
        weather, terrain = _pair_weather_terrain(a, b, *foes)
        abilities = [str(mon.get("ability") or "") for mon in (a, b, *foes)]
        scores = []
        for user in (a, b):
            taken = max(
                (_card_pressure(foe, user, weather, terrain, all_field_abilities=abilities) or 0.0)
                for foe in foes
            )
            dealt = max(
                (_card_pressure(user, foe, weather, terrain, all_field_abilities=abilities) or 0.0)
                for foe in foes
            )
            # A lead that gets removed by one opposing move is a liability
            # even when its partner wins the other one-on-one matchup.
            scores.append((dealt - taken) / 65.0 - max(0.0, (taken - 75.0) / 25.0))
        return sum(scores)

    def pair_score(pair: tuple[str, str]) -> float:
        a, b = (own[sp] for sp in pair)
        score = _synergy_and_denial_tags(normalize_id(a.get("species")), [b], [])[0] * 0.5
        score += _weather_room_bonus(a, [b])
        abilities = {normalize_id(mon.get("ability")) for mon in (a, b)}
        intim_count = sum(1 for mon in (a, b) if normalize_id(mon.get("ability")) == "intimidate")
        if intim_count >= 2:
            score -= 1.2 if opp_has_defiant_comp else 0.4
        elif intim_count == 1 and opp_has_defiant_comp:
            score -= 0.3
        for mon, partner in ((a, b), (b, a)):
            moves = {normalize_id(m) for m in _card_move_names(mon)}
            score += 0.5 * bool(moves & SPEED_CONTROL_MOVES)
            score += 0.45 * ("fakeout" in moves and "psychicsurge" not in abilities)
            if "earthquake" in moves and not is_grounded(partner, _mon_types(partner)):
                score += 0.5
            if "grassyglide" in moves and "grassysurge" in abilities:
                score += 0.35
            if "expandingforce" in moves and "psychicsurge" in abilities:
                score += 0.55
            if "electroshot" in moves and "drizzle" in abilities:
                score += 0.55
        if opp_mons:
            answers = [max(x, y) + 0.25 * min(x, y) for x, y in zip(*(matchups[sp] for sp in pair))]
            score += sum(answers) / len(answers)
        if foe_pairs:
            scenarios = sorted(lead_pressure(a, b, foes) for foes in foe_pairs)
            worst_cases = scenarios[:3]
            score += 0.55 * sum(worst_cases) / len(worst_cases) + 0.45 * sum(scenarios) / len(scenarios)
        return score

    leads_ranked = {pair: pair_score(pair) for pair in combinations(roster, 2)}
    ranked = []
    for squad in combinations(roster, 4):
        mons = [own[sp] for sp in squad]
        roles = _roster_role_flags(mons)
        score = 0.25 * sum(roles.values())
        if roster_phys >= 1 and roster_spec >= 1:
            sq_p, sq_s = _roster_offense_counts(mons)
            if sq_p >= 1 and sq_s >= 1:
                score += 0.55
        if opp_mons:
            answers = [sorted(column, reverse=True) for column in zip(*(matchups[sp] for sp in squad))]
            score += sum(best + 0.45 * second + 0.15 * worst for best, second, _, worst in answers) / len(answers)
        score += 0.35 * sum(
            _synergy_and_denial_tags(normalize_id(a.get("species")), [b], [])[0]
            for a, b in combinations(mons, 2)
        )
        def lead_and_reserve_score(pair: tuple[str, str]) -> float:
            back = [sp for sp in squad if sp not in pair]
            unsafe_switches = [
                min(reserve_pressure[sp, idx] for sp in back) for idx in range(len(foe_pairs))
            ]
            worst = sorted(unsafe_switches, reverse=True)[:3]
            penalty = sum(max(0.0, value - 65.0) for value in worst) / (30.0 * len(worst)) if worst else 0.0
            return 0.6 * leads_ranked[pair] - penalty

        leads = max(combinations(squad, 2), key=lead_and_reserve_score)
        ranked.append((score + lead_and_reserve_score(leads), squad, leads))
    return sorted(ranked, key=lambda entry: -entry[0])


def smart_lineup_fallback(
    roster: list[str], state: GameState, memory: PokemonBattleMemory | None = None,
) -> dict[str, Any]:
    ranked = _rank_lineups(roster, _extract_my_roster_details(state, memory), _extract_opponent_preview_roster(state, memory))
    _, bring, leads = ranked[0]
    return {"type": "select_lineup", "bring": list(bring), "leads": list(leads)}


def build_lineup_prompt(
    roster: list[str],
    state: GameState,
    memory: PokemonBattleMemory | None = None,
    *,
    ranked: list[tuple[float, tuple[str, ...], tuple[str, str]]] | None = None,
) -> str:
    """Build a high-signal Open-Sheet Team Preview prompt with 6x6 matchup matrix & top candidate squads."""
    opp_mons = _extract_opponent_preview_roster(state, memory)
    my_details = _extract_my_roster_details(state, memory)

    lines = [
        "PHASE: VGC Team Preview (bring 4 of 6, lead 2 of those 4). Choose a coherent 4-mon plan + win condition.",
        "OPPONENT 6-MON ROSTER (with Draft Open-Sheet info if cached):",
    ]
    if opp_mons:
        for om in opp_mons:
            osp = str(om.get("species") or om.get("name") or "?")
            ots = _format_types(_mon_types(om, osp))
            oab = str(om.get("ability") or "")
            oit = str(om.get("item") or "")
            omvs = _card_move_names(om)
            ospe = effective_speed(om, species_fallback=osp)
            ometa = [ots, f"Spe~{ospe}"]
            if oab:
                ometa.append(oab)
            if oit and normalize_id(oit) not in ("unknownitem", "unknown", "none"):
                ometa.append(oit)
            if omvs:
                ometa.append("/".join(omvs))
            lines.append(f"  - {osp} [{' | '.join(ometa)}]")
    else:
        lines.append("  - unknown")

    lines.append("YOUR 6-MON ROSTER (use exact species names) + MATCHUP VS OPP:")
    for sp in roster:
        info = my_details.get(normalize_id(sp)) or {}
        types = _mon_types(info, sp)
        item = str(info.get("item") or "")
        ability = str(info.get("ability") or "")
        moves = _card_move_names(info)
        spe = effective_speed(info, species_fallback=sp)

        mu_parts: list[str] = []
        if opp_mons and types:
            good = []
            bad = []
            avg_sc = 0.0
            for om in opp_mons:
                osp = str(om.get("species") or om.get("name") or "?")
                sc = _card_matchup(info or {"species": sp}, om)
                avg_sc += sc
                if sc >= 1.0:
                    good.append(osp)
                elif sc <= -1.0:
                    bad.append(osp)
            avg_sc /= len(opp_mons)
            mu_parts.append(f"avg:{avg_sc:+.1f}")
            if good:
                mu_parts.append("beats:" + ",".join(good[:3]))
            if bad:
                mu_parts.append("weak:" + ",".join(bad[:3]))

        meta = [_format_types(types), f"Spe~{spe}"]
        if ability:
            meta.append(ability)
        if item:
            meta.append(item)
        if moves:
            meta.append("/".join(moves))
        mu_s = (" | " + " ".join(mu_parts)) if mu_parts else ""
        lines.append(f"- {sp} [{' | '.join(meta)}]{mu_s}")

    if len(roster) >= 4 and opp_mons:
        lines.append("TOP COVERAGE SQUAD CANDIDATES (advisory, using known moves/items/EVs):")
        if ranked is None:
            ranked = _rank_lineups(roster, my_details, opp_mons)
        for idx, (score, combo, leads) in enumerate(ranked[:3], start=1):
            lines.append(f"  #{idx}: {', '.join(combo)} | lead {' + '.join(leads)} (score {score:+.1f})")
    lines.append(
        "Name the strongest opposing lead pair your plan must handle. Check shared weather, spread attacks, and priority into each slot. "
        "Identify a safe replacement against that pair and a way to stop speed setup or weaken HP-dependent spread damage. "
        "A turn-one Fake Out only buys one turn. Respect Focus Sash, Assault Vest, Booster Energy, and Defiant/Competitive punishes."
    )

    lines.append(
        'Return JSON: {"bring":[4 exact species],"leads":[2 of bring],"win_condition":"<1 short gameplan>","reasoning_summary":"<1 short sentence>"}'
    )
    return "\n".join(lines)


# -- Phase 3: Doubles turn analysis ----------------------------------------------------------


def _extract_names_set(raw: Any) -> set[str]:
    """Normalize a dict ({name: start_turn/bool}) or list or str into a set of normalized IDs.

    Note: In Showdown/poke-env, lead abilities set weather/terrain on turn ``0``
    (e.g. ``{"GRASSY_TERRAIN": 0}``), so integer ``0`` MUST be treated as ACTIVE!
    """
    if isinstance(raw, dict):
        return {
            normalize_id(str(k))
            for k, v in raw.items()
            if k and v is not None and v is not False and v != ""
        }
    if isinstance(raw, list):
        out: set[str] = set()
        for item in raw:
            if isinstance(item, dict):
                nm = item.get("name") or item.get("id") or item.get("condition")
                if nm:
                    out.add(normalize_id(str(nm)))
            elif item:
                out.add(normalize_id(str(item)))
        return out
    if isinstance(raw, str) and raw.strip():
        n = normalize_id(raw)
        return {n} if n and n != "none" else set()
    return set()


def _extract_single_condition(raw: Any) -> str:
    """Extract a single weather/terrain name from str, dict, or list (preserving turn-0 conditions)."""
    if isinstance(raw, str):
        cleaned = raw.strip()
        return "" if normalize_id(cleaned) in ("", "none", "null") else cleaned
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k and v is not None and v is not False and v != "":
                ks = str(k).strip()
                if normalize_id(ks) not in ("", "none", "null"):
                    return ks
        return ""
    if isinstance(raw, list):
        for item in raw:
            val = _extract_single_condition(item)
            if val:
                return val
        return ""
    return ""


def _extract_start_turns(raw: Any) -> dict[str, int]:
    """Extract normalized condition_id -> integer start_turn from dict-formatted Showdown/poke-env payloads."""
    out: dict[str, int] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            nid = normalize_id(str(k))
            if nid and isinstance(v, int) and not isinstance(v, bool):
                out[nid] = v
    return out


def _turns_remaining(start_turn: int | None, current_turn: Any, duration: int) -> int | None:
    """Compute turns remaining including the current turn when ``0 <= start_turn <= current_turn``."""
    if not isinstance(start_turn, int) or not isinstance(current_turn, int) or current_turn <= 0:
        return None
    if start_turn < 0 or start_turn > current_turn:
        return None
    # Start turn 0 (lead ability entry) is active for turns 1..duration; mid-battle turn S is active for S..(S+duration-1).
    rem = (duration - current_turn + 1) if start_turn == 0 else (start_turn + duration - current_turn)
    return rem if 1 <= rem <= duration + 3 else None


def _extract_field_info(state: GameState, my_side: dict[str, Any], opp_side: dict[str, Any]) -> dict[str, Any]:
    obs = _obs_dict(state)
    field = obs.get("field") if isinstance(obs.get("field"), dict) else {}
    fields_raw = obs.get("fields")
    fields_set = _extract_names_set(fields_raw)

    weather = _extract_single_condition(field.get("weather")) or _extract_single_condition(obs.get("weather"))
    terrain = _extract_single_condition(field.get("terrain")) or _extract_single_condition(obs.get("terrain"))
    if not terrain:
        for fname in sorted(fields_set):
            if "terrain" in fname:
                terrain = fname
                break

    trick_room = bool(
        field.get("trick_room")
        or field.get("trickroom")
        or obs.get("trick_room")
        or obs.get("trickroom")
        or ("trickroom" in fields_set)
    )

    def _side_conds(side: dict[str, Any], top_level: Any = None) -> set[str]:
        out: set[str] = set()
        if isinstance(side, dict):
            out |= _extract_names_set(side.get("side_conditions") or side.get("conditions"))
        if top_level is not None:
            out |= _extract_names_set(top_level)
        return out

    my_conds = _side_conds(my_side, obs.get("side_conditions"))
    opp_conds = _side_conds(opp_side, obs.get("opponent_side_conditions"))
    turn = obs.get("turn")

    # Optional remaining-turn countdowns when poke-env provides start_turn <= current_turn
    field_starts = _extract_start_turns(fields_raw)
    weather_starts = _extract_start_turns(obs.get("weather")) or _extract_start_turns(field.get("weather"))
    my_starts = _extract_start_turns(obs.get("side_conditions"))
    if isinstance(my_side, dict):
        my_starts.update(_extract_start_turns(my_side.get("side_conditions") or my_side.get("conditions")))
    opp_starts = _extract_start_turns(obs.get("opponent_side_conditions"))
    if isinstance(opp_side, dict):
        opp_starts.update(_extract_start_turns(opp_side.get("side_conditions") or opp_side.get("conditions")))

    cond_durations = {
        "tailwind": 4, "trickroom": 5, "reflect": 5, "lightscreen": 5, "auroraveil": 5,
    }
    my_cond_rem = {
        c: rem for c in my_conds
        if (rem := _turns_remaining(my_starts.get(c), turn, cond_durations.get(c, 5))) is not None
    }
    opp_cond_rem = {
        c: rem for c in opp_conds
        if (rem := _turns_remaining(opp_starts.get(c), turn, cond_durations.get(c, 5))) is not None
    }
    weather_rem = _turns_remaining(weather_starts.get(normalize_id(weather)), turn, 5) if weather else None
    terrain_rem = _turns_remaining(field_starts.get(normalize_id(terrain)), turn, 5) if terrain else None
    tr_rem = _turns_remaining(field_starts.get("trickroom"), turn, 5) if trick_room else None

    return {
        "turn": turn,
        "weather": weather,
        "terrain": terrain,
        "trick_room": trick_room,
        "my_tailwind": "tailwind" in my_conds,
        "opp_tailwind": "tailwind" in opp_conds,
        "my_conds": sorted(my_conds),
        "opp_conds": sorted(opp_conds),
        "weather_rem": weather_rem,
        "terrain_rem": terrain_rem,
        "tr_rem": tr_rem,
        "my_cond_rem": my_cond_rem,
        "opp_cond_rem": opp_cond_rem,
    }


def _mon_list_from(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [m for m in raw if isinstance(m, dict)]
    if isinstance(raw, dict):
        return [m for m in raw.values() if isinstance(m, dict)]
    return []


def _positioned_actives(raw: list[Any]) -> list[dict[str, Any]]:
    return [
        dict(mon, _board_position=index)
        for index, mon in enumerate(raw, 1)
        if isinstance(mon, dict) and not mon.get("fainted")
    ]


def _extract_battle_sides(
    state: GameState,
    memory: PokemonBattleMemory | None = None,
    template: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Extract ``(my_actives, my_bench, opp_actives, field_info)`` enriched with Draft OTS and filtered to brought mons."""
    obs = _obs_dict(state)

    my_actives: list[dict[str, Any]] = []
    my_bench: list[dict[str, Any]] = []
    opp_actives: list[dict[str, Any]] = []

    my_side = obs.get("my_side") or obs.get("self") or obs.get("player") or obs.get("side") or {}
    opp_side = obs.get("opponent_side") or obs.get("opponent") or obs.get("opp") or {}

    if isinstance(my_side, dict):
        if isinstance(my_side.get("active"), list):
            my_actives = _positioned_actives(my_side["active"])
        if isinstance(my_side.get("bench"), list):
            my_bench = [m for m in my_side["bench"] if isinstance(m, dict)]
        elif my_side.get("team"):
            for m in _mon_list_from(my_side.get("team")):
                if m.get("active"):
                    my_actives.append(m)
                else:
                    my_bench.append(m)
    if isinstance(opp_side, dict):
        if isinstance(opp_side.get("active"), list):
            opp_actives = _positioned_actives(opp_side["active"])
        elif opp_side.get("team"):
            opp_actives = [m for m in _mon_list_from(opp_side.get("team")) if m.get("active")]

    if not my_actives:
        for k in ("active_pokemon", "my_active"):
            raw = obs.get(k)
            cand = _positioned_actives(raw) if isinstance(raw, list) else _mon_list_from(raw)
            if cand or isinstance(raw, list):
                my_actives = cand
                break
    if not opp_actives:
        for k in ("opponent_active_pokemon", "opponent_active"):
            raw = obs.get(k)
            cand = _positioned_actives(raw) if isinstance(raw, list) else _mon_list_from(raw)
            if cand or isinstance(raw, list):
                opp_actives = cand
                break

    if obs.get("team") and (not my_actives or not my_bench):
        need_actives = not my_actives
        need_bench = not my_bench
        team_mons = _mon_list_from(obs.get("team"))
        active_ids = {normalize_id(m.get("species") or m.get("name")) for m in my_actives}
        for m in team_mons:
            nid = normalize_id(m.get("species") or m.get("name"))
            if m.get("active"):
                if need_actives:
                    my_actives.append(m)
            elif need_bench and nid not in active_ids:
                my_bench.append(m)

    if not opp_actives and not isinstance(obs.get("opponent_active_pokemon"), list) and obs.get("opponent_team"):
        opp_actives = [m for m in _mon_list_from(obs.get("opponent_team")) if m.get("active") and not m.get("fainted")]

    if not my_actives and not isinstance(obs.get("active_pokemon"), list) and isinstance(template, dict) and isinstance(template.get("slots"), list):
        for slot in sorted(template["slots"], key=lambda s: s.get("slot", 0) if isinstance(s, dict) else 0):
            act = slot.get("active") if isinstance(slot, dict) else None
            if isinstance(act, dict) and (act.get("species") or act.get("name")):
                my_actives.append(act)

    # Filter out the 2 unbrought Pokémon from 6-mon Showdown team payloads!
    if memory is not None and memory.my_brought:
        brought_ids = {normalize_id(s) for s in memory.my_brought}
        my_bench = [m for m in my_bench if normalize_id(m.get("species") or m.get("name")) in brought_ids]
    elif len(my_actives) + len(my_bench) > 4:
        # Fallback if reconnected mid-battle without Team Preview memory
        sw_ids: set[str] = set()
        avail_sw = obs.get("available_switches")
        if isinstance(avail_sw, list):
            for sl in avail_sw:
                if isinstance(sl, list):
                    for s in sl:
                        sp = s.get("species") if isinstance(s, dict) else s
                        if sp:
                            sw_ids.add(normalize_id(str(sp)))
        if isinstance(template, dict) and isinstance(template.get("slots"), list):
            for slot in template["slots"]:
                for opt in (slot.get("options") or []) if isinstance(slot, dict) else []:
                    if isinstance(opt, dict) and opt.get("type") == "switch" and opt.get("species"):
                        sw_ids.add(normalize_id(str(opt["species"])))
        if sw_ids or any(m.get("revealed") or m.get("fainted") for m in my_bench):
            my_bench = [
                m for m in my_bench
                if m.get("revealed") or m.get("fainted") or normalize_id(m.get("species") or m.get("name")) in sw_ids
            ]

    if memory is not None:
        # Parse protocol log BEFORE enriching so consumed items / paradox boosts / revealed moves apply immediately!
        memory._parse_protocol_log(obs, [m for m in my_actives if not m.get("fainted")])
        my_actives = [memory.enrich_mon(m, is_opponent=False) for m in my_actives if not m.get("fainted")]
        my_bench = [memory.enrich_mon(m, is_opponent=False) for m in my_bench]
        opp_actives = [memory.enrich_mon(m, is_opponent=True) for m in opp_actives if not m.get("fainted")]
    else:
        my_actives = [dict(m, _is_opponent=False) for m in my_actives if not m.get("fainted")]
        opp_actives = [dict(m, _is_opponent=True) for m in opp_actives if not m.get("fainted")]

    field_info = _extract_field_info(state, my_side if isinstance(my_side, dict) else {}, opp_side if isinstance(opp_side, dict) else {})
    return my_actives, my_bench, opp_actives, field_info


def _format_field_summary(field_info: dict[str, Any]) -> str:
    parts: list[str] = []
    if field_info.get("turn") is not None:
        parts.append(f"Turn {field_info['turn']}")
    if field_info.get("weather"):
        wrem = field_info.get("weather_rem")
        parts.append(f"weather:{field_info['weather']}" + (f"({wrem}t-left)" if wrem else ""))
    if field_info.get("terrain"):
        trem = field_info.get("terrain_rem")
        parts.append(f"terrain:{field_info['terrain']}" + (f"({trem}t-left)" if trem else ""))
    if field_info.get("trick_room"):
        tr_rem = field_info.get("tr_rem")
        parts.append("TRICK_ROOM" + (f"({tr_rem}t-left)" if tr_rem else ""))
    if field_info.get("my_conds"):
        my_rem = field_info.get("my_cond_rem") or {}
        my_fmt = [f"{c}({my_rem[c]}t-left)" if my_rem.get(c) else c for c in field_info["my_conds"]]
        parts.append(f"my:{','.join(my_fmt)}")
    if field_info.get("opp_conds"):
        opp_rem = field_info.get("opp_cond_rem") or {}
        opp_fmt = [f"{c}({opp_rem[c]}t-left)" if opp_rem.get(c) else c for c in field_info["opp_conds"]]
        parts.append(f"opp:{','.join(opp_fmt)}")
    return " | ".join(parts) or "standard"


def _format_boosts_tag(mon: dict[str, Any] | None) -> str:
    boosts = extract_boosts(mon)
    labels = (("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe"))
    parts = [f"{lbl}{boosts[k]:+d}" for k, lbl in labels if boosts.get(k, 0) != 0]
    return " " + ",".join(parts) if parts else ""


def _is_empty_species(sp: Any) -> bool:
    if not sp or not isinstance(sp, str):
        return True
    low = sp.strip().lower()
    return low in ("", "none", "null", "empty", "(empty position)") or "empty" in low


def _resolve_target_options(
    option: dict[str, Any],
    slot_num: int,
    slots: list[dict[str, Any]],
    opp_actives: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return normalized list of ``{"target": int, "side": str, "species": str | None, "empty": bool}``."""
    targets = option.get("targets") or []
    metadata = {
        t["target"]: t for t in option.get("target_options") or []
        if isinstance(t, dict) and type(t.get("target")) is int
    }
    my_pos = slots[slot_num].get("board_position", -(slot_num + 1))
    obs_targets = {m.get("_board_position", i): m for i, m in enumerate(opp_actives, 1)}
    resolved = []
    for target in targets:
        if type(target) is not int:
            continue
        if target > 0:
            inferred = (obs_targets.get(target) or {}).get("species") or (obs_targets.get(target) or {}).get("name")
            side = "opponent"
        elif target < 0:
            owner = slot_num if target == my_pos else 1 - slot_num
            inferred = (slots[owner].get("active") or {}).get("species")
            side = "self" if owner == slot_num else "ally"
        else:
            side, inferred = "none", None

        info = metadata.get(target, {})
        side = str(info.get("side") or side).lower()
        species = info.get("species", inferred)
        empty = side in {"opponent", "ally"} and _is_empty_species(species) and (
            "species" in info or bool(opp_actives) or side == "ally"
        )
        resolved.append({"target": target, "side": side, "species": species, "empty": empty})
    return resolved


def _find_mon_info(species: str | None, pool: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not species:
        return None
    nid = normalize_id(species)
    for m in pool:
        if normalize_id(m.get("species") or m.get("name")) == nid:
            return m
    return None


def _build_speed_order_strip(
    my_actives: list[dict[str, Any]],
    opp_actives: list[dict[str, Any]],
    field_info: dict[str, Any],
) -> str:
    entries: list[tuple[int, str]] = []
    w = field_info.get("weather", "")
    t = field_info.get("terrain", "")
    for i, m in enumerate(my_actives):
        sp = str(m.get("species") or f"My{i}")
        spe = effective_speed(m, species_fallback=sp, has_tailwind=field_info["my_tailwind"], weather=w, terrain=t)
        entries.append((spe, f"MY {sp}({spe})"))
    for i, m in enumerate(opp_actives):
        sp = str(m.get("species") or f"Opp{i + 1}")
        spe = effective_speed(m, species_fallback=sp, has_tailwind=field_info["opp_tailwind"], weather=w, terrain=t)
        entries.append((spe, f"OPP[{m.get('_board_position', i + 1)}] {sp}({spe})"))
    if not entries:
        return "unknown"
    reverse = not field_info.get("trick_room", False)
    entries.sort(key=lambda x: x[0], reverse=reverse)
    mode = "TRICK ROOM (slowest first)" if not reverse else "normal (fastest first)"
    order = entries[0][1]
    for (previous, _), (speed, label) in zip(entries, entries[1:]):
        order += (" = " if previous == speed else " > ") + label
    return f"{mode}: {order}"


def _opp_live_priority_moves(
    foe: dict[str, Any],
    field_info: dict[str, Any],
    memory: PokemonBattleMemory | None,
    my_actives: list[dict[str, Any]],
) -> list[tuple[int, str]]:
    """Return live positive-priority offensive/disruption moves ``[(priority, move_id), ...]`` for an active foe."""
    foe_sp = str(foe.get("species") or foe.get("name") or "")
    foe_ab = str(foe.get("ability") or "")
    foe_types = _mon_types(foe, foe_sp)
    terrain = field_info.get("terrain", "")
    my_abs = {normalize_id(m.get("ability")) for m in my_actives if isinstance(m, dict)}
    prio_blocked_side = bool(my_abs & {"armortail", "dazzling", "queenlymajesty"})

    locked = memory.opp_locked_move(foe_sp) if memory is not None else ""
    raw_moves = [locked] if locked else _card_move_names(foe)
    entered = memory.entered_this_turn(foe_sp, is_mine=False) if memory is not None else (field_info.get("turn") in (None, 1))
    live: list[tuple[int, str]] = []
    for raw_m in raw_moves:
        mid = normalize_id(raw_m)
        if not mid or mid in PROTECT_MOVES or mid in REDIRECTION_MOVES or mid == "helpinghand":
            continue
        if mid in ("fakeout", "firstimpression") and not entered:
            continue
        _, cat, bp, _ = move_profile(raw_m)
        pr = move_priority(mid, attacker_ability=foe_ab, category=cat, terrain=terrain, attacker=foe, attacker_types=foe_types)
        if pr <= 0:
            continue
        if prio_blocked_side and (bp > 0 or mid in STATUS_MOVES | {"taunt", "encore", "partingshot"}):
            continue
        if bp > 0 or mid in ("fakeout", "taunt", "encore", "thunderwave", "willowisp", "spore", "sleeppowder"):
            live.append((pr, mid))
    live.sort(key=lambda x: -x[0])
    return live


def _opp_priority_threat_against(
    foe: dict[str, Any],
    target: dict[str, Any],
    field_info: dict[str, Any],
    memory: PokemonBattleMemory | None,
    my_actives: list[dict[str, Any]],
    opp_actives: list[dict[str, Any]],
) -> tuple[int, float, bool]:
    """Return ``(highest_blocking_prio, max_prio_dmg_pct, can_flinch_us)`` of a foe against one of our active mons."""
    live = _opp_live_priority_moves(foe, field_info, memory, my_actives)
    if not live:
        return 0, 0.0, False
    w = field_info.get("weather", "")
    t = field_info.get("terrain", "")
    my_conds = field_info.get("my_conds") or []
    my_abs = [str(m.get("ability") or "") for m in my_actives if isinstance(m, dict)]
    all_abs = my_abs + [str(m.get("ability") or "") for m in opp_actives if isinstance(m, dict)]
    foe_types = _mon_types(foe)
    tgt_types = _mon_types(target)
    tgt_ab = normalize_id(target.get("ability"))
    tgt_item = normalize_id(target.get("item"))
    tgt_hp = hp_percent(target)
    tgt_hp_val = 100.0 if tgt_hp is None else tgt_hp

    top_blocking_prio = 0
    best_prio_dmg = 0.0
    can_flinch = False
    for pr, mid in live:
        mtype, cat, bp, acc = move_profile(mid)
        if mid == "fakeout":
            imm = check_move_immunity(
                mid, mtype, cat, foe, target, tgt_types,
                terrain=t, opposing_abilities=my_abs, attacker_types=foe_types,
            )
            if not imm and "ghost" not in tgt_types and tgt_ab not in ("innerfocus", "shielddust") and tgt_item != "covertcloak":
                can_flinch = True
                top_blocking_prio = max(top_blocking_prio, pr)
            continue
        if bp > 0:
            lo, hi, _ = estimate_damage_pct(
                move_id=mid, base_power=bp, move_type=mtype, category=cat,
                attacker=foe, attacker_types=foe_types,
                defender=target, defender_types=tgt_types,
                weather=w, terrain=t, all_field_abilities=all_abs,
                opposing_abilities=my_abs, opposing_target=True,
                defender_side_conditions=my_conds,
                defender_active_count=max(1, len(my_actives)),
            )
            est = ((lo + hi) / 2.0) * acc
            if est > best_prio_dmg:
                best_prio_dmg = est
            if hi >= tgt_hp_val * 0.90:
                top_blocking_prio = max(top_blocking_prio, pr)
    return top_blocking_prio, best_prio_dmg, can_flinch


def _hit_punish_info(
    move: str,
    mtype: str,
    category: str,
    user: dict[str, Any],
    foe: dict[str, Any],
    hi: int,
    avg_dmg: float,
    target_hp: float,
    accuracy: float,
) -> tuple[float, float, list[str]]:
    """Return ``(score_penalty, extra_recoil_pct, prompt_tags)`` for contact recoil & hit-triggered defender abilities."""
    user_ab = normalize_id(user.get("ability"))
    user_item = normalize_id(user.get("item"))
    def_ab = normalize_id(foe.get("ability"))
    def_item = normalize_id(foe.get("item"))
    ignores_ab = user_ab in ("moldbreaker", "teravolt", "turboblaze")
    hits_count = multi_hit_expected_count(move, user_item)
    contact = is_contact_move(move, category, user_ab, user_item)
    non_ko = hi < target_hp

    penalty = 0.0
    recoil = 0.0
    tags: list[str] = []

    if contact:
        if not ignores_ab and def_ab in ("roughskin", "ironbarbs"):
            recoil += 12.5 * hits_count * accuracy
            tags.append("!ROUGH-SKIN" if def_ab == "roughskin" else "!IRON-BARBS")
        if def_item == "rockyhelmet":
            recoil += 16.7 * hits_count * accuracy
            tags.append("!ROCKY-HELMET")

    if non_ko and not ignores_ab:
        foe_moves = {normalize_id(m) for m in _card_move_names(foe)}
        hit_mult = min(2.5, hits_count)
        if def_ab == "stamina":
            has_bp = "bodypress" in foe_moves
            if avg_dmg < target_hp * 0.55:
                penalty += (36.0 if has_bp else 20.0) * hit_mult
            else:
                penalty += (14.0 if has_bp else 8.0) * hit_mult
            tags.append("!STAMINA+BPress!" if has_bp else "!STAMINA")
        elif def_ab == "thermalexchange" and mtype == "fire":
            penalty += 24.0 * hit_mult
            tags.append("!THERMAL-EXCH")
        elif def_ab == "steamengine" and mtype in ("fire", "water"):
            penalty += 34.0
            tags.append("!STEAM-ENGINE")
        elif def_ab == "justified" and mtype == "dark":
            penalty += 20.0 * hit_mult
            tags.append("!JUSTIFIED")
        elif def_ab == "watercompaction" and mtype == "water":
            penalty += 24.0 * hit_mult
            tags.append("!WATER-COMPACT")
        elif def_ab == "weakarmor" and category.lower().startswith("phys"):
            penalty += 14.0 * hit_mult
            tags.append("!WEAK-ARMOR")
        elif def_ab in ("berserk", "angershell") and target_hp > 50.0 and (target_hp - avg_dmg) <= 50.0:
            penalty += 12.0
            tags.append(f"!{def_ab.upper()}")

    return penalty, recoil, tags


def _threat_matrix_summary(
    my_actives: list[dict[str, Any]],
    opp_actives: list[dict[str, Any]],
    field_info: dict[str, Any],
    memory: PokemonBattleMemory | None = None,
) -> str:
    """Summarize each opponent's real incoming move threats and live tactical flags."""
    if not my_actives or not opp_actives:
        return ""
    w = field_info.get("weather", "")
    t = field_info.get("terrain", "")
    my_conds = field_info.get("my_conds") or []
    all_abs = [str(m.get("ability") or "") for m in opp_actives + my_actives if m.get("ability")]
    threats: list[str] = []
    for oi, om in enumerate(opp_actives):
        osp = str(om.get("species") or f"Opp{oi + 1}")
        omvs = [normalize_id(x) for x in _card_move_names(om)]
        locked_mv = memory.opp_locked_move(osp) if memory is not None else ""
        best_hits: list[str] = []
        for mi, mm in enumerate(my_actives):
            msp = str(mm.get("species") or f"My{mi}")
            est = _card_pressure(
                om, mm, w, t,
                defender_side_conditions=my_conds,
                defender_active_count=max(1, len(my_actives)),
                all_field_abilities=all_abs,
                locked_move=locked_mv,
            )
            my_hp = hp_percent(mm)
            my_hp_val = 100.0 if my_hp is None else my_hp
            if est is not None and (est >= 40.0 or est >= my_hp_val * 0.75):
                ko_flag = " KO!" if est >= my_hp_val else ""
                best_hits.append(f"{msp}(~{est:.0f}%{ko_flag})")
        extras: list[str] = []
        if locked_mv:
            extras.append(f"LOCKED:{locked_mv}")
        live_prios = _opp_live_priority_moves(om, field_info, memory, my_actives)
        if any(mid == "fakeout" for _, mid in live_prios):
            extras.append("FAKEOUT-LIVE!(P+3)")
        for pr, pmid in live_prios:
            if pmid != "fakeout" and len(extras) < 5:
                extras.append(f"{pmid}(P+{pr})")
        if any(x in PROTECT_MOVES for x in omvs) and not locked_mv:
            opp_ps = memory.opp_protect_count(osp) if memory is not None else 0
            if opp_ps >= 1:
                extras.append(f"ProtStreak:{opp_ps}({33 if opp_ps == 1 else 11}%)")
            else:
                extras.append("hasProtect")
        if any(x in REDIRECTION_MOVES for x in omvs) and not locked_mv:
            extras.append("hasRedir")
        if "wideguard" in omvs and not locked_mv:
            extras.append("hasWideGuard")
        oab = normalize_id(om.get("ability"))
        oit = normalize_id(om.get("item"))
        if oab == "stamina":
            extras.append("stamina+BodyPress!" if "bodypress" in omvs else "stamina(avoid-weak-hits)")
        elif oab in UNSEEN_BYPASS_PROTECT:
            extras.append(f"{oab}(BYPASSES-PROTECT!)")
        elif oab in (
            "defiant", "competitive", "magicbounce", "armortail", "dazzling", "queenlymajesty",
            "goodasgold", "roughskin", "ironbarbs", "mirrorarmor", "clearbody", "steamengine", "thermalexchange",
        ):
            extras.append(oab)
        if oit in ("focussash", "mentalherb", "clearamulet", "covertcloak", "assaultvest", "boosterenergy", "rockyhelmet"):
            ohp = hp_percent(om)
            if oit == "focussash" and ohp is not None and ohp < 99.9:
                extras.append("sash(INACTIVE)")
            else:
                extras.append(oit)
        note = ""
        if best_hits:
            note += f" threatens {','.join(best_hits)}"
        if extras:
            note += f" [{','.join(extras)}]"
        if note:
            threats.append(f"OPP[{om.get('_board_position', oi + 1)}] {osp}{note}")
    return " | ".join(threats)


# -- 1-Ply Joint (slot_0, slot_1) Evaluator --------------------------------------------------


_PERSONAL_PROTECT = PROTECT_MOVES - {"wideguard", "quickguard"}
_PROTECT_BYPASS_MOVES = frozenset({"feint", "phantomforce", "shadowforce", "hyperspacefury", "hyperspacehole"})
_SPEED_SETUP = {"tailwind", "trickroom"}
_HP_POWER_MOVES = {"eruption", "waterspout", "dragonenergy"}
_IncomingAttack = tuple[str, int, bool, float, float, bool]  # Move, priority, spread, damage, accuracy, bypasses_protect
_IncomingThreat = tuple[list[_IncomingAttack], int, bool]  # Attacks, blocking priority, Fake Out


def _field_speed(mon: dict[str, Any], field: dict[str, Any], *, mine: bool) -> int:
    return effective_speed(
        mon, has_tailwind=field["my_tailwind" if mine else "opp_tailwind"],
        weather=field["weather"], terrain=field["terrain"],
    )


def _earlier(speed: int, other: int, trick_room: bool) -> bool:
    return speed < other if trick_room else speed > other


def _speed_setup_score(
    move: str, user: dict[str, Any], allies: list[dict[str, Any]], foes: list[dict[str, Any]],
    field: dict[str, Any], threat: float,
) -> float:
    if move == "tailwind" and field["my_tailwind"]:
        return -95.0
    if not foes:
        return 8.0
    our_speeds = [_field_speed(m, field, mine=True) for m in allies]
    foe_speeds = [_field_speed(m, field, mine=False) for m in foes]
    reversed_order = field["trick_room"]
    gains = sum(
        int(_earlier(our_speed * (2 if move == "tailwind" else 1), their_speed,
                     not reversed_order if move == "trickroom" else reversed_order))
        - int(_earlier(our_speed, their_speed, reversed_order))
        for our_speed in our_speeds for their_speed in foe_speeds
    )
    if gains <= 0:
        return -12.0
    hp = hp_percent(user)
    if len(allies) == 1 and (hp if hp is not None else 100.0) <= max(threat, 25.0):
        return -15.0
    if move == "trickroom" and threat >= (hp if hp is not None else 100.0):
        return -12.0
    value = min(48.0, 14.0 + 12.0 * gains)
    if move == "trickroom" and reversed_order and field["my_tailwind"]:
        value *= 0.25
    return value


def _enumerate_slot_candidates(
    slot_num: int,
    slots: list[dict[str, Any]],
    my_actives: list[dict[str, Any]],
    my_bench: list[dict[str, Any]],
    opp_actives: list[dict[str, Any]],
    field: dict[str, Any],
    memory: PokemonBattleMemory | None,
    last_protected: bool,
) -> list[dict[str, Any]]:
    slot = slots[slot_num]
    active = slot.get("active") or {}
    species = str(active.get("species") or "")
    user = _find_mon_info(species, my_actives) or (memory.enrich_mon(active, species, is_opponent=False) if memory else active)
    other_active = slots[1 - slot_num].get("active") or {}
    partner_species = other_active.get("species")
    partner = _find_mon_info(partner_species, my_actives) or (other_active if not _is_empty_species(partner_species) else None)
    if partner and memory:
        partner = memory.enrich_mon(partner, is_opponent=False)
    foes = {m.get("_board_position", i): m for i, m in enumerate(opp_actives, 1)}
    foe_abilities = [str(m.get("ability") or "") for m in opp_actives]
    field_abilities = foe_abilities + [str(m.get("ability") or "") for m in my_actives]
    weather, terrain = field["weather"], field["terrain"]
    my_conds = field.get("my_conds") or []
    opp_conds = field.get("opp_conds") or []
    user_types = _mon_types(user)
    user_hp = hp_percent(user)
    user_hp_val = 100.0 if user_hp is None else user_hp
    user_item = normalize_id(user.get("item"))
    user_speed = _field_speed(user, field, mine=True)
    incoming = max(
        (
            _card_pressure(
                foe, user, weather, terrain,
                defender_side_conditions=my_conds,
                defender_active_count=max(1, len(my_actives)),
                all_field_abilities=field_abilities,
                locked_move=memory.opp_locked_move(str(foe.get("species") or "")) if memory else "",
            ) or 0.0
            for foe in opp_actives
        ),
        default=0.0,
    )
    fakeout_eligible = memory.entered_this_turn(species) if memory else field["turn"] in (None, 1)
    streak = memory.protect_streak(species) if memory else int(last_protected)
    has_healthy_bench = any(not m.get("fainted") for m in my_bench)

    candidates = []
    for index, option in enumerate(slot["options"]):
        kind = option["type"]
        if kind == "pass":
            candidates.append({"payload": {"type": "pass"}, "score": -70.0, "label": "PASS"})
            continue

        if kind == "switch":
            switch_species = option["species"]
            incoming_mon = _find_mon_info(switch_species, my_bench) or {"species": switch_species}
            if memory:
                incoming_mon = memory.enrich_mon(incoming_mon, is_opponent=False)
            improvement = sum(_card_matchup(incoming_mon, foe) - _card_matchup(user, foe) for foe in opp_actives)
            improvement /= max(1, len(opp_actives))

            # Evaluate Intimidate intelligently (avoid triggering Defiant/Competitive!)
            entry_ability = normalize_id(incoming_mon.get("ability"))
            entry_bonus = 0.0
            if entry_ability == "intimidate":
                for foe in opp_actives:
                    fab = normalize_id(foe.get("ability"))
                    fit = normalize_id(foe.get("item"))
                    fprof = _mon_offense_profile(foe)
                    if fab == "competitive":
                        entry_bonus -= 22.0
                    elif fab == "defiant":
                        entry_bonus -= 22.0 if fprof in ("physical", "mixed") else 2.0
                    elif fab == "mirrorarmor":
                        entry_bonus -= 8.0
                    elif fit != "clearamulet" and fab not in ({"innerfocus", "oblivious", "owntempo", "scrappy"} | STAT_DROP_IMMUNE_ABILITIES) and fprof in ("physical", "mixed"):
                        entry_bonus += 5.5
            elif entry_ability in ("drizzle", "drought", "grassysurge", "psychicsurge"):
                entry_bonus += 3.5

            switch_in_threat = max(
                (
                    _card_pressure(
                        foe, incoming_mon, weather, terrain,
                        defender_side_conditions=my_conds,
                        defender_active_count=max(1, len(my_actives)),
                        all_field_abilities=field_abilities,
                    ) or 0.0
                    for foe in opp_actives
                ),
                default=0.0,
            )
            new_hp = hp_percent(incoming_mon)
            hp_penalty = 0.18 * (100.0 - new_hp) if new_hp is not None else 0.0
            score = 8.5 * improvement + entry_bonus - hp_penalty - 0.18 * switch_in_threat
            if slot.get("force_switch"):
                # Replacement is free, but matching into a likely OHKO immediately
                # limits the next turn. Account for the live field as well as type fit.
                score += 48.0 - 0.65 * max(0.0, switch_in_threat - 45.0)
            else:
                score += 0.38 * min(incoming, user_hp_val) - 18.0
            candidates.append({
                "payload": {"type": "switch", "species": switch_species}, "score": score,
                "label": f"SWITCH->{switch_species}", "switch_in": incoming_mon,
                "voluntary_switch": not bool(slot.get("force_switch")),
            })
            continue

        mid = option["move_id"]
        move = normalize_id(mid)
        mtype, category, power, accuracy = move_profile(option)
        rain = "rain" in normalize_id(weather) or "drizzle" in normalize_id(weather)
        if move in {"hurricane", "thunder", "bleakwindstorm", "wildboltstorm", "sandsearstorm"} and rain:
            accuracy = 1.0
        charging = move == "electroshot" and not rain and user_item != "powerherb"
        if charging:
            accuracy *= 0.52
        if move in {"suckerpunch", "thunderclap"}:
            accuracy *= 0.74
        priority = move_priority(
            move, attacker_ability=str(user.get("ability") or ""), category=category, terrain=terrain,
            attacker=user, attacker_types=user_types,
        )
        spread = move in SPREAD_MOVES
        if move == "expandingforce":
            spread = "psychic" in normalize_id(terrain) and is_grounded(user, user_types)

        def damage(
            defender: dict[str, Any], *, ally: bool = False, reduced: bool = False,
            mid: str = mid, power: float = power, mtype: str = mtype, category: str = category,
        ) -> tuple[int, int, str]:
            return estimate_damage_pct(
                move_id=mid, base_power=power, move_type=mtype, category=category,
                attacker=user, attacker_types=user_types, defender=defender, defender_types=_mon_types(defender),
                is_spread=reduced, weather=weather, terrain=terrain, all_field_abilities=field_abilities,
                opposing_abilities=() if ally else foe_abilities, opposing_target=not ally,
                defender_side_conditions=my_conds if ally else opp_conds,
                defender_active_count=max(1, len(my_actives) if ally else len(opp_actives)),
            )

        targets = _resolve_target_options(option, slot_num, slots, opp_actives)
        for target in targets or [{"target": None, "side": "none", "species": None}]:
            tid, side = target["target"], target["side"]
            payload: dict[str, Any] = {"type": "move", "move_id": mid}
            if tid is not None:
                payload["target"] = tid
            label = f"{mid}(opt {index})" if tid is None else f"{mid}->[{tid}]{target['species'] or ''}(opt {index})"
            cand: dict[str, Any] = {
                "payload": payload, "score": 0.0, "label": label,
                "move": move, "category": category,
                "hit_count": max(1, int(round(multi_hit_expected_count(move, user_item)))),
                "hits": {}, "speed": user_speed, "priority": priority,
                "recoil": 0.0, "target_id": tid, "target_side": side,
                "flinch_target": None, "status_target": None, "self_drop_pen": 0.0,
            }
            score = 0.0
            if target.get("empty"):
                score = -185.0
            elif move in _PERSONAL_PROTECT:
                turns_to_stall = bool(field["opp_tailwind"] or field["trick_room"])
                opp_has_residual = any(
                    normalize_id(f.get("status")) in ("brn", "burn", "burned", "psn", "tox", "poison", "poisoned")
                    for f in opp_actives
                )
                protectable_incoming = max(
                    (
                        _card_pressure(
                            foe, user, weather, terrain,
                            defender_side_conditions=my_conds,
                            defender_active_count=max(1, len(my_actives)),
                            all_field_abilities=field_abilities,
                            locked_move=memory.opp_locked_move(str(foe.get("species") or "")) if memory else "",
                        ) or 0.0
                        for foe in opp_actives
                        if normalize_id(foe.get("ability")) not in UNSEEN_BYPASS_PROTECT
                    ),
                    default=0.0,
                )
                survival = 0.34 * min(protectable_incoming, user_hp_val)
                streak_pen = 0.0 if streak == 0 else (28.0 if streak == 1 else 48.0 * streak)
                score = (survival + 9.0 * turns_to_stall) / (3 ** min(4, streak)) - streak_pen
                if not partner:
                    if not has_healthy_bench and not turns_to_stall and not opp_has_residual:
                        score -= 65.0
                        cand["solo_stall_no_value"] = True
                    else:
                        score -= 14.0
                cand["protect_chance"] = 1.0 / (3 ** min(4, streak))
                cand["protect_survival"] = survival / (3 ** min(4, streak))
            elif move in _SPEED_SETUP:
                score = _speed_setup_score(move, user, my_actives, opp_actives, field, incoming)
            elif move in SCREEN_MOVES:
                if move in my_conds:
                    score = -95.0
                elif move == "auroraveil" and "snow" not in normalize_id(weather) and "hail" not in normalize_id(weather):
                    score = -95.0
                else:
                    matching = 0
                    for foe in opp_actives:
                        fprof = _mon_offense_profile(foe)
                        if move == "auroraveil" or (move == "reflect" and fprof in ("physical", "mixed")) or (move == "lightscreen" and fprof in ("special", "mixed")):
                            matching += 1
                    score = 30.0 if matching >= 2 else (19.0 if matching == 1 else 0.0)
            elif move in REDIRECTION_MOVES:
                score = 22.0 if partner and move != "allyswitch" else -35.0
            elif move in {"wideguard", "quickguard"}:
                threatened = any(
                    ({normalize_id(m) for m in _card_move_names(foe)} & (
                        SPREAD_MOVES if move == "wideguard" else PRIORITY_MOVES | {"fakeout"}
                    ))
                    for foe in opp_actives
                )
                score = 20.0 if threatened else -8.0
            elif move == "haze":
                own_boosts = sum(sum(extract_boosts(mon).values()) for mon in my_actives)
                foe_boosts = sum(sum(extract_boosts(mon).values()) for mon in opp_actives)
                score = max(-45.0, min(54.0, 12.0 * (foe_boosts - own_boosts) - 12.0))
            elif side == "ally":
                ally_ab = normalize_id(partner.get("ability")) if isinstance(partner, dict) else ""
                if move in HEAL_ALLY_MOVES:
                    if move == "helpinghand":
                        score = 2.0  # Real value comes from 1.5x boost in _joint_hit_value!
                    elif move in ("pollenpuff", "healpulse", "floralhealing"):
                        ally_hp = hp_percent(partner)
                        score = max(-10.0, (100.0 - (ally_hp if ally_hp is not None else 100.0)) * 0.48 - 6.0)
                    else:
                        score = 14.0
                elif power and mtype and mtype in BENEFICIAL_ABSORB_ABILITIES.get(ally_ab, frozenset()):
                    # Beneficial ally-proc combo (e.g. Water into Water Absorb/Storm Drain, Electric into Lightning Rod)
                    score = 10.0
                else:
                    # NEVER recommend hitting or status-sabotaging your own ally!
                    score = -210.0
            elif side == "self":
                if power:
                    score = -210.0
                elif move in RECOVERY_MOVES:
                    score = max(-8.0, (100.0 - user_hp_val) * 0.55 - 8.0) if incoming < user_hp_val else -12.0
                elif move in SETUP_MOVES:
                    score = 24.0 if incoming < user_hp_val * 0.6 else 2.0
                else:
                    score = -180.0
            elif power:
                recipients = foes if spread and side == "none" else ({tid: foes.get(tid) or {"species": target["species"]}} if side == "opponent" else {})
                if move in {"fakeout", "firstimpression"} and not fakeout_eligible:
                    recipients = {}
                    score = -170.0
                for pos, foe in recipients.items():
                    lo, hi, _ = damage(foe, reduced=spread and len(recipients) + bool(partner and move in ALL_ADJACENT_SPREAD) > 1)
                    if not hi:
                        score -= 65.0 if len(recipients) == 1 else 0.0
                        continue
                    cand["hits"][pos] = (lo, hi, accuracy)
                    target_hp = hp_percent(foe)
                    hit_size = min((lo + hi) / 2.0, target_hp if target_hp is not None else 100.0)
                    def_ability = normalize_id(foe.get("ability"))
                    def_item = normalize_id(foe.get("item"))
                    if move == "fakeout":
                        if def_ability not in {"innerfocus", "shielddust"} and def_item != "covertcloak":
                            foe_threat = max(
                                (_card_pressure(foe, ally_m, weather, terrain, defender_side_conditions=my_conds) or 0.0 for ally_m in my_actives),
                                default=0.0,
                            )
                            score += 24.0 + 0.18 * foe_threat
                            cand["flinch_target"] = pos
                    elif move in DRAIN_MOVES and user_hp_val < 95.0:
                        hp_ratio = extract_mon_stats(foe)["hp"] / max(1.0, float(extract_mon_stats(user)["hp"]))
                        heal_pct = min(100.0 - user_hp_val, hit_size * hp_ratio * 0.5)
                        score += 0.35 * heal_pct * accuracy
                    # Secondary utility bonuses on attacking moves
                    if move in ("icywind", "electroweb") and def_item != "clearamulet" and def_ability not in ("defiant", "competitive"):
                        score += 7.0 * accuracy
                    elif move in ("snarl", "spiritbreak", "mysticalfire", "strugglebug") and def_item != "clearamulet":
                        if def_ability in ("defiant", "competitive"):
                            score -= 18.0
                        elif _mon_offense_profile(foe) in ("special", "mixed"):
                            score += 5.5 * accuracy
                    elif move == "breakingswipe" and def_item != "clearamulet":
                        if def_ability in ("defiant", "competitive"):
                            score -= 18.0
                        elif _mon_offense_profile(foe) in ("physical", "mixed"):
                            score += 5.5 * accuracy
                    elif move == "knockoff" and def_item and def_item not in ("unknownitem", "none"):
                        score += 5.0 * accuracy

                    if move in RECOIL_FRACTIONS:
                        hp_ratio = extract_mon_stats(foe)["hp"] / max(1.0, float(extract_mon_stats(user)["hp"]))
                        cand["recoil"] += hit_size * hp_ratio * RECOIL_FRACTIONS[move] * accuracy

                    # Contact recoil (Rough Skin/Iron Barbs/Rocky Helmet) & hit-triggered abilities (Stamina/Steam Engine/etc.)
                    punish_pen, punish_recoil, _ = _hit_punish_info(
                        move, mtype, category, user, foe, hi, (lo + hi) / 2.0,
                        target_hp if target_hp is not None else 100.0, accuracy,
                    )
                    score -= punish_pen
                    cand["recoil"] += punish_recoil

                if move in SELF_STAT_DROP_MOVES and cand["hits"]:
                    user_ab_id = normalize_id(user.get("ability"))
                    if user_ab_id != "contrary" and user_item != "whiteherb":
                        cand["self_drop_pen"] = 5.0 if SELF_STAT_DROP_MOVES[move] >= 2 else 2.5

                if user_item == "lifeorb" and cand["hits"]:
                    cand["recoil"] += 10.0 * accuracy
                if move in ALL_ADJACENT_SPREAD and side == "none":
                    cand["ally_damage"] = lambda ally, hit=damage, count=len(foes): hit(ally, ally=True, reduced=count > 0)
                if move in PIVOT_MOVES and cand["hits"] and has_healthy_bench:
                    score += 5.0
                if not foes and score == 0.0:
                    score = 0.3 * power * accuracy
            elif side == "opponent":
                foe = foes.get(tid) or {"species": target["species"]}
                foe_sp = str(foe.get("species") or target.get("species") or "")
                immunity = check_move_immunity(
                    mid, mtype, category, user, foe, _mon_types(foe), terrain=terrain,
                    opposing_abilities=foe_abilities, attacker_types=user_types,
                )
                if immunity:
                    score = -100.0
                elif move == "partingshot":
                    fab = normalize_id(foe.get("ability"))
                    fit = normalize_id(foe.get("item"))
                    if fab in ("defiant", "competitive", "contrary"):
                        score = -75.0
                    elif fit == "clearamulet":
                        score = -40.0
                    else:
                        score = (24.0 if has_healthy_bench else 12.0) * accuracy
                elif move == "encore":
                    prev_mv = memory.opp_previous_move(foe_sp) if memory is not None else ""
                    if memory is not None and not prev_mv:
                        score = -95.0
                    elif prev_mv in PROTECT_MOVES | SPEED_CONTROL_MOVES | SETUP_MOVES | {"fakeout"}:
                        score = 46.0 * accuracy
                        cand["status_target"] = (move, tid)
                    else:
                        score = 18.0 * accuracy
                        cand["status_target"] = (move, tid)
                elif move == "taunt":
                    fit = normalize_id(foe.get("item"))
                    foe_mvs = {normalize_id(x) for x in _card_move_names(foe)}
                    if fit == "assaultvest" or (memory is not None and normalize_id(foe_sp) in memory.opp_taunted):
                        score = -85.0
                    elif foe_mvs & HIGH_VALUE_TAUNT_TARGETS:
                        score = (10.0 if fit == "mentalherb" else 34.0) * accuracy
                        cand["status_target"] = (move, tid)
                    elif foe_mvs & PROTECT_MOVES:
                        score = (4.0 if fit == "mentalherb" else 12.0) * accuracy
                        cand["status_target"] = (move, tid)
                    elif foe_mvs:
                        score = -15.0
                    else:
                        score = 16.0 * accuracy
                        cand["status_target"] = (move, tid)
                elif move in STATUS_MOVES:
                    score = 38.0 * accuracy
                    cand["status_target"] = (move, tid)
                else:
                    score = 15.0 * accuracy
            elif move in RECOVERY_MOVES:
                score = max(-8.0, (100.0 - user_hp_val) * 0.55 - 8.0) if incoming < user_hp_val else -12.0
            elif move in SETUP_MOVES:
                score = 24.0 if incoming < user_hp_val * 0.6 else 2.0
            else:
                score = 5.0

            recoil = cand["recoil"]
            cand["score"] = score - 0.60 * recoil
            if user_hp is not None and recoil >= user_hp:
                cand["score"] -= 28.0
            candidates.append(cand)
    return candidates


def _hit_outcomes(hit: tuple[float, float, float] | None, *, helping_hand: bool = False) -> list[tuple[float, float]]:
    if hit is None:
        return [(0.0, 1.0)]
    low, high, accuracy = hit
    power = 1.5 if helping_hand else 1.0
    if accuracy >= 0.9999:
        return [(power * (low + fraction * (high - low)), 1.0 / 3.0) for fraction in (0.0, 0.5, 1.0)]
    return [(0.0, 1.0 - accuracy)] + [
        (power * (low + fraction * (high - low)), accuracy / 3.0) for fraction in (0.0, 0.5, 1.0)
    ]


def _acts_before(candidate: dict[str, Any], priority: int, speed: int, trick_room: bool) -> float:
    our_priority = candidate.get("priority", 0)
    if our_priority != priority:
        return float(our_priority > priority)
    our_speed = candidate.get("speed", 0)
    return 0.5 if our_speed == speed else float(_earlier(our_speed, speed, trick_room))


def _incoming_attacks(
    foe: dict[str, Any], target: dict[str, Any], field: dict[str, Any],
    abilities: list[str], our_abilities: list[str], our_count: int, memory: PokemonBattleMemory | None,
) -> list[_IncomingAttack]:
    """Precompute opponent damage, keeping move order and HP-dependent attacks separate."""
    terrain = field["terrain"]
    foe_species = foe.get("species")
    locked = memory.opp_locked_move(foe_species) if memory else ""
    moves = [locked] if locked else foe.get("moves") or []
    attacks = []
    for move in moves:
        if not isinstance(move, (str, dict)):
            continue
        move_id = normalize_id(move if isinstance(move, str) else move.get("move_id") or move.get("id") or move.get("name"))
        move_type, category, power, accuracy = move_profile(move)
        if not power or move_id == "fakeout":
            continue
        if move_id == "firstimpression" and not (
            memory.entered_this_turn(foe_species, is_mine=False) if memory else field["turn"] in (None, 1)
        ):
            continue
        priority = move_priority(move_id, attacker_ability=foe.get("ability") or "", category=category,
                                 terrain=terrain, attacker=foe, attacker_types=_mon_types(foe))
        spread = move_id in SPREAD_MOVES
        if move_id == "expandingforce":
            spread = "psychic" in normalize_id(terrain) and is_grounded(foe, _mon_types(foe))
        low, high, _ = estimate_damage_pct(
            move_id=move_id, base_power=power, move_type=move_type, category=category,
            attacker=foe, attacker_types=_mon_types(foe), defender=target, defender_types=_mon_types(target),
            weather=field["weather"], terrain=terrain, is_spread=spread and (
                our_count > 1 or move_id in ALL_ADJACENT_SPREAD
            ),
            all_field_abilities=abilities, opposing_abilities=our_abilities,
            defender_side_conditions=field["my_conds"], defender_active_count=our_count,
        )
        if "rain" in normalize_id(field["weather"]) and move_id in {
            "hurricane", "thunder", "bleakwindstorm", "wildboltstorm", "sandsearstorm"
        }:
            accuracy = 1.0
        if move_id in {"suckerpunch", "thunderclap"}:
            accuracy *= 0.74
        if high:
            foe_ab = normalize_id(foe.get("ability"))
            foe_item = normalize_id(foe.get("item"))
            bypasses_protect = (move_id in _PROTECT_BYPASS_MOVES) or (
                foe_ab in UNSEEN_BYPASS_PROTECT and is_contact_move(move_id, category, foe_ab, foe_item)
            )
            attacks.append((move_id, priority, spread, (low + high) / 2.0, accuracy, bypasses_protect))
    return attacks


# Chance a Pokemon acts this turn given its status: asleep (wakes after 1-3 turns), frozen (20% thaw),
# paralyzed (25% full paralysis). Used for our own actives and for predicting opponent attacks.
def _status_act_chance(mon: dict[str, Any] | None) -> float:
    status = normalize_id((mon or {}).get("status"))
    if status in ("slp", "sleep", "asleep"):
        return 0.33
    if status in ("frz", "freeze", "frozen"):
        return 0.2
    if status in ("par", "paralysis", "paralyzed"):
        return 0.75
    return 1.0


# Berries that heal mid-turn: (heal %, HP % at or below which they trigger).
_HEAL_BERRIES = {
    "sitrusberry": (25.0, 50.0),
    "wikiberry": (33.3, 25.0), "figyberry": (33.3, 25.0), "aguavberry": (33.3, 25.0),
    "iapapaberry": (33.3, 25.0), "magoberry": (33.3, 25.0),
}


def _joint_hit_value(
    first: dict[str, Any],
    second: dict[str, Any],
    pos: int,
    foe: dict[str, Any],
    field: dict[str, Any],
    *,
    foe_block_prios: tuple[int, int] = (0, 0),
    action_chances: tuple[float, float] = (1.0, 1.0),
) -> tuple[float, float, float]:
    hit_0 = first.get("hits", {}).get(pos)
    hit_1 = second.get("hits", {}).get(pos)
    if hit_0 is None and hit_1 is None:
        return 0.0, 0.0, 0.0
    hp = hp_percent(foe)
    hp = 100.0 if hp is None else hp
    speed = _field_speed(foe, field, mine=False)
    trick_room = field["trick_room"]

    def before_foe(candidate: dict[str, Any], partner: dict[str, Any], foe_prio: int) -> float:
        priority = candidate.get("priority", 0)
        if priority != foe_prio:
            return float(priority > foe_prio)
        our_speed = candidate.get("speed", 0)
        if partner.get("move") == "tailwind" and not field["my_tailwind"]:
            if partner["priority"] > 0 or _earlier(partner["speed"], speed, trick_room):
                our_speed *= 2
        return 0.5 if our_speed == speed else float(_earlier(our_speed, speed, trick_room))

    fast_0 = before_foe(first, second, foe_block_prios[0])
    fast_1 = before_foe(second, first, foe_block_prios[1])
    value = ko = early_ko = 0.0
    def outcomes(
        hit: tuple[float, float, float] | None, chance: float, partner: dict[str, Any],
    ) -> list[tuple[float, float]]:
        if hit is not None:
            hit = (hit[0], hit[1], hit[2] * chance)
        return _hit_outcomes(hit, helping_hand=partner.get("move") == "helpinghand")

    # Model mid-turn Stamina (+Def after earlier hit) and Multiscale/Shadow Shield break on double-targets.
    def_ab = normalize_id(foe.get("ability"))
    def_stage = extract_boosts(foe).get("def", 0)
    second_hit_scale_if_0_first = 1.0
    second_hit_scale_if_1_first = 1.0
    if hit_0 is not None and hit_1 is not None:
        if def_ab == "stamina":
            ignores_def = ALWAYS_CRIT_MOVES | {"sacredsword", "darkestlariat"}
            if str(second.get("category") or "").startswith("phys") and second.get("move") not in ignores_def:
                h0 = max(1, int(first.get("hit_count", 1)))
                second_hit_scale_if_0_first = stage_multiplier(def_stage) / stage_multiplier(min(6, def_stage + h0))
            if str(first.get("category") or "").startswith("phys") and first.get("move") not in ignores_def:
                h1 = max(1, int(second.get("hit_count", 1)))
                second_hit_scale_if_1_first = stage_multiplier(def_stage) / stage_multiplier(min(6, def_stage + h1))
        elif def_ab in ("multiscale", "shadowshield") and hp >= 99.9:
            second_hit_scale_if_0_first = 2.0
            second_hit_scale_if_1_first = 2.0

    p0_first = _acts_before(first, second.get("priority", 0), second.get("speed", 0), trick_room) if (hit_0 and hit_1) else 1.0
    berry_heal, berry_trigger = _HEAL_BERRIES.get(normalize_id(foe.get("item")), (0.0, 0.0))

    for damage_0, p0 in outcomes(hit_0, action_chances[0], second):
        for damage_1, p1 in outcomes(hit_1, action_chances[1], first):
            chance = p0 * p1
            if damage_0 > 0.0 and damage_1 > 0.0 and (
                second_hit_scale_if_0_first != 1.0 or second_hit_scale_if_1_first != 1.0
            ):
                eff_total = (
                    p0_first * (damage_0 + damage_1 * second_hit_scale_if_0_first)
                    + (1.0 - p0_first) * (damage_1 + damage_0 * second_hit_scale_if_1_first)
                )
            else:
                eff_total = damage_0 + damage_1
            # A berry that triggers after the first hit heals before the second one lands.
            heal = 0.0
            if berry_heal and damage_0 > 0.0 and damage_1 > 0.0:
                def triggers(first_damage: float) -> float:
                    return float(first_damage < hp and hp - first_damage <= berry_trigger)
                heal = berry_heal * (p0_first * triggers(damage_0) + (1.0 - p0_first) * triggers(damage_1))
            value += chance * min(hp, max(0.0, eff_total - heal))
            if eff_total >= hp + heal:
                ko += chance
                early_ko += chance * max(
                    fast_0 if damage_0 >= hp else 0.0,
                    fast_1 if damage_1 >= hp else 0.0,
                    min(fast_0, fast_1),
                )
    return value + 52.0 * ko + 22.0 * early_ko, ko, early_ko


def _score_exchange(
    first: dict[str, Any],
    second: dict[str, Any],
    slot_mons: list[dict[str, Any] | None],
    opp_actives: list[dict[str, Any]],
    field: dict[str, Any],
    foe_speeds: dict[int, int],
    incoming: dict[tuple[int, str, int], _IncomingThreat],
    *,
    replacement: bool,
) -> tuple[float, dict[int, float], list[str]]:
    """Estimate actions that resolve and damage retained after retaliation."""
    adjustment = 0.0
    notes: list[str] = []
    trick_room = field["trick_room"]
    doubles = sum(mon is not None for mon in slot_mons) > 1
    # Count damage only when the user can act. Then value the remaining
    # retaliation, including attacks into a voluntary switch or Protect.
    pair = (first, second)
    ordered_pair = tuple(
        dict(cand, speed=cand.get("speed", 0) * 2)
        if partner.get("move") == "tailwind" and not field["my_tailwind"]
        and partner.get("priority", 0) > cand.get("priority", 0) else cand
        for cand, partner in ((first, second), (second, first))
    )
    chances = [1.0, 1.0]
    power_factors = [1.0, 1.0]
    for i, cand in enumerate(ordered_pair):
        if slot_mons[i] is not None and cand["payload"]["type"] == "move":
            chances[i] *= _status_act_chance(slot_mons[i])

    def earlier_hits(pos: int, priority: int, speed: int, chance: list[float]) -> float:
        damage = 0.0
        for index, cand in enumerate(ordered_pair):
            hit = cand.get("hits", {}).get(pos)
            if hit:
                low, high, accuracy = hit
                damage += ((low + high) / 2.0) * accuracy * chance[index] * _acts_before(
                    cand, priority, speed, trick_room
                )
        return damage

    def interrupts(pos: int, priority: int, speed: int, chance: list[float]) -> float:
        return max((
            chance[index] * _acts_before(cand, priority, speed, trick_room)
            for index, cand in enumerate(ordered_pair) if cand.get("flinch_target") == pos
        ), default=0.0)

    def guarded(priority: int, speed: int, spread: bool, chance: list[float]) -> float:
        return max((
            chance[index] * _acts_before(cand, priority, speed, trick_room)
            for index, cand in enumerate(ordered_pair)
            if (spread and cand.get("move") == "wideguard")
            or (priority > 0 and cand.get("move") == "quickguard")
        ), default=0.0)

    def reduced_damage(
        foe: dict[str, Any], pos: int, move: str, priority: int, speed: int,
        damage: float, chip: float, foe_hp: float, chance: list[float],
    ) -> float:
        if move in _HP_POWER_MOVES:
            damage *= max(0.0, 1.0 - chip / max(1.0, foe_hp))
        item = normalize_id(foe.get("item"))
        move_type, category, _, _ = move_profile(move)
        item_boost = 1.0
        if item == "lifeorb":
            item_boost = 1.3
        elif ((item == "choiceband" and category == "physical") or
              (item == "choicespecs" and category == "special")):
            item_boost = 1.5
        elif item and not item.endswith("mask") and TYPE_BOOST_ITEMS.get(item) == move_type:
            item_boost = 1.2
        if item_boost > 1.0:
            knock_off = max((
                chance[index] * hit[2] * _acts_before(cand, priority, speed, trick_room)
                for index, cand in enumerate(ordered_pair)
                if cand.get("move") == "knockoff" and (hit := cand["hits"].get(pos))
            ), default=0.0)
            damage *= 1.0 - knock_off * (1.0 - 1.0 / item_boost)
        return damage

    if not replacement:
        for i, cand in enumerate(ordered_pair):
            mon = slot_mons[i]
            if mon is None or cand["payload"]["type"] != "move" or cand.get("protect_chance"):
                continue
            hps = hp_percent(mon)
            hps = 100.0 if hps is None else hps
            species = normalize_id(mon.get("species"))
            fast_damage = []
            for idx, foe in enumerate(opp_actives, 1):
                pos = foe.get("_board_position", idx)
                speed = foe_speeds[pos]
                attacks, _, flinch = incoming[i, species, pos]
                foe_act = _status_act_chance(foe)
                if flinch:
                    before = 1.0 - _acts_before(cand, 3, speed, trick_room)
                    stopped = interrupts(pos, 3, speed, [1.0, 1.0])
                    chances[i] *= 1.0 - 0.65 * foe_act * before * (1.0 - stopped)
                foe_hp = hp_percent(foe)
                foe_hp = 100.0 if foe_hp is None else foe_hp
                best = (0.0, 0.0)
                for move, priority, spread, damage, accuracy, _ in attacks:
                    before = 1.0 - _acts_before(cand, priority, speed, trick_room)
                    if not before:
                        continue
                    chip = earlier_hits(pos, priority, speed, [1.0, 1.0])
                    damage = reduced_damage(foe, pos, move, priority, speed, damage, chip, foe_hp, [1.0, 1.0])
                    chance = before * accuracy * foe_act * (1.0 - interrupts(pos, priority, speed, [1.0, 1.0]))
                    chance *= 1.0 - guarded(priority, speed, spread, [1.0, 1.0])
                    # Smooth around damage rolls and ties instead of assuming a guaranteed stop.
                    chance *= min(1.0, max(0.0, (foe_hp * 1.08 - chip) / max(1.0, foe_hp * 0.16)))
                    if not spread and doubles:
                        chance *= 0.88
                    if damage * chance > best[0] * best[1]:
                        best = (damage, chance)
                fast_damage.append(best)
            for damage, chance in fast_damage:
                ko_risk = min(1.0, max(0.0, (damage / max(1.0, hps) - 0.90) / 0.20))
                chances[i] *= 1.0 - chance * ko_risk
            if cand.get("move") in _HP_POWER_MOVES:
                power_factors[i] = max(0.05, 1.0 - sum(
                    min(hps, damage) * chance for damage, chance in fast_damage
                ) / max(1.0, hps))
            if len(fast_damage) == 2 and all(damage < hps for damage, _ in fast_damage):
                if sum(damage for damage, _ in fast_damage) >= hps:
                    chances[i] *= 1.0 - 0.7 * fast_damage[0][1] * fast_damage[1][1]
            if chances[i] < 0.95:
                adjustment -= max(0.0, cand["score"]) * (1.0 - chances[i])
                notes.append(f"s{i}:ACT~{chances[i]:.0%}")
            if any(damage * 1.10 >= hps and chance > 0.25 for damage, chance in fast_damage):
                notes.append(f"s{i}:RISKS-KO-FIRST!")

    pair = tuple(
        dict(cand, hits={pos: (low * power_factors[i], high * power_factors[i], accuracy)
                        for pos, (low, high, accuracy) in cand.get("hits", {}).items()})
        if power_factors[i] < 1.0 else cand
        for i, cand in enumerate(pair)
    )
    ordered_pair = tuple(
        dict(ordered, hits=pair[i].get("hits", {})) for i, ordered in enumerate(ordered_pair)
    )
    all_kos_by_pos: dict[int, float] = {}
    value_by_pos: dict[int, float] = {}
    for idx, foe in enumerate(opp_actives, 1):
        pos = foe.get("_board_position", idx)
        blocking_priority = tuple(
            incoming.get((i, normalize_id((mon or {}).get("species")), pos), ([], 0, False))[1]
            for i, mon in enumerate(slot_mons)
        )
        value, ko, early = _joint_hit_value(
            *pair, pos, foe, field, foe_block_prios=blocking_priority,
            action_chances=(chances[0], chances[1]),
        )
        adjustment += value
        all_kos_by_pos[pos] = ko
        value_by_pos[pos] = value
        if ko >= 0.25:
            notes.append(f"KO[{pos}]~{ko:.0%} (before foe ~{early:.0%})")

    # Focus fire into Protect wastes both attacks. When both slots hit the same foe that is likely to
    # Protect this turn, keep part of that line's value in doubt. Kept modest: focusing for a KO is often right.
    for idx, foe in enumerate(opp_actives, 1):
        pos = foe.get("_board_position", idx)
        protect_prob = float(foe.get("_protect_prob", 0.0) or 0.0)
        if protect_prob <= 0.0 or not all(cand.get("hits", {}).get(pos) for cand in pair):
            continue
        if any(cand.get("move") == "fakeout" for cand in pair) and foe.get("_fresh_on_field"):
            protect_prob = max(protect_prob, 0.45)  # Protect is the standard answer to Fake Out on a fresh lead
        penalty = 0.6 * protect_prob * max(0.0, value_by_pos.get(pos, 0.0))
        if penalty > 0.5:
            adjustment -= penalty
            notes.append(f"FOCUS-INTO-PROTECT?[{pos}]~{protect_prob:.0%}")

    # Stamina raises Defense +1 for every damaging hit, permanently. Each non-KO hit makes the holder's
    # future Body Press stronger and our later physical attacks weaker, so charge for the boosts handed over.
    for idx, foe in enumerate(opp_actives, 1):
        pos = foe.get("_board_position", idx)
        if normalize_id(foe.get("ability")) != "stamina":
            continue
        room = 6 - extract_boosts(foe).get("def", 0)
        if room <= 0:
            continue
        not_ko = 1.0 - all_kos_by_pos.get(pos, 0.0)
        has_body_press = "bodypress" in {normalize_id(m) for m in _card_move_names(foe)}
        for i, cand in enumerate(pair):
            hit = cand.get("hits", {}).get(pos)
            if not hit or hit[1] <= 0:
                continue
            low, high, accuracy = hit
            boosts = min(room, max(1, int(cand.get("hit_count", 1) or 1)))
            per_boost = 10.0 + (8.0 if (low + high) / 2.0 < 25.0 else 0.0)  # weak hits: boost for little damage
            if has_body_press:
                per_boost *= 1.5
            penalty = per_boost * boosts * accuracy * chances[i] * not_ko
            if penalty > 0.5:
                adjustment -= penalty
                notes.append(f"s{i}:FEEDS-STAMINA(+{boosts}Def)")

    if not replacement:
        for i, cand in enumerate(pair):
            mon = cand.get("switch_in") or slot_mons[i]
            if mon is None:
                continue
            hp = hp_percent(mon)
            hp = 100.0 if hp is None else hp
            species = normalize_id(mon.get("species"))
            threats = []
            for idx, foe in enumerate(opp_actives, 1):
                pos = foe.get("_board_position", idx)
                speed = foe_speeds[pos]
                attacks, _, _ = incoming[i, species, pos]
                foe_act = _status_act_chance(foe)
                foe_hp = hp_percent(foe)
                foe_hp = 100.0 if foe_hp is None else foe_hp
                worst = 0.0
                prot_chance = 0.0 if cand.get("solo_stall_no_value") else cand.get("protect_chance", 0.0)
                for move, priority, spread, damage, accuracy, bypasses_protect in attacks:
                    chip = earlier_hits(pos, priority, speed, chances)
                    damage = reduced_damage(foe, pos, move, priority, speed, damage, chip, foe_hp, chances)
                    if not spread and doubles:
                        accuracy *= 0.72
                    stopped = max(
                        interrupts(pos, priority, speed, chances),
                        guarded(priority, speed, spread, chances),
                        min(1.0, max(0.0, (chip - 0.92 * foe_hp) / max(1.0, 0.16 * foe_hp))),
                    )
                    # Recoil happens before a later opponent attack and can put the user in KO range.
                    hp_after_recoil = max(1.0, hp - cand.get("recoil", 0.0) * chances[i])
                    ko_value = 46.0 * min(1.0, max(0.0, (damage / hp_after_recoil - 0.90) / 0.20))
                    prot_mult = 1.0 if bypasses_protect else (1.0 - prot_chance)
                    worst = max(worst, (min(hp, damage) + ko_value) * accuracy * foe_act * (1.0 - stopped) * prot_mult)
                threats.append(worst)
            pressure = sum(threats)
            adjustment -= 0.80 * pressure + cand.get("protect_survival", 0.0)
            if pressure >= 65.0:
                notes.append(f"s{i}:INCOMING HIGH")

    return adjustment, all_kos_by_pos, notes


def rank_joint_doubles_lines(
    template: dict[str, Any],
    state: GameState,
    *,
    memory: PokemonBattleMemory | None = None,
    last_protected: tuple[bool, bool] = (False, False),
) -> list[tuple[float, dict[str, Any], dict[str, Any], str]]:
    """Rank server-offered pairs using capped damage, KO timing, survival-before-acting, and support value."""
    slots = sorted(template["slots"], key=lambda s: s.get("slot", 0))
    my_actives, my_bench, opp_actives, field = _extract_battle_sides(state, memory, template=template)
    if memory is not None:
        memory.update_battle_turn(state, my_actives, opp_actives)
    candidates = [
        _enumerate_slot_candidates(i, slots, my_actives, my_bench, opp_actives, field, memory, last_protected[i])
        for i in (0, 1)
    ]
    for foe in opp_actives:
        species = foe.get("species")
        moves = {normalize_id(m) for m in _card_move_names(foe)}
        fresh = bool(memory.entered_this_turn(species, is_mine=False)) if memory else field.get("turn") in (None, 1)
        foe["_fresh_on_field"] = fresh
        if not moves & _PERSONAL_PROTECT or _status_act_chance(foe) < 0.5:
            foe["_protect_prob"] = 0.0
        elif memory is not None and memory.opp_protect_count(species) > 0:
            foe["_protect_prob"] = 0.1  # just protected: a repeat only works 1/3 of the time
        else:
            foe["_protect_prob"] = 0.3 if fresh else 0.2

    slot_mons: list[dict[str, Any] | None] = []
    for i in (0, 1):
        sp = str((slots[i].get("active") or {}).get("species") or "")
        mon = _find_mon_info(sp, my_actives)
        slot_mons.append(mon)

    foe_speeds = {
        foe.get("_board_position", idx): _field_speed(foe, field, mine=False)
        for idx, foe in enumerate(opp_actives, 1)
    }
    our_abilities = [str(mon.get("ability") or "") for mon in my_actives]
    # Cache by opponent position and recipient, including legal switch-ins.
    incoming: dict[tuple[int, str, int], _IncomingThreat] = {}
    for i, options in enumerate(candidates):
        recipients = {normalize_id(mon.get("species")): mon for mon in (
            [slot_mons[i]] + [option.get("switch_in") for option in options]
        ) if mon}
        for species, mon in recipients.items():
            abilities = our_abilities.copy()
            active = slot_mons[i]
            if active and species != normalize_id(active.get("species")):
                old_ability = str(active.get("ability") or "")
                abilities.remove(old_ability)
                abilities.append(str(mon.get("ability") or ""))
            for idx, foe in enumerate(opp_actives, 1):
                pos = foe.get("_board_position", idx)
                attacks = _incoming_attacks(
                    foe, mon, field, abilities + [str(f.get("ability") or "") for f in opp_actives],
                    abilities, max(1, len(my_actives)), memory,
                )
                priority, _, flinch = _opp_priority_threat_against(foe, mon, field, memory, my_actives, opp_actives)
                incoming[i, species, pos] = attacks, priority, flinch

    all_pass_only = all(all(opt.get("type") == "pass" for opt in slot["options"]) for slot in slots)
    replacement = any(slot.get("force_switch") for slot in slots)
    ranked: list[tuple[float, dict[str, Any], dict[str, Any], str]] = []
    for first in candidates[0]:
        for second in candidates[1]:
            a, b = first["payload"], second["payload"]
            if a["type"] == b["type"] == "switch" and normalize_id(a["species"]) == normalize_id(b["species"]):
                continue
            if a["type"] == b["type"] == "pass" and not all_pass_only:
                continue
            total = first["score"] + second["score"]
            notes: list[str] = []

            # Ally-hitting spread move check (e.g. Earthquake, Surf, Discharge)
            for index, (user, partner) in enumerate(((first, second), (second, first))):
                spread = user.get("ally_damage")
                if spread is not None:
                    ally = partner.get("switch_in")
                    if ally is None:
                        active = slots[1 - index].get("active") or {}
                        ally = _find_mon_info(active.get("species"), my_actives) or active
                    if not _is_empty_species(ally.get("species")):
                        low, high, _ = spread(ally)
                        hp = hp_percent(ally)
                        hp = 100.0 if hp is None else hp
                        dmg_val = min(hp, (low + high) / 2.0) * (1.0 - partner.get("protect_chance", 0.0))
                        if dmg_val:
                            total -= 1.5 * dmg_val + 28.0 * (dmg_val >= hp)
                            notes.append(f"ALLY~{dmg_val:.0f}%")

            exchange_score, all_kos_by_pos, exchange_notes = _score_exchange(
                first, second, slot_mons, opp_actives, field, foe_speeds, incoming,
                replacement=replacement,
            )
            total += exchange_score
            notes.extend(exchange_notes)

            # Battle-ending turn check: waive self-stat-drop penalties if this turn finishes the last foes,
            # and penalize pointless setup/screens when we already win this turn.
            finishes_all_active = bool(opp_actives) and all(
                all_kos_by_pos.get(f.get("_board_position", i), 0.0) >= 0.99 for i, f in enumerate(opp_actives, 1)
            )
            no_opp_back = memory is not None and memory.opp_alive_count() <= len(opp_actives)
            battle_ending_turn = finishes_all_active and no_opp_back
            if battle_ending_turn:
                for cand in (first, second):
                    if cand.get("move") in (SCREEN_MOVES | _SPEED_SETUP | SETUP_MOVES):
                        total -= 18.0
            else:
                for cand in (first, second):
                    total -= cand.get("self_drop_pen", 0.0)

            # Joint anti-redundancy penalties
            if first.get("move") in _SPEED_SETUP and second.get("move") in _SPEED_SETUP:
                total -= 125.0
            if first.get("protect_chance") and second.get("protect_chance"):
                total -= 18.0 if (field["opp_tailwind"] or field["trick_room"]) else 48.0
            if first.get("voluntary_switch") and second.get("voluntary_switch"):
                total -= 24.0
            if first.get("flinch_target") is not None and first.get("flinch_target") == second.get("flinch_target"):
                total -= 34.0
            if first.get("status_target") is not None and first.get("status_target") == second.get("status_target"):
                total -= 38.0
            if first.get("move") == second.get("move") and first.get("move") in (
                SCREEN_MOVES | REDIRECTION_MOVES | {"wideguard", "quickguard"}
            ):
                total -= 45.0
            if (first.get("move") == "helpinghand" and not second.get("hits")) or (
                second.get("move") == "helpinghand" and not first.get("hits")
            ):
                total -= 70.0
            note = f" [{', '.join(notes)}]" if notes else ""
            ranked.append((total, a, b, f"s0={first['label']} + s1={second['label']}{note}"))
    return sorted(ranked, key=lambda line: -line[0])


def build_doubles_prompt(
    template: dict[str, Any],
    state: GameState,
    memory: PokemonBattleMemory | None = None,
    *,
    ranked: list[tuple[float, dict[str, Any], dict[str, Any], str]] | None = None,
) -> str:
    """Build a compact high-signal doubles turn prompt with Scoreboard, Speed Order, Boosts, KO %, Threats, and Top-5 Lines."""
    slots = sorted(template["slots"], key=lambda s: s.get("slot", 0))
    my_actives, my_bench, opp_actives, field_info = _extract_battle_sides(state, memory, template=template)
    if memory is not None and ranked is None:
        memory.update_battle_turn(state, my_actives, opp_actives)

    w = field_info.get("weather", "")
    terr = field_info.get("terrain", "")
    my_conds = field_info.get("my_conds") or []
    opp_conds = field_info.get("opp_conds") or []
    opp_abs = [str(m.get("ability") or "") for m in opp_actives]
    all_abs = opp_abs + [str(m.get("ability") or "") for m in my_actives]

    def _fmt_mon(m: dict[str, Any], *, show_ots: bool = False) -> str:
        sp = str(m.get("species") or m.get("name") or "?")
        ts = _format_types(_mon_types(m, sp))
        hp = hp_percent(m)
        hp_s = f"{hp:.0f}%" if hp is not None else "?%"
        status = m.get("status")
        st_s = f" {str(status).upper()}" if status and str(status).lower() not in ("none", "ok", "") else ""
        boost_s = _format_boosts_tag(m)
        ab = str(m.get("ability") or "")
        it = str(m.get("item") or "")
        if normalize_id(it) in ("unknownitem", "unknown", "none"):
            it = ""
        extra = ""
        if show_ots:
            parts = [x for x in (ab, it) if x]
            mvs = _card_move_names(m)
            if mvs:
                parts.append("moves:" + "/".join(mvs))
            if memory is not None:
                locked_mv = memory.opp_locked_move(sp)
                prev_mv = memory.opp_previous_move(sp)
                if locked_mv:
                    parts.append(f"LOCKED:{locked_mv}")
                elif prev_mv:
                    parts.append(f"last:{prev_mv}")
            if parts:
                extra = " {" + "; ".join(parts) + "}"
        return f"{sp}({ts}, {hp_s}{st_s}{boost_s}){extra}"

    opp_line = ", ".join(f"[{m.get('_board_position', i + 1)}] {_fmt_mon(m, show_ots=True)}" for i, m in enumerate(opp_actives)) or "see target labels"
    bench_line = ", ".join(_fmt_mon(m) for m in my_bench if not m.get("fainted")) or "none"

    lines = [
        f"PHASE: VGC Doubles Turn | FIELD: {_format_field_summary(field_info)}",
    ]
    if memory is not None and (memory.my_brought or memory.seen_opp_species):
        opp_unrev = memory.opp_unrevealed_count()
        fainted_s = f"; opp fainted: {','.join(sorted(memory.fainted_opp_species))}" if memory.fainted_opp_species else ""
        lines.append(
            f"SCOREBOARD: YOU {memory.my_alive_count()}/4 alive | OPP {memory.opp_alive_count()}/4 alive ({opp_unrev} unrevealed in back{fainted_s})"
        )
    lines.extend([
        f"SPEED ORDER: {_build_speed_order_strip(my_actives, opp_actives, field_info)} (within same priority bracket)",
        f"OPPONENTS: {opp_line}",
        f"YOUR BENCH: {bench_line}",
    ])
    obs = _obs_dict(state)
    protocol = obs.get("protocol_log") or obs.get("protocol_log_tail")
    if isinstance(protocol, str):
        protocol = protocol.splitlines()
    if isinstance(protocol, list):
        events = [
            line[:180] for line in protocol[-48:]
            if isinstance(line, str) and line.startswith((
                "|move|", "|switch|", "|faint|", "|-damage|", "|-heal|", "|-fail|", "|-miss|", "|-weather|", "|-enditem|",
            ))
        ]
        if events:
            lines.append("RECENT BATTLE EVENTS (server protocol): " + " / ".join(events[-12:]))
    if len(my_actives) == 1 and not any(not m.get("fainted") for m in my_bench):
        lines.append("LAST POKEMON: compare immediate KO chances, priority, and incoming damage before using setup.")
    if memory is not None and memory.win_condition:
        lines.append(f"SAVED WIN CONDITION: {memory.win_condition} Reassess it after reveals and KOs.")
    if memory is not None:
        unseen = memory.unseen_opp_bench_candidates()
        if unseen:
            lines.append(f"OPP UNSEEN BENCH CANDIDATES ({memory.opp_unrevealed_count()} of these): {', '.join(unseen)}")
    threat_s = _threat_matrix_summary(my_actives, opp_actives, field_info, memory=memory)
    if threat_s:
        lines.append(f"INCOMING THREATS: {threat_s}")
    if any(_HP_POWER_MOVES.intersection(normalize_id(m) for m in _card_move_names(foe)) for foe in opp_actives):
        lines.append("HP-POWERED SPREAD THREAT: damage before Eruption, Water Spout, or Dragon Energy reduces its power immediately. Check whether the foe can pivot to a fixed-power move.")
    clock = obs.get("clock")
    if isinstance(clock, dict):
        banks = [clock.get(key) for key in ("bank_seconds_left", "timer_bank_seconds")]
        if any(isinstance(value, (float, int)) and not isinstance(value, bool) and value <= 45 for value in banks):
            lines.append("LOW PERSONAL TIME BANK: keep decisions fast. An empty personal bank can forfeit the battle.")

    lines.append(
        "TARGET RULES: Pick option index + exact target int (use 0 when 0=FIELD/NONE is listed; use null ONLY when target=null is shown). "
        "OPPONENT=foe, ALLY=your partner (NEVER hit or status-sabotage your own ally!), SELF=user. "
        "No duplicate switches. Pass both slots only if both offer only pass."
    )

    for num, slot in enumerate(slots):
        active = slot.get("active") if isinstance(slot.get("active"), dict) else {}
        sp = str(active.get("species") or f"Slot{num}")
        active_info = _find_mon_info(sp, my_actives) or (memory.enrich_mon(active, sp, is_opponent=False) if memory else active)
        atk_types = _mon_types(active_info, sp)
        hp = hp_percent(active_info)
        hp_s = f", {hp:.0f}%" if hp is not None else ""
        status = active_info.get("status")
        st_s = f" {str(status).upper()}" if status and str(status).lower() not in ("none", "ok", "") else ""
        boost_s = _format_boosts_tag(active_info)
        ab_own = str(active_info.get("ability") or "")
        it_own = str(active_info.get("item") or "")
        it_disp = (
            f"{it_own}(INACTIVE)"
            if normalize_id(it_own) == "focussash" and hp is not None and hp < 99.9
            else it_own
        )
        gear_s = f" {{{'/'.join(x for x in (ab_own, it_disp) if x)}}}" if (ab_own or it_disp) else ""
        forced = " [FORCED SWITCH]" if slot.get("force_switch") else ""
        fakeout_ok = memory.entered_this_turn(sp, is_mine=True) if memory is not None else True
        prot_s = memory.protect_streak(sp) if memory is not None else 0
        slot_move_ids = {normalize_id(o.get("move_id")) for o in slot["options"] if o.get("type") == "move"}
        state_flags: list[str] = []
        if not fakeout_ok and (slot_move_ids & {"fakeout", "firstimpression"}):
            state_flags.append("NOT-TURN-1:FakeOut-FAILS")
        if prot_s >= 1:
            state_flags.append(f"ProtStreak:{prot_s}({33 if prot_s == 1 else 11}%)")
        flag_str = f" [{' | '.join(state_flags)}]" if state_flags else ""

        other_active = slots[1 - num].get("active") if isinstance(slots[1 - num].get("active"), dict) else {}
        ally_sp = str(other_active.get("species") or "")
        ally_info = _find_mon_info(ally_sp, my_actives) or (memory.enrich_mon(other_active, ally_sp, is_opponent=False) if memory else other_active)
        ally_types = _mon_types(ally_info, ally_sp)

        lines.append(f"\nSLOT_{num}: {sp} ({_format_types(atk_types)}{hp_s}{st_s}{boost_s}){gear_s}{forced}{flag_str}")

        for idx, opt in enumerate(slot["options"]):
            otype = opt.get("type")
            if otype == "pass":
                lines.append(f"  {idx}: PASS")
            elif otype == "switch":
                sw_sp = str(opt.get("species") or "?")
                sw_info = _find_mon_info(sw_sp, my_bench) or (memory.enrich_mon(opt, sw_sp, is_opponent=False) if memory else opt)
                sw_types = _mon_types(sw_info, sw_sp)
                sw_hp = hp_percent(sw_info)
                sw_hp_s = f", {sw_hp:.0f}%" if sw_hp is not None else ""
                sw_st = sw_info.get("status")
                sw_st_s = f" {str(sw_st).upper()}" if sw_st and str(sw_st).lower() not in ("none", "ok", "") else ""
                mu_s = ""
                if opp_actives and sw_types:
                    sc = sum(_card_matchup(sw_info, om) for om in opp_actives) / len(opp_actives)
                    mu_s = f" mu:{sc:+.1f}"
                ab_s = f" [{sw_info['ability']}]" if sw_info.get("ability") else ""
                lines.append(f"  {idx}: SWITCH -> {sw_sp} ({_format_types(sw_types)}{sw_hp_s}{sw_st_s}{mu_s}){ab_s}")
            elif otype == "move":
                mid = str(opt.get("move_id") or "?")
                nid = normalize_id(mid)
                mtype, cat, bp, accuracy = move_profile(opt)
                stab = " STAB" if mtype and mtype in atk_types else ""
                tags = _move_tags(mid)
                if nid in {"fakeout", "firstimpression"} and not fakeout_ok:
                    tags.append("WILL-FAIL!")
                if nid == "tailwind" and field_info["my_tailwind"]:
                    tags.append("ALREADY-ACTIVE:WILL-FAIL!")
                if nid in SCREEN_MOVES and nid in my_conds:
                    tags.append("ALREADY-ACTIVE:WILL-FAIL!")
                if nid == "auroraveil" and "snow" not in normalize_id(w) and "hail" not in normalize_id(w):
                    tags.append("NO-SNOW:WILL-FAIL!")
                if nid == "trickroom" and field_info["trick_room"]:
                    tags.append("TR-ACTIVE:WILL-TURN-OFF!")
                if nid in _PERSONAL_PROTECT and prot_s >= 1:
                    tags.append(f"STREAK={prot_s}:FAILS-{67 if prot_s == 1 else 89}%!")
                prio = move_priority(
                    nid, attacker_ability=str(active_info.get("ability") or ""),
                    category=cat, terrain=terr, attacker=active_info, attacker_types=atk_types,
                )
                prio_s = f" P{prio:+d}" if prio != 0 else ""
                is_spread = nid in SPREAD_MOVES and (
                    nid != "expandingforce" or ("psychic" in normalize_id(terr) and is_grounded(active_info, atk_types))
                )
                if nid in {"hurricane", "thunder", "bleakwindstorm", "wildboltstorm", "sandsearstorm"} and ("rain" in normalize_id(w) or "drizzle" in normalize_id(w)):
                    accuracy = 1.0
                if nid == "electroshot" and "rain" not in normalize_id(w) and normalize_id(active_info.get("item")) != "powerherb":
                    tags.append("CHARGES-FIRST")
                tag_s = (" [" + ",".join(tags) + "]") if tags else ""
                spread_reduction = is_spread and len(opp_actives) + bool(ally_sp and nid in ALL_ADJACENT_SPREAD) > 1
                acc_s = f" {accuracy:.0%} acc" if accuracy < 0.999 else ""
                bp_s = multi_hit_bp_label(nid, bp, normalize_id(it_own))
                header = f"MOVE {mid} ({mtype.capitalize() or '?'} {cat[:4]} {bp_s}{stab}{prio_s}{acc_s}){tag_s}"

                t_opts = _resolve_target_options(opt, num, slots, opp_actives)
                spread_targets = not t_opts or all(t["side"] == "none" for t in t_opts)
                if not t_opts or (is_spread and spread_targets):
                    target_label = "targets: 0=FIELD/NONE" if t_opts else "target=null"
                    if bp and opp_actives:
                        effs = []
                        for om in opp_actives:
                            osp = str(om.get("species") or "foe")
                            lo_d, hi_d, dtag = estimate_damage_pct(
                                move_id=mid, base_power=bp, move_type=mtype, category=cat,
                                attacker=active_info, attacker_types=atk_types,
                                defender=om, defender_types=_mon_types(om, osp),
                                is_spread=spread_reduction, weather=w, terrain=terr,
                                opposing_abilities=opp_abs, all_field_abilities=all_abs,
                                defender_side_conditions=opp_conds,
                                defender_active_count=max(1, len(opp_actives)),
                            )
                            warn_tags: list[str] = []
                            if hi_d > 0:
                                o_hp = hp_percent(om)
                                _, _, warn_tags = _hit_punish_info(
                                    nid, mtype, cat, active_info, om,
                                    hi_d, (lo_d + hi_d) / 2.0,
                                    100.0 if o_hp is None else o_hp, accuracy,
                                )
                            warn_s = ("," + ",".join(warn_tags)) if warn_tags else ""
                            effs.append(f"{osp}:{dtag}{warn_s}")
                        ally_warn = ""
                        if nid in ALL_ADJACENT_SPREAD and not _is_empty_species(ally_sp):
                            _, _, atag = estimate_damage_pct(
                                move_id=mid, base_power=bp, move_type=mtype, category=cat,
                                attacker=active_info, attacker_types=atk_types,
                                defender=ally_info, defender_types=ally_types,
                                is_spread=spread_reduction, weather=w, terrain=terr,
                                opposing_abilities=(), all_field_abilities=all_abs, opposing_target=False,
                                defender_side_conditions=my_conds,
                                defender_active_count=max(1, len(my_actives)),
                            )
                            ally_warn = f" | ALLY {ally_sp}: {atag}"
                        lines.append(f"  {idx}: {header} {target_label} (vs {', '.join(effs)}{ally_warn})")
                    else:
                        lines.append(f"  {idx}: {header} {target_label}")
                else:
                    t_parts = []
                    for t in t_opts:
                        tid = t["target"]
                        side = t["side"]
                        tsp = str(t.get("species") or "")
                        if side == "opponent":
                            if t.get("empty"):
                                t_parts.append(f"{tid}=EMPTY-SLOT (DO NOT TARGET)")
                                continue
                            opp_info = _find_mon_info(tsp, opp_actives)
                            def_types = _mon_types(opp_info, tsp)
                            if bp and mtype:
                                eff_type = ate_converted_type(mid, mtype, active_info) or mtype
                                mult = 2.0 * type_effectiveness(eff_type, set(def_types) - {"water"}) if (nid == "freezedry" and "water" in def_types) else type_effectiveness(eff_type, def_types)
                                lo_d, hi_d, dtag = estimate_damage_pct(
                                    move_id=mid, base_power=bp, move_type=mtype, category=cat,
                                    attacker=active_info, attacker_types=atk_types,
                                    defender=opp_info, defender_types=def_types,
                                    is_spread=spread_reduction, weather=w, terrain=terr,
                                    opposing_abilities=opp_abs, all_field_abilities=all_abs,
                                    defender_side_conditions=opp_conds,
                                    defender_active_count=max(1, len(opp_actives)),
                                )
                                warn_tags: list[str] = []
                                if opp_info is not None and hi_d > 0:
                                    o_hp = hp_percent(opp_info)
                                    _, _, warn_tags = _hit_punish_info(
                                        nid, mtype, cat, active_info, opp_info,
                                        hi_d, (lo_d + hi_d) / 2.0,
                                        100.0 if o_hp is None else o_hp, accuracy,
                                    )
                                warn_s = ("," + ",".join(warn_tags)) if warn_tags else ""
                                t_parts.append(f"{tid}=OPPONENT {tsp}({effectiveness_tag(mult)},{dtag}{warn_s})")
                            else:
                                imm = check_move_immunity(
                                    mid, mtype, cat, active_info, opp_info, def_types,
                                    terrain=terr, opposing_abilities=opp_abs,
                                    attacker_types=atk_types,
                                )
                                extra_notes: list[str] = []
                                if imm:
                                    extra_notes.append(imm)
                                elif nid == "encore" and memory is not None:
                                    pm = memory.opp_previous_move(tsp)
                                    extra_notes.append(f"locks:{pm}" if pm else "NO-PRIOR-MOVE:WILL-FAIL!")
                                elif nid == "taunt" and opp_info:
                                    oit = normalize_id(opp_info.get("item"))
                                    if oit == "assaultvest":
                                        extra_notes.append("FOE-ASSAULT-VEST:USELESS")
                                    elif oit == "mentalherb":
                                        extra_notes.append("FOE-MENTAL-HERB")
                                elif nid == "partingshot" and opp_info:
                                    oab = normalize_id(opp_info.get("ability"))
                                    oit = normalize_id(opp_info.get("item"))
                                    if oab in ("defiant", "competitive"):
                                        extra_notes.append(f"TRIGGERS-{oab.upper()}!")
                                    elif oit == "clearamulet":
                                        extra_notes.append("FOE-CLEAR-AMULET")
                                imm_s = f"({','.join(extra_notes)})" if extra_notes else ""
                                t_parts.append(f"{tid}=OPPONENT {tsp}{imm_s}")
                        elif side == "ally":
                            ally_ab = normalize_id(ally_info.get("ability")) if isinstance(ally_info, dict) else ""
                            if t.get("empty"):
                                t_parts.append(f"{tid}=EMPTY-ALLY-SLOT (DO NOT TARGET)")
                            elif nid in HEAL_ALLY_MOVES:
                                t_parts.append(f"{tid}=ALLY {tsp} (SUPPORT)")
                            elif bp and mtype and mtype in BENEFICIAL_ABSORB_ABILITIES.get(ally_ab, frozenset()):
                                t_parts.append(f"{tid}=ALLY {tsp} (ALLY-ABSORB:{ally_ab}!)")
                            else:
                                t_parts.append(f"{tid}=ALLY {tsp} (DO NOT HIT)")
                        elif side == "self":
                            t_parts.append(f"{tid}=SELF {tsp}")
                        else:
                            t_parts.append(f"{tid}=FIELD/NONE")
                    lines.append(f"  {idx}: {header} | targets: {'; '.join(t_parts)}")

    # Append Top 5 1-ply joint tactical lines as high-signal advisory context for the LLM
    joint = ranked if ranked is not None else rank_joint_doubles_lines(template, state, memory=memory)
    if joint:
        viable = [line for line in joint if line[0] >= joint[0][0] - 90.0]
        lines.append("\nTOP JOINT TACTICAL LINES (advisory estimates against attacks; consider opponent Protect, switches and disruption):")
        lines.append("ACT estimates whether the Pokémon gets its move off. INCOMING HIGH flags substantial retaliation even if your moves connect.")
        seen_pairs: set[tuple[str, str]] = set()
        diverse = []
        for idx, line in enumerate(viable):
            pair = tuple(str(slot.get("move_id") or slot.get("species") or slot["type"]) for slot in line[1:3])
            if idx < 2 or pair not in seen_pairs:
                seen_pairs.add(pair)
                diverse.append(line)
            if len(diverse) == 5:
                break
        defensive = next((line for line in viable if any(
            play["type"] == "switch" or normalize_id(play.get("move_id")) in PROTECT_MOVES
            for play in line[1:3]
        )), None)
        if defensive is not None and defensive not in diverse:
            diverse.append(defensive)
        for rank_i, (sc, _, _, desc) in enumerate(diverse, start=1):
            lines.append(f"  #{rank_i}: {desc} (est {sc:+.0f})")

    lines.append(
        'Return JSON: {"slot_0":{"option":0,"target":1},"slot_1":{"option":0,"target":0},"reasoning_summary":"<1 short sentence>"}'
    )
    return "\n".join(lines)


def smart_doubles_fallback(
    template: dict[str, Any],
    state: GameState,
    *,
    last_protected: tuple[bool, bool] = (False, False),
    memory: PokemonBattleMemory | None = None,
) -> dict[str, Any]:
    """Select the highest-scoring legal joint ``(slot_0, slot_1)`` pair respecting all VGC constraints."""
    ranked = rank_joint_doubles_lines(template, state, memory=memory, last_protected=last_protected)
    if ranked:
        _, p0, p1, _ = ranked[0]
        return {"type": "doubles_turn", "slot_0": p0, "slot_1": p1}

    raise ValueError("No legal joint doubles action was offered by the server")
