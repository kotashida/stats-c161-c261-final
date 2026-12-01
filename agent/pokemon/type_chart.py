"""18-type Pokémon effectiveness chart and VGC damage/matchup helpers."""

from __future__ import annotations

from typing import Iterable

TYPES: tuple[str, ...] = (
    "normal",
    "fire",
    "water",
    "electric",
    "grass",
    "ice",
    "fighting",
    "poison",
    "ground",
    "flying",
    "psychic",
    "bug",
    "rock",
    "ghost",
    "dragon",
    "dark",
    "steel",
    "fairy",
)

# Attacking type -> {defending type: multiplier} for all non-1.0 matchups (Gen 9).
_CHART: dict[str, dict[str, float]] = {
    "normal": {"rock": 0.5, "ghost": 0.0, "steel": 0.5},
    "fire": {
        "fire": 0.5,
        "water": 0.5,
        "grass": 2.0,
        "ice": 2.0,
        "bug": 2.0,
        "rock": 0.5,
        "dragon": 0.5,
        "steel": 2.0,
    },
    "water": {
        "fire": 2.0,
        "water": 0.5,
        "grass": 0.5,
        "ground": 2.0,
        "rock": 2.0,
        "dragon": 0.5,
    },
    "electric": {
        "water": 2.0,
        "electric": 0.5,
        "grass": 0.5,
        "ground": 0.0,
        "flying": 2.0,
        "dragon": 0.5,
    },
    "grass": {
        "fire": 0.5,
        "water": 2.0,
        "grass": 0.5,
        "poison": 0.5,
        "ground": 2.0,
        "flying": 0.5,
        "bug": 0.5,
        "rock": 2.0,
        "dragon": 0.5,
        "steel": 0.5,
    },
    "ice": {
        "fire": 0.5,
        "water": 0.5,
        "grass": 2.0,
        "ice": 0.5,
        "ground": 2.0,
        "flying": 2.0,
        "dragon": 2.0,
        "steel": 0.5,
    },
    "fighting": {
        "normal": 2.0,
        "ice": 2.0,
        "poison": 0.5,
        "flying": 0.5,
        "psychic": 0.5,
        "bug": 0.5,
        "rock": 2.0,
        "ghost": 0.0,
        "dark": 2.0,
        "steel": 2.0,
        "fairy": 0.5,
    },
    "poison": {
        "grass": 2.0,
        "poison": 0.5,
        "ground": 0.5,
        "rock": 0.5,
        "ghost": 0.5,
        "steel": 0.0,
        "fairy": 2.0,
    },
    "ground": {
        "fire": 2.0,
        "electric": 2.0,
        "grass": 0.5,
        "poison": 2.0,
        "flying": 0.0,
        "bug": 0.5,
        "rock": 2.0,
        "steel": 2.0,
    },
    "flying": {
        "electric": 0.5,
        "grass": 2.0,
        "fighting": 2.0,
        "bug": 2.0,
        "rock": 0.5,
        "steel": 0.5,
    },
    "psychic": {
        "fighting": 2.0,
        "poison": 2.0,
        "psychic": 0.5,
        "dark": 0.0,
        "steel": 0.5,
    },
    "bug": {
        "fire": 0.5,
        "grass": 2.0,
        "fighting": 0.5,
        "poison": 0.5,
        "flying": 0.5,
        "psychic": 2.0,
        "ghost": 0.5,
        "dark": 2.0,
        "steel": 0.5,
        "fairy": 0.5,
    },
    "rock": {
        "fire": 2.0,
        "ice": 2.0,
        "fighting": 0.5,
        "ground": 0.5,
        "flying": 2.0,
        "bug": 2.0,
        "steel": 0.5,
    },
    "ghost": {
        "normal": 0.0,
        "psychic": 2.0,
        "ghost": 2.0,
        "dark": 0.5,
    },
    "dragon": {
        "dragon": 2.0,
        "steel": 0.5,
        "fairy": 0.0,
    },
    "dark": {
        "fighting": 0.5,
        "psychic": 2.0,
        "ghost": 2.0,
        "dark": 0.5,
        "fairy": 0.5,
    },
    "steel": {
        "fire": 0.5,
        "water": 0.5,
        "electric": 0.5,
        "ice": 2.0,
        "rock": 2.0,
        "steel": 0.5,
        "fairy": 2.0,
    },
    "fairy": {
        "fire": 0.5,
        "fighting": 2.0,
        "poison": 0.5,
        "dragon": 2.0,
        "dark": 2.0,
        "steel": 0.5,
    },
}

# Fallback species -> types table for common VGC staples when observation omits types.
SPECIES_TYPES: dict[str, tuple[str, ...]] = {
    "incineroar": ("fire", "dark"),
    "rillaboom": ("grass",),
    "urshifu": ("fighting", "dark"),
    "urshifurapidstrike": ("fighting", "water"),
    "amoonguss": ("grass", "poison"),
    "tornadus": ("flying",),
    "fluttermane": ("ghost", "fairy"),
    "chienpao": ("dark", "ice"),
    "chiyu": ("dark", "fire"),
    "ironhands": ("fighting", "electric"),
    "ironbundle": ("ice", "water"),
    "ironcrown": ("steel", "psychic"),
    "ragingbolt": ("electric", "dragon"),
    "landorus": ("ground", "flying"),
    "landorustherian": ("ground", "flying"),
    "gholdengo": ("steel", "ghost"),
    "kingambit": ("dark", "steel"),
    "dragonite": ("dragon", "flying"),
    "archaludon": ("steel", "dragon"),
    "pelipper": ("water", "flying"),
    "torkoal": ("fire",),
    "hatterene": ("psychic", "fairy"),
    "indeedee": ("psychic", "normal"),
    "indeedeef": ("psychic", "normal"),
    "cresselia": ("psychic",),
    "dondozo": ("water",),
    "tatsugiri": ("dragon", "water"),
    "ursaluna": ("ground", "normal"),
    "ursalunabloodmoon": ("ground", "normal"),
    "farigiraf": ("normal", "psychic"),
    "whimsicott": ("grass", "fairy"),
    "grimmsnarl": ("dark", "fairy"),
    "ogerpon": ("grass",),
    "ogerponhearthflame": ("grass", "fire"),
    "ogerponwellspring": ("grass", "water"),
    "ogerponcornerstone": ("grass", "rock"),
    "calyrexshadow": ("psychic", "ghost"),
    "calyrexice": ("psychic", "ice"),
    "miraidon": ("electric", "dragon"),
    "koraidon": ("fighting", "dragon"),
    "kyogre": ("water",),
    "groudon": ("ground",),
    "zacian": ("fairy", "steel"),
    "zamazenta": ("fighting", "steel"),
    "terapagos": ("normal",),
    "porygon2": ("normal",),
    "primarina": ("water", "fairy"),
    "sneasler": ("fighting", "poison"),
    "annihilape": ("fighting", "ghost"),
    "maushold": ("normal",),
    "arcanine": ("fire",),
    "arcaninehisui": ("fire", "rock"),
    "basculegion": ("water", "ghost"),
    "entei": ("fire",),
    "gougingfire": ("fire", "dragon"),
    "walkingwake": ("water", "dragon"),
    "roaringmoon": ("dragon", "dark"),
    "tinglu": ("dark", "ground"),
    "wochien": ("dark", "grass"),
    "glimmora": ("rock", "poison"),
    "sinistcha": ("grass", "ghost"),
    "volcarona": ("bug", "fire"),
    "garchomp": ("dragon", "ground"),
    "tyranitar": ("rock", "dark"),
    "excadrill": ("ground", "steel"),
    "clefable": ("fairy",),
    "clefairy": ("fairy",),
    "murkrow": ("dark", "flying"),
    "talonflame": ("fire", "flying"),
    "gastrodon": ("water", "ground"),
    "rotomwash": ("electric", "water"),
    "rotomheat": ("electric", "fire"),
    "dragapult": ("dragon", "ghost"),
    "hydreigon": ("dark", "dragon"),
    "sylveon": ("fairy",),
    "ninetalesalola": ("ice", "fairy"),
    "abomasnow": ("grass", "ice"),
    "blastoise": ("water",),
    "venusaur": ("grass", "poison"),
    "charizard": ("fire", "flying"),
    "snorlax": ("normal",),
    "metagross": ("steel", "psychic"),
    "salamence": ("dragon", "flying"),
    "kommoo": ("dragon", "fighting"),
    "corviknight": ("flying", "steel"),
    "toxapex": ("poison", "water"),
    "ferrothorn": ("grass", "steel"),
    "zapdos": ("electric", "flying"),
    "suicune": ("water",),
    "heatran": ("fire", "steel"),
    "latias": ("dragon", "psychic"),
    "latios": ("dragon", "psychic"),
    "regieleki": ("electric",),
    "regidrago": ("dragon",),
    "spectrier": ("ghost",),
    "glastrier": ("ice",),
    "tapufini": ("water", "fairy"),
    "tapukoko": ("electric", "fairy"),
    "tapulele": ("psychic", "fairy"),
    "tapubulu": ("grass", "fairy"),
    "kartana": ("grass", "steel"),
    "celesteela": ("steel", "flying"),
    "smeargle": ("normal",),
    "politoed": ("water",),
    "kingdra": ("water", "dragon"),
    "ludicolo": ("water", "grass"),
    "barraskewda": ("water",),
    "baxcalibur": ("dragon", "ice"),
    "palafin": ("water",),
    "armarouge": ("fire", "psychic"),
    "ceruledge": ("fire", "ghost"),
    "garganacl": ("rock",),
    "flamigo": ("flying", "fighting"),
    "kilowattrel": ("electric", "flying"),
    "bellibolt": ("electric",),
    "orthworm": ("steel",),
    "espathra": ("psychic",),
    "jumpluff": ("grass", "flying"),
    "lilliganthisui": ("grass", "fighting"),
    "goodrahisui": ("steel", "dragon"),
    "braviaryhisui": ("psychic", "flying"),
    "overqwil": ("dark", "poison"),
    "typhlosionhisui": ("fire", "ghost"),
    "samurotthisui": ("water", "dark"),
    "decidueyehisui": ("grass", "fighting"),
    "bloodmoonursaluna": ("ground", "normal"),
    "okidogi": ("poison", "fighting"),
    "munkidori": ("poison", "psychic"),
    "fezandipiti": ("poison", "fairy"),
    "pecharunt": ("poison", "ghost"),
    "ironvaliant": ("fairy", "fighting"),
    "ironmoth": ("fire", "poison"),
    "ironjugulis": ("dark", "flying"),
    "irontreads": ("ground", "steel"),
    "ironthorns": ("rock", "electric"),
    "ironleaves": ("grass", "psychic"),
    "ironboulder": ("rock", "psychic"),
    "greattusk": ("ground", "fighting"),
    "screamtail": ("fairy", "psychic"),
    "brutebonnet": ("grass", "dark"),
    "slitherwing": ("bug", "fighting"),
    "sandyshocks": ("electric", "ground"),
    "sableye": ("dark", "ghost"),
    "mimikyu": ("ghost", "fairy"),
    "milotic": ("water",),
    "gyarados": ("water", "flying"),
    "scizor": ("bug", "steel"),
    "gengar": ("ghost", "poison"),
    "raichu": ("electric",),
    "gallade": ("psychic", "fighting"),
    "tinkaton": ("fairy", "steel"),
    "weezing": ("poison",),
    "weezinggalar": ("poison", "fairy"),
    "thundurus": ("electric", "flying"),
    "thundurustherian": ("electric", "flying"),
    "tornadustherian": ("flying",),
    "enamorus": ("fairy", "flying"),
    "enamorustherian": ("fairy", "flying"),
    "urshifusinglestrike": ("fighting", "dark"),
    "klefki": ("steel", "fairy"),
    "indeedeem": ("psychic", "normal"),
    "calyrex": ("psychic", "grass"),
    "lunala": ("psychic", "ghost"),
    "solgaleo": ("psychic", "steel"),
    "necrozmaduskmane": ("psychic", "steel"),
    "necrozmadawnwings": ("psychic", "ghost"),
    "eternatus": ("poison", "dragon"),
    "rayquaza": ("dragon", "flying"),
    "hooh": ("fire", "flying"),
    "lugia": ("psychic", "flying"),
    "dialga": ("steel", "dragon"),
    "palkia": ("water", "dragon"),
    "giratina": ("ghost", "dragon"),
    "reshiram": ("dragon", "fire"),
    "zekrom": ("dragon", "electric"),
    "kyuremwhite": ("dragon", "ice"),
    "kyuremblack": ("dragon", "ice"),
    "mewtwo": ("psychic",),
    "zoroarkhisui": ("normal", "ghost"),
    "dusclops": ("ghost",),
    "dusknoir": ("ghost",),
    "mienshao": ("fighting",),
    "hitmontop": ("fighting",),
    "scrafty": ("dark", "fighting"),
    "conkeldurr": ("fighting",),
    "hariyama": ("fighting",),
    "tsareena": ("grass",),
    "weavile": ("dark", "ice"),
    "mamoswine": ("ice", "ground"),
    "cetitan": ("ice",),
    "ninetales": ("fire",),
    "lilligant": ("grass",),
    "pachirisu": ("electric",),
    "electabuzz": ("electric",),
    "magmar": ("fire",),
    "togekiss": ("fairy", "flying"),
    "azumarill": ("water", "fairy"),
    "empoleon": ("water", "steel"),
    "swampert": ("water", "ground"),
    "skeledirge": ("fire", "ghost"),
    "meowscarada": ("grass", "dark"),
    "quaquaval": ("water", "fighting"),
    "chandelure": ("ghost", "fire"),
    "goodra": ("dragon",),
    "hippowdon": ("ground",),
    "lycanroc": ("rock",),
    "coalossal": ("rock", "fire"),
    "magnezone": ("electric", "steel"),
    "lucario": ("fighting", "steel"),
    "bronzong": ("steel", "psychic"),
    "cinderace": ("fire",),
    "alakazam": ("psychic",),
    "rhyperior": ("ground", "rock"),
    "porygonz": ("normal",),
    "mandibuzz": ("dark", "flying"),
    "krookodile": ("ground", "dark"),
    "breloom": ("grass", "fighting"),
    "gardevoir": ("psychic", "fairy"),
    "blaziken": ("fire", "fighting"),
    "gliscor": ("ground", "flying"),
    "araquanid": ("water", "bug"),
    "mudsdale": ("ground",),
    "comfey": ("fairy",),
    "oranguru": ("normal", "psychic"),
    "duraludon": ("steel", "dragon"),
    "toxtricity": ("electric", "poison"),
    "reuniclus": ("psychic",),
    "gothitelle": ("psychic",),
    "jellicent": ("water", "ghost"),
    "haxorus": ("dragon",),
    "bisharp": ("dark", "steel"),
    "hawlucha": ("fighting", "flying"),
    "noivern": ("flying", "dragon"),
    "decidueye": ("grass", "ghost"),
    "inteleon": ("water",),
    "slowbro": ("water", "psychic"),
    "slowking": ("water", "psychic"),
    "slowkinggalar": ("poison", "psychic"),
    "lapras": ("water", "ice"),
    "clodsire": ("poison", "ground"),
    "espeon": ("psychic",),
    "umbreon": ("dark",),
    "heracross": ("bug", "fighting"),
    "blissey": ("normal",),
    "chansey": ("normal",),
    "zapdosgalar": ("fighting", "flying"),
    "moltres": ("fire", "flying"),
    "moltresgalar": ("dark", "flying"),
    "articuno": ("ice", "flying"),
    "articunogalar": ("psychic", "flying"),
    "raikou": ("electric",),
    "cobalion": ("steel", "fighting"),
    "terrakion": ("rock", "fighting"),
    "virizion": ("grass", "fighting"),
    "registeel": ("steel",),
    "regirock": ("rock",),
    "regice": ("ice",),
    "diancie": ("rock", "fairy"),
    "magearna": ("steel", "fairy"),
    "volcanion": ("fire", "water"),
    "rotommow": ("electric", "grass"),
    "rotomfrost": ("electric", "ice"),
    "rotomfan": ("electric", "flying"),
}


def normalize_id(name: str | None) -> str:
    """Normalize a Pokémon species/move/type name to lowercase alphanumeric."""
    if not name:
        return ""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def normalize_type(type_name: str | None) -> str:
    t = normalize_id(type_name)
    return t if t in _CHART else ""


def type_effectiveness(move_type: str | None, defender_types: Iterable[str]) -> float:
    """Compute Gen 9 type effectiveness multiplier (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)."""
    atk = normalize_type(move_type)
    if not atk:
        return 1.0
    row = _CHART[atk]
    mult = 1.0
    for raw_def in defender_types:
        defn = normalize_type(raw_def)
        if defn:
            mult *= row.get(defn, 1.0)
    return mult


def effectiveness_tag(mult: float) -> str:
    if mult == 0.0:
        return "0x IMMUNE"
    if mult >= 4.0:
        return "4x SE"
    if mult >= 2.0:
        return "2x SE"
    if mult <= 0.25:
        return "0.25x RES"
    if mult < 1.0:
        return "0.5x RES"
    return "1x"


def infer_species_types(species: str | None, explicit_types: Iterable[str] | None = None) -> tuple[str, ...]:
    """Return normalized types from observation if provided, else fallback lookup."""
    if explicit_types:
        cleaned = tuple(t for t in (normalize_type(x) for x in explicit_types) if t)
        if cleaned:
            return cleaned
    key = normalize_id(species)
    if key in SPECIES_TYPES:
        return SPECIES_TYPES[key]
    # Try stripping form suffix if hyphenated (e.g., "ogerpon-wellspring" -> "ogerpon").
    if species and "-" in str(species):
        base = normalize_id(str(species).split("-", 1)[0])
        if base in SPECIES_TYPES:
            return SPECIES_TYPES[base]
    return ()


def effective_power(
    base_power: int | float,
    move_type: str | None,
    attacker_types: Iterable[str],
    defender_types: Iterable[str],
    *,
    accuracy: int | float | None = 100,
    is_spread: bool = False,
) -> float:
    """Estimate effective move power (BP * STAB * type_mult * spread * acc)."""
    bp = float(base_power or 0)
    if bp <= 0:
        return 0.0
    atk = normalize_type(move_type)
    atk_types = {normalize_type(t) for t in attacker_types if normalize_type(t)}
    stab = 1.5 if atk and atk in atk_types else 1.0
    mult = type_effectiveness(atk, defender_types)
    if mult == 0.0:
        return 0.0
    if accuracy in (None, True, 0):
        acc_factor = 1.0
    else:
        acc_val = float(accuracy)
        acc_prob = acc_val if acc_val <= 1.0 else acc_val / 100.0
        acc_factor = min(1.0, max(0.3, acc_prob))
    spread_factor = 0.75 if is_spread else 1.0
    return bp * stab * mult * spread_factor * acc_factor


def matchup_score(my_types: Iterable[str], opp_types: Iterable[str]) -> float:
    """Rough type matchup score for ``my_types`` against ``opp_types`` (>0 favors us)."""
    mine = [normalize_type(t) for t in my_types if normalize_type(t)]
    theirs = [normalize_type(t) for t in opp_types if normalize_type(t)]
    if not mine or not theirs:
        return 0.0
    best_off = max(type_effectiveness(t, theirs) for t in mine)
    worst_def = max(type_effectiveness(t, mine) for t in theirs)
    # Super-effective offense is good; 4x/2x weakness is bad.
    return (best_off - 1.0) * 1.2 - (worst_def - 1.0) * 1.4
