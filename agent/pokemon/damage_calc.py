"""Level-50 Gen 9 VGC damage calculator, speed-order engine, and ability/item/field mechanics."""

from __future__ import annotations

from typing import Any, Iterable

from .type_chart import normalize_id, normalize_type, type_effectiveness

# Spread moves that ONLY hit opposing Pokémon (safe for your ally!)
FOE_ONLY_SPREAD = frozenset({
    "dazzlinggleam", "heatwave", "rockslide", "makeitrain", "bleakwindstorm",
    "sandsearstorm", "wildboltstorm", "snarl", "icywind", "electroweb",
    "muddywater", "blizzard", "hypervoice", "astralbarrage", "glaciallance",
    "precipiceblades", "originpulse", "waterspout", "eruption", "expandingforce",
    "breakingswipe", "matchagotcha", "razorleaf", "aircutter", "acid",
    "strugglebug", "incinerate", "swift", "twister", "springtidestorm",
    "diamondstorm", "thousandarrows", "thousandwaves", "coreenforcer",
    "clangingscales", "overdrive", "mortalspin", "fierywrath", "dragonenergy",
    "glaciate", "burningjealousy",
})

# Spread moves that HIT YOUR OWN ALLY as well as foes!
ALL_ADJACENT_SPREAD = frozenset({
    "earthquake", "surf", "discharge", "lavaplume", "sludgewave",
    "bulldoze", "paraboliccharge", "petalblizzard", "explosion", "selfdestruct",
    "mindblown", "mistyexplosion", "sparklingaria", "brutalswing", "searing_shot",
    "searingshot", "boomburst", "magnitude",
})

SPREAD_MOVES = FOE_ONLY_SPREAD | ALL_ADJACENT_SPREAD

POWDER_MOVES = frozenset({"spore", "sleeppowder", "stunspore", "poisonpowder", "ragepowder", "cottonspore"})

SOUND_MOVES = frozenset({
    "snarl", "hypervoice", "partingshot", "alluringvoice", "psychicnoise",
    "overdrive", "clangingscales", "boomburst", "bugbuzz", "perishsong",
    "sparklingaria", "torchsong", "relicsong", "disarmingvoice", "round",
})

BALL_BOMB_MOVES = frozenset({
    "sludgebomb", "shadowball", "energyball", "pollenpuff", "aurasphere",
    "focusblast", "weatherball", "electroball", "gyroball", "seedbomb",
    "pyroball", "rockblast", "bulletseed", "acid_spray", "acidspray",
    "mistball", "octazooka", "zapcannon",
})

PUNCH_MOVES = frozenset({
    "drainpunch", "machpunch", "bulletpunch", "jetpunch", "firepunch",
    "icepunch", "thunderpunch", "shadowpunch", "hammerarm", "meteormash",
    "plasmafists", "ragefist", "skyuppercut", "wickedblow", "surgingstrikes",
})

SLICING_MOVES = frozenset({
    "sacredsword", "secretsword", "kowtowcleave", "razorshell", "aquacutter",
    "bitterblade", "ceaselessedge", "leafblade", "nightslash", "psychocut",
    "xscissor", "airslash", "aircutter", "behemothblade", "populationbomb",
    "mighty_cleave", "mightycleave", "psyblade", "tachyoncutter",
})

BITING_MOVES = frozenset({"crunch", "icefang", "firefang", "thunderfang", "psychicfangs", "fishiousrend", "jawlock"})

PULSE_MOVES = frozenset({"darkpulse", "dragonpulse", "waterpulse", "aurasphere", "originpulse", "terrainpulse"})

ALWAYS_CRIT_MOVES = frozenset({"surgingstrikes", "wickedblow", "flowertrick", "frostbreath", "stormthrow"})

DRAIN_MOVES = frozenset({
    "drainpunch", "gigadrain", "hornleech", "matchagotcha", "paraboliccharge",
    "bitterblade", "drainingkiss", "leechlife", "oblivionwing", "strengthsap",
})

MAGIC_BOUNCE_REFLECTED = frozenset({
    "taunt", "encore", "spore", "sleeppowder", "willowisp", "thunderwave",
    "partingshot", "leechseed", "yawn", "hypnosis", "glare", "toxic",
    "stunspore", "roar", "whirlwind", "torment", "disable", "stealthrock",
    "spikes", "toxicspikes", "stickyweb", "swagger", "flatter", "charm",
    "scaryface", "faketears", "eerieimpulse", "stringshot",
})

# Move priority brackets (non-zero priorities common in VGC)
MOVE_PRIORITY: dict[str, int] = {
    "helpinghand": 5,
    "protect": 4, "detect": 4, "spikyshield": 4, "kingsshield": 4,
    "banefulbunker": 4, "silktrap": 4, "burningbulwark": 4, "endure": 4,
    "fakeout": 3, "quickguard": 3, "wideguard": 3, "upperhand": 3, "craftyshield": 3,
    "extremespeed": 2, "feint": 2, "firstimpression": 2, "followme": 2, "ragepowder": 2, "allyswitch": 2,
    "grassyglide": 1, "suckerpunch": 1, "aquajet": 1, "jetpunch": 1, "iceshard": 1,
    "bulletpunch": 1, "machpunch": 1, "shadowsneak": 1, "quickattack": 1, "accelerock": 1,
    "vacuumwave": 1, "thunderclap": 1, "watershuriken": 1, "babydolleyes": 1,
    "vitalthrow": -1,
    "avalance": -4, "avalanche": -4, "revenge": -4,
    "counter": -5, "mirrorcoat": -5,
    "roar": -6, "whirlwind": -6, "dragontail": -6, "circlethrow": -6,
    "trickroom": -7,
}

# Ability -> set of immune attacking types
ABILITY_TYPE_IMMUNITY: dict[str, frozenset[str]] = {
    "levitate": frozenset({"ground"}),
    "eartheater": frozenset({"ground"}),
    "waterabsorb": frozenset({"water"}),
    "stormdrain": frozenset({"water"}),
    "dryskin": frozenset({"water"}),
    "flashfire": frozenset({"fire"}),
    "wellbakedbody": frozenset({"fire"}),
    "voltabsorb": frozenset({"electric"}),
    "lightningrod": frozenset({"electric"}),
    "motordrive": frozenset({"electric"}),
    "sapsipper": frozenset({"grass"}),
}

PRIORITY_BLOCKING_ABILITIES = frozenset({"armortail", "dazzling", "queenlymajesty"})
UNSEEN_BYPASS_PROTECT = frozenset({"unseenfist"})

# Abilities that beneficially absorb / proc off an incoming move of a matching type (useful for ally-proc combos!)
BENEFICIAL_ABSORB_ABILITIES: dict[str, frozenset[str]] = {
    k: v for k, v in ABILITY_TYPE_IMMUNITY.items() if k != "levitate"
}

# Abilities that block Intimidate / opponent stat drops
STAT_DROP_IMMUNE_ABILITIES = frozenset({"clearbody", "whitesmoke", "fullmetalbody", "mirrorarmor"})

# Physical moves that do NOT make contact (so they avoid Rough Skin / Iron Barbs / Rocky Helmet / Fluffy contact halving)
NON_CONTACT_PHYSICAL = frozenset({
    "earthquake", "rockslide", "stoneedge", "precipiceblades", "iciclecrash",
    "iciclespear", "iceshard", "sacredfire", "bulldoze", "gunkshot", "razorshell",
    "bulletseed", "rockblast", "scaleshot", "pinmissile", "bonemerang",
    "dragondarts", "diamondstorm", "thousandarrows", "thousandwaves",
    "petalblizzard", "razorleaf", "psychocut", "seedbomb", "pyroball",
    "ivycudgel", "magnitude", "rocktomb", "smackdown", "icespinner",
    "glacialance", "glaciallance", "orderup", "mountain_gale", "mountaingale",
    "fissure", "poisonsting", "twineedle", "attackorder", "poltergeist",
    "spiritshackle", "leafage", "shadowbone", "magnetbomb", "barrage",
    "egg_bomb", "eggbomb", "present", "payday", "fling", "naturalgift",
})

# Rare special moves that DO make contact
CONTACT_SPECIAL = frozenset({"grassknot", "drainingkiss", "infestation", "petaldance", "wringout", "trumpcard"})

# Moves that lower the user's own stats (magnitude: 2 for -2 Atk/SpA, 1 for -1 Def/SpD/Spe/SpA)
SELF_STAT_DROP_MOVES: dict[str, int] = {
    "dracometeor": 2, "overheat": 2, "leafstorm": 2, "fleurcannon": 2, "psychoboost": 2,
    "makeitrain": 1, "closecombat": 1, "headlongrush": 1, "superpower": 2,
    "armorcannon": 1, "dragonascent": 1, "vcreate": 2, "scaleshot": 1,
    "hammerarm": 1, "spinout": 1, "clangingscales": 1, "hyperspacefury": 1,
}


def is_contact_move(
    move_id: str,
    category: str,
    attacker_ability: str = "",
    attacker_item: str = "",
) -> bool:
    """Return True if a move makes contact (triggering Rough Skin / Iron Barbs / Rocky Helmet / Fluffy)."""
    mid = normalize_id(move_id)
    cat = (category or "").strip().lower()
    ab = normalize_id(attacker_ability)
    it = normalize_id(attacker_item)
    if not mid or cat.startswith("stat"):
        return False
    if ab == "longreach" or it == "protectivepads":
        return False
    if it == "punchingglove" and mid in PUNCH_MOVES:
        return False
    if cat.startswith("phys"):
        return mid not in NON_CONTACT_PHYSICAL
    return mid in CONTACT_SPECIAL


def multi_hit_expected_count(move_id: str, attacker_item: str = "") -> float:
    """Expected number of individual strikes for multi-hit moves (matters for Stamina, Rough Skin, Sash)."""
    mid = normalize_id(move_id)
    it = normalize_id(attacker_item)
    if mid in ("iciclespear", "bulletseed", "rockblast", "scaleshot", "pinmissile", "watershuriken"):
        return 4.5 if it == "loadeddice" else 3.17
    if mid in ("surgingstrikes", "tripleaxel", "tripledive"):
        return 3.0
    if mid in ("dualwingbeat", "tachyoncutter", "twinbeam", "bonemerang", "doublehit", "dragondarts"):
        return 2.0
    if mid == "populationbomb":
        return 9.0 if it == "widelens" else 6.0
    return 1.0


def multi_hit_bp_label(move_id: str, bp: float, attacker_item: str = "") -> str:
    """Human-readable base power label exposing multi-hit scaling (e.g. ``25x4-5BP``)."""
    mid = normalize_id(move_id)
    it = normalize_id(attacker_item)
    base = int(bp)
    if mid in ("iciclespear", "bulletseed", "rockblast", "scaleshot", "pinmissile", "watershuriken"):
        return f"{base}x4-5BP" if it == "loadeddice" else f"{base}x2-5BP"
    if mid == "surgingstrikes":
        return f"{base}x3BP"
    if mid in ("dualwingbeat", "tachyoncutter", "twinbeam", "bonemerang", "doublehit"):
        return f"{base}x2BP"
    if mid == "tripleaxel":
        return "20+40+60BP"
    if mid == "populationbomb":
        return f"{base}x1-10BP"
    return f"{base}BP"

# Type-boosting items (1.2x damage)
TYPE_BOOST_ITEMS: dict[str, str] = {
    "charcoal": "fire", "flameplate": "fire", "hearthflamemask": "fire",
    "mysticwater": "water", "splashplate": "water", "wellspringmask": "water",
    "miracleseed": "grass", "meadowplate": "grass",
    "magnet": "electric", "zapplate": "electric",
    "nevermeltice": "ice", "icicleplate": "ice",
    "blackbelt": "fighting", "fistplate": "fighting",
    "poisonbarb": "poison", "toxicplate": "poison",
    "softsand": "ground", "earthplate": "ground",
    "sharpbeak": "flying", "skyplate": "flying",
    "twistedspoon": "psychic", "mindplate": "psychic",
    "silverpowder": "bug", "insectplate": "bug",
    "hardstone": "rock", "stoneplate": "rock", "cornerstonemask": "rock",
    "spelltag": "ghost", "spookyplate": "ghost",
    "dragonfang": "dragon", "dracoplate": "dragon",
    "blackglasses": "dark", "dreadplate": "dark",
    "metalcoat": "steel", "ironplate": "steel",
    "fairyfeather": "fairy", "pixieplate": "fairy",
    "silkscarf": "normal",
}

# Super-effective resist berries (0.5x on SE hit of matching type)
RESIST_BERRIES: dict[str, str] = {
    "occaberry": "fire",
    "passhoberry": "water",
    "wacanberry": "electric",
    "rindoberry": "grass",
    "yacheberry": "ice",
    "chopleberry": "fighting",
    "kebiaberry": "poison",
    "shucaberry": "ground",
    "cobaberry": "flying",
    "payapaberry": "psychic",
    "tangaberry": "bug",
    "chartiberry": "rock",
    "kasibberry": "ghost",
    "habanberry": "dragon",
    "colburberry": "dark",
    "babiriberry": "steel",
    "roseliberry": "fairy",
}

# Complete 25 Pokémon natures: nature_id -> (boosted_stat, lowered_stat)
NATURES: dict[str, tuple[str | None, str | None]] = {
    "adamant": ("atk", "spa"),
    "lonely": ("atk", "def"),
    "naughty": ("atk", "spd"),
    "brave": ("atk", "spe"),
    "bold": ("def", "atk"),
    "impish": ("def", "spa"),
    "lax": ("def", "spd"),
    "relaxed": ("def", "spe"),
    "modest": ("spa", "atk"),
    "mild": ("spa", "def"),
    "rash": ("spa", "spd"),
    "quiet": ("spa", "spe"),
    "calm": ("spd", "atk"),
    "gentle": ("spd", "def"),
    "careful": ("spd", "spa"),
    "sassy": ("spd", "spe"),
    "timid": ("spe", "atk"),
    "hasty": ("spe", "def"),
    "jolly": ("spe", "spa"),
    "naive": ("spe", "spd"),
    "hardy": (None, None),
    "docile": (None, None),
    "serious": (None, None),
    "bashful": (None, None),
    "quirky": (None, None),
}

# Base stats (HP, Atk, Def, SpA, SpD, Spe) for common VGC staples (Level 50 estimation when stats omitted).
SPECIES_BASE_STATS: dict[str, tuple[int, int, int, int, int, int]] = {
    "incineroar": (95, 115, 90, 80, 90, 60),
    "rillaboom": (100, 125, 90, 60, 70, 85),
    "urshifu": (100, 130, 100, 63, 60, 97),
    "urshifurapidstrike": (100, 130, 100, 63, 60, 97),
    "amoonguss": (114, 85, 70, 85, 80, 30),
    "tornadus": (79, 115, 70, 125, 80, 111),
    "fluttermane": (55, 55, 55, 135, 135, 135),
    "chienpao": (80, 120, 80, 90, 65, 135),
    "chiyu": (55, 80, 80, 135, 120, 100),
    "ironhands": (154, 140, 108, 50, 68, 50),
    "ironbundle": (56, 80, 114, 124, 60, 136),
    "ironcrown": (90, 72, 100, 122, 108, 98),
    "ragingbolt": (125, 73, 91, 137, 89, 75),
    "landorus": (89, 125, 90, 115, 80, 101),
    "landorustherian": (89, 145, 90, 105, 80, 91),
    "gholdengo": (87, 60, 95, 133, 91, 84),
    "kingambit": (100, 135, 120, 60, 85, 50),
    "dragonite": (91, 134, 95, 100, 100, 80),
    "archaludon": (90, 105, 130, 125, 65, 85),
    "pelipper": (60, 50, 100, 95, 70, 65),
    "torkoal": (70, 85, 140, 85, 70, 20),
    "hatterene": (57, 90, 95, 136, 103, 29),
    "indeedee": (60, 65, 55, 105, 95, 95),
    "indeedeef": (70, 55, 65, 95, 105, 85),
    "indeedeem": (60, 65, 55, 105, 95, 95),
    "cresselia": (120, 70, 110, 75, 120, 85),
    "dondozo": (150, 100, 115, 65, 65, 35),
    "tatsugiri": (68, 50, 60, 120, 95, 82),
    "ursaluna": (130, 140, 105, 45, 80, 50),
    "ursalunabloodmoon": (113, 70, 120, 135, 65, 52),
    "bloodmoonursaluna": (113, 70, 120, 135, 65, 52),
    "farigiraf": (120, 90, 70, 110, 70, 60),
    "whimsicott": (60, 67, 85, 77, 75, 116),
    "grimmsnarl": (95, 120, 65, 95, 75, 60),
    "klefki": (57, 80, 91, 80, 87, 75),
    "ogerpon": (80, 120, 84, 60, 96, 110),
    "ogerponhearthflame": (80, 120, 84, 60, 96, 110),
    "ogerponwellspring": (80, 120, 84, 60, 96, 110),
    "ogerponcornerstone": (80, 120, 84, 60, 96, 110),
    "calyrexshadow": (100, 85, 80, 165, 100, 150),
    "calyrexice": (100, 165, 150, 85, 130, 50),
    "miraidon": (100, 85, 100, 135, 115, 135),
    "koraidon": (100, 135, 115, 85, 100, 135),
    "kyogre": (100, 100, 90, 150, 140, 90),
    "groudon": (100, 150, 140, 100, 90, 90),
    "zacian": (92, 150, 115, 80, 115, 148),
    "zamazenta": (92, 120, 140, 80, 140, 128),
    "terapagos": (95, 95, 110, 105, 110, 85),
    "lunala": (137, 113, 89, 137, 107, 97),
    "solgaleo": (137, 137, 107, 113, 89, 97),
    "necrozmaduskmane": (97, 157, 127, 113, 109, 77),
    "necrozmadawnwings": (97, 113, 109, 157, 127, 77),
    "rayquaza": (105, 150, 90, 150, 90, 95),
    "eternatus": (140, 85, 95, 145, 95, 130),
    "hooh": (106, 130, 90, 110, 154, 90),
    "lugia": (106, 90, 130, 90, 154, 110),
    "dialga": (100, 120, 120, 150, 100, 90),
    "palkia": (90, 120, 100, 150, 120, 100),
    "kyuremwhite": (125, 120, 90, 170, 100, 95),
    "kyuremblack": (125, 170, 100, 120, 90, 95),
    "porygon2": (85, 80, 90, 105, 95, 60),
    "primarina": (80, 74, 74, 126, 116, 60),
    "sneasler": (80, 130, 60, 40, 80, 120),
    "annihilape": (110, 115, 80, 50, 90, 90),
    "maushold": (74, 75, 70, 65, 75, 111),
    "arcanine": (90, 110, 80, 100, 80, 95),
    "arcaninehisui": (95, 115, 80, 95, 80, 90),
    "basculegion": (120, 112, 65, 80, 75, 78),
    "entei": (115, 115, 85, 90, 75, 100),
    "gougingfire": (105, 115, 121, 65, 93, 91),
    "walkingwake": (99, 83, 91, 125, 83, 109),
    "roaringmoon": (105, 139, 71, 55, 101, 119),
    "tinglu": (155, 110, 125, 55, 80, 45),
    "wochien": (85, 85, 100, 95, 135, 70),
    "glimmora": (83, 55, 90, 130, 81, 86),
    "sinistcha": (71, 60, 106, 121, 80, 70),
    "volcarona": (85, 60, 65, 135, 105, 100),
    "garchomp": (108, 130, 95, 80, 85, 102),
    "tyranitar": (100, 134, 110, 95, 100, 61),
    "excadrill": (110, 135, 60, 50, 65, 88),
    "clefable": (95, 70, 73, 95, 90, 60),
    "clefairy": (70, 45, 48, 60, 65, 35),
    "murkrow": (60, 85, 42, 85, 42, 91),
    "talonflame": (78, 81, 71, 74, 69, 126),
    "gastrodon": (111, 83, 68, 92, 82, 39),
    "rotomwash": (50, 65, 107, 105, 107, 86),
    "rotomheat": (50, 65, 107, 105, 107, 86),
    "dragapult": (88, 120, 75, 100, 75, 142),
    "hydreigon": (92, 105, 90, 125, 90, 98),
    "sylveon": (95, 65, 65, 110, 130, 60),
    "ninetalesalola": (73, 67, 75, 81, 100, 109),
    "heatran": (91, 90, 106, 130, 106, 77),
    "metagross": (80, 135, 130, 95, 90, 70),
    "salamence": (95, 135, 80, 110, 80, 100),
    "kommoo": (75, 110, 125, 100, 105, 85),
    "corviknight": (98, 87, 105, 53, 85, 67),
    "zapdos": (90, 90, 85, 125, 90, 100),
    "suicune": (100, 75, 115, 90, 115, 85),
    "regieleki": (80, 100, 50, 100, 50, 200),
    "regidrago": (200, 100, 50, 100, 50, 80),
    "smeargle": (55, 20, 35, 20, 45, 75),
    "politoed": (90, 75, 75, 90, 100, 70),
    "kingdra": (75, 95, 95, 95, 95, 85),
    "baxcalibur": (115, 145, 92, 75, 86, 87),
    "palafin": (100, 160, 97, 106, 87, 100),
    "armarouge": (85, 60, 100, 125, 80, 75),
    "ceruledge": (75, 125, 80, 60, 100, 85),
    "garganacl": (100, 100, 130, 45, 90, 35),
    "lilliganthisui": (70, 105, 75, 50, 75, 105),
    "typhlosionhisui": (73, 84, 78, 119, 85, 95),
    "goodrahisui": (80, 100, 100, 110, 150, 60),
    "ironvaliant": (74, 130, 90, 120, 60, 116),
    "ironmoth": (80, 70, 60, 140, 110, 110),
    "greattusk": (115, 131, 131, 53, 53, 87),
    "screamtail": (115, 65, 99, 65, 115, 111),
    "brutebonnet": (111, 127, 99, 79, 99, 55),
    "sableye": (50, 75, 75, 65, 65, 50),
    "mimikyu": (55, 90, 80, 50, 105, 96),
    "milotic": (95, 60, 79, 100, 125, 81),
    "gyarados": (95, 125, 79, 60, 100, 81),
    "scizor": (70, 130, 100, 55, 80, 65),
    "gengar": (60, 65, 60, 130, 75, 110),
    "raichu": (60, 90, 55, 90, 80, 110),
    "gallade": (68, 125, 65, 65, 115, 80),
    "tinkaton": (85, 75, 77, 70, 105, 94),
    "weezing": (65, 90, 120, 85, 70, 60),
    "weezinggalar": (65, 90, 120, 85, 70, 60),
    "thundurus": (79, 115, 70, 125, 80, 111),
    "thundurustherian": (79, 105, 70, 145, 80, 101),
    "tornadustherian": (79, 100, 80, 110, 90, 121),
    "enamorus": (74, 115, 70, 135, 80, 106),
    "enamorustherian": (74, 115, 110, 135, 100, 46),
    "urshifusinglestrike": (100, 130, 100, 63, 60, 97),
    "weavile": (70, 120, 65, 45, 85, 125),
    "mamoswine": (110, 130, 80, 70, 60, 80),
    "magnezone": (70, 70, 115, 130, 90, 60),
    "lucario": (70, 110, 70, 115, 70, 90),
    "alakazam": (55, 50, 45, 135, 95, 120),
    "flamigo": (82, 115, 74, 75, 64, 90),
    "kilowattrel": (70, 70, 60, 105, 60, 125),
    "irontreads": (90, 112, 120, 72, 70, 106),
    "ironjugulis": (94, 80, 86, 122, 80, 108),
    "ironboulder": (90, 120, 80, 68, 108, 124),
    "okidogi": (88, 128, 115, 58, 86, 80),
    "tsareena": (72, 120, 98, 50, 98, 72),
    "mienshao": (65, 125, 60, 95, 60, 105),
    "scrafty": (65, 90, 115, 45, 115, 58),
    "conkeldurr": (105, 140, 95, 55, 65, 45),
    "dusclops": (40, 70, 130, 60, 130, 25),
    "azumarill": (100, 50, 80, 60, 80, 50),
    "empoleon": (84, 86, 88, 111, 101, 60),
    "swampert": (100, 110, 90, 85, 90, 60),
    "skeledirge": (104, 75, 100, 110, 75, 66),
    "meowscarada": (76, 110, 70, 81, 70, 123),
    "chandelure": (60, 55, 90, 145, 90, 80),
    "rhyperior": (115, 140, 130, 55, 55, 40),
    "latias": (80, 80, 90, 110, 130, 110),
    "latios": (80, 90, 80, 130, 110, 110),
    "moltresgalar": (90, 85, 90, 100, 125, 90),
    "articuno": (90, 85, 100, 95, 125, 85),
    "abomasnow": (90, 92, 75, 92, 85, 60),
    "jumpluff": (75, 55, 70, 55, 95, 110),
    "charizard": (78, 84, 78, 109, 85, 100),
    "venusaur": (80, 82, 83, 100, 100, 80),
    "blastoise": (79, 83, 100, 85, 105, 78),
    "gliscor": (75, 95, 125, 45, 75, 95),
    "araquanid": (68, 70, 92, 50, 132, 42),
}
_DEFAULT_BASE_STATS = (85, 95, 85, 95, 85, 85)


# Fallback metadata for Gen 9 VGC competitive moves. Live move metadata takes precedence.
# (type, category, base_power, accuracy_percent)
_MOVE_PROFILES: dict[str, tuple[str, str, int, int]] = {
    # Normal
    "bodyslam": ("normal", "physical", 85, 100),
    "boomburst": ("normal", "special", 140, 100),
    "bloodmoon": ("normal", "special", 140, 100),
    "doubleedge": ("normal", "physical", 120, 100),
    "explosion": ("normal", "physical", 250, 100),
    "extremespeed": ("normal", "physical", 80, 100),
    "facade": ("normal", "physical", 70, 100),
    "fakeout": ("normal", "physical", 40, 100),
    "feint": ("normal", "physical", 30, 100),
    "hypervoice": ("normal", "special", 90, 100),
    "populationbomb": ("normal", "physical", 20, 90),
    "quickattack": ("normal", "physical", 40, 100),
    "superfang": ("normal", "physical", 1, 90),
    "terablast": ("normal", "special", 80, 100),
    "terastarstorm": ("normal", "special", 120, 100),
    "triattack": ("normal", "special", 80, 100),
    "weatherball": ("normal", "special", 50, 100),
    # Fire
    "armorcannon": ("fire", "special", 120, 100),
    "bitterblade": ("fire", "physical", 90, 100),
    "burningjealousy": ("fire", "special", 70, 100),
    "eruption": ("fire", "special", 150, 100),
    "fireblast": ("fire", "special", 110, 85),
    "firepunch": ("fire", "physical", 75, 100),
    "flamethrower": ("fire", "special", 90, 100),
    "flareblitz": ("fire", "physical", 120, 100),
    "heatcrash": ("fire", "physical", 100, 100),
    "heatwave": ("fire", "special", 95, 90),
    "incinerate": ("fire", "special", 60, 100),
    "lavaplume": ("fire", "special", 80, 100),
    "mysticalfire": ("fire", "special", 75, 100),
    "overheat": ("fire", "special", 130, 90),
    "pyroball": ("fire", "physical", 120, 90),
    "sacredfire": ("fire", "physical", 100, 95),
    "searingshot": ("fire", "special", 100, 100),
    "temperflare": ("fire", "physical", 75, 100),
    "torchsong": ("fire", "special", 80, 100),
    # Water
    "aquacutter": ("water", "physical", 70, 100),
    "aquajet": ("water", "physical", 40, 100),
    "chillingwater": ("water", "special", 50, 100),
    "flipturn": ("water", "physical", 60, 100),
    "hydropump": ("water", "special", 110, 80),
    "hydrosteam": ("water", "special", 80, 100),
    "jetpunch": ("water", "physical", 60, 100),
    "liquidation": ("water", "physical", 85, 100),
    "muddywater": ("water", "special", 90, 85),
    "originpulse": ("water", "special", 110, 85),
    "scald": ("water", "special", 80, 100),
    "sparklingaria": ("water", "special", 90, 100),
    "steameruption": ("water", "special", 110, 95),
    "surf": ("water", "special", 90, 100),
    "surgingstrikes": ("water", "physical", 25, 100),
    "waterfall": ("water", "physical", 80, 100),
    "watershuriken": ("water", "special", 15, 100),
    "waterspout": ("water", "special", 150, 100),
    "wavecrash": ("water", "physical", 120, 100),
    # Electric
    "boltstrike": ("electric", "physical", 130, 85),
    "discharge": ("electric", "special", 80, 100),
    "electrodrift": ("electric", "special", 100, 100),
    "electroshot": ("electric", "special", 130, 100),
    "electroweb": ("electric", "special", 55, 95),
    "fusionbolt": ("electric", "physical", 100, 100),
    "overdrive": ("electric", "special", 80, 100),
    "paraboliccharge": ("electric", "special", 65, 100),
    "risingvoltage": ("electric", "special", 70, 100),
    "supercellslam": ("electric", "physical", 100, 95),
    "thunder": ("electric", "special", 110, 70),
    "thunderbolt": ("electric", "special", 90, 100),
    "thunderclap": ("electric", "special", 70, 100),
    "thunderpunch": ("electric", "physical", 75, 100),
    "voltswitch": ("electric", "special", 70, 100),
    "wildboltstorm": ("electric", "special", 100, 80),
    "wildcharge": ("electric", "physical", 90, 100),
    "zingzap": ("electric", "physical", 80, 100),
    # Grass
    "bulletseed": ("grass", "physical", 25, 100),
    "energyball": ("grass", "special", 90, 100),
    "flowertrick": ("grass", "physical", 70, 100),
    "gigadrain": ("grass", "special", 75, 100),
    "grassknot": ("grass", "special", 80, 100),
    "grassyglide": ("grass", "physical", 55, 100),
    "hornleech": ("grass", "physical", 75, 100),
    "ivycudgel": ("grass", "physical", 100, 100),
    "leafblade": ("grass", "physical", 90, 100),
    "leafstorm": ("grass", "special", 130, 90),
    "matchagotcha": ("grass", "special", 80, 90),
    "petalblizzard": ("grass", "physical", 90, 100),
    "powerwhip": ("grass", "physical", 120, 85),
    "razorleaf": ("grass", "physical", 55, 95),
    "seedbomb": ("grass", "physical", 80, 100),
    "solarbeam": ("grass", "special", 120, 100),
    "woodhammer": ("grass", "physical", 120, 100),
    # Ice
    "avalanche": ("ice", "physical", 60, 100),
    "blizzard": ("ice", "special", 110, 70),
    "freezedry": ("ice", "special", 70, 100),
    "glaciallance": ("ice", "physical", 120, 100),
    "glaciate": ("ice", "special", 65, 95),
    "icebeam": ("ice", "special", 90, 100),
    "icepunch": ("ice", "physical", 75, 100),
    "iceshard": ("ice", "physical", 40, 100),
    "icespinner": ("ice", "physical", 80, 100),
    "iciclecrash": ("ice", "physical", 85, 90),
    "iciclespear": ("ice", "physical", 25, 100),
    "icywind": ("ice", "special", 55, 95),
    "tripleaxel": ("ice", "physical", 20, 90),
    # Fighting
    "aurasphere": ("fighting", "special", 80, 100),
    "bodypress": ("fighting", "physical", 80, 100),
    "brickbreak": ("fighting", "physical", 75, 100),
    "closecombat": ("fighting", "physical", 120, 100),
    "collisioncourse": ("fighting", "physical", 100, 100),
    "drainpunch": ("fighting", "physical", 75, 100),
    "focusblast": ("fighting", "special", 120, 70),
    "hammerarm": ("fighting", "physical", 100, 90),
    "lowkick": ("fighting", "physical", 80, 100),
    "machpunch": ("fighting", "physical", 40, 100),
    "sacredsword": ("fighting", "physical", 90, 100),
    "secretsword": ("fighting", "special", 85, 100),
    "superpower": ("fighting", "physical", 120, 100),
    "thunderouskick": ("fighting", "physical", 90, 100),
    "upperhand": ("fighting", "physical", 65, 100),
    "vacuumwave": ("fighting", "special", 40, 100),
    # Poison
    "acidspray": ("poison", "special", 40, 100),
    "clearsmog": ("poison", "special", 50, 100),
    "direclaw": ("poison", "physical", 80, 100),
    "gunkshot": ("poison", "physical", 120, 80),
    "malignantchain": ("poison", "special", 100, 100),
    "mortalspin": ("poison", "physical", 30, 100),
    "poisonjab": ("poison", "physical", 80, 100),
    "sludgebomb": ("poison", "special", 90, 100),
    "sludgewave": ("poison", "special", 95, 100),
    # Ground
    "bonemerang": ("ground", "physical", 50, 90),
    "bulldoze": ("ground", "physical", 60, 100),
    "earthpower": ("ground", "special", 90, 100),
    "earthquake": ("ground", "physical", 100, 100),
    "headlongrush": ("ground", "physical", 120, 100),
    "highhorsepower": ("ground", "physical", 95, 95),
    "precipiceblades": ("ground", "physical", 120, 85),
    "sandsearstorm": ("ground", "special", 100, 80),
    "scorchingsands": ("ground", "special", 70, 100),
    "stompingtantrum": ("ground", "physical", 75, 100),
    "thousandarrows": ("ground", "physical", 90, 100),
    # Flying
    "acrobatics": ("flying", "physical", 55, 100),
    "aeroblast": ("flying", "special", 100, 95),
    "aircutter": ("flying", "special", 60, 95),
    "airslash": ("flying", "special", 75, 95),
    "bleakwindstorm": ("flying", "special", 100, 80),
    "bravebird": ("flying", "physical", 120, 100),
    "dragonascent": ("flying", "physical", 120, 100),
    "dualwingbeat": ("flying", "physical", 40, 90),
    "hurricane": ("flying", "special", 110, 70),
    # Psychic
    "expandingforce": ("psychic", "special", 80, 100),
    "freezingglare": ("psychic", "special", 90, 100),
    "luminacrash": ("psychic", "special", 80, 100),
    "photongeyser": ("psychic", "special", 100, 100),
    "psyblade": ("psychic", "physical", 80, 100),
    "psychic": ("psychic", "special", 90, 100),
    "psychicfangs": ("psychic", "physical", 85, 100),
    "psychicnoise": ("psychic", "special", 75, 100),
    "psyshock": ("psychic", "special", 80, 100),
    "psystrike": ("psychic", "special", 100, 100),
    "twinbeam": ("psychic", "special", 40, 100),
    "zenheadbutt": ("psychic", "physical", 80, 90),
    # Bug
    "bugbuzz": ("bug", "special", 90, 100),
    "firstimpression": ("bug", "physical", 90, 100),
    "leechlife": ("bug", "physical", 80, 100),
    "pinmissile": ("bug", "physical", 25, 95),
    "pollenpuff": ("bug", "special", 90, 100),
    "strugglebug": ("bug", "special", 50, 100),
    "uturn": ("bug", "physical", 70, 100),
    "xscissor": ("bug", "physical", 80, 100),
    # Rock
    "accelerock": ("rock", "physical", 40, 100),
    "diamondstorm": ("rock", "physical", 100, 95),
    "headsmash": ("rock", "physical", 150, 80),
    "meteorbeam": ("rock", "special", 120, 90),
    "mightycleave": ("rock", "physical", 95, 100),
    "powergem": ("rock", "special", 80, 100),
    "rockblast": ("rock", "physical", 25, 90),
    "rockslide": ("rock", "physical", 75, 90),
    "saltcure": ("rock", "physical", 40, 100),
    "stoneedge": ("rock", "physical", 100, 80),
    # Ghost
    "astralbarrage": ("ghost", "special", 120, 100),
    "bittermalice": ("ghost", "special", 75, 100),
    "hex": ("ghost", "special", 65, 100),
    "moongeistbeam": ("ghost", "special", 100, 100),
    "phantomforce": ("ghost", "physical", 90, 100),
    "poltergeist": ("ghost", "physical", 110, 90),
    "ragefist": ("ghost", "physical", 50, 100),
    "shadowball": ("ghost", "special", 80, 100),
    "shadowclaw": ("ghost", "physical", 70, 100),
    "shadowsneak": ("ghost", "physical", 40, 100),
    # Dragon
    "breakingswipe": ("dragon", "physical", 60, 100),
    "clangingscales": ("dragon", "special", 110, 100),
    "dracometeor": ("dragon", "special", 130, 90),
    "dragonclaw": ("dragon", "physical", 80, 100),
    "dragondarts": ("dragon", "physical", 50, 100),
    "dragonenergy": ("dragon", "special", 150, 100),
    "dragonpulse": ("dragon", "special", 85, 100),
    "dynamaxcannon": ("dragon", "special", 100, 100),
    "ficklebeam": ("dragon", "special", 80, 100),
    "glaiverush": ("dragon", "physical", 120, 100),
    "outrage": ("dragon", "physical", 120, 100),
    "scaleshot": ("dragon", "physical", 25, 90),
    "spacialrend": ("dragon", "special", 100, 95),
    # Dark
    "crunch": ("dark", "physical", 80, 100),
    "darkestlariat": ("dark", "physical", 85, 100),
    "darkpulse": ("dark", "special", 80, 100),
    "fierywrath": ("dark", "special", 90, 100),
    "foulplay": ("dark", "physical", 95, 100),
    "knockoff": ("dark", "physical", 65, 100),
    "kowtowcleave": ("dark", "physical", 85, 100),
    "lashout": ("dark", "physical", 75, 100),
    "nightdaze": ("dark", "special", 85, 95),
    "ruination": ("dark", "special", 1, 90),
    "snarl": ("dark", "special", 55, 95),
    "suckerpunch": ("dark", "physical", 70, 100),
    "throatchop": ("dark", "physical", 80, 100),
    "wickedblow": ("dark", "physical", 75, 100),
    # Steel
    "behemothbash": ("steel", "physical", 100, 100),
    "behemothblade": ("steel", "physical", 100, 100),
    "bulletpunch": ("steel", "physical", 40, 100),
    "flashcannon": ("steel", "special", 80, 100),
    "gigatonhammer": ("steel", "physical", 160, 100),
    "hardpress": ("steel", "physical", 100, 100),
    "heavyslam": ("steel", "physical", 100, 100),
    "ironhead": ("steel", "physical", 80, 100),
    "makeitrain": ("steel", "special", 120, 100),
    "meteormash": ("steel", "physical", 90, 90),
    "smartstrike": ("steel", "physical", 70, 100),
    "steelbeam": ("steel", "special", 140, 95),
    "sunsteelstrike": ("steel", "physical", 100, 100),
    "tachyoncutter": ("steel", "special", 50, 100),
    # Fairy
    "alluringvoice": ("fairy", "special", 80, 100),
    "dazzlinggleam": ("fairy", "special", 80, 100),
    "drainingkiss": ("fairy", "special", 50, 100),
    "fleurcannon": ("fairy", "special", 130, 90),
    "mistyexplosion": ("fairy", "special", 100, 100),
    "moonblast": ("fairy", "special", 95, 100),
    "playrough": ("fairy", "physical", 90, 90),
    "spiritbreak": ("fairy", "physical", 75, 100),
    "springtidestorm": ("fairy", "special", 100, 80),
}

RECOIL_FRACTIONS = dict.fromkeys(
    ("flareblitz", "bravebird", "woodhammer", "wavecrash", "doubleedge"), 1 / 3,
) | {"wildcharge": 1 / 4, "headsmash": 1 / 2, "headcharge": 1 / 4}


def move_profile(move: dict[str, Any] | str) -> tuple[str, str, float, float]:
    """Return ``(move_type, category, base_power, hit_probability)``.

    Normalizes both percentage accuracies (``100``, ``95``, ``80``) and fractional
    probabilities (``1.0``, ``0.95``, ``0.8``) used by live Showdown/poke-env payloads.
    """
    if isinstance(move, str):
        move = {"move_id": move}
    mid = normalize_id(move.get("move_id") or move.get("id") or move.get("name"))
    mtype, category, power, accuracy = _MOVE_PROFILES.get(mid, ("", "status", 0, 100))
    bp = float(move.get("base_power", move.get("basePower", power)) or 0)
    acc = move.get("accuracy", accuracy)
    if acc is True or acc is None:
        chance = 1.0
    elif isinstance(acc, bool):
        chance = 0.0
    else:
        acc_val = float(acc)
        if acc_val <= 0.0:
            chance = 0.0
        elif acc_val <= 1.0:
            # Live server sends fractional probabilities (1.0, 0.95, 0.80, ...).
            chance = acc_val
        else:
            chance = min(1.0, acc_val / 100.0)
    card_type = move.get("type") if move.get("type") != "move" else None
    resolved_type = normalize_type(move.get("move_type") or card_type or mtype)
    resolved_cat = str(
        move.get("category") or (category if power else ("physical" if bp else "status"))
    ).lower()
    return resolved_type, resolved_cat, bp, chance


def hp_percent(mon: dict[str, Any] | None) -> float | None:
    if not mon:
        return None
    # Team Preview / unrevealed opponent placeholders report max_hp=0, current_hp=0, current_hp_fraction=0.
    max_hp_raw = mon.get("max_hp", mon.get("maxhp"))
    if isinstance(max_hp_raw, (int, float)) and not isinstance(max_hp_raw, bool) and max_hp_raw == 0 and not mon.get("fainted"):
        return None
    for key in ("current_hp_fraction", "hp_fraction", "hp_pct", "hp_percent"):
        value = mon.get(key)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            return float(value) * (100.0 if key.endswith("_fraction") else 1.0)
    current = mon.get("hp", mon.get("current_hp"))
    maximum = mon.get("max_hp", mon.get("maxhp"))
    if isinstance(current, (float, int)) and isinstance(maximum, (float, int)) and maximum > 0:
        return 100.0 * current / maximum
    if isinstance(current, str) and "/" in current:
        try:
            current_hp, max_hp = map(float, current.split()[0].split("/"))
            return 100.0 * current_hp / max_hp if max_hp > 0 else None
        except ValueError:
            pass
    return None


def base_stats_for(species: str | None) -> tuple[int, int, int, int, int, int]:
    key = normalize_id(species)
    if key in SPECIES_BASE_STATS:
        return SPECIES_BASE_STATS[key]
    if species and "-" in str(species):
        base = normalize_id(str(species).split("-", 1)[0])
        if base in SPECIES_BASE_STATS:
            return SPECIES_BASE_STATS[base]
    return _DEFAULT_BASE_STATS


def level50_stat(
    base: int, *, is_hp: bool = False, ev: int = 84, iv: int = 31, nature: float = 1.0, level: int = 50,
) -> int:
    """Compute a Level-50 (or custom level) Pokémon stat from base stat, EV, IV, and nature."""
    if is_hp:
        if base == 1:  # Shedinja
            return 1
        return ((2 * base + iv + ev // 4) * level) // 100 + level + 10
    raw = ((2 * base + iv + ev // 4) * level) // 100 + 5
    return int(raw * nature)


def stage_multiplier(stage: int) -> float:
    s = max(-6, min(6, int(stage)))
    return (2.0 + s) / 2.0 if s >= 0 else 2.0 / (2.0 - s)


def _nature_multiplier(nature_name: Any, stat_key: str) -> float:
    nid = normalize_id(str(nature_name or ""))
    up, down = NATURES.get(nid, (None, None))
    if stat_key == up:
        return 1.1
    if stat_key == down:
        return 0.9
    return 1.0


def extract_mon_stats(mon: dict[str, Any] | None, species_fallback: str | None = None) -> dict[str, int]:
    """Compute exact Level-50 stats when ``stats`` or Draft ``evs``/``nature`` exist, else VGC heuristic EVs."""
    sp = (mon.get("species") or mon.get("name")) if isinstance(mon, dict) else species_fallback
    b_hp, b_atk, b_def, b_spa, b_spd, b_spe = base_stats_for(str(sp or species_fallback or ""))
    bases = {"hp": b_hp, "atk": b_atk, "def": b_def, "spa": b_spa, "spd": b_spd, "spe": b_spe}

    if isinstance(mon, dict) and isinstance(mon.get("base_stats"), dict):
        for k in ("hp", "atk", "def", "spa", "spd", "spe"):
            val = mon["base_stats"].get(k)
            if isinstance(val, (int, float)) and val > 0:
                bases[k] = int(val)

    level = 50
    if isinstance(mon, dict) and isinstance(mon.get("level"), int) and 1 <= mon["level"] <= 100:
        level = mon["level"]

    evs_raw = mon.get("evs") if isinstance(mon, dict) and isinstance(mon.get("evs"), dict) else None
    ivs_raw = mon.get("ivs") if isinstance(mon, dict) and isinstance(mon.get("ivs"), dict) else {}
    nature_raw = mon.get("nature") if isinstance(mon, dict) else None
    has_explicit_spread = bool(evs_raw) or (normalize_id(str(nature_raw or "")) in NATURES)

    if has_explicit_spread:
        est: dict[str, int] = {}
        for k in ("hp", "atk", "def", "spa", "spd", "spe"):
            ev = int((evs_raw or {}).get(k, 0) or 0)
            iv = int(ivs_raw.get(k, 31) if ivs_raw.get(k) is not None else 31)
            nat = 1.0 if k == "hp" else _nature_multiplier(nature_raw, k)
            est[k] = level50_stat(bases[k], is_hp=(k == "hp"), ev=ev, iv=iv, nature=nat, level=level)
    else:
        # Role-based competitive VGC fallback EVs when OTS spread is unavailable (e.g. opponent Pick #1).
        sp_id = normalize_id(str(sp or species_fallback or ""))
        bulky_support = sp_id in {
            "incineroar", "amoonguss", "cresselia", "porygon2", "grimmsnarl", "klefki",
            "indeedeef", "farigiraf", "wochien", "tinglu", "milotic", "dusclops",
            "sinistcha", "clefairy", "clefable", "gastrodon", "toxapex", "umbreon",
            "screamtail", "suicune", "corviknight",
        }
        if bulky_support:
            spd_heavy = bases["spd"] >= bases["def"] and sp_id not in {"amoonguss", "milotic", "corviknight", "gastrodon"}
            est = {
                "hp": level50_stat(bases["hp"], is_hp=True, ev=244, level=level),
                "atk": level50_stat(bases["atk"], ev=4, level=level),
                "def": level50_stat(bases["def"], ev=60 if spd_heavy else 188, nature=1.0 if spd_heavy else 1.1, level=level),
                "spa": level50_stat(bases["spa"], ev=4, level=level),
                "spd": level50_stat(bases["spd"], ev=204 if spd_heavy else 76, nature=1.1 if spd_heavy else 1.0, level=level),
                "spe": level50_stat(bases["spe"], ev=4, level=level),
            }
        else:
            est = {
                "hp": level50_stat(bases["hp"], is_hp=True, ev=100, level=level),
                "atk": level50_stat(bases["atk"], ev=252 if bases["atk"] >= bases["spa"] else 0, nature=1.05 if bases["atk"] >= bases["spa"] else 1.0, level=level),
                "def": level50_stat(bases["def"], ev=60, level=level),
                "spa": level50_stat(bases["spa"], ev=252 if bases["spa"] > bases["atk"] else 0, nature=1.05 if bases["spa"] > bases["atk"] else 1.0, level=level),
                "spd": level50_stat(bases["spd"], ev=60, level=level),
                "spe": level50_stat(bases["spe"], ev=252 if bases["spe"] >= 80 else 4, nature=1.05 if bases["spe"] >= 95 else 1.0, level=level),
            }

    if isinstance(mon, dict):
        stats_raw = mon.get("stats")
        if isinstance(stats_raw, dict):
            for k in ("hp", "atk", "def", "spa", "spd", "spe"):
                val = stats_raw.get(k)
                if isinstance(val, (int, float)) and val > 0:
                    est[k] = int(val)
        mx = mon.get("max_hp") or mon.get("maxhp")
        # Never mistake Showdown's opponent HP-percentage scale (max_hp == 100) for actual Level-50 HP!
        is_opp_pct = bool(mon.get("_is_opponent")) or (
            isinstance(mx, (int, float)) and int(mx) == 100 and est["hp"] > 115
        )
        if isinstance(mx, (int, float)) and not isinstance(mx, bool) and mx > 30 and not is_opp_pct:
            est["hp"] = int(mx)
    return est


def extract_boosts(mon: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(mon, dict):
        return {}
    raw = mon.get("boosts") or mon.get("stat_stages") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k).lower(): int(v) for k, v in raw.items() if isinstance(v, (int, float))}


def paradox_boost_stat(
    mon: dict[str, Any] | None,
    stats: dict[str, int],
    *,
    weather: str = "",
    terrain: str = "",
) -> str | None:
    """Return the stat boosted by Protosynthesis / Quark Drive if active, else ``None``."""
    if not isinstance(mon, dict):
        return None
    ability = normalize_id(mon.get("ability"))
    if ability not in ("protosynthesis", "quarkdrive"):
        return None
    item = normalize_id(mon.get("item"))
    w = normalize_id(weather)
    t = normalize_id(terrain)
    active = bool(mon.get("_paradox_active")) or item == "boosterenergy"
    if ability == "protosynthesis" and ("sun" in w or "drought" in w):
        active = True
    elif ability == "quarkdrive" and "electric" in t:
        active = True
    if not active:
        return None
    boosts = extract_boosts(mon)
    order = ("atk", "def", "spa", "spd", "spe")
    best_stat = max(
        order,
        key=lambda k: (stats.get(k, 0) * stage_multiplier(boosts.get(k, 0)), -order.index(k)),
    )
    return best_stat


def move_priority(
    move_id: str, *, attacker_ability: str = "", category: str = "", terrain: str = "",
    attacker: dict[str, Any] | None = None, attacker_types: Iterable[str] = (),
) -> int:
    mid = normalize_id(move_id)
    if mid == "grassyglide":
        return int("grass" in normalize_id(terrain) and is_grounded(attacker, attacker_types))
    prio = MOVE_PRIORITY.get(mid, 0)
    if normalize_id(attacker_ability) == "prankster" and str(category).lower().startswith("stat"):
        prio += 1
    hp = hp_percent(attacker)
    if normalize_id(attacker_ability) == "galewings" and (hp is None or hp >= 99.9) and mid in (
        "tailwind", "bravebird", "hurricane", "acrobatics", "dualwingbeat", "airslash", "bleakwindstorm",
    ):
        prio += 1
    return prio


def effective_speed(
    mon: dict[str, Any] | None,
    *,
    species_fallback: str | None = None,
    has_tailwind: bool = False,
    weather: str = "",
    terrain: str = "",
) -> int:
    """Compute effective speed incorporating EVs/nature, stages, Choice Scarf, Paradox boost, Tailwind, Paralysis, and weather."""
    stats = extract_mon_stats(mon, species_fallback)
    spe = float(stats["spe"])
    boosts = extract_boosts(mon)
    spe *= stage_multiplier(boosts.get("spe", 0))

    item = normalize_id(mon.get("item")) if isinstance(mon, dict) else ""
    ability = normalize_id(mon.get("ability")) if isinstance(mon, dict) else ""
    status = normalize_id(mon.get("status")) if isinstance(mon, dict) else ""
    w = normalize_id(weather)

    if paradox_boost_stat(mon, stats, weather=weather, terrain=terrain) == "spe":
        spe *= 1.5
    if item == "choicescarf":
        spe *= 1.5
    if has_tailwind:
        spe *= 2.0
    if status in ("par", "paralysis", "paralyzed"):
        spe *= 0.5
    if ability == "swiftswim" and ("rain" in w or "drizzle" in w):
        spe *= 2.0
    elif ability == "chlorophyll" and ("sun" in w or "drought" in w):
        spe *= 2.0
    elif ability == "sandrush" and "sand" in w:
        spe *= 2.0
    elif ability == "slushrush" and ("snow" in w or "hail" in w):
        spe *= 2.0
    elif ability == "surgesurfer" and "electric" in normalize_id(terrain):
        spe *= 2.0
    return max(1, int(round(spe)))


def is_grounded(mon: dict[str, Any] | None, types: Iterable[str]) -> bool:
    tset = {normalize_type(t) for t in types}
    if "flying" in tset:
        return False
    ability = normalize_id(mon.get("ability")) if isinstance(mon, dict) else ""
    item = normalize_id(mon.get("item")) if isinstance(mon, dict) else ""
    if ability == "levitate" or item == "airballoon":
        return False
    return True


# Abilities that turn Normal-type moves into another type with a 1.2x power boost.
ATE_ABILITIES = {"pixilate": "fairy", "aerilate": "flying", "refrigerate": "ice", "galvanize": "electric"}


def ate_converted_type(move_id: str, move_type: str | None, attacker: dict[str, Any] | None) -> str | None:
    """Return the converted type for a Normal move used by a Pixilate/Aerilate/etc. user, else None."""
    if not isinstance(attacker, dict) or normalize_type(move_type) != "normal":
        return None
    if normalize_id(move_id) in ("weatherball", "terrainpulse", "naturalgift", "judgment", "multiattack", "technoblast"):
        return None
    return ATE_ABILITIES.get(normalize_id(attacker.get("ability")))


def check_move_immunity(
    move_id: str,
    move_type: str | None,
    category: str,
    attacker: dict[str, Any] | None,
    defender: dict[str, Any] | None,
    defender_types: Iterable[str],
    *,
    terrain: str = "",
    opposing_abilities: Iterable[str] = (),
    attacker_types: Iterable[str] = (),
    opposing_target: bool = True,
) -> str | None:
    """Return a short immunity reason string if the move is blocked/0x, else ``None``."""
    mid = normalize_id(move_id)
    mtype = normalize_type(ate_converted_type(mid, move_type, attacker) or move_type)
    cat = str(category or "").lower()
    atk_ab = normalize_id(attacker.get("ability")) if isinstance(attacker, dict) else ""
    def_ab = normalize_id(defender.get("ability")) if isinstance(defender, dict) else ""
    def_item = normalize_id(defender.get("item")) if isinstance(defender, dict) else ""
    def_tset = {normalize_type(t) for t in defender_types if normalize_type(t)}
    opp_abs = {normalize_id(a) for a in opposing_abilities if a}
    ignores_ability = atk_ab in ("moldbreaker", "teravolt", "turboblaze")

    # Priority blocks (Psychic Terrain, Armor Tail, Dazzling, Queenly Majesty)
    prio = move_priority(
        mid, attacker_ability=atk_ab, category=cat, terrain=terrain,
        attacker=attacker, attacker_types=attacker_types,
    )
    if opposing_target and prio > 0 and mid not in (
        "protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
        "silktrap", "burningbulwark", "wideguard", "quickguard", "helpinghand",
        "followme", "ragepowder", "allyswitch", "tailwind", "lightscreen", "reflect", "auroraveil",
    ):
        if not ignores_ability and (opp_abs & PRIORITY_BLOCKING_ABILITIES):
            return "IMMUNE[PriorityBlocked]"
        if "psychic" in normalize_id(terrain) and is_grounded(defender, def_tset):
            return "IMMUNE[PsychicTerrain]"

    # Powder moves vs Grass / Overcoat / Safety Goggles
    if mid in POWDER_MOVES:
        if "grass" in def_tset:
            return "IMMUNE[Grass]"
        if (def_ab == "overcoat" and not ignores_ability) or def_item == "safetygoggles":
            return f"IMMUNE[{def_ab or def_item}]"

    # Soundproof & Bulletproof
    if not ignores_ability:
        if def_ab == "soundproof" and mid in SOUND_MOVES:
            return "IMMUNE[Soundproof]"
        if def_ab == "bulletproof" and mid in BALL_BOMB_MOVES:
            return "IMMUNE[Bulletproof]"

    if mid in {"spore", "sleeppowder", "hypnosis", "yawn", "darkvoid"}:
        status = normalize_id(defender.get("status")) if defender else ""
        if status not in ("", "none", "ok", "healthy", "null"):
            return "IMMUNE[AlreadyStatused]"
        if not ignores_ability and def_ab in ("insomnia", "vitalspirit", "purifyingsalt", "comatose"):
            return f"IMMUNE[{def_ab}]"
        if any(t in normalize_id(terrain) for t in ("electric", "misty")) and is_grounded(defender, def_tset):
            return "IMMUNE[TerrainPreventsSleep]"
    if mid in {"thunderwave", "willowisp", "glare", "toxic"}:
        status = normalize_id(defender.get("status")) if defender else ""
        if status not in ("", "none", "ok", "healthy", "null"):
            return "IMMUNE[AlreadyStatused]"
        if ((mid == "thunderwave" and def_tset & {"electric", "ground"})
                or (mid == "glare" and "electric" in def_tset)
                or (mid == "willowisp" and "fire" in def_tset)
                or (mid == "toxic" and atk_ab != "corrosion" and def_tset & {"poison", "steel"})):
            return "IMMUNE[Type]"
        if mid == "willowisp" and not ignores_ability and def_ab in ("thermalexchange", "waterveil", "waterbubble"):
            return f"IMMUNE[{def_ab}]"
        if not ignores_ability and def_ab == "purifyingsalt":
            return "IMMUNE[PurifyingSalt]"
        if "misty" in normalize_id(terrain) and is_grounded(defender, def_tset):
            return "IMMUNE[TerrainPreventsStatus]"

    if mid == "leechseed" and "grass" in def_tset:
        return "IMMUNE[Grass]"

    if mid == "taunt" and not ignores_ability and def_ab in ("oblivious", "aromaveil"):
        return f"IMMUNE[{def_ab}]"

    # Status move blocks (Good as Gold, Magic Bounce, Prankster vs Dark)
    if cat.startswith("stat"):
        if not ignores_ability and def_ab == "goodasgold":
            return "IMMUNE[GoodAsGold]"
        if opposing_target and not ignores_ability and def_ab == "magicbounce" and mid in MAGIC_BOUNCE_REFLECTED:
            return "IMMUNE[MagicBounce!]"
        if opposing_target and atk_ab == "prankster" and "dark" in def_tset:
            return "IMMUNE[PranksterVsDark]"
        return None

    # Damaging move type immunities
    if mtype:
        if type_effectiveness(mtype, def_tset) == 0.0:
            # Scrappy / Mind's Eye ignore Normal/Fighting vs Ghost; Thousand Arrows hits Flying
            if mid == "thousandarrows" and "flying" in def_tset:
                pass
            elif not (atk_ab in ("scrappy", "mindseye") and mtype in ("normal", "fighting") and "ghost" in def_tset):
                return "IMMUNE[Type]"
        if not ignores_ability and def_ab in ABILITY_TYPE_IMMUNITY and mtype in ABILITY_TYPE_IMMUNITY[def_ab]:
            return f"IMMUNE[{def_ab}]"
        if mtype == "ground" and mid != "thousandarrows" and def_item == "airballoon":
            return "IMMUNE[AirBalloon]"

    return None


def _effective_weather_ball_type(weather: str) -> tuple[str, float]:
    w = normalize_id(weather)
    if "sun" in w or "drought" in w:
        return "fire", 100.0
    if "rain" in w or "drizzle" in w:
        return "water", 100.0
    if "snow" in w or "hail" in w:
        return "ice", 100.0
    if "sand" in w:
        return "rock", 100.0
    return "normal", 50.0


def estimate_damage_pct(
    *,
    move_id: str,
    base_power: float,
    move_type: str | None,
    category: str,
    attacker: dict[str, Any] | None,
    attacker_types: Iterable[str],
    defender: dict[str, Any] | None,
    defender_types: Iterable[str],
    is_spread: bool = False,
    weather: str = "",
    terrain: str = "",
    opposing_abilities: Iterable[str] = (),
    all_field_abilities: Iterable[str] = (),
    opposing_target: bool = True,
    defender_side_conditions: Iterable[str] = (),
    defender_active_count: int = 2,
) -> tuple[int, int, str]:
    """Estimate Gen 9 doubles damage as ``(min_pct, max_pct, tag)``."""
    mid = normalize_id(move_id)
    cat = str(category or "").lower()
    mtype = normalize_type(move_type)
    bp = float(base_power)

    # Weather Ball dynamically changes type & doubles BP in weather
    if mid == "weatherball":
        wb_type, wb_bp = _effective_weather_ball_type(weather)
        mtype = wb_type
        bp = wb_bp

    ate_type = ate_converted_type(mid, mtype, attacker)
    if ate_type and bp > 0:
        mtype = ate_type
        bp *= 1.2

    if bp <= 0 or cat.startswith("stat"):
        imm = check_move_immunity(
            mid, mtype, cat, attacker, defender, defender_types,
            terrain=terrain, opposing_abilities=opposing_abilities,
            attacker_types=attacker_types, opposing_target=opposing_target,
        )
        return (0, 0, imm or "STATUS")

    imm = check_move_immunity(
        mid, mtype, cat, attacker, defender, defender_types,
        terrain=terrain, opposing_abilities=opposing_abilities,
        attacker_types=attacker_types, opposing_target=opposing_target,
    )
    if imm:
        return (0, 0, imm)

    # Fixed half-HP moves (Ruination, Super Fang)
    if mid in ("ruination", "superfang"):
        rem_hp = hp_percent(defender)
        rem_hp = 100.0 if rem_hp is None else rem_hp
        half = max(1, int(round(rem_hp * 0.5)))
        return (half, half, f"{half}-{half}% 2HKO")

    atk_tset = {normalize_type(t) for t in attacker_types if normalize_type(t)}
    def_tset = {normalize_type(t) for t in defender_types if normalize_type(t)}
    atk_ab = normalize_id(attacker.get("ability")) if isinstance(attacker, dict) else ""
    def_ab = normalize_id(defender.get("ability")) if isinstance(defender, dict) else ""
    atk_item = normalize_id(attacker.get("item")) if isinstance(attacker, dict) else ""
    def_item = normalize_id(defender.get("item")) if isinstance(defender, dict) else ""
    atk_status = normalize_id(attacker.get("status")) if isinstance(attacker, dict) else ""
    def_status = normalize_id(defender.get("status")) if isinstance(defender, dict) else ""
    field_abs = {normalize_id(a) for a in all_field_abilities if a}
    def_conds = {normalize_id(c) for c in defender_side_conditions if c}
    ignores_ability = atk_ab in ("moldbreaker", "teravolt", "turboblaze")

    matchup_types = def_tset
    if atk_ab in {"scrappy", "mindseye"} and mtype in {"normal", "fighting"}:
        matchup_types = def_tset - {"ghost"}
    elif mid == "thousandarrows" and "flying" in matchup_types:
        matchup_types = matchup_types - {"flying"}

    if mid == "freezedry" and "water" in matchup_types:
        # Freeze-Dry is 2x super effective against Water!
        type_mult = 2.0 * type_effectiveness(mtype, matchup_types - {"water"})
    else:
        type_mult = type_effectiveness(mtype, matchup_types) if mtype else 1.0
    if type_mult == 0.0:
        return (0, 0, "IMMUNE[Type]")

    atk_stats = extract_mon_stats(attacker)
    def_stats = extract_mon_stats(defender)
    atk_boosts = dict(extract_boosts(attacker))
    def_boosts = dict(extract_boosts(defender))

    is_phys = cat.startswith("phys")
    always_crit = mid in ALWAYS_CRIT_MOVES
    raw_per_hit_bp = bp

    # Multi-hit and conditional base power adjustments
    if mid in ("iciclespear", "bulletseed", "rockblast", "scaleshot", "pinmissile", "watershuriken"):
        bp *= 4.5 if atk_item == "loadeddice" else 3.17
    elif mid == "surgingstrikes":
        bp *= 3.0
    elif mid in ("dualwingbeat", "tachyoncutter", "twinbeam", "bonemerang", "doublehit"):
        bp *= 2.0
    elif mid == "dragondarts" and defender_active_count <= 1:
        bp *= 2.0
    elif mid == "tripleaxel":
        bp *= 5.0  # Expected ~5x of 20BP = 100BP across 3 accuracy rolls
    elif mid == "populationbomb":
        bp *= 9.0 if atk_item == "widelens" else 6.0

    if mid == "expandingforce" and "psychic" in normalize_id(terrain) and is_grounded(attacker, atk_tset):
        bp *= 1.5
    if mid == "risingvoltage" and "electric" in normalize_id(terrain) and is_grounded(defender, def_tset):
        bp *= 2.0
    if mid == "electroshot":
        atk_boosts["spa"] = atk_boosts.get("spa", 0) + 1
    if mid == "knockoff" and def_item and def_item not in ("unknownitem", "none"):
        bp *= 1.5
    if mid == "acrobatics" and not atk_item:
        bp *= 2.0
    if mid == "facade" and atk_status not in ("", "none", "ok", "healthy", "null"):
        bp *= 2.0
    if mid == "hex" and def_status not in ("", "none", "ok", "healthy", "null"):
        bp *= 2.0
    if mid in {"eruption", "waterspout", "dragonenergy"} and hp_percent(attacker) is not None:
        bp = max(1.0, bp * float(hp_percent(attacker)) / 100.0)
    if atk_ab == "technician" and raw_per_hit_bp <= 60:
        bp *= 1.5
    if atk_ab == "sheerforce" and mid in {
        "earthpower", "sludgebomb", "icebeam", "flamethrower", "thunderbolt",
        "rockslide", "ironhead", "moonblast", "psychic", "shadowball", "flashcannon",
        "crunch", "waterfall", "liquidation", "flareblitz", "heatwave", "blizzard",
        "hurricane", "bleakwindstorm", "sandsearstorm", "wildboltstorm", "playrough",
        "iciclecrash", "body_slam", "bodyslam", "energyball", "darkpulse", "airslash",
        "mysticalfire", "spiritbreak", "icywind", "electroweb", "snarl",
    }:
        bp *= 1.3
    if atk_ab == "ironfist" and mid in PUNCH_MOVES:
        bp *= 1.2
    if atk_ab == "sharpness" and mid in SLICING_MOVES:
        bp *= 1.5
    if atk_ab == "strongjaw" and mid in BITING_MOVES:
        bp *= 1.5
    if atk_ab == "megalauncher" and mid in PULSE_MOVES:
        bp *= 1.5
    if atk_ab == "punkrock" and mid in SOUND_MOVES:
        bp *= 1.3
    if atk_ab == "toughclaws" and is_contact_move(mid, cat, atk_ab, atk_item):
        bp *= 1.3
    if atk_ab == "transistor" and mtype == "electric":
        bp *= 1.3
    if atk_ab == "dragonsmaw" and mtype == "dragon":
        bp *= 1.5
    if atk_ab == "waterbubble" and mtype == "water":
        bp *= 2.0
    if atk_ab in ("collisioncourse", "hadronengine", "orichalcumpulse"):
        pass  # Handled below where appropriate

    # Determine offensive & defensive stats (with Foul Play, Body Press, Psyshock, Unaware, Always-Crit)
    atk_paradox = paradox_boost_stat(attacker, atk_stats, weather=weather, terrain=terrain)
    def_paradox = paradox_boost_stat(defender, def_stats, weather=weather, terrain=terrain)

    if mid == "foulplay":
        atk_stage = def_boosts.get("atk", 0)
        if def_ab == "unaware" and not ignores_ability:
            atk_stage = 0
        if always_crit and atk_stage < 0:
            atk_stage = 0
        a_stat = float(def_stats["atk"]) * stage_multiplier(atk_stage)
        def_stage = 0 if atk_ab == "unaware" else def_boosts.get("def", 0)
        if always_crit and def_stage > 0:
            def_stage = 0
        d_stat = float(def_stats["def"]) * stage_multiplier(def_stage)
        uses_phys_def = True
    elif mid == "bodypress":
        atk_stage = 0 if (def_ab == "unaware" and not ignores_ability) else atk_boosts.get("def", 0)
        if always_crit and atk_stage < 0:
            atk_stage = 0
        a_stat = float(atk_stats["def"]) * stage_multiplier(atk_stage)
        if atk_paradox == "def":
            a_stat *= 1.3
        def_stage = 0 if atk_ab == "unaware" else def_boosts.get("def", 0)
        if always_crit and def_stage > 0:
            def_stage = 0
        d_stat = float(def_stats["def"]) * stage_multiplier(def_stage)
        uses_phys_def = True
    elif is_phys:
        atk_stage = 0 if (def_ab == "unaware" and not ignores_ability) else atk_boosts.get("atk", 0)
        if always_crit and atk_stage < 0:
            atk_stage = 0
        a_stat = float(atk_stats["atk"]) * stage_multiplier(atk_stage)
        def_stage = 0 if (atk_ab == "unaware" or mid in ("sacredsword", "darkestlariat")) else def_boosts.get("def", 0)
        if always_crit and def_stage > 0:
            def_stage = 0
        d_stat = float(def_stats["def"]) * stage_multiplier(def_stage)
        if atk_ab in ("hugepower", "purepower"):
            a_stat *= 2.0
        if atk_ab == "guts" and atk_status not in ("", "none", "ok", "healthy", "null"):
            a_stat *= 1.5
        if atk_ab == "orichalcumpulse" and ("sun" in normalize_id(weather) or "drought" in normalize_id(weather)):
            a_stat *= 1.3333
        if atk_paradox == "atk":
            a_stat *= 1.3
        if atk_item == "choiceband":
            a_stat *= 1.5
        if "tabletsofruin" in field_abs and atk_ab != "tabletsofruin":
            a_stat *= 0.75
        if "swordofruin" in field_abs and def_ab != "swordofruin":
            d_stat *= 0.75
        uses_phys_def = True
    else:
        atk_stage = 0 if (def_ab == "unaware" and not ignores_ability) else atk_boosts.get("spa", 0)
        if always_crit and atk_stage < 0:
            atk_stage = 0
        a_stat = float(atk_stats["spa"]) * stage_multiplier(atk_stage)
        if atk_ab == "hadronengine" and "electric" in normalize_id(terrain):
            a_stat *= 1.3333
        if atk_paradox == "spa":
            a_stat *= 1.3
        if atk_item == "choicespecs":
            a_stat *= 1.5
        if "vesselofruin" in field_abs and atk_ab != "vesselofruin":
            a_stat *= 0.75
        if mid in ("psyshock", "psystrike", "secretsword"):
            def_stage = 0 if atk_ab == "unaware" else def_boosts.get("def", 0)
            if always_crit and def_stage > 0:
                def_stage = 0
            d_stat = float(def_stats["def"]) * stage_multiplier(def_stage)
            if "swordofruin" in field_abs and def_ab != "swordofruin":
                d_stat *= 0.75
            uses_phys_def = True
        else:
            def_stage = 0 if atk_ab == "unaware" else def_boosts.get("spd", 0)
            if always_crit and def_stage > 0:
                def_stage = 0
            d_stat = float(def_stats["spd"]) * stage_multiplier(def_stage)
            if def_item == "assaultvest":
                d_stat *= 1.5
            if "beadsofruin" in field_abs and def_ab != "beadsofruin":
                d_stat *= 0.75
            uses_phys_def = False

    if uses_phys_def:
        if def_paradox == "def":
            d_stat *= 1.3
        if not ignores_ability and def_ab == "furcoat":
            d_stat *= 2.0
        if "snow" in normalize_id(weather) and "ice" in def_tset:
            d_stat *= 1.5
    else:
        if def_paradox == "spd":
            d_stat *= 1.3
        if "sand" in normalize_id(weather) and "rock" in def_tset:
            d_stat *= 1.5

    if def_item == "eviolite":
        d_stat *= 1.5

    # Level defaults to 50 for battle snapshots without draft details.
    level = (attacker or {}).get("level")
    level = level if type(level) is int and 1 <= level <= 100 else 50
    dmg = (((2 * level // 5 + 2) * bp * (a_stat / max(1.0, d_stat))) / 50.0) + 2.0

    # Spread multiplier in doubles (0.75x)
    if is_spread:
        dmg *= 0.75

    # Weather modifiers
    w = normalize_id(weather)
    if "sun" in w or "drought" in w:
        if mtype == "fire":
            dmg *= 1.5
        elif mtype == "water":
            dmg *= 1.5 if mid == "hydrosteam" else 0.5
    elif "rain" in w or "drizzle" in w:
        if mtype == "water":
            dmg *= 1.5
        elif mtype == "fire":
            dmg *= 0.5

    # Always-crit 1.5x
    if always_crit and not (def_ab in ("battlearmor", "shellarmor") and not ignores_ability):
        dmg *= 1.5

    # Terrain modifiers
    terr = normalize_id(terrain)
    if "grass" in terr:
        if mtype == "grass" and is_grounded(attacker, atk_tset):
            dmg *= 1.3
        if mid in ("earthquake", "bulldoze", "magnitude") and is_grounded(defender, def_tset):
            dmg *= 0.5
    elif "psychic" in terr and mtype == "psychic" and is_grounded(attacker, atk_tset):
        dmg *= 1.3
    elif "electric" in terr and mtype == "electric" and is_grounded(attacker, atk_tset):
        dmg *= 1.3
    elif "misty" in terr and mtype == "dragon" and is_grounded(defender, def_tset):
        dmg *= 0.5

    # STAB (1.5x, or 2.0x Adaptability)
    if mtype and mtype in atk_tset:
        dmg *= 2.0 if atk_ab == "adaptability" else 1.5

    # Type effectiveness
    dmg *= type_mult

    # Collision Course / Electro Drift 1.333x on super effective
    if mid in ("collisioncourse", "electrodrift") and type_mult >= 2.0:
        dmg *= 1.3333

    # Burn halves physical damage (except Facade / Guts)
    if is_phys and atk_status in ("brn", "burn", "burned") and atk_ab != "guts" and mid != "facade":
        dmg *= 0.5

    # Reflect / Light Screen / Aurora Veil (ignored by crits and Infiltrator)
    if not always_crit and atk_ab != "infiltrator" and def_conds:
        # The doubles format sets the screen multiplier even with one slot left.
        screen_mult = 2.0 / 3.0
        if is_phys and ("reflect" in def_conds or "auroraveil" in def_conds):
            dmg *= screen_mult
        elif not is_phys and ("lightscreen" in def_conds or "auroraveil" in def_conds):
            dmg *= screen_mult

    # Item & defender ability modifiers
    if atk_item == "lifeorb":
        dmg *= 1.3
    elif atk_item == "expertbelt" and type_mult >= 2.0:
        dmg *= 1.2
    elif mtype and TYPE_BOOST_ITEMS.get(atk_item) == mtype:
        dmg *= 1.2

    if mtype and type_mult >= 2.0 and RESIST_BERRIES.get(def_item) == mtype:
        dmg *= 0.5

    if not ignores_ability:
        if def_ab == "thickfat" and mtype in ("fire", "ice"):
            dmg *= 0.5
        if def_ab == "purifyingsalt" and mtype == "ghost":
            dmg *= 0.5
        if def_ab == "waterbubble" and mtype == "fire":
            dmg *= 0.5
        if def_ab == "icescales" and not is_phys:
            dmg *= 0.5
        if def_ab == "punkrock" and mid in SOUND_MOVES:
            dmg *= 0.5
        if def_ab == "fluffy":
            if mtype == "fire":
                dmg *= 2.0
            if is_contact_move(mid, cat, atk_ab, atk_item):
                dmg *= 0.5
        if def_ab in ("filter", "solidrock", "prismarmor") and type_mult >= 2.0:
            dmg *= 0.75
        def_hp_cur = hp_percent(defender)
        if def_ab in ("multiscale", "shadowshield") and (def_hp_cur is None or def_hp_cur >= 99.9):
            dmg *= 0.5

    def_max_hp = max(1.0, float(def_stats["hp"]))
    min_pct = int(round((dmg * 0.85 / def_max_hp) * 100.0))
    max_pct = int(round((dmg * 1.00 / def_max_hp) * 100.0))
    rem_hp = hp_percent(defender)
    if rem_hp is None:
        rem_hp = 100.0

    # Focus Sash / Sturdy only activates at full HP and does NOT block multi-hit KOs
    is_multi_hit = mid in (
        "iciclespear", "bulletseed", "rockblast", "scaleshot", "pinmissile",
        "watershuriken", "surgingstrikes", "dualwingbeat", "tachyoncutter",
        "twinbeam", "bonemerang", "doublehit", "tripleaxel", "populationbomb",
    )
    sash_note = ""
    if rem_hp >= 99.9 and max_pct >= 100 and not is_multi_hit and (
        def_item == "focussash" or (def_ab == "sturdy" and not ignores_ability)
    ):
        sash_note = " (SASH!)" if def_item == "focussash" else " (STURDY!)"
        # Preserve a sliver so a second attack can be valued without a false solo KO.
        cap = 100.0 * (def_max_hp - 1.0) / def_max_hp
        min_pct, max_pct = min(min_pct, int(cap)), min(max_pct, int(cap))

    if min_pct >= rem_hp and not sash_note:
        ko_tag = "KO!"
    elif max_pct >= rem_hp and not sash_note:
        ko_tag = "ROLL-KO"
    elif min_pct * 2 >= rem_hp:
        ko_tag = "2HKO"
    else:
        ko_tag = f"{type_mult:g}x"

    return (min_pct, max_pct, f"{min_pct}-{max_pct}% {ko_tag}{sash_note}")
