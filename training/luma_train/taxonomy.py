"""Scene taxonomy shared by training, export and the app.

SCENE_CLASSES must stay identical (names and order) to `SceneKind.allCases` in
LumaCore/Sources/LumaCore/SceneTaxonomy.swift: the Core ML classifier's labels
are these strings and the app maps them with `SceneKind(rawValue:)`.
"""
from __future__ import annotations

SCENE_CLASSES: tuple[str, ...] = (
    "portrait", "group", "food", "architecture", "street", "nightCity",
    "mountain", "coast", "lakeReflection", "forest", "snow", "sunset", "sky",
    "flower", "pet", "indoor", "document", "general",
)

CLASS_INDEX = {name: i for i, name in enumerate(SCENE_CLASSES)}

# Places365 category -> Luma scene. Categories not listed are either mapped to
# "general" (if in GENERAL_PLACES) or dropped. Places365 names use the
# "/letter/name[/sub]" form; we key by the part after the letter.
PLACES365_MAP: dict[str, str] = {
    # architecture / city
    "skyscraper": "architecture", "tower": "architecture", "office_building": "architecture",
    "building_facade": "architecture", "church/outdoor": "architecture", "temple/asia": "architecture",
    "castle": "architecture", "palace": "architecture", "bridge": "architecture",
    "downtown": "architecture", "pagoda": "architecture", "mosque/outdoor": "architecture",
    "embassy": "architecture", "courthouse": "architecture", "lighthouse": "architecture",
    "street": "street", "alley": "street", "crosswalk": "street", "downtown/street": "street",
    "market/outdoor": "street", "bazaar/outdoor": "street", "plaza": "street", "promenade": "street",
    "shopfront": "street", "highway": "street",
    # landscape
    "mountain": "mountain", "mountain_path": "mountain", "mountain_snowy": "snow", "canyon": "mountain",
    "valley": "mountain", "cliff": "mountain", "butte": "mountain", "volcano": "mountain",
    "crevasse": "snow", "glacier": "snow", "ice_floe": "snow", "ski_slope": "snow", "snowfield": "snow",
    "beach": "coast", "coast": "coast", "ocean": "coast", "sea_cliff": "coast", "harbor": "coast",
    "boardwalk": "coast", "islet": "coast", "wave": "coast",
    "lake/natural": "lakeReflection", "pond": "lakeReflection", "lagoon": "lakeReflection",
    "swamp": "lakeReflection", "river": "lakeReflection",
    "forest/broadleaf": "forest", "forest_path": "forest", "forest_road": "forest", "rainforest": "forest",
    "bamboo_forest": "forest", "tree_farm": "forest", "waterfall": "forest",
    "sky": "sky", "field/wild": "sky", "desert/sand": "sky", "badlands": "mountain",
    # flowers, indoor, food
    "botanical_garden": "flower", "flower_garden": "flower", "greenhouse/indoor": "flower",
    "living_room": "indoor", "bedroom": "indoor", "kitchen": "indoor", "office": "indoor",
    "dining_room": "indoor", "library/indoor": "indoor", "museum/indoor": "indoor",
    "restaurant": "indoor", "coffee_shop": "indoor", "bookstore": "indoor",
    "sushi_bar": "food", "pizzeria": "food", "bakery/shop": "food", "delicatessen": "food",
}

GENERAL_PLACES = {"parking_lot", "garage/indoor", "corridor", "lobby", "elevator/door"}

# Pairs 0.12 confused (substring matching, keyword priority). Used for
# hard-negative sampling and for the evaluation report.
CONFUSABLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("architecture", "sky"),          # "skyscraper" contained "sky"
    ("indoor", "flower"),             # "houseplant" contained "plant"
    ("food", "flower"),               # fruit / plants on a table
    ("street", "architecture"),
    ("nightCity", "sunset"),
    ("lakeReflection", "coast"),
    ("portrait", "street"),           # small people in a street scene
    ("portrait", "mountain"),         # person in a landscape
    ("snow", "sky"),                  # bright low-saturation scenes
)


def map_places365(category: str) -> str | None:
    """'/s/skyscraper' or 'skyscraper' -> 'architecture'. Returns None to drop."""
    name = category.strip()
    if name.startswith("/"):
        parts = name.split("/")[2:]           # drop '' and the letter
        name = "/".join(parts)
    if name in PLACES365_MAP:
        return PLACES365_MAP[name]
    base = name.split("/")[0]
    if base in PLACES365_MAP:
        return PLACES365_MAP[base]
    if name in GENERAL_PLACES or base in GENERAL_PLACES:
        return "general"
    return None


def soft_target(labels: dict[str, float], smoothing: float = 0.05) -> list[float]:
    """Soft label vector from {class: weight}; supports mixed scenes
    (e.g. portrait 0.7 + coast 0.3) annotated by humans."""
    unknown = set(labels) - set(CLASS_INDEX)
    if unknown:
        raise ValueError(f"unknown scene classes: {sorted(unknown)}")
    total = sum(max(0.0, w) for w in labels.values())
    if total <= 0:
        raise ValueError("labels must have positive weight")
    n = len(SCENE_CLASSES)
    vec = [smoothing / n] * n
    for name, w in labels.items():
        vec[CLASS_INDEX[name]] += (1 - smoothing) * max(0.0, w) / total
    return vec
