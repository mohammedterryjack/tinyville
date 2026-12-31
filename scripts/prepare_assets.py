#!/usr/bin/env python3
"""Prepare minimal Tinyville assets from Stanford's generative_agents repo.

Pre-renders the_ville_jan7.json (140x100 tiles, 32x32 px = 4480x3200) into:
  - app/static/assets/map_bg.webp  (ground, walls, furniture, decorations)
  - app/static/assets/map_fg.png   (foreground roofs/trees drawn over agents)
And copies the 25 character sprites, portraits, speech bubble, maze CSVs,
and bootstrap persona data into app/data/ and app/static/assets/.
"""
import csv
import json
import os
import shutil
from pathlib import Path
from PIL import Image

SRC = Path("/tmp/generative_agents")
DST = Path("/workspace/tinyville")

ASSETS_SRC = SRC / "environment/frontend_server/static_dirs/assets"
STORAGE_SRC = SRC / "environment/frontend_server/storage/base_the_ville_n25"

STATIC_ASSETS = DST / "app/static/assets"
DATA_DIR = DST / "app/data"

TILESET_PATHS = {
    "blocks": "the_ville/visuals/map_assets/blocks/blocks_1.png",
    "Room_Builder_32x32": "the_ville/visuals/map_assets/v1/Room_Builder_32x32.png",
    "interiors_pt1": "the_ville/visuals/map_assets/v1/interiors_pt1.png",
    "interiors_pt2": "the_ville/visuals/map_assets/v1/interiors_pt2.png",
    "interiors_pt3": "the_ville/visuals/map_assets/v1/interiors_pt3.png",
    "interiors_pt4": "the_ville/visuals/map_assets/v1/interiors_pt4.png",
    "interiors_pt5": "the_ville/visuals/map_assets/v1/interiors_pt5.png",
    "CuteRPG_Field_B": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Field_B.png",
    "CuteRPG_Field_C": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Field_C.png",
    "CuteRPG_Harbor_C": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Harbor_C.png",
    "CuteRPG_Village_B": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Village_B.png",
    "CuteRPG_Forest_B": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Forest_B.png",
    "CuteRPG_Desert_C": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Desert_C.png",
    "CuteRPG_Mountains_B": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Mountains_B.png",
    "CuteRPG_Desert_B": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Desert_B.png",
    "CuteRPG_Forest_C": "the_ville/visuals/map_assets/cute_rpg_word_VXAce/tilesets/CuteRPG_Forest_C.png",
}

BG_LAYERS = [
    "Bottom Ground",
    "Exterior Ground",
    "Exterior Decoration L1",
    "Exterior Decoration L2",
    "Interior Ground",
    "Wall",
    "Interior Furniture L1",
    "Interior Furniture L2 ",
]
FG_LAYERS = [
    "Foreground L1",
    "Foreground L2",
]

FLIP_H = 0x80000000
FLIP_V = 0x40000000
FLIP_D = 0x20000000
GID_MASK = 0x1FFFFFFF


def render_map():
    tmap_path = ASSETS_SRC / "the_ville/visuals/the_ville_jan7.json"
    tmap = json.loads(tmap_path.read_text())
    tw = tmap["tilewidth"]
    th = tmap["tileheight"]
    w = tmap["width"]
    h = tmap["height"]
    print(f"Map: {w}x{h} tiles ({w*tw}x{h*th} px)")

    # Load tilesets sorted by firstgid descending for fast lookup
    tilesets = []
    for ts in tmap["tilesets"]:
        name = ts["name"]
        rel = TILESET_PATHS.get(name)
        if not rel:
            print(f"  skip tileset {name}")
            continue
        img = Image.open(ASSETS_SRC / rel).convert("RGBA")
        cols = ts.get("columns") or (img.width // tw)
        tilesets.append((ts["firstgid"], name, img, cols))
    tilesets.sort(key=lambda x: x[0], reverse=True)

    tile_cache = {}

    def get_tile(raw_gid: int):
        if raw_gid == 0:
            return None
        if raw_gid in tile_cache:
            return tile_cache[raw_gid]
        fh = bool(raw_gid & FLIP_H)
        fv = bool(raw_gid & FLIP_V)
        fd = bool(raw_gid & FLIP_D)
        gid = raw_gid & GID_MASK
        for firstgid, _name, img, cols in tilesets:
            if gid >= firstgid:
                local = gid - firstgid
                tx = (local % cols) * tw
                ty = (local // cols) * th
                if ty + th > img.height or tx + tw > img.width:
                    return None
                tile = img.crop((tx, ty, tx + tw, ty + th))
                if fd:
                    tile = tile.transpose(Image.Transpose.TRANSPOSE)
                if fh:
                    tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if fv:
                    tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                tile_cache[raw_gid] = tile
                return tile
        return None

    layers_by_name = {ly["name"]: ly for ly in tmap["layers"] if ly.get("type") == "tilelayer"}

    bg = Image.new("RGBA", (w * tw, h * th), (34, 48, 34, 255))
    for lname in BG_LAYERS:
        ly = layers_by_name.get(lname)
        if not ly:
            print(f"  WARN missing BG layer {lname!r}")
            continue
        data = ly["data"]
        for idx, raw_gid in enumerate(data):
            if raw_gid == 0:
                continue
            tile = get_tile(raw_gid)
            if tile is not None:
                x = (idx % w) * tw
                y = (idx // w) * th
                bg.alpha_composite(tile, (x, y))
        print(f"  rendered BG layer: {lname}")

    fg = Image.new("RGBA", (w * tw, h * th), (0, 0, 0, 0))
    for lname in FG_LAYERS:
        ly = layers_by_name.get(lname)
        if not ly:
            print(f"  WARN missing FG layer {lname!r}")
            continue
        data = ly["data"]
        for idx, raw_gid in enumerate(data):
            if raw_gid == 0:
                continue
            tile = get_tile(raw_gid)
            if tile is not None:
                x = (idx % w) * tw
                y = (idx // w) * th
                fg.alpha_composite(tile, (x, y))
        print(f"  rendered FG layer: {lname}")

    STATIC_ASSETS.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(STATIC_ASSETS / "map_bg.webp", "WEBP", quality=88, method=6)
    fg.save(STATIC_ASSETS / "map_fg.png", "PNG", optimize=True)
    # Also save a small 1/4-scale preview for the minimap
    bg.convert("RGB").resize((w * 4, h * 4), Image.Resampling.NEAREST).save(
        STATIC_ASSETS / "map_mini.webp", "WEBP", quality=82
    )
    print("Saved map_bg.webp, map_fg.png, map_mini.webp")


def copy_characters_and_data():
    # Character sprites & portraits
    char_dst = STATIC_ASSETS / "characters"
    prof_dst = char_dst / "profile"
    prof_dst.mkdir(parents=True, exist_ok=True)
    for p in (ASSETS_SRC / "characters").glob("*.png"):
        shutil.copy2(p, char_dst / p.name)
    shutil.copy2(ASSETS_SRC / "characters/atlas.json", char_dst / "atlas.json")
    for p in (ASSETS_SRC / "characters/profile").glob("*.png"):
        shutil.copy2(p, prof_dst / p.name)

    sb_dst = STATIC_ASSETS / "speech_bubble"
    sb_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ASSETS_SRC / "speech_bubble/v3.png", sb_dst / "v3.png")

    # Maze CSVs & special_blocks
    maze_dst = DATA_DIR / "maze"
    if maze_dst.exists():
        shutil.rmtree(maze_dst)
    shutil.copytree(ASSETS_SRC / "the_ville/matrix", maze_dst)

    # Extract 25 personas + initial positions + history into a single clean personas_n25.json
    env_init = json.loads((STORAGE_SRC / "environment/0.json").read_text())
    whispers = {}
    with (ASSETS_SRC / "the_ville/agent_history_init_n25.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["Name"].strip()
            parts = [w.strip() for w in row["Whisper"].split(";") if w.strip()]
            whispers[name] = parts

    personas = []
    for pdir in sorted((STORAGE_SRC / "personas").iterdir()):
        if not pdir.is_dir():
            continue
        scratch = json.loads((pdir / "bootstrap_memory/scratch.json").read_text())
        spatial = json.loads((pdir / "bootstrap_memory/spatial_memory.json").read_text())
        name = scratch["name"]
        pos = env_init.get(name, {"x": 58, "y": 9})
        personas.append({
            "name": name,
            "first_name": scratch["first_name"],
            "last_name": scratch["last_name"],
            "age": scratch["age"],
            "innate": scratch["innate"],
            "learned": scratch["learned"],
            "currently": scratch["currently"],
            "lifestyle": scratch["lifestyle"],
            "daily_plan_req": scratch["daily_plan_req"],
            "living_area": scratch["living_area"],
            "vision_r": scratch.get("vision_r", 8),
            "start_tile": [int(pos["x"]), int(pos["y"])],
            "sprite": name.replace(" ", "_") + ".png",
            "initial_memories": whispers.get(name, []),
            "spatial_memory": spatial,
        })

    # Put Isabella Rodriguez, Maria Lopez, Klaus Mueller, Sam Moore, John Lin, Mei Lin,
    # Eddy Lin, Arthur Burton first so smaller agent-count presets (8, 12) include the
    # iconic Valentine's Day party + mayoral election + family storylines!
    priority = [
        "Isabella Rodriguez",
        "Maria Lopez",
        "Klaus Mueller",
        "Arthur Burton",
        "Ryan Park",
        "Sam Moore",
        "John Lin",
        "Mei Lin",
        "Eddy Lin",
        "Tom Moreno",
        "Jane Moreno",
        "Abigail Chen",
    ]
    def sort_key(p):
        try:
            return (0, priority.index(p["name"]))
        except ValueError:
            return (1, p["name"])
    personas.sort(key=sort_key)

    (DATA_DIR / "personas_n25.json").write_text(json.dumps(personas, indent=2), encoding="utf-8")
    print(f"Exported {len(personas)} personas to app/data/personas_n25.json")


if __name__ == "__main__":
    render_map()
    copy_characters_and_data()
