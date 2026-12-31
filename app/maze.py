"""Smallville 140x100 tile maze loader and A* pathfinder.

Derived from Stanford's Generative Agents (Park et al., 2023, Apache-2.0).
"""
from __future__ import annotations

import csv
import heapq
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Tile = Tuple[int, int]


class Maze:
    def __init__(self, maze_dir: Path):
        self.maze_dir = Path(maze_dir)
        meta = json.loads((self.maze_dir / "maze_meta_info.json").read_text(encoding="utf-8"))
        self.world_name: str = meta["world_name"]
        self.width: int = int(meta["maze_width"])
        self.height: int = int(meta["maze_height"])
        self.tile_size: int = int(meta["sq_tile_size"])

        sb = self.maze_dir / "special_blocks"
        mz = self.maze_dir / "maze"

        self.sector_blocks = self._load_blocks(sb / "sector_blocks.csv", idx=2)
        self.arena_blocks = self._load_blocks(sb / "arena_blocks.csv", idx=3)
        self.object_blocks = self._load_blocks(sb / "game_object_blocks.csv", idx=3)
        self.spawn_blocks = self._load_blocks(sb / "spawning_location_blocks.csv", idx=3)

        self.collision = self._load_grid(mz / "collision_maze.csv")
        self.sector_grid = self._load_grid(mz / "sector_maze.csv")
        self.arena_grid = self._load_grid(mz / "arena_maze.csv")
        self.object_grid = self._load_grid(mz / "game_object_maze.csv")

        # Pre-index walkable tiles per sector, arena, and object
        self.sector_tiles: Dict[str, List[Tile]] = {}
        self.arena_tiles: Dict[Tuple[str, str], List[Tile]] = {}
        self.object_tiles: Dict[Tuple[str, str, str], List[Tile]] = {}
        self.sector_centers: Dict[str, Tile] = {}

        sector_accum: Dict[str, List[Tile]] = {}
        for y in range(self.height):
            for x in range(self.width):
                sec = self.sector_blocks.get(self.sector_grid[y][x], "")
                arn = self.arena_blocks.get(self.arena_grid[y][x], "")
                obj = self.object_blocks.get(self.object_grid[y][x], "")
                if sec:
                    sector_accum.setdefault(sec, []).append((x, y))
                walkable = self.is_walkable(x, y)
                if sec and walkable:
                    self.sector_tiles.setdefault(sec, []).append((x, y))
                if sec and arn and walkable:
                    self.arena_tiles.setdefault((sec, arn), []).append((x, y))
                if sec and arn and obj:
                    target = (x, y) if walkable else self._nearest_walkable(x, y)
                    if target:
                        self.object_tiles.setdefault((sec, arn, obj), []).append(target)

        for sec, pts in sector_accum.items():
            cx = sum(p[0] for p in pts) // len(pts)
            cy = sum(p[1] for p in pts) // len(pts)
            self.sector_centers[sec] = (cx, cy)

        self.all_sectors: List[str] = sorted(self.sector_tiles.keys())

        # Keep only tiles in the main connected walkable component (the town the
        # residents live in). Some sector-labelled tiles sit in sealed pockets
        # (e.g. behind counters); sending an agent there leaves it stuck outside.
        from collections import deque
        seen: set = set()
        comps: List[set] = []
        for yy in range(self.height):
            for xx in range(self.width):
                if self.is_walkable(xx, yy) and (xx, yy) not in seen:
                    comp = {(xx, yy)}
                    seen.add((xx, yy))
                    dq = deque([(xx, yy)])
                    while dq:
                        cx, cy = dq.popleft()
                        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                            if self.is_walkable(nx, ny) and (nx, ny) not in seen:
                                seen.add((nx, ny))
                                comp.add((nx, ny))
                                dq.append((nx, ny))
                    comps.append(comp)
        # The largest component is the unreachable outer border; the town is the
        # component that contains the public hubs (e.g. Hobbs Cafe).
        hub = self.sector_tiles.get("Hobbs Cafe") or []
        main = next((c for c in comps if hub and hub[0] in c), None)
        if main is None:
            main = max(comps, key=len) if comps else set()
        self.main_component = main
        for d in (self.sector_tiles, self.arena_tiles, self.object_tiles):
            for k in list(d.keys()):
                kept = [t for t in d[k] if t in main]
                if kept:
                    d[k] = kept

    @staticmethod
    def _load_blocks(path: Path, idx: int) -> Dict[str, str]:
        out: Dict[str, str] = {}
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) > idx:
                    out[row[0].strip()] = row[idx].strip()
        return out

    def _load_grid(self, path: Path) -> List[List[str]]:
        raw = [c.strip() for c in path.read_text(encoding="utf-8").replace("\n", ",").split(",") if c.strip() != ""]
        grid: List[List[str]] = []
        for y in range(self.height):
            row = raw[y * self.width : (y + 1) * self.width]
            if len(row) < self.width:
                row.extend(["0"] * (self.width - len(row)))
            grid.append(row)
        return grid

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_walkable(self, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        return self.collision[y][x] == "0"

    def _nearest_walkable(self, x: int, y: int, max_r: int = 3) -> Optional[Tile]:
        for r in range(1, max_r + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) == r or abs(dy) == r:
                        nx, ny = x + dx, y + dy
                        if self.is_walkable(nx, ny):
                            return (nx, ny)
        return None

    def tile_info(self, x: int, y: int) -> Dict[str, str]:
        if not self.in_bounds(x, y):
            return {"sector": "", "arena": "", "object": ""}
        return {
            "sector": self.sector_blocks.get(self.sector_grid[y][x], ""),
            "arena": self.arena_blocks.get(self.arena_grid[y][x], ""),
            "object": self.object_blocks.get(self.object_grid[y][x], ""),
        }

    def resolve_sector(self, query: str) -> str:
        """Fuzzy-match a sector name to a valid Smallville sector."""
        if not query:
            return "Johnson Park"
        q = query.strip().lower()
        for s in self.all_sectors:
            if s.lower() == q:
                return s
        for s in self.all_sectors:
            if q in s.lower() or s.lower() in q:
                return s
        # Keyword match
        q_words = set(q.replace("'", "").split())
        best = ("Johnson Park", 0)
        for s in self.all_sectors:
            s_words = set(s.lower().replace("'", "").split())
            overlap = len(q_words & s_words)
            if overlap > best[1]:
                best = (s, overlap)
        return best[0]

    def pick_tile(
        self,
        sector: str,
        arena: Optional[str] = None,
        obj: Optional[str] = None,
        rng: Optional[random.Random] = None,
    ) -> Tile:
        r = rng or random
        sec = self.resolve_sector(sector)
        if arena and obj and (sec, arena, obj) in self.object_tiles:
            return r.choice(self.object_tiles[(sec, arena, obj)])
        if arena:
            for (s, a), tiles in self.arena_tiles.items():
                if s == sec and arena.lower() in a.lower():
                    return r.choice(tiles)
        tiles = self.sector_tiles.get(sec)
        if tiles:
            return r.choice(tiles)
        return (58, 9)

    def find_path(self, start: Tile, goal: Tile) -> List[Tile]:
        """A* shortest path on the 4-connected collision grid."""
        if start == goal:
            return [start]
        if not self.is_walkable(goal[0], goal[1]):
            alt = self._nearest_walkable(goal[0], goal[1], max_r=4)
            if not alt:
                return [start]
            goal = alt
        if not self.is_walkable(start[0], start[1]):
            alt = self._nearest_walkable(start[0], start[1], max_r=4)
            if alt:
                start = alt
        return list(self._astar_cached(start, goal))

    @lru_cache(maxsize=4096)
    def _astar_cached(self, start: Tile, goal: Tile) -> Tuple[Tile, ...]:
        gx, gy = goal
        open_heap: List[Tuple[int, int, Tile]] = [(abs(start[0] - gx) + abs(start[1] - gy), 0, start)]
        came_from: Dict[Tile, Tile] = {}
        g_score: Dict[Tile, int] = {start: 0}
        closed = set()
        max_expansions = 12000
        exp = 0

        while open_heap and exp < max_expansions:
            _, g, cur = heapq.heappop(open_heap)
            if cur == goal:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return tuple(path)
            if cur in closed:
                continue
            closed.add(cur)
            exp += 1
            cx, cy = cur
            ng = g + 1
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if not self.is_walkable(nx, ny):
                    continue
                nb = (nx, ny)
                if nb in closed:
                    continue
                if ng < g_score.get(nb, 1_000_000):
                    g_score[nb] = ng
                    came_from[nb] = cur
                    h = abs(nx - gx) + abs(ny - gy)
                    heapq.heappush(open_heap, (ng + h, ng, nb))

        return (start,)

    def sector_labels(self) -> List[Dict[str, object]]:
        return [
            {"name": s, "x": self.sector_centers[s][0], "y": self.sector_centers[s][1]}
            for s in self.all_sectors
            if s in self.sector_centers
        ]
