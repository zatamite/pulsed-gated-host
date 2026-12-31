"""Volume 4 Smart Atlas Query Library & CLI (`v4/tools/atlas_query.py`).

Zero-dependency (stdlib JSON only) unified query interface wrapping ALL 5 MaleCNS v1.0 atlases:
  1. Static Smart Matrix        (`v3/results/v3_smart_capability_matrix.json`)
  2. Nonlinear 471-DN Atlas     (`v4/results/exp_v4_00_local_fast_atlas.json`)
  3. Upstream Trigger Library   (`v4/results/v4_upstream_trigger_library.json`)
  4. Brakes & Release Atlas     (`v4/results/exp_v4_02_brakes_and_release_atlas.json`)
  5. Seeded 30x30 Pairs Matrix  (`v4/results/exp_v4_01_30x30_seeded_pairs.json`)

CLI examples:
  python v4/tools/atlas_query.py drivers T1_groom_ratio --dn-only --max-pop 3.0 --top 10
  python v4/tools/atlas_query.py triggers DNpe050
  python v4/tools/atlas_query.py brakes walk_stance_hz --context walk --top 8
  python v4/tools/atlas_query.py pair P1_strict DNpe050
  python v4/tools/atlas_query.py synergies vPR6 --top 8
  python v4/tools/atlas_query.py conflicts dPR1 --top 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS = {
    "static": REPO_ROOT / "v3" / "results" / "v3_smart_capability_matrix.json",
    "atlas": REPO_ROOT / "v4" / "results" / "exp_v4_00_local_fast_atlas.json",
    "upstream": REPO_ROOT / "v4" / "results" / "v4_upstream_trigger_library.json",
    "brakes": REPO_ROOT / "v4" / "results" / "exp_v4_02_brakes_and_release_atlas.json",
    "pairs": REPO_ROOT / "v4" / "results" / "exp_v4_01_30x30_seeded_pairs.json",
}


class FlyAtlas:
    """Unified 1-line loader & query interface across all 5 MaleCNS v1.0 V3/V4 matrices."""

    def __init__(self, paths: dict[str, Path] = PATHS) -> None:
        self.data: dict[str, dict[str, Any] | None] = {}
        for k, p in paths.items():
            self.data[k] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def available(self) -> dict[str, bool]:
        return {k: (v is not None) for k, v in self.data.items()}

    def _resolve_key(self, name: str, d: dict[str, Any]) -> str | None:
        if name in d:
            return name
        for pfx in ("DN::", "MOD::"):
            if f"{pfx}{name}" in d:
                return f"{pfx}{name}"
        low = name.lower()
        for k in d:
            if k.lower() == low or k.split("::")[-1].lower() == low:
                return k
        return None

    def drivers(
        self,
        metric: str,
        top: int = 10,
        dn_only: bool = False,
        max_pop: float | None = None,
        with_triggers: bool = True,
    ) -> list[dict[str, Any]]:
        atlas = self.data["atlas"]
        if not atlas:
            return [{"error": "exp_v4_00_local_fast_atlas.json not found"}]
        up = self.data["upstream"]["targets"] if self.data["upstream"] else {}
        base = atlas["baseline_means"].get(metric, 0.0)
        rows = []
        for k, v in atlas["conditions"].items():
            if k == "baseline":
                continue
            if dn_only and not k.startswith("DN::"):
                continue
            m = v["means"]
            if metric not in m:
                return [{"error": f"Unknown metric '{metric}'. Sample: {sorted(m)[:12]}"}]
            if max_pop is not None and m["pop_hz"] > max_pop:
                continue
            rec: dict[str, Any] = {
                "switch": k,
                "value": round(float(m[metric]), 3),
                "delta": round(float(m[metric]) - float(base), 3),
                "pop_hz": round(float(m["pop_hz"]), 2),
            }
            if with_triggers and k in up:
                rec["top_trigger"] = up[k]["dominant_trigger"]
                rec["top_suppressor"] = up[k]["dominant_suppressor"]
            rows.append(rec)
        rows.sort(key=lambda r: -r["value"])
        return rows[:top]

    def triggers(self, node: str) -> dict[str, Any]:
        up_d = self.data["upstream"]
        at_d = self.data["atlas"]
        st_d = self.data["static"]
        out: dict[str, Any] = {"query": node}
        if up_d:
            uk = self._resolve_key(node, up_d["targets"])
            if uk:
                out["upstream"] = {"key": uk, **up_d["targets"][uk]}
        if at_d:
            ak = self._resolve_key(node, at_d["conditions"])
            if ak:
                m = at_d["conditions"][ak]["means"]
                out["nonlinear_outputs"] = {
                    "key": ak,
                    **{k: round(float(m[k]), 3) for k in ("walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "wing_steering_MNs", "dPR1", "vPR6", "vPR6_vm_mv", "Delta7_vm_mv", "MN9", "MDN", "GF", "TTMn", "pop_hz") if k in m},
                }
        if st_d:
            bare = node.split("::")[-1].lower()
            for nd in st_d["nodes"]:
                if nd["name"].lower() == bare:
                    out["static_biophysics"] = nd
                    break
        return out

    def brakes(self, metric: str, context: str = "walk", top: int = 10) -> dict[str, Any]:
        bd = self.data["brakes"]
        if not bd:
            return {"error": "exp_v4_02_brakes_and_release_atlas.json not found"}
        ck = "walk_context" if context.startswith("w") else "courtship_context"
        ctx = bd[ck]
        if metric not in ctx["top_releases"]:
            return {"error": f"Unknown brake metric '{metric}'. Options: {list(ctx['top_releases'].keys())}"}
        return {
            "context": ck,
            "intact_val": ctx["intact_ctrl"].get(metric),
            "intact_pop_hz": ctx["intact_ctrl"].get("pop_hz"),
            "top_releases": ctx["top_releases"][metric][:top],
        }

    def pair(self, a: str, b: str) -> dict[str, Any]:
        pd = self.data["pairs"]
        if not pd:
            return {"error": "exp_v4_01_30x30_seeded_pairs.json not yet finished"}
        p = pd["pairs"]
        k1, k2 = f"{a}+{b}", f"{b}+{a}"
        key = k1 if k1 in p else (k2 if k2 in p else None)
        if not key:
            return {"error": f"Pair ({a}, {b}) not in 30x30. Modules: {pd['modules_30']}"}
        return {"pair": key, "results": p[key]}

    def synergies(self, metric: str, top: int = 10) -> list[dict[str, Any]]:
        pd = self.data["pairs"]
        if not pd:
            return [{"error": "exp_v4_01_30x30_seeded_pairs.json not yet finished"}]
        return pd["top_synergies"].get(metric, [])[:top]

    def conflicts(self, metric: str, top: int = 10) -> list[dict[str, Any]]:
        pd = self.data["pairs"]
        if not pd:
            return [{"error": "exp_v4_01_30x30_seeded_pairs.json not yet finished"}]
        return pd["top_conflicts"].get(metric, [])[:top]


def main() -> None:
    ap = argparse.ArgumentParser(description="Query all 5 Volume 3/4 MaleCNS v1.0 smart matrices.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")

    p_d = sub.add_parser("drivers")
    p_d.add_argument("metric")
    p_d.add_argument("--top", type=int, default=10)
    p_d.add_argument("--dn-only", action="store_true")
    p_d.add_argument("--max-pop", type=float, default=None)

    p_t = sub.add_parser("triggers")
    p_t.add_argument("node")

    p_b = sub.add_parser("brakes")
    p_b.add_argument("metric")
    p_b.add_argument("--context", choices=("walk", "courtship"), default="walk")
    p_b.add_argument("--top", type=int, default=10)

    p_p = sub.add_parser("pair")
    p_p.add_argument("a")
    p_p.add_argument("b")

    p_s = sub.add_parser("synergies")
    p_s.add_argument("metric")
    p_s.add_argument("--top", type=int, default=10)

    p_c = sub.add_parser("conflicts")
    p_c.add_argument("metric")
    p_c.add_argument("--top", type=int, default=10)

    args = ap.parse_args()
    fa = FlyAtlas()
    if args.cmd == "status":
        out = fa.available()
    elif args.cmd == "drivers":
        out = fa.drivers(args.metric, top=args.top, dn_only=args.dn_only, max_pop=args.max_pop)
    elif args.cmd == "triggers":
        out = fa.triggers(args.node)
    elif args.cmd == "brakes":
        out = fa.brakes(args.metric, context=args.context, top=args.top)
    elif args.cmd == "pair":
        out = fa.pair(args.a, args.b)
    elif args.cmd == "synergies":
        out = fa.synergies(args.metric, top=args.top)
    else:
        out = fa.conflicts(args.metric, top=args.top)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
