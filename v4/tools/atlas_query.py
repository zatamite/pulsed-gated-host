"""Volume 4 Smart Atlas Query Library & CLI (`v4/tools/atlas_query.py`).

Zero-dependency (stdlib JSON only) unified query interface wrapping ALL MaleCNS v1.0 atlases
(automatically preferring the publishable A100 `n_reps=8` atlas when present!):
  1. Static Smart Matrix             (`v3/results/v3_smart_capability_matrix.json`)
  2. Nonlinear 471-DN Atlas          (`v4/results/exp_v4_00_h100_471dn_atlas.json` [n=8] -> fallback `local_fast` [n=2])
  3. Upstream Trigger Library        (`v4/results/v4_upstream_trigger_library.json`)
  4. Brakes & Release Atlas          (`v4/results/exp_v4_02_brakes_and_release_atlas.json`)
  5. Seeded 30x30 Pairs Matrix       (`v4/results/exp_v4_01_30x30_seeded_pairs.json`, n=2, 6 V4.00 winners)
  6. Publishable 30x30 Pairs Matrix  (`v4/results/exp_v4_00_h100_30x30_pairs.json`, n=4, 30 canonical hubs)

CLI examples:
  python v4/tools/atlas_query.py status
  python v4/tools/atlas_query.py drivers vPR6 --dn-only --top 5
  python v4/tools/atlas_query.py drivers T1_groom_ratio --dn-only --max-pop 3.0 --top 10
  python v4/tools/atlas_query.py triggers DNpe050
  python v4/tools/atlas_query.py brakes walk_stance_hz --context walk --top 8
  python v4/tools/atlas_query.py pair DNge035 DNpe050
  python v4/tools/atlas_query.py pair P1_strict DNp36
  python v4/tools/atlas_query.py synergies vPR6_vm_mv --source publishable --top 8
  python v4/tools/atlas_query.py conflicts MN9 --source publishable --top 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ATLAS_PUB_PATH = REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_471dn_atlas.json"
ATLAS_FAST_PATH = REPO_ROOT / "v4" / "results" / "exp_v4_00_local_fast_atlas.json"
PATHS = {
    "static": REPO_ROOT / "v3" / "results" / "v3_smart_capability_matrix.json",
    "atlas": ATLAS_PUB_PATH if ATLAS_PUB_PATH.exists() else ATLAS_FAST_PATH,
    "upstream": REPO_ROOT / "v4" / "results" / "v4_upstream_trigger_library.json",
    "brakes": REPO_ROOT / "v4" / "results" / "exp_v4_02_brakes_and_release_atlas.json",
    "pairs": REPO_ROOT / "v4" / "results" / "exp_v4_01_30x30_seeded_pairs.json",
    "pairs_publishable": REPO_ROOT / "v4" / "results" / "exp_v4_00_h100_30x30_pairs.json",
}


class FlyAtlas:
    """Unified 1-line loader & query interface across all MaleCNS v1.0 V3/V4 matrices."""

    def __init__(self, paths: dict[str, Path] = PATHS) -> None:
        self.paths = dict(paths)
        self.data: dict[str, dict[str, Any] | None] = {}
        for k, p in self.paths.items():
            self.data[k] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def available(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, d in self.data.items():
            if d is None:
                out[k] = {"loaded": False}
                continue
            params = d.get("params") or {}
            out[k] = {
                "loaded": True,
                "file": self.paths[k].name,
                "gpu": d.get("gpu", "cpu"),
                "n_reps": d.get("n_reps", params.get("n_reps")),
            }
        return out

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
            return [{"error": "No V4.00 atlas JSON found"}]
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
            wb = (v.get("welch_vs_baseline") or {}).get(metric)
            if isinstance(wb, dict):
                rec["welch_p"] = wb.get("p")
                rec["cohens_d"] = wb.get("d")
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
                c = at_d["conditions"][ak]
                m = c["means"]
                wb = c.get("welch_vs_baseline") or {}
                out["nonlinear_outputs"] = {
                    "key": ak,
                    "n_reps": c.get("n_reps"),
                    **{k: round(float(m[k]), 3) for k in ("walk_stance_hz", "walk_swing_hz", "T1_groom_ratio", "wing_steering_MNs", "dPR1", "vPR6", "vPR6_vm_mv", "Delta7_vm_mv", "MN9", "MDN", "GF", "TTMn", "pop_hz") if k in m},
                }
                if wb:
                    out["welch_vs_baseline"] = wb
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
        matches: dict[str, Any] = {}
        for src_name, dk in (("seeded", "pairs"), ("publishable", "pairs_publishable")):
            pd = self.data.get(dk)
            if not pd:
                continue
            p = pd["pairs"]
            k1, k2 = f"{a}+{b}", f"{b}+{a}"
            key = k1 if k1 in p else (k2 if k2 in p else None)
            if key:
                matches[src_name] = {
                    "pair": key,
                    "n_reps": pd.get("n_reps", (pd.get("params") or {}).get("n_reps")),
                    "results": p[key],
                }
        if not matches:
            return {
                "error": f"Pair ({a}, {b}) not found in loaded 30x30 matrices.",
                "seeded_modules": self.data["pairs"]["modules_30"] if self.data["pairs"] else [],
                "publishable_modules": self.data["pairs_publishable"]["modules_30"] if self.data["pairs_publishable"] else [],
            }
        return {"query": [a, b], "matches": matches}

    def _rank_pairs(self, metric: str, source: str, positive: bool, top: int) -> list[dict[str, Any]]:
        key = "pairs_publishable" if source == "publishable" else "pairs"
        pd = self.data.get(key)
        if not pd:
            alt_key = "pairs" if key == "pairs_publishable" else "pairs_publishable"
            pd = self.data.get(alt_key)
        if not pd:
            return [{"error": "No 30x30 pairwise JSON loaded"}]

        # Seeded JSON already separates top_synergies / top_conflicts
        pre_key = "top_synergies" if positive else "top_conflicts"
        if pre_key in pd:
            return pd[pre_key].get(metric, [])[:top]

        # Publishable JSON stores all pairs in pd["pairs"]; rank positive/negative on the fly
        rows: list[dict[str, Any]] = []
        for pk, metrics in pd["pairs"].items():
            if metric not in metrics:
                continue
            m = metrics[metric]
            syn = float(m["synergy"])
            if (positive and syn > 0) or (not positive and syn < 0):
                a, b = pk.split("+", 1)
                rows.append({
                    "a": a, "b": b,
                    "pair": m["pair"], "a_val": m["a"], "b_val": m["b"],
                    "synergy": m["synergy"],
                })
        rows.sort(key=(lambda r: -r["synergy"]) if positive else (lambda r: r["synergy"]))
        return rows[:top]

    def synergies(self, metric: str, top: int = 10, source: str = "seeded") -> list[dict[str, Any]]:
        return self._rank_pairs(metric, source=source, positive=True, top=top)

    def conflicts(self, metric: str, top: int = 10, source: str = "seeded") -> list[dict[str, Any]]:
        return self._rank_pairs(metric, source=source, positive=False, top=top)


def main() -> None:
    ap = argparse.ArgumentParser(description="Query all Volume 3/4 MaleCNS v1.0 smart matrices.")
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
    p_s.add_argument("--source", choices=("seeded", "publishable"), default="seeded")
    p_s.add_argument("--top", type=int, default=10)

    p_c = sub.add_parser("conflicts")
    p_c.add_argument("metric")
    p_c.add_argument("--source", choices=("seeded", "publishable"), default="seeded")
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
        out = fa.synergies(args.metric, top=args.top, source=args.source)
    else:
        out = fa.conflicts(args.metric, top=args.top, source=args.source)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
