"""Export lossless active FlyWire v783 sub-connectome for the real-time browser
spiking engine ('Window Into the Mind' v2.2).

Runs a 7-probe PyTorch CUDA active-set sweep on the exact repaired 138,639-neuron
v783 connectome (Sugar, Sugar+Bitter, LH1_L, LH1_R, LH2_L, LH2_R, Wash+PAM+PPL1)
and preserves:
  - Every neuron that spiked in any probe (100% lossless active set)
  - All 20 named circuit groups + hemispheric APL_L/R + APL in/out neurons
  - ALL 62,261 real plastic KC -> MBON synapses (untouched weights & locks)
  - Exact sub_to_full[N_sub] mapping back to v783_brain_3d.bin coordinates

Outputs: demo/assets/v783_subconnectome.bin (magic: FLYSUB01)
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_BIN = REPO_ROOT / "demo" / "assets" / "v783_connectome.bin"
OUT_BIN = REPO_ROOT / "demo" / "assets" / "v783_subconnectome.bin"

GROUP_NAMES = [
    "kc", "mbon_pam", "mbon_ppl1", "pam_dan", "ppl1_dan",
    "sugar_grn", "bitter_grn",
    "lh1_l", "lh1_r", "lh2_l", "lh2_r", "blended_dist",
    "dna02", "mn9_l", "speed_dn",
    "jo_ce", "groom_dn", "mdn", "gf", "p9",
]


def load_full_v783(path: Path) -> dict:
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != b"FLYV7832":
            raise ValueError(f"Expected FLYV7832 magic, got {magic!r}")
        N, n_st, n_pl = struct.unpack("<III", f.read(12))
        w_syn, f_poi, apl_l, apl_r = struct.unpack("<ffII", f.read(16))

        pre_indptr = np.frombuffer(f.read((N + 1) * 4), dtype=np.uint32).copy()
        st_post = np.frombuffer(f.read(n_st * 4), dtype=np.int32).copy()
        st_cnt = np.frombuffer(f.read(n_st * 2), dtype=np.int16).copy()

        pl_pre_indptr = np.frombuffer(f.read((N + 1) * 4), dtype=np.uint32).copy()
        pl_pre = np.frombuffer(f.read(n_pl * 4), dtype=np.int32).copy()
        pl_post = np.frombuffer(f.read(n_pl * 4), dtype=np.int32).copy()
        pl_w_init = np.frombuffer(f.read(n_pl * 4), dtype=np.float32).copy()
        pl_lock = np.frombuffer(f.read(n_pl), dtype=np.uint8).copy()

        apl_in, apl_in_w, apl_out, apl_out_w = [], [], [], []
        for _ in range(2):
            nin, nout = struct.unpack("<II", f.read(8))
            apl_in.append(np.frombuffer(f.read(nin * 4), dtype=np.int32).copy())
            apl_in_w.append(np.frombuffer(f.read(nin * 4), dtype=np.float32).copy())
            apl_out.append(np.frombuffer(f.read(nout * 4), dtype=np.int32).copy())
            apl_out_w.append(np.frombuffer(f.read(nout * 4), dtype=np.float32).copy())

        groups: dict[str, np.ndarray] = {}
        for nm in GROUP_NAMES:
            cnt = struct.unpack("<I", f.read(4))[0]
            groups[nm] = np.frombuffer(f.read(cnt * 4), dtype=np.int32).copy()

    return {
        "N": N, "n_st": n_st, "n_pl": n_pl,
        "w_syn": w_syn, "f_poi": f_poi, "apl_l": apl_l, "apl_r": apl_r,
        "pre_indptr": pre_indptr, "st_post": st_post, "st_cnt": st_cnt,
        "pl_pre_indptr": pl_pre_indptr, "pl_pre": pl_pre, "pl_post": pl_post,
        "pl_w_init": pl_w_init, "pl_lock": pl_lock,
        "apl_in": apl_in, "apl_in_w": apl_in_w,
        "apl_out": apl_out, "apl_out_w": apl_out_w,
        "groups": groups,
    }


def main() -> None:
    print("=== Exporting Lossless Browser Sub-Connectome (FLYSUB01) ===")
    d = load_full_v783(SRC_BIN)
    N = d["N"]
    n_pl = d["n_pl"]
    w_syn = d["w_syn"]
    f_poi = d["f_poi"]
    G = d["groups"]

    pre_of_st = np.repeat(np.arange(N, dtype=np.int32), np.diff(d["pre_indptr"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loaded full v783 (N={N:,}, E_st={d['n_st']:,}, E_pl={n_pl:,}) | device={dev}")

    rows = np.concatenate([d["st_post"], d["pl_post"]])
    cols = np.concatenate([pre_of_st, d["pl_pre"]])
    vals = np.concatenate([d["st_cnt"].astype(np.float32) * w_syn, d["pl_w_init"]])
    W = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([rows, cols]), dtype=torch.int64, device=dev),
        torch.tensor(vals, dtype=torch.float32, device=dev),
        size=(N, N),
    ).coalesce().to_sparse_csr()

    dt = 0.1
    a_m = float(np.exp(-dt / 20.0))
    a_s = float(np.exp(-dt / 5.0))
    c_gs = float((5.0 / (20.0 - 5.0)) * (a_m - a_s))
    poi_w = float(w_syn * f_poi)

    def probe(label: str, rates_list: list[tuple[int, float]], dur_ms: int = 500) -> np.ndarray:
        torch.manual_seed(42)
        v = torch.full((N,), -52.0, device=dev)
        g = torch.zeros((N,), device=dev)
        ref = torch.zeros((N,), dtype=torch.int16, device=dev)
        buf = [torch.zeros((N,), device=dev) for _ in range(18)]
        ever_fired = torch.zeros((N,), dtype=torch.bool, device=dev)
        counts = torch.zeros((N,), dtype=torch.int32, device=dev)
        p_idx = torch.tensor([i for i, _ in rates_list], dtype=torch.int64, device=dev)
        p_prob = torch.tensor([min(1.0, r * (dt / 1000.0)) for _, r in rates_list], dtype=torch.float32, device=dev)
        is_poi = torch.zeros((N,), dtype=torch.bool, device=dev)
        is_poi[p_idx] = True
        ptr = 0
        steps = int(round(dur_ms / dt))
        with torch.no_grad():
            for _ in range(steps):
                spk_d = buf[ptr]
                if spk_d.any():
                    g.add_(torch.mv(W, spk_d))
                rnd = torch.rand(p_idx.shape, device=dev) < p_prob
                if rnd.any():
                    v[p_idx[rnd]] += poi_w
                active = ref == 0
                ref = torch.clamp(ref - 1, min=0)
                v_new = -52.0 + (v - (-52.0)) * a_m + g * c_gs
                g_new = g * a_s
                v = torch.where(active, v_new, v)
                g = torch.where(active, g_new, g)
                spk = active & (v > -45.0)
                v = torch.where(spk, torch.full_like(v, -52.0), v)
                g = torch.where(spk, torch.zeros_like(g), g)
                ref = torch.where(spk & (~is_poi), torch.full_like(ref, 22), ref)
                buf[ptr] = spk.float()
                ever_fired |= spk
                counts += spk.int()
                ptr = (ptr + 1) % 18
        sec = dur_ms / 1000.0
        mn9 = counts[int(G["mn9_l"][0])].item() / sec
        dl = counts[int(G["dna02"][0])].item() / sec
        dr = counts[int(G["dna02"][1])].item() / sec
        nf = int(ever_fired.sum().item())
        print(f"  {label:16s} | fired={nf:5d} | MN9={mn9:5.1f} Hz | DNa02 L/R={dl:5.1f}/{dr:5.1f} Hz")
        return ever_fired.cpu().numpy()

    probes = [
        ("Sugar", [(int(i), 200.0) for i in G["sugar_grn"]]),
        ("Sugar+Bitter", [(int(i), 200.0) for i in G["sugar_grn"]] + [(int(i), 200.0) for i in G["bitter_grn"]]),
        ("LH1_L", [(int(i), 180.0) for i in G["lh1_l"]] + [(int(i), 30.0) for i in G["lh1_r"]]),
        ("LH1_R", [(int(i), 30.0) for i in G["lh1_l"]] + [(int(i), 180.0) for i in G["lh1_r"]]),
        ("LH2_L", [(int(i), 180.0) for i in G["lh2_l"]] + [(int(i), 30.0) for i in G["lh2_r"]]),
        ("LH2_R", [(int(i), 30.0) for i in G["lh2_l"]] + [(int(i), 180.0) for i in G["lh2_r"]]),
        ("Wash+PAM+PPL1", [(int(i), 150.0) for i in G["blended_dist"]] + [(int(i), 120.0) for i in G["pam_dan"]] + [(int(i), 120.0) for i in G["ppl1_dan"]]),
    ]
    all_fired = np.zeros(N, dtype=bool)
    for label, rl in probes:
        all_fired |= probe(label, rl, dur_ms=500)

    keep = all_fired.copy()
    for nm in GROUP_NAMES:
        keep[G[nm]] = True
    keep[d["apl_l"]] = True
    keep[d["apl_r"]] = True
    for s in range(2):
        keep[d["apl_in"][s]] = True
        keep[d["apl_out"][s]] = True
    # Ensure every plastic KC->MBON endpoint is included (already guaranteed by kc/mbon groups)
    keep[d["pl_pre"]] = True
    keep[d["pl_post"]] = True

    sub_to_full = np.flatnonzero(keep).astype(np.int32)
    N_sub = int(sub_to_full.size)
    assert N_sub < 65536, f"N_sub={N_sub} exceeds uint16 max!"
    full_to_sub = np.full(N, -1, dtype=np.int32)
    full_to_sub[sub_to_full] = np.arange(N_sub, dtype=np.int32)

    # Filter & remap static CSR edges strictly inside sub-connectome (100% lossless on fired graph!)
    e_mask = keep[pre_of_st] & keep[d["st_post"]]
    st_pre_sub = full_to_sub[pre_of_st[e_mask]]
    st_post_sub = full_to_sub[d["st_post"][e_mask]].astype(np.uint16)
    st_cnt_sub = d["st_cnt"][e_mask].astype(np.int16)
    order_st = np.argsort(st_pre_sub, kind="mergesort")
    st_pre_sub = st_pre_sub[order_st]
    st_post_sub = st_post_sub[order_st]
    st_cnt_sub = st_cnt_sub[order_st]
    pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(pre_indptr_sub[1:], st_pre_sub, 1)
    np.cumsum(pre_indptr_sub, out=pre_indptr_sub)
    E_st_sub = int(st_post_sub.size)
    assert int(pre_indptr_sub[-1]) == E_st_sub

    # Remap ALL 62,261 plastic KC->MBON edges (zero dropped!)
    pl_pre_sub = full_to_sub[d["pl_pre"]].astype(np.int32)
    pl_post_sub = full_to_sub[d["pl_post"]].astype(np.uint16)
    assert np.all(pl_pre_sub >= 0) and np.all(full_to_sub[d["pl_post"]] >= 0)
    order_pl = np.argsort(pl_pre_sub, kind="mergesort")
    pl_pre_sub_u16 = pl_pre_sub[order_pl].astype(np.uint16)
    pl_post_sub = pl_post_sub[order_pl]
    pl_w_sub = d["pl_w_init"][order_pl].astype(np.float32)
    pl_lock_sub = d["pl_lock"][order_pl].astype(np.uint8)
    pl_pre_indptr_sub = np.zeros(N_sub + 1, dtype=np.uint32)
    np.add.at(pl_pre_indptr_sub[1:], pl_pre_sub[order_pl], 1)
    np.cumsum(pl_pre_indptr_sub, out=pl_pre_indptr_sub)
    assert int(pl_pre_indptr_sub[-1]) == n_pl

    apl_l_sub = int(full_to_sub[d["apl_l"]])
    apl_r_sub = int(full_to_sub[d["apl_r"]])

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_BIN.open("wb") as f:
        f.write(b"FLYSUB01")
        f.write(struct.pack("<IIIffII", N_sub, E_st_sub, n_pl, w_syn, f_poi, apl_l_sub, apl_r_sub))
        f.write(sub_to_full.tobytes())
        # Static CSR
        f.write(pre_indptr_sub.tobytes())
        f.write(st_post_sub.tobytes())
        f.write(st_cnt_sub.tobytes())
        # Plastic CSR (all 62,261 KC->MBON)
        f.write(pl_pre_indptr_sub.tobytes())
        f.write(pl_pre_sub_u16.tobytes())
        f.write(pl_post_sub.tobytes())
        f.write(pl_w_sub.tobytes())
        f.write(pl_lock_sub.tobytes())
        # Hemispheric APL tables
        for s in range(2):
            in_sub = full_to_sub[d["apl_in"][s]].astype(np.uint16)
            out_sub = full_to_sub[d["apl_out"][s]].astype(np.uint16)
            f.write(struct.pack("<II", int(in_sub.size), int(out_sub.size)))
            f.write(in_sub.tobytes())
            f.write(d["apl_in_w"][s].astype(np.float32).tobytes())
            f.write(out_sub.tobytes())
            f.write(d["apl_out_w"][s].astype(np.float32).tobytes())
        # 20 named neuron groups in exact FLYV7832 order
        for nm in GROUP_NAMES:
            g_sub = full_to_sub[G[nm]].astype(np.uint16)
            f.write(struct.pack("<I", int(g_sub.size)))
            if g_sub.size > 0:
                f.write(g_sub.tobytes())

    size_mb = OUT_BIN.stat().st_size / (1024 * 1024)
    print(f"\n[OK] Wrote {OUT_BIN}")
    print(f"     N_sub={N_sub:,} (<65536 PASS) | E_static={E_st_sub:,} | E_plastic={n_pl:,} | Size={size_mb:.2f} MB")


if __name__ == "__main__":
    main()
