# Volume 5 — *Fly World* Design & Architecture Blueprint

> **Design Philosophy:** *"Science-First Core + Intentional 'Enhance the Truth' Layer"*
> Every sensory event and high-level decision inside **Fly World** is anchored in real published *Drosophila* EM connectomes (**Adult ♀ `FlyWire v783`**, **Adult ♂ `MaleCNS v1.0`**, and **Larva L1 `Winding et al. 2023`**). Where real connectomes hit hardware/framerate or anatomical limits (e.g., 60 FPS articulated walking, 20-minute copulation clock, discrete 4-basin compass drift, multi-hop sugar/bitter gating), the gameplay layer explicitly **enhances** the world for clarity and fun—and always labels the boundary honestly in-game.

---

## 1. Honest Architecture Boundary (Science vs. Gameplay Layer)

| Layer | Real EM Connectome (Under the Hood) | Intentional Gameplay / Visual Layer |
|---|---|---|
| **Brain Simulation** | Real `dualBrainWorker.js` running pruned **MaleCNS v1.0** (`1,767n / 116,341e`) and **FlyWire v783** (`1,647n / 55,989e`), plus real **Winding 2023** larval 3D coordinates (`934n / 27,396e`). | Calm color-coded spike flares, live synaptic firing beams, Mind-Link camera follow, and human-readable "Thought Feed" captions translated from live circuit rates. |
| **Sensory → Behavior** | `LPLC2/LC4 → GF` predator escape; `BM_InOm/JO → aDN` grooming; `LC10a → P1 → dPR1/DNa02` courtship chase & wing song; `SAG → pC1a → vpoDN` receptivity; `pC1d/e → aIPg` territorial fencing. | Smooth Schmitt-trigger bout holds, click-to-place world tools (Peach, Mold, Dust, Predator, Day/Night), and subtle audio wing-song synthesis. |
| **Navigation & Compass** | `V4.11b` intact-brain slow-NMDA `EPG` persistence (`1,200 ms: 22/32, 22.1°`; `2,000 ms: 17/32, 31.7°`; `0`-silencing). | Live 8-wedge Compass Ring visibly transitioning from **Sun Lock (day)** to **4-Basin NMDA Drift (`0°/90°/180°/315°`, night)**. Honest label: not a drift-free gyro! |
| **Memory & Learning** | Real 3-factor `KC → MBON` STDP (`V4.5a` adult & `V4.10b` larval `5/5 PASS`). | Live **Synapse Microscope** showing dendritic actin micro-hairs growing/pruning at accelerated game time. |
| **Physics & Lifecycle** | Informed by `V3.16` upright tripod gait & Crickmore 2-phase copulation timing. | 60 FPS procedural tripod kinematics, parabolic short flight hops, `60×` biological clock, and **Egg → L1/L2/L3 Larva → Puparium → Golden `wᵃ` Firstborn** brood ecology. |

---

## 2. Core Playable Loop (*Fly World Alpha* — `demo/web/world.html`)

**Fantasy:** You are tending a miniature sunlit micro-terrarium where real fruit-fly connectomes forage, sing, fight, flee, learn, and raise a new generation.

### Sandbox Tools (Click Directly on the 3D World!)
1. **👆 Mind-Link / Inspect (Default):** Click any fly (Adult ♂, Adult ♀, or Firstborn/Larva) to lock the camera and open its live **Mind-Link Panel** (rotating 3D firing brain, 8-wedge `EPG` compass, 4 biological gauges, and live Thought Feed).
2. **🍑 Drop Peach Slice:** Places an interactive nectar patch where you click — flies smell it, orient toward it, feed (`MN9`), and trigger real `PAM` reward waves.
3. **🧪 Drop Bitter Mold:** Places a bitter spot — triggers `MDN` recoil & `PPL1` aversive flashes.
4. **💨 Puff Dust Cloud:** Spawns a localized dust cloud at the cursor — triggers `BM → aDN` grooming bouts.
5. **🦅 Predator Swoop:** Sweeps a hawk shadow directly through the clicked point — triggers `LPLC2 → GF` escape jumps and tests courtship abort rules.
6. **☀️ / 🌑 Day–Night Cycle:** Switches lighting to moonlit pitch darkness so the `EPG` compass enters `V4.11b` slow-NMDA 4-basin mode.

### 5 Ecology Milestones
1. **Sweet Tooth** — Watch a fly discover and feed on a dropped peach slice.
2. **Wing Song** — Witness unilateral `90°` male courtship wing song (`dPR1 / vPR6`).
3. **Close Call** — Trigger a predator shadow escape jump (`LPLC2 → GF`).
4. **New Generation** — Watch a mated female lay an egg and hatch a larva.
5. **Night Owl** — Toggle pitch darkness and observe the `EPG` compass holding in its 4 discrete basins.

---

## 3. Roadmap Beyond Alpha (If Taking Fly World to a Full Indie/Desktop Game)

- **Milestone W5.1 (Current — `world.html` Alpha):** Standalone playable browser sandbox with click-on-world tools, live Mind-Link hologram, `EPG` compass, and 5 milestones.
- **Milestone W5.2 (Memory-Driven Spatial Foraging):** Feed each dropped peach/mold patch's odor tag into per-fly `KC → MBON` weights so individual flies visibly *avoid* mold spots they previously tasted and *return* to rich peach slices.
- **Milestone W5.3 (Multi-Species & Weather):** Add a second rival male (male–male lunging via `Tk` / `aIPg`!), wind gusts, and rain droplets (hydrophobic wing-grooming spikes).
- **Milestone W5.4 (Native Desktop Build):** Export the pruned connectome binaries (`*.bin`) into Godot 4 / Unity / Unreal with a lightweight C++ / Rust / CUDA SpMM sidecar for `10–20` simultaneous living insects with zero browser overhead.
