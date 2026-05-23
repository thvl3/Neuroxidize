# Evolvers — Architecture Document

A Rust-based artificial life simulator where 2D creatures with neural network brains evolve over generations through natural selection. Built for CSE 310 Applied Programming, Module 2 (Language — Rust).

---

## 1. Project Goals & Constraints

### Goals
- Simulate hundreds-to-thousands of agents in real time with neural-network brains
- Demonstrate emergent evolved behavior (food-seeking, wall avoidance, clustering) over generations
- Provide live visualization with interactive controls for demo purposes
- Showcase idiomatic Rust: ownership, parallelism via `rayon`, zero-cost abstractions, sound concurrency

### Non-Goals (v1)
- 3D rendering
- Networked multiplayer
- GPU compute (deferred to stretch goals — CPU + `rayon` is the v1 target)
- Photorealistic graphics
- Sexual reproduction with full crossover (start with asexual + mutation)

### Performance Targets
- 1,000+ creatures at 60 FPS on a modern laptop
- 10,000+ creatures at 30 FPS with `rayon` parallelization
- Sim-tick rate decoupled from render rate (allow 100x speedup mode)

---

## 2. Tech Stack

| Concern | Crate | Why |
|---|---|---|
| Windowing + rendering | `macroquad` | Simplest 2D rendering in Rust; immediate-mode; minimal boilerplate |
| UI / controls | `egui` (via `egui-macroquad`) | Sliders, graphs, stat panels |
| Parallelism | `rayon` | Data parallelism over creature population |
| Math / vectors | `glam` | SIMD-friendly Vec2, fast |
| RNG | `rand`, `rand_distr` | Mutations need gaussian noise |
| Serialization | `serde`, `bincode` | Save/load sim state |
| Logging | `tracing`, `tracing-subscriber` | Structured logs |
| CLI args | `clap` (derive) | Configurable startup |

**Rust edition:** 2021. **MSRV:** stable (latest).

---

## 3. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         main.rs                              │
│  - parse CLI args                                            │
│  - initialize World                                          │
│  - run main loop (sim ticks + render)                        │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┬─────────────┐
        ▼            ▼            ▼             ▼
   ┌────────┐  ┌──────────┐  ┌────────┐  ┌───────────┐
   │ world  │  │ creature │  │  brain │  │   ui      │
   │        │  │          │  │  (NN)  │  │ (egui)    │
   └────────┘  └──────────┘  └────────┘  └───────────┘
        │            │            │             │
        └────────────┴────────────┴─────────────┘
                         │
                  ┌──────▼──────┐
                  │  rendering  │
                  │ (macroquad) │
                  └─────────────┘
```

### Module Layout

```
src/
├── main.rs              # Entry point, main loop, CLI
├── config.rs            # All tunable parameters
├── world.rs             # World grid, food spawning, spatial queries
├── creature.rs          # Creature struct, sensors, actions, energy
├── brain.rs             # Neural network: layers, forward pass, mutation
├── genome.rs            # Genetic encoding + reproduction logic
├── physics.rs           # Movement, collision, toroidal wrapping
├── sim.rs               # Simulation tick: orchestrates one step
├── stats.rs             # Per-generation metrics, history buffers
├── render.rs            # Drawing creatures, food, world
├── ui.rs                # egui panels: controls, graphs, brain inspector
├── persist.rs           # Save/load via serde + bincode
└── lib.rs               # Re-exports, integration tests entry point
```

---

## 4. Core Data Structures

### 4.1 World

```rust
pub struct World {
    pub width: f32,
    pub height: f32,
    pub creatures: Vec<Creature>,
    pub food: Vec<Food>,
    pub generation: u32,
    pub tick: u64,
    pub spatial_index: SpatialGrid,  // for fast neighbor queries
    pub config: SimConfig,
    pub rng: StdRng,                 // deterministic, seedable
    pub stats: StatsHistory,
}

pub struct Food {
    pub pos: Vec2,
    pub energy: f32,
}
```

**Toroidal world:** positions wrap at boundaries. All distance calculations must use the shortest-path-on-a-torus formula.

**SpatialGrid:** uniform grid of cells (e.g. cell size = max sensor range). Each cell holds `Vec<usize>` indices into `creatures` / `food`. Rebuilt each tick. Avoids O(n²) sensor queries.

### 4.2 Creature

```rust
pub struct Creature {
    pub id: u64,                    // monotonically increasing
    pub pos: Vec2,
    pub heading: f32,               // radians
    pub energy: f32,
    pub age: u32,                   // ticks alive
    pub generation: u32,            // generation born in
    pub lineage_id: u64,            // ancestral lineage marker
    pub brain: Brain,
    pub genome: Genome,
    pub color: [f32; 3],            // derived from genome for visualization
    pub alive: bool,
}
```

Lifecycle states are encoded by `alive: bool` + `energy`. Dead creatures are swept once per tick (not every frame, to avoid index churn).

### 4.3 Brain (Neural Network)

```rust
pub struct Brain {
    pub layers: Vec<DenseLayer>,
}

pub struct DenseLayer {
    pub weights: Vec<f32>,          // flattened row-major, len = inputs * outputs
    pub biases: Vec<f32>,           // len = outputs
    pub inputs: usize,
    pub outputs: usize,
    pub activation: Activation,
}

pub enum Activation {
    Tanh,
    ReLU,
    Sigmoid,
    Linear,
}
```

**Architecture for v1:** 3 layers
- Input: 10 neurons (see Sensors below)
- Hidden: 16 neurons, tanh
- Output: 4 neurons, tanh

Flattened `Vec<f32>` rather than nested vecs — better cache locality and trivially serializable. Forward pass is a hand-rolled matmul; later swap for `ndarray` or SIMD if profiling justifies it.

### 4.4 Genome

```rust
pub struct Genome {
    pub weights_flat: Vec<f32>,     // all brain weights concatenated
    pub mutation_rate: f32,         // self-evolving meta-parameter
    pub mutation_strength: f32,     // gaussian sigma
}
```

The genome IS the flattened weights of the brain plus metadata. Reproduction = clone genome → mutate → instantiate new brain from genome. Keeping mutation rate IN the genome lets evolution tune its own search strategy.

### 4.5 Stats

```rust
pub struct StatsHistory {
    pub population_per_gen: Vec<u32>,
    pub avg_lifespan_per_gen: Vec<f32>,
    pub max_lifespan_per_gen: Vec<u32>,
    pub avg_energy_per_gen: Vec<f32>,
    pub current_gen_births: u32,
    pub current_gen_deaths: u32,
    pub lineage_counts: HashMap<u64, u32>,
}
```

Ring-buffered to avoid unbounded growth in long runs (cap at, say, 10,000 generations of history).

---

## 5. Sensors & Actions (Brain I/O)

### 5.1 Sensor Inputs (10 floats, all normalized to [-1, 1] or [0, 1])

| Idx | Sensor | Description |
|---|---|---|
| 0 | Energy | Current energy / max energy |
| 1 | Age | Age / max expected age |
| 2 | Vision NE distance | Nearest food distance in forward-left 60° cone |
| 3 | Vision N distance | Nearest food distance in forward 60° cone |
| 4 | Vision NW distance | Nearest food distance in forward-right 60° cone |
| 5 | Creature density | # creatures within sensor radius / max |
| 6 | Nearest creature angle | Relative angle to closest creature |
| 7 | Boundary proximity | Distance to wall (always 1.0 in toroidal world; placeholder for future) |
| 8 | Bias | Constant 1.0 (always-on input) |
| 9 | Random | Noise input — helps break symmetry early in evolution |

### 5.2 Outputs (4 floats, tanh-bounded [-1, 1])

| Idx | Output | Effect |
|---|---|---|
| 0 | Turn | Multiplied by max turn rate, added to heading |
| 1 | Thrust | Forward speed (clamped to [0, max_speed]) |
| 2 | Eat | If > 0.5, attempt to eat food at current position |
| 3 | Reproduce | If > 0.5 AND energy > threshold, attempt to reproduce |

---

## 6. Simulation Tick — Detailed Order of Operations

A single tick (`sim::step`) runs in this exact order:

1. **Rebuild spatial index** — bucket food + creatures into the grid
2. **Sense phase (parallel)** — each creature reads sensors from world state. Read-only. `rayon::par_iter`.
3. **Think phase (parallel)** — each creature does brain forward pass, produces 4 outputs. `rayon::par_iter_mut` over creatures (but does NOT touch world).
4. **Act phase (sequential)** — apply movement, eating, reproduction. Sequential because eating/reproducing mutates shared world state (food list, creature list). Could be parallelized later with per-cell locks but keep it simple in v1.
5. **Metabolism** — subtract energy cost per tick: base + movement cost + brain-size cost
6. **Death sweep** — mark `alive = false` for energy ≤ 0 or age > max_age
7. **Reproduction** — for creatures that triggered reproduce + meet threshold, clone genome, mutate, spawn child at parent position with offset, deduct energy from parent
8. **Food spawn** — spawn new food at config rate, capped at max food
9. **Cull dead** — every N ticks (e.g. 30), remove dead creatures from the vec to keep it tight
10. **Stats update** — record metrics; on generation rollover (e.g. tick % 1000 == 0 or population events), bump `generation`

### Parallelization Rules
- Sense + think phases are read-only over creatures → safe with `rayon::par_iter` and `par_iter_mut` respectively
- Act phase mutates shared structures (food vec, creature spawn list) → sequential, OR use a deferred-mutation pattern: each creature returns an `Action` enum, collected into a Vec, then applied sequentially

### Deferred Mutation Pattern (Recommended)

```rust
pub enum Action {
    Move { dx: f32, dy: f32, dheading: f32 },
    Eat { creature_idx: usize },
    Reproduce { parent_idx: usize },
}

// Phase 2+3 (parallel): produce actions
let actions: Vec<Action> = world.creatures
    .par_iter()
    .enumerate()
    .map(|(i, c)| c.decide(&world, i))
    .collect();

// Phase 4 (sequential): apply actions
for action in actions {
    world.apply(action);
}
```

This is clean, correct, and fast.

---

## 7. Reproduction & Mutation

### Asexual Reproduction (v1)
- Triggered when `energy > REPRODUCE_THRESHOLD` AND output[3] > 0.5
- Parent loses `REPRODUCE_COST` energy
- Child genome = `parent.genome.mutated()`
- Child spawns at `parent.pos + small_random_offset`
- Child inherits `lineage_id` from parent

### Mutation
For each weight in the genome:
- With probability `mutation_rate`, add `Normal(0, mutation_strength).sample(&mut rng)`
- `mutation_rate` itself mutates: with probability 0.01, multiplied by `Normal(1.0, 0.1)`
- Clamped to reasonable bounds `[0.001, 0.5]`

### Sexual Reproduction (Stretch)
- When two creatures meet AND both have `reproduce` output high AND both have sufficient energy
- Child genome = uniform crossover (per-weight 50/50 from each parent) + mutation
- More biologically realistic, enables sexual selection dynamics

---

## 8. Rendering

### Display Layers (bottom to top)
1. Background (dark color, maybe subtle grid)
2. Food (small green circles)
3. Creatures (triangle pointing in heading direction, color = lineage)
4. Sensor visualization (optional toggle: draw vision cones for selected creature)
5. UI overlay (egui)

### Camera
- Default: full world fits on screen
- Pan: drag with right mouse, or WASD
- Zoom: scroll wheel
- "Follow creature" mode: click a creature, camera tracks it

### Performance
- Don't allocate per frame; reuse vertex buffers
- For 10k+ creatures, batch into a single draw call (macroquad's `draw_*` functions are immediate but reasonably fast; if it becomes the bottleneck, drop to raw `miniquad`)

---

## 9. UI (egui Panels)

### Control Panel (left side)
- Pause / Play / Step button
- Speed multiplier slider (1x to 1000x)
- Mutation rate override slider
- Food spawn rate slider
- Max population slider
- Reset world button (with confirm)
- Seed input box (for reproducibility)
- Save / Load buttons

### Stats Panel (right side)
- Current generation, tick, population
- Live line graph: population over time
- Live line graph: avg lifespan per generation
- Top-3 lineages by count
- FPS counter, tick rate

### Brain Inspector (bottom, toggleable)
- Click a creature → opens inspector
- Visualize brain: nodes as circles, edges as lines (color = weight sign, thickness = magnitude)
- Live-highlight activations during ticks
- Show this creature's: age, energy, generation, lineage, # offspring

---

## 10. Configuration (config.rs)

All magic numbers live here. Serializable so configs can ship as `.toml` files.

```rust
#[derive(Serialize, Deserialize, Clone)]
pub struct SimConfig {
    // World
    pub world_width: f32,        // 1000.0
    pub world_height: f32,       // 1000.0
    pub initial_population: u32, // 200
    pub initial_food: u32,       // 500
    pub max_food: u32,           // 1000
    pub food_spawn_per_tick: f32,// 2.0

    // Creature physics
    pub max_speed: f32,          // 2.0
    pub max_turn_rate: f32,      // 0.3 rad/tick
    pub sensor_radius: f32,      // 80.0
    pub creature_radius: f32,    // 4.0

    // Energy
    pub initial_energy: f32,     // 100.0
    pub max_energy: f32,         // 200.0
    pub base_metabolism: f32,    // 0.1 per tick
    pub move_cost: f32,          // 0.05 * speed
    pub food_energy: f32,        // 40.0
    pub reproduce_threshold: f32,// 150.0
    pub reproduce_cost: f32,     // 80.0
    pub max_age: u32,            // 3000 ticks

    // Brain
    pub hidden_layer_size: usize, // 16
    pub initial_mutation_rate: f32,    // 0.05
    pub initial_mutation_strength: f32,// 0.1

    // Sim
    pub seed: u64,
    pub spatial_grid_cell_size: f32,   // = sensor_radius
}
```

---

## 11. Persistence

### Save Format
- `bincode`-serialized `World` struct
- Filename: `evolvers_save_gen{N}_{timestamp}.bin`
- Compression (optional, stretch): `zstd`

### What Gets Saved
- Full `SimConfig`
- RNG state (so resumed runs are deterministic)
- All creatures including brains/genomes
- All food
- Stats history
- Generation counter, tick counter

### Load Validation
- Check version field (add a `version: u32` to World)
- Reject if `SimConfig` schema mismatches (or migrate)

---

## 12. CLI Interface

```bash
# Run with defaults
evolvers

# Custom config
evolvers --config experiments/high_mutation.toml

# Headless mode (no rendering, just sim + stats to stdout)
evolvers --headless --ticks 1000000 --seed 42

# Load from save
evolvers --load saves/evolvers_save_gen500_1715600000.bin

# Override individual params
evolvers --initial-population 500 --mutation-rate 0.1
```

Use `clap` derive for argument parsing.

---

## 13. Testing Strategy

### Unit Tests
- `brain::forward_pass` — known weights produce known outputs
- `genome::mutate` — mutation respects rate (statistical test over many calls)
- `physics::toroidal_distance` — wrap-around math is correct
- `world::spatial_index` — neighbor queries return correct sets
- `creature::sense` — given a fixed world, sensors produce expected values

### Integration Tests
- Run 100 ticks with seed=42, assert population/food counts deterministic
- Save → load → save → byte-compare round-trip
- Headless mode: 10,000 ticks completes without panic

### Property Tests (with `proptest`)
- Forward pass: any valid weight set produces finite outputs (no NaN/Inf)
- Mutation: child genome length always equals parent genome length

### Benchmarks (with `criterion`)
- Single tick at population sizes: 100, 1k, 10k, 50k
- Forward pass for one creature
- Spatial index rebuild

---

## 14. Implementation Order (suggested for Claude Code)

This is the order to build in. Each stage should compile and run before the next.

### Stage 1: Skeleton (1-2 hours)
1. `cargo new evolvers` + add dependencies to `Cargo.toml`
2. Empty modules per the layout in §3
3. `main.rs` opens a macroquad window, draws a colored background
4. `SimConfig` defined with defaults

### Stage 2: World + Creatures (no brains) (2 hours)
5. `World` and `Creature` structs
6. Spawn N creatures at random positions with random headings
7. Render creatures as triangles, food as green circles
8. Creatures move in a straight line (no brains yet); wrap toroidally
9. Energy ticks down; creatures die at energy ≤ 0

### Stage 3: Brain (2 hours)
10. `DenseLayer` + `Brain::forward` (hand-rolled matmul)
11. Sensor calculation (the 10 inputs from §5.1)
12. Wire sensors → brain → outputs → movement
13. With random brains, creatures should now move in non-trivial patterns

### Stage 4: Evolution (2 hours)
14. `Genome` with mutation
15. Reproduction logic
16. Food spawning
17. Run sim; verify avg lifespan increases over generations

### Stage 5: Parallelization (1 hour)
18. Convert sense + think phases to `rayon::par_iter`
19. Benchmark before/after with `criterion`
20. Tune `spatial_grid_cell_size`

### Stage 6: UI + Polish (2 hours)
21. `egui` panels: controls, stats graphs
22. Brain inspector (click creature)
23. Pause / speed controls
24. Save / load

### Stage 7: Demo Prep (1 hour)
25. Tune config for visually compelling evolution
26. Pre-saved checkpoints at generations 1, 50, 500, 5000 to fast-load during demo
27. Write a `demo.sh` script that loads the right checkpoint and starts at the right speed

---

## 15. Key Risks & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Evolution doesn't produce visible behavior in available time | Medium | Tune fitness pressure: small worlds, scarce food. Pre-bake a high-generation save. |
| Performance bottleneck in sensor queries | High | Spatial grid from day 1; benchmark early; consider quadtree if grid insufficient |
| `rayon` data races / mutex contention | Low (Rust prevents data races) | Use the deferred-mutation pattern in §6 |
| NN weights diverge to NaN | Medium | Clamp activations; clip weights to `[-10, 10]`; sanitize on load |
| egui ↔ macroquad integration fragility | Medium | Use `egui-macroquad` glue crate; pin exact version |
| Sim becomes non-deterministic, breaking saves | Low | Single `StdRng` in World, seeded from config; never use thread_rng |

---

## 16. Stretch Goals (post-v1)

1. **GPU compute via `wgpu`** — port the forward pass to a WGSL compute shader. Each thread = one creature. This is the biggest performance win and the most direct parallel to your Metal version.
2. **Predator/prey species** — two creature types with different sensor sets, eating each other
3. **Pheromone trails** — creatures emit signals onto a 2D scalar field; sensed by others. Enables emergent communication.
4. **Speciation tracking** — measure genetic distance; visualize species as colored clusters
5. **Recurrent neural networks** — add hidden-state memory neurons so creatures can "remember"
6. **Web export** — compile to WASM, host an interactive demo on a webpage
7. **Headless training cluster** — run thousands of sims in parallel headless, save best lineages, transplant into UI sim

---

## 17. Coding Standards

- `cargo fmt` on every commit
- `cargo clippy -- -D warnings` clean
- Public items get doc comments (`///`)
- No `unwrap()` in non-test code — use `expect("descriptive message")` or proper error handling
- `unsafe` blocks need a `// SAFETY:` comment justifying the invariant
- Errors flow via `Result<T, EvolversError>` with `thiserror`-derived enum

---

## 18. Cargo.toml (starting point)

```toml
[package]
name = "evolvers"
version = "0.1.0"
edition = "2021"

[dependencies]
macroquad = "0.4"
egui = "0.27"
egui-macroquad = "0.15"  # check latest compatible
rayon = "1.10"
glam = { version = "0.27", features = ["serde"] }
rand = "0.8"
rand_distr = "0.4"
rand_chacha = "0.3"      # deterministic seeded RNG
serde = { version = "1", features = ["derive"] }
bincode = "1.3"
clap = { version = "4", features = ["derive"] }
tracing = "0.1"
tracing-subscriber = "0.3"
thiserror = "1"
toml = "0.8"

[dev-dependencies]
proptest = "1"
criterion = "0.5"

[profile.release]
lto = "thin"
codegen-units = 1
opt-level = 3

[[bench]]
name = "tick_bench"
harness = false
```

---

## 19. What "Done" Looks Like for the Demo

- A polished window opens at full HD resolution
- 500 creatures appear, moving erratically (random brains)
- Press "Speed x100" — generations fly by, visible improvement in food-seeking
- Click a creature — its brain visualization appears, lighting up with activations
- Stats panel shows clear upward trend in avg lifespan
- Load a pre-saved generation-5000 checkpoint — show visibly competent creatures
- Crank mutation rate to 0.5 — watch population collapse, then partially recover with new mutants
- Total runtime cost: under 30% CPU usage on the demo laptop

---

## 20. Glossary

- **Tick** — one discrete sim step (target ~60/sec at 1x speed)
- **Generation** — bumped every N ticks OR on certain population events; used for stat bucketing
- **Genome** — the flattened, serializable, mutatable representation of a brain's weights
- **Lineage** — a unique ID tracing ancestry back to a founder creature, used for visualization
- **Toroidal** — world topology where edges wrap (a flat torus)
- **Fitness pressure** — environmental harshness that selects for capable creatures

---

*End of architecture document. Feed this to Claude Code along with a directive like "Build Stage 1 of ARCHITECTURE.md" to start.*