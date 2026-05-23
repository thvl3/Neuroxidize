# Overview

Neuroxidize is a real-time artificial-life simulator written from scratch in Rust. A few hundred 2D creatures, each with its own small feed-forward neural network, live on a toroidal world, sense nearby food and neighbors, eat, age, die, and asexually reproduce with mutation. Over many generations, behavior visibly improves — random twitching turns into directed food-seeking — and the on-screen stats graph traces the population's fitness over time.

I built this project to push past "hello world" Rust and exercise the parts of the language that make it interesting: ownership and borrowing across a hot simulation loop, parallel iteration with `rayon`, struct/impl-based modeling of a fairly large domain, serde-driven save/load, and a real-time UI loop driven by `macroquad`. The goal was to learn Rust by writing a project too big to fake my way through — something where the borrow checker would actually have opinions and where performance mattered enough to think about data layout.

[Software Demo Video](http://youtube.link.goes.here)

# Development Environment

- **Editor:** Visual Studio Code with the `rust-analyzer` extension
- **Toolchain:** Rust stable (2021 edition), built with `cargo`
- **Platform:** macOS (Darwin), also runs on Linux

**Language:** Rust. Key libraries used:

- `macroquad` — windowing and 2D rendering
- `rayon` — data-parallel iteration over the creature population
- `glam` — SIMD-friendly `Vec2` math
- `rand`, `rand_distr`, `rand_chacha` — seeded RNG and gaussian-distributed mutation noise
- `serde` + `bincode` — binary save/load of the full world state
- `clap` — command-line argument parsing
- `tracing` — structured logging
- `criterion` and `proptest` (dev) — benchmarks and property tests

# Useful Websites

- [The Rust Programming Language Book](https://doc.rust-lang.org/book/)
- [Rust by Example](https://doc.rust-lang.org/rust-by-example/)
- [docs.rs](https://docs.rs/) — crate documentation
- [macroquad documentation](https://docs.rs/macroquad/latest/macroquad/)
- [Rayon documentation](https://docs.rs/rayon/latest/rayon/)
- [Serde documentation](https://serde.rs/)

# Future Work

- Add a sexual-reproduction mode with uniform crossover between two parent genomes
- Port the brain forward pass to a `wgpu` compute shader for GPU-scale populations
- Add predator/prey species with distinct sensor sets
- Add pheromone trails on a 2D scalar field for emergent communication
- Track speciation (genetic distance clusters) and color the population by species
