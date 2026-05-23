use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use neuroxidize::config::SimConfig;
use neuroxidize::sim;
use neuroxidize::world::World;

fn bench_tick(c: &mut Criterion) {
    let mut group = c.benchmark_group("sim_step");
    for &pop in &[100u32, 500, 1000, 2000, 5000] {
        let mut cfg = SimConfig::default();
        cfg.initial_population = pop;
        // Scale world & food roughly with population for comparable density.
        let scale = (pop as f32 / 200.0).sqrt();
        cfg.world_width = 1000.0 * scale;
        cfg.world_height = 1000.0 * scale;
        cfg.initial_food = (500.0 * scale * scale) as u32;
        cfg.max_food = (1000.0 * scale * scale) as u32;

        group.bench_with_input(BenchmarkId::from_parameter(pop), &cfg, |b, cfg| {
            let mut world = World::new(cfg.clone());
            // warm up so spatial grids are populated
            sim::step(&mut world);
            b.iter(|| {
                sim::step(black_box(&mut world));
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_tick);
criterion_main!(benches);
