use std::time::Instant;

use neuroxidize::config::SimConfig;
use neuroxidize::sim;
use neuroxidize::world::World;

fn run(label: &str, pop: u32, ticks: u32) {
    let mut cfg = SimConfig::default();
    cfg.initial_population = pop;
    let scale = (pop as f32 / 200.0).sqrt();
    cfg.world_width = 1000.0 * scale;
    cfg.world_height = 1000.0 * scale;
    cfg.initial_food = (500.0 * scale * scale) as u32;
    cfg.max_food = (1000.0 * scale * scale) as u32;
    cfg.food_spawn_per_tick = 2.0 * scale * scale;

    let mut world = World::new(cfg);
    let t0 = Instant::now();
    for _ in 0..ticks {
        sim::step(&mut world);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let tps = ticks as f64 / elapsed;
    println!(
        "[{}] pop={} ticks={} alive={} food={} gens={} eats={} births={}  ->  {:.0} ticks/s ({:.2}s)",
        label,
        pop,
        ticks,
        world.alive_count(),
        world.food.len(),
        world.stats.max_generation,
        world.stats.total_eats,
        world.stats.total_births,
        tps,
        elapsed
    );
}

fn main() {
    run("default", 200, 5000);
    run("pop500", 500, 2000);
    run("pop2000", 2000, 1000);
    run("pop5000", 5000, 500);
}
