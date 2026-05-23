use neuroxidize::config::SimConfig;
use neuroxidize::persist;
use neuroxidize::sim;
use neuroxidize::world::World;

fn main() {
    let mut world = World::new(SimConfig::default());
    for _ in 0..500 {
        sim::step(&mut world);
    }
    let before_alive = world.alive_count();
    let before_tick = world.tick;
    let path = "/tmp/neuroxidize_test_save.bin";
    persist::save(&world, path).expect("save");
    let mut loaded = persist::load(path).expect("load");
    assert_eq!(loaded.tick, before_tick);
    assert_eq!(loaded.alive_count(), before_alive);
    // Continue running both for 100 more ticks; results should match (same rng state).
    for _ in 0..100 {
        sim::step(&mut world);
        sim::step(&mut loaded);
    }
    println!(
        "after save+load+100 more ticks:\n  original: alive={} eats={} births={}\n  loaded:   alive={} eats={} births={}",
        world.alive_count(),
        world.stats.total_eats,
        world.stats.total_births,
        loaded.alive_count(),
        loaded.stats.total_eats,
        loaded.stats.total_births,
    );
    assert_eq!(world.alive_count(), loaded.alive_count(), "determinism broken across save/load");
    println!("save/load round-trip OK (deterministic)");
}
