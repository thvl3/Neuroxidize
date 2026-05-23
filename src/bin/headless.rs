use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use neuroxidize::config::SimConfig;
use neuroxidize::persist;
use neuroxidize::sim;
use neuroxidize::world::World;

#[derive(Parser, Debug)]
#[command(about = "Run neuroxidize headlessly. Bake checkpoints, grind generations.")]
struct Args {
    /// Seed override.
    #[arg(long)]
    seed: Option<u64>,

    /// Use the visually-tuned demo preset instead of defaults.
    #[arg(long)]
    demo: bool,

    /// Initial population override.
    #[arg(long)]
    initial_population: Option<u32>,

    /// Maximum tick budget (sim ends here even if target gen not reached).
    #[arg(long, default_value_t = 1_000_000)]
    ticks: u64,

    /// Stop early once max_generation reaches this value. 0 disables.
    #[arg(long, default_value_t = 0)]
    until_gen: u32,

    /// Save a checkpoint the first time max_generation crosses each of these values.
    /// Format: comma-separated, e.g. --checkpoint-gens 1,50,500,5000
    #[arg(long, value_delimiter = ',')]
    checkpoint_gens: Vec<u32>,

    /// Directory to write checkpoints into.
    #[arg(long, default_value = "checkpoints")]
    checkpoint_dir: PathBuf,

    /// Save final state to this path (in addition to checkpoints).
    #[arg(long)]
    save: Option<PathBuf>,

    /// Load an existing save and resume from there.
    #[arg(long)]
    load: Option<PathBuf>,

    /// Print a one-line progress report every N ticks.
    #[arg(long, default_value_t = 5000)]
    progress: u64,
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();

    let mut world = if let Some(path) = &args.load {
        println!("loading {}", path.display());
        persist::load(path)?
    } else {
        let mut cfg = if args.demo {
            SimConfig::demo()
        } else {
            SimConfig::default()
        };
        if let Some(s) = args.seed {
            cfg.seed = s;
        }
        if let Some(p) = args.initial_population {
            cfg.initial_population = p;
        }
        World::new(cfg)
    };

    let preset_name = if args.demo { "demo" } else { "default" };
    println!(
        "headless start: preset={} seed={} pop={} world={}x{} ticks-budget={}",
        preset_name,
        world.config.seed,
        world.alive_count(),
        world.config.world_width as i32,
        world.config.world_height as i32,
        args.ticks
    );

    let mut pending: BTreeSet<u32> = args.checkpoint_gens.iter().copied().collect();
    if !pending.is_empty() {
        std::fs::create_dir_all(&args.checkpoint_dir)?;
    }

    let t0 = Instant::now();
    let start_tick = world.tick;
    for _ in 0..args.ticks {
        sim::step(&mut world);

        // Checkpoint when max_generation crosses each requested threshold.
        let g = world.stats.max_generation;
        let mut hit: Vec<u32> = pending.iter().copied().filter(|&t| g >= t).collect();
        for t in hit.drain(..) {
            pending.remove(&t);
            let path = args.checkpoint_dir.join(format!("gen_{:05}.bin", t));
            persist::save(&world, &path)?;
            let elapsed = t0.elapsed().as_secs_f64();
            println!(
                "  checkpoint gen {} at tick {} (alive={} food={}) -> {} [{:.1}s]",
                t,
                world.tick,
                world.alive_count(),
                world.food.len(),
                path.display(),
                elapsed,
            );
        }

        if args.progress > 0 && (world.tick - start_tick) % args.progress == 0 {
            let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
            let tps = (world.tick - start_tick) as f64 / elapsed;
            println!(
                "tick {} | alive {} | food {} | gen {} | eats {} | births {} | {:.0} ticks/s",
                world.tick,
                world.alive_count(),
                world.food.len(),
                world.stats.max_generation,
                world.stats.total_eats,
                world.stats.total_births,
                tps,
            );
        }

        if args.until_gen > 0 && world.stats.max_generation >= args.until_gen {
            println!(
                "reached gen {} at tick {}, stopping early.",
                world.stats.max_generation, world.tick
            );
            break;
        }

        if world.alive_count() == 0 {
            println!("population extinct at tick {}", world.tick);
            break;
        }
    }

    if let Some(path) = &args.save {
        persist::save(&world, path)?;
        println!("final state saved -> {}", path.display());
    }

    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "done. ticks_run={} alive={} max_gen={} eats={} births={} ({:.1}s)",
        world.tick - start_tick,
        world.alive_count(),
        world.stats.max_generation,
        world.stats.total_eats,
        world.stats.total_births,
        elapsed,
    );
    Ok(())
}
