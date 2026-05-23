use glam::Vec2;
use rand::Rng;
use rayon::prelude::*;

use crate::brain::Brain;
use crate::creature::Creature;
use crate::physics::{toroidal_delta, wrap};
use crate::stats::POPULATION_HISTORY_INTERVAL;
use crate::world::{Food, World};
use crate::{NUM_ACTIONS, NUM_SENSORS};

const DEAD_SWEEP_INTERVAL: u64 = 30;
const EAT_THRESHOLD: f32 = 0.0;
const REPRODUCE_THRESHOLD: f32 = 0.0;
const BITE_RADIUS_MULTIPLIER: f32 = 3.0;

pub fn step(world: &mut World) {
    world.stats.reset_tick_counters();
    let cfg = world.config.clone();

    // Rebuild spatial indices (food may have moved/respawned and creatures shift each tick).
    world.rebuild_grids();

    // Pre-roll a noise value per creature so sensing stays read-only over world.
    let noise: Vec<f32> = (0..world.creatures.len())
        .map(|_| world.rng.gen_range(-1.0_f32..1.0_f32))
        .collect();

    // Sense + think (parallel; read-only over world).
    let actions: Vec<[f32; NUM_ACTIONS]> = world
        .creatures
        .par_iter()
        .enumerate()
        .map(|(i, c)| {
            if !c.alive {
                return [0.0; NUM_ACTIONS];
            }
            let inputs = c.sense(world, i, noise[i]);
            let raw = c.brain.forward(&inputs);
            let mut o = [0.0_f32; NUM_ACTIONS];
            for k in 0..NUM_ACTIONS {
                o[k] = raw[k];
            }
            o
        })
        .collect();

    // Movement + metabolism + age + death.
    for (i, c) in world.creatures.iter_mut().enumerate() {
        if !c.alive {
            continue;
        }
        let out = actions[i];
        let turn = out[0].clamp(-1.0, 1.0);
        let thrust = ((out[1] + 1.0) * 0.5).clamp(0.0, 1.0);

        c.heading += turn * cfg.max_turn_rate;
        let speed = thrust * cfg.max_speed;
        let dx = c.heading.cos() * speed;
        let dy = c.heading.sin() * speed;
        c.pos.x = wrap(c.pos.x + dx, world.width);
        c.pos.y = wrap(c.pos.y + dy, world.height);

        c.energy -= cfg.base_metabolism + cfg.move_cost * speed;
        c.age += 1;
    }

    // Eat phase. Defer food removal until end so spatial grid indices stay valid.
    let bite_radius = cfg.creature_radius * BITE_RADIUS_MULTIPLIER;
    let bite_r2 = bite_radius * bite_radius;
    let mut consumed: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut eats: Vec<(usize, usize)> = Vec::new(); // (creature_idx, food_idx)
    for i in 0..world.creatures.len() {
        if !world.creatures[i].alive || actions[i][2] <= EAT_THRESHOLD {
            continue;
        }
        let cx = world.creatures[i].pos.x;
        let cy = world.creatures[i].pos.y;

        let mut best: Option<(usize, f32)> = None;
        world.food_grid.query_radius(cx, cy, bite_radius, |fid| {
            let j = fid as usize;
            if consumed.contains(&j) || j >= world.food.len() {
                return;
            }
            let f = &world.food[j];
            let dx = toroidal_delta(cx, f.pos.x, world.width);
            let dy = toroidal_delta(cy, f.pos.y, world.height);
            let d2 = dx * dx + dy * dy;
            if d2 <= bite_r2 && best.map_or(true, |(_, bd)| d2 < bd) {
                best = Some((j, d2));
            }
        });
        if let Some((j, _)) = best {
            consumed.insert(j);
            eats.push((i, j));
        }
    }
    for &(i, j) in &eats {
        let gain = world.food[j].energy;
        let new_energy = (world.creatures[i].energy + gain).min(cfg.max_energy);
        world.creatures[i].energy = new_energy;
        world.stats.total_eats += 1;
        world.stats.eats_this_tick += 1;
    }
    let mut to_remove: Vec<usize> = consumed.into_iter().collect();
    to_remove.sort_unstable_by(|a, b| b.cmp(a));
    for j in to_remove {
        if j < world.food.len() {
            world.food.swap_remove(j);
        }
    }

    // Death sweep — mark and count.
    for c in world.creatures.iter_mut() {
        if c.alive && (c.energy <= 0.0 || c.age > cfg.max_age) {
            c.alive = false;
            world.stats.total_deaths += 1;
            world.stats.deaths_this_tick += 1;
        }
    }

    // Reproduce phase — collect children into a separate buffer.
    let mut children: Vec<Creature> = Vec::new();
    for i in 0..world.creatures.len() {
        if !world.creatures[i].alive {
            continue;
        }
        if actions[i][3] <= REPRODUCE_THRESHOLD {
            continue;
        }
        if world.creatures[i].energy <= cfg.reproduce_threshold {
            continue;
        }

        world.creatures[i].energy -= cfg.reproduce_cost;
        let parent_pos = world.creatures[i].pos;
        let parent_lineage = world.creatures[i].lineage_id;
        let parent_gen = world.creatures[i].generation;
        let parent_color = world.creatures[i].color;
        let parent_genome = world.creatures[i].genome.clone();

        let child_genome = parent_genome.mutated(&mut world.rng);
        let child_brain = Brain::from_params(
            &child_genome.params,
            NUM_SENSORS,
            cfg.hidden_layer_size,
            NUM_ACTIONS,
        );

        let ox = world.rng.gen_range(-6.0_f32..6.0_f32);
        let oy = world.rng.gen_range(-6.0_f32..6.0_f32);
        let child_pos = Vec2::new(
            wrap(parent_pos.x + ox, world.width),
            wrap(parent_pos.y + oy, world.height),
        );
        let child_heading = world.rng.gen_range(0.0_f32..std::f32::consts::TAU);
        let child_color = [
            (parent_color[0] + world.rng.gen_range(-0.04_f32..0.04_f32)).clamp(0.25, 1.0),
            (parent_color[1] + world.rng.gen_range(-0.04_f32..0.04_f32)).clamp(0.25, 1.0),
            (parent_color[2] + world.rng.gen_range(-0.04_f32..0.04_f32)).clamp(0.25, 1.0),
        ];

        let child_id = world.next_id;
        world.next_id += 1;
        let child_gen = parent_gen + 1;
        if child_gen > world.stats.max_generation {
            world.stats.max_generation = child_gen;
        }

        children.push(Creature {
            id: child_id,
            pos: child_pos,
            heading: child_heading,
            energy: cfg.reproduce_cost * 0.6,
            age: 0,
            generation: child_gen,
            lineage_id: parent_lineage,
            color: child_color,
            alive: true,
            brain: child_brain,
            genome: child_genome,
        });
    }
    let n_children = children.len() as u64;
    world.creatures.extend(children);
    world.stats.total_births += n_children;
    world.stats.births_this_tick += n_children as u32;

    // Food spawn.
    let target = cfg.food_spawn_per_tick;
    let whole = target.floor() as u32;
    let frac = target - whole as f32;
    let extra = if world.rng.gen::<f32>() < frac { 1 } else { 0 };
    let to_spawn = whole + extra;
    for _ in 0..to_spawn {
        if world.food.len() >= cfg.max_food as usize {
            break;
        }
        let pos = Vec2::new(
            world.rng.gen_range(0.0..world.width),
            world.rng.gen_range(0.0..world.height),
        );
        world.food.push(Food { pos, energy: cfg.food_energy });
    }

    // Cull dead periodically.
    if world.tick % DEAD_SWEEP_INTERVAL == 0 {
        world.creatures.retain(|c| c.alive);
    }

    if world.tick % POPULATION_HISTORY_INTERVAL == 0 {
        let pop = world.alive_count() as u32;
        let food = world.food.len() as u32;
        world.stats.record_sample(pop, food);
    }

    world.tick += 1;

    // Rebuild grids so any post-step queries (e.g. brain inspector capture_activations
    // during the render frame) see indices consistent with the current creature/food vecs.
    world.rebuild_grids();
}
