use glam::Vec2;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::brain::Brain;
use crate::config::SimConfig;
use crate::genome::Genome;
use crate::physics::toroidal_delta;
use crate::world::World;
use crate::{NUM_ACTIONS, NUM_SENSORS};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Creature {
    pub id: u64,
    pub pos: Vec2,
    pub heading: f32,
    pub energy: f32,
    pub age: u32,
    pub generation: u32,
    pub lineage_id: u64,
    pub color: [f32; 3],
    pub alive: bool,
    pub brain: Brain,
    pub genome: Genome,
}

impl Creature {
    pub fn random<R: Rng>(id: u64, config: &SimConfig, rng: &mut R) -> Self {
        let genome = Genome::random(
            NUM_SENSORS,
            config.hidden_layer_size,
            NUM_ACTIONS,
            config.initial_mutation_rate,
            config.initial_mutation_strength,
            rng,
        );
        let brain = Brain::from_params(
            &genome.params,
            NUM_SENSORS,
            config.hidden_layer_size,
            NUM_ACTIONS,
        );
        Self {
            id,
            pos: Vec2::new(
                rng.gen_range(0.0..config.world_width),
                rng.gen_range(0.0..config.world_height),
            ),
            heading: rng.gen_range(0.0..std::f32::consts::TAU),
            energy: config.initial_energy,
            age: 0,
            generation: 0,
            lineage_id: id,
            color: [
                rng.gen_range(0.4..1.0),
                rng.gen_range(0.4..1.0),
                rng.gen_range(0.4..1.0),
            ],
            alive: true,
            brain,
            genome,
        }
    }

    pub fn sense(&self, world: &World, my_idx: usize, noise: f32) -> [f32; NUM_SENSORS] {
        let cfg = &world.config;
        let max_energy = cfg.max_energy;
        let max_age = cfg.max_age as f32;
        let sensor_radius = cfg.sensor_radius;

        let s_energy = (self.energy / max_energy).clamp(0.0, 1.0);
        let s_age = (self.age as f32 / max_age).clamp(0.0, 1.0);

        // Three vision cones, each 60° wide, centered at heading and heading ± 60°.
        const CONE_OFFSET: f32 = std::f32::consts::FRAC_PI_3; // 60°
        const CONE_HALF: f32 = std::f32::consts::FRAC_PI_6; // 30°

        let mut cone_left: f32 = 0.0;
        let mut cone_center: f32 = 0.0;
        let mut cone_right: f32 = 0.0;

        world
            .food_grid
            .query_radius(self.pos.x, self.pos.y, sensor_radius, |fid| {
                let j = fid as usize;
                if j >= world.food.len() {
                    return;
                }
                let f = &world.food[j];
                let dx = toroidal_delta(self.pos.x, f.pos.x, world.width);
                let dy = toroidal_delta(self.pos.y, f.pos.y, world.height);
                let dist = (dx * dx + dy * dy).sqrt();
                if dist == 0.0 || dist > sensor_radius {
                    return;
                }
                let rel = wrap_angle(dy.atan2(dx) - self.heading);
                let signal = 1.0 - (dist / sensor_radius);
                if rel.abs() < CONE_HALF {
                    cone_center = cone_center.max(signal);
                }
                if (rel - CONE_OFFSET).abs() < CONE_HALF {
                    cone_left = cone_left.max(signal);
                }
                if (rel + CONE_OFFSET).abs() < CONE_HALF {
                    cone_right = cone_right.max(signal);
                }
            });

        let mut neighbor_count: u32 = 0;
        let mut nearest_angle: f32 = 0.0;
        let mut nearest_dist = f32::INFINITY;
        world
            .creature_grid
            .query_radius(self.pos.x, self.pos.y, sensor_radius, |cid| {
                let j = cid as usize;
                if j == my_idx || j >= world.creatures.len() {
                    return;
                }
                let other = &world.creatures[j];
                if !other.alive {
                    return;
                }
                let dx = toroidal_delta(self.pos.x, other.pos.x, world.width);
                let dy = toroidal_delta(self.pos.y, other.pos.y, world.height);
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > sensor_radius {
                    return;
                }
                neighbor_count += 1;
                if dist < nearest_dist {
                    nearest_dist = dist;
                    nearest_angle = wrap_angle(dy.atan2(dx) - self.heading);
                }
            });
        let s_density = (neighbor_count as f32 / 20.0).clamp(0.0, 1.0);
        let s_nearest_angle = nearest_angle / std::f32::consts::PI;

        [
            s_energy,
            s_age,
            cone_left,
            cone_center,
            cone_right,
            s_density,
            s_nearest_angle,
            1.0, // boundary placeholder (toroidal world)
            1.0, // bias
            noise,
        ]
    }
}

fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let mut x = a % TAU;
    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }
    x
}
