use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimConfig {
    pub world_width: f32,
    pub world_height: f32,
    pub initial_population: u32,
    pub initial_food: u32,
    pub max_food: u32,
    pub food_spawn_per_tick: f32,

    pub max_speed: f32,
    pub max_turn_rate: f32,
    pub sensor_radius: f32,
    pub creature_radius: f32,

    pub initial_energy: f32,
    pub max_energy: f32,
    pub base_metabolism: f32,
    pub move_cost: f32,
    pub food_energy: f32,
    pub reproduce_threshold: f32,
    pub reproduce_cost: f32,
    pub max_age: u32,

    pub hidden_layer_size: usize,
    pub initial_mutation_rate: f32,
    pub initial_mutation_strength: f32,

    pub seed: u64,
    pub spatial_grid_cell_size: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            world_width: 1000.0,
            world_height: 1000.0,
            initial_population: 200,
            initial_food: 500,
            max_food: 1000,
            food_spawn_per_tick: 2.0,

            max_speed: 2.0,
            max_turn_rate: 0.3,
            sensor_radius: 80.0,
            creature_radius: 4.0,

            initial_energy: 100.0,
            max_energy: 200.0,
            base_metabolism: 0.1,
            move_cost: 0.05,
            food_energy: 40.0,
            reproduce_threshold: 150.0,
            reproduce_cost: 80.0,
            max_age: 3000,

            hidden_layer_size: 16,
            initial_mutation_rate: 0.05,
            initial_mutation_strength: 0.1,

            seed: 42,
            spatial_grid_cell_size: 80.0,
        }
    }
}

impl SimConfig {
    /// Tighter selection pressure, denser world, shorter lifespans —
    /// produces visible behavioral evolution within a few hundred generations.
    pub fn demo() -> Self {
        Self {
            world_width: 800.0,
            world_height: 800.0,
            initial_population: 250,
            initial_food: 400,
            max_food: 800,
            food_spawn_per_tick: 1.4,

            max_speed: 2.2,
            max_turn_rate: 0.35,
            sensor_radius: 90.0,
            creature_radius: 4.0,

            initial_energy: 100.0,
            max_energy: 200.0,
            base_metabolism: 0.12,
            move_cost: 0.05,
            food_energy: 45.0,
            reproduce_threshold: 130.0,
            reproduce_cost: 70.0,
            max_age: 1200,

            hidden_layer_size: 16,
            initial_mutation_rate: 0.05,
            initial_mutation_strength: 0.1,

            seed: 42,
            spatial_grid_cell_size: 90.0,
        }
    }
}
