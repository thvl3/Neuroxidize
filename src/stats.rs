use serde::{Deserialize, Serialize};

pub const POPULATION_HISTORY_CAP: usize = 240;
pub const POPULATION_HISTORY_INTERVAL: u64 = 30;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatsHistory {
    pub total_births: u64,
    pub total_deaths: u64,
    pub total_eats: u64,
    pub births_this_tick: u32,
    pub deaths_this_tick: u32,
    pub eats_this_tick: u32,
    pub max_generation: u32,
    pub population_history: Vec<u32>,
    pub food_history: Vec<u32>,
}

impl StatsHistory {
    pub fn reset_tick_counters(&mut self) {
        self.births_this_tick = 0;
        self.deaths_this_tick = 0;
        self.eats_this_tick = 0;
    }

    pub fn record_sample(&mut self, population: u32, food: u32) {
        if self.population_history.len() >= POPULATION_HISTORY_CAP {
            self.population_history.remove(0);
        }
        if self.food_history.len() >= POPULATION_HISTORY_CAP {
            self.food_history.remove(0);
        }
        self.population_history.push(population);
        self.food_history.push(food);
    }
}
