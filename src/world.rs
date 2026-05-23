use glam::Vec2;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::config::SimConfig;
use crate::creature::Creature;
use crate::stats::StatsHistory;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Food {
    pub pos: Vec2,
    pub energy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGrid {
    pub cell_size: f32,
    pub cols: usize,
    pub rows: usize,
    pub width: f32,
    pub height: f32,
    pub cells: Vec<Vec<u32>>,
}

impl SpatialGrid {
    pub fn new(width: f32, height: f32, cell_size: f32) -> Self {
        let cols = ((width / cell_size).ceil() as usize).max(1);
        let rows = ((height / cell_size).ceil() as usize).max(1);
        Self {
            cell_size,
            cols,
            rows,
            width,
            height,
            cells: vec![Vec::new(); cols * rows],
        }
    }

    pub fn clear(&mut self) {
        for c in &mut self.cells {
            c.clear();
        }
    }

    #[inline]
    fn cell_xy(&self, x: f32, y: f32) -> (usize, usize) {
        let cx = ((x / self.cell_size).floor() as isize).rem_euclid(self.cols as isize) as usize;
        let cy = ((y / self.cell_size).floor() as isize).rem_euclid(self.rows as isize) as usize;
        (cx, cy)
    }

    pub fn insert(&mut self, id: u32, x: f32, y: f32) {
        let (cx, cy) = self.cell_xy(x, y);
        self.cells[cy * self.cols + cx].push(id);
    }

    /// Calls `f(id)` for every id whose cell is within `radius` of (x, y).
    /// Toroidal: wraps cell coordinates. Returns ids in cells that overlap a square
    /// inscribing the radius; caller must do exact distance check.
    pub fn query_radius<F: FnMut(u32)>(&self, x: f32, y: f32, radius: f32, mut f: F) {
        let r_cells = (radius / self.cell_size).ceil() as isize + 1;
        let (cx, cy) = self.cell_xy(x, y);
        let cx = cx as isize;
        let cy = cy as isize;
        let cols = self.cols as isize;
        let rows = self.rows as isize;
        for dy in -r_cells..=r_cells {
            let ny = (cy + dy).rem_euclid(rows) as usize;
            for dx in -r_cells..=r_cells {
                let nx = (cx + dx).rem_euclid(cols) as usize;
                let cell = &self.cells[ny * self.cols + nx];
                for &id in cell {
                    f(id);
                }
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct World {
    pub width: f32,
    pub height: f32,
    pub creatures: Vec<Creature>,
    pub food: Vec<Food>,
    pub generation: u32,
    pub tick: u64,
    pub config: SimConfig,
    pub rng: ChaCha8Rng,
    pub next_id: u64,
    pub stats: StatsHistory,
    #[serde(skip, default = "default_food_grid")]
    pub food_grid: SpatialGrid,
    #[serde(skip, default = "default_creature_grid")]
    pub creature_grid: SpatialGrid,
}

fn default_food_grid() -> SpatialGrid {
    SpatialGrid::new(1.0, 1.0, 1.0)
}
fn default_creature_grid() -> SpatialGrid {
    SpatialGrid::new(1.0, 1.0, 1.0)
}

impl World {
    pub fn new(config: SimConfig) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        let width = config.world_width;
        let height = config.world_height;

        let mut next_id: u64 = 0;
        let creatures: Vec<Creature> = (0..config.initial_population)
            .map(|_| {
                let c = Creature::random(next_id, &config, &mut rng);
                next_id += 1;
                c
            })
            .collect();

        let food: Vec<Food> = (0..config.initial_food)
            .map(|_| Food {
                pos: Vec2::new(rng.gen_range(0.0..width), rng.gen_range(0.0..height)),
                energy: config.food_energy,
            })
            .collect();

        let cell_size = config.spatial_grid_cell_size;
        let food_grid = SpatialGrid::new(width, height, cell_size);
        let creature_grid = SpatialGrid::new(width, height, cell_size);

        let mut w = Self {
            width,
            height,
            creatures,
            food,
            generation: 0,
            tick: 0,
            config,
            rng,
            next_id,
            stats: StatsHistory::default(),
            food_grid,
            creature_grid,
        };
        w.rebuild_grids();
        w
    }

    pub fn alive_count(&self) -> usize {
        self.creatures.iter().filter(|c| c.alive).count()
    }

    pub fn rebuild_grids(&mut self) {
        self.food_grid.clear();
        for (i, f) in self.food.iter().enumerate() {
            self.food_grid.insert(i as u32, f.pos.x, f.pos.y);
        }
        self.creature_grid.clear();
        for (i, c) in self.creatures.iter().enumerate() {
            if c.alive {
                self.creature_grid.insert(i as u32, c.pos.x, c.pos.y);
            }
        }
    }
}
