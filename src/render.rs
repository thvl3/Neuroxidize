use macroquad::prelude::*;

use crate::creature::Creature;
use crate::world::World;

pub struct Camera {
    pub scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Camera {
    pub fn fit_world(world: &World, screen_w: f32, screen_h: f32) -> Self {
        Self::fit_world_in_rect(world, screen_w, screen_h)
    }

    pub fn fit_world_in_rect(world: &World, view_w: f32, view_h: f32) -> Self {
        let scale = (view_w / world.width).min(view_h / world.height);
        let offset_x = (view_w - world.width * scale) * 0.5;
        let offset_y = (view_h - world.height * scale) * 0.5;
        Self { scale, offset_x, offset_y }
    }

    pub fn project(&self, x: f32, y: f32) -> (f32, f32) {
        (x * self.scale + self.offset_x, y * self.scale + self.offset_y)
    }

    pub fn unproject(&self, sx: f32, sy: f32) -> (f32, f32) {
        ((sx - self.offset_x) / self.scale, (sy - self.offset_y) / self.scale)
    }
}

pub fn draw_world(world: &World, cam: &Camera) {
    let food_color = Color::from_rgba(80, 200, 90, 255);
    for f in &world.food {
        let (px, py) = cam.project(f.pos.x, f.pos.y);
        draw_circle(px, py, 2.0_f32.max(cam.scale * 1.5), food_color);
    }

    let r = (world.config.creature_radius * cam.scale).max(2.0);
    for c in &world.creatures {
        if !c.alive {
            continue;
        }
        let (cx, cy) = cam.project(c.pos.x, c.pos.y);
        let h = c.heading;
        let nose = Vec2::new(cx + h.cos() * r * 1.6, cy + h.sin() * r * 1.6);
        let left = Vec2::new(
            cx + (h + 2.5).cos() * r,
            cy + (h + 2.5).sin() * r,
        );
        let right = Vec2::new(
            cx + (h - 2.5).cos() * r,
            cy + (h - 2.5).sin() * r,
        );
        let color = Color::new(c.color[0], c.color[1], c.color[2], 1.0);
        draw_triangle(nose, left, right, color);
    }
}

pub fn draw_world_bounds(world: &World, cam: &Camera) {
    let (x, y) = cam.project(0.0, 0.0);
    draw_rectangle_lines(
        x,
        y,
        world.width * cam.scale,
        world.height * cam.scale,
        1.0,
        Color::from_rgba(60, 70, 90, 255),
    );
}

pub fn draw_selection_overlay(world: &World, cam: &Camera, creature: &Creature) {
    let (cx, cy) = cam.project(creature.pos.x, creature.pos.y);
    let r = (world.config.creature_radius * cam.scale).max(2.0);
    draw_circle_lines(cx, cy, r * 3.0, 1.5, YELLOW);

    // Three vision cones (60° each, centered at heading and heading ± 60°).
    let sensor_r = world.config.sensor_radius * cam.scale;
    let cone_colors = [
        Color::new(0.9, 0.3, 0.3, 0.18), // left
        Color::new(0.9, 0.9, 0.3, 0.18), // center
        Color::new(0.3, 0.6, 0.9, 0.18), // right
    ];
    let offsets = [
        std::f32::consts::FRAC_PI_3,
        0.0,
        -std::f32::consts::FRAC_PI_3,
    ];
    for (i, off) in offsets.iter().enumerate() {
        let center = creature.heading + off;
        let half = std::f32::consts::FRAC_PI_6;
        draw_cone(cx, cy, sensor_r, center, half, cone_colors[i]);
    }
}

fn draw_cone(cx: f32, cy: f32, radius: f32, center_angle: f32, half_angle: f32, color: Color) {
    const SEGMENTS: usize = 12;
    let start = center_angle - half_angle;
    let step = (2.0 * half_angle) / SEGMENTS as f32;
    let mut prev = Vec2::new(cx + start.cos() * radius, cy + start.sin() * radius);
    let apex = Vec2::new(cx, cy);
    for i in 1..=SEGMENTS {
        let a = start + step * i as f32;
        let cur = Vec2::new(cx + a.cos() * radius, cy + a.sin() * radius);
        draw_triangle(apex, prev, cur, color);
        prev = cur;
    }
}

pub fn draw_population_graph(world: &World, x: f32, y: f32, w: f32, h: f32) {
    let pop = &world.stats.population_history;
    let food = &world.stats.food_history;
    if pop.is_empty() {
        return;
    }
    let max_p = *pop.iter().max().unwrap_or(&1).max(food.iter().max().unwrap_or(&1)) as f32;
    let max_p = max_p.max(1.0);

    draw_rectangle(x, y, w, h, Color::new(0.05, 0.06, 0.09, 0.7));
    draw_rectangle_lines(x, y, w, h, 1.0, Color::from_rgba(60, 70, 90, 200));

    let plot = |series: &Vec<u32>, color: Color| {
        let n = series.len();
        if n < 2 { return; }
        let dx = w / (n - 1) as f32;
        for i in 0..n - 1 {
            let x1 = x + dx * i as f32;
            let x2 = x + dx * (i + 1) as f32;
            let y1 = y + h - (series[i] as f32 / max_p) * h;
            let y2 = y + h - (series[i + 1] as f32 / max_p) * h;
            draw_line(x1, y1, x2, y2, 1.5, color);
        }
    };
    plot(food, Color::from_rgba(100, 220, 100, 200));
    plot(pop, Color::from_rgba(240, 200, 80, 220));

    draw_text(&format!("pop (max {:.0})", max_p), x + 4.0, y + 12.0, 12.0, GRAY);
}

pub fn pick_creature_at<'a>(world: &'a World, world_x: f32, world_y: f32, max_dist: f32) -> Option<&'a Creature> {
    use crate::physics::toroidal_delta;
    let mut best: Option<(&Creature, f32)> = None;
    let max2 = max_dist * max_dist;
    for c in &world.creatures {
        if !c.alive { continue; }
        let dx = toroidal_delta(world_x, c.pos.x, world.width);
        let dy = toroidal_delta(world_y, c.pos.y, world.height);
        let d2 = dx * dx + dy * dy;
        if d2 <= max2 && best.map_or(true, |(_, bd)| d2 < bd) {
            best = Some((c, d2));
        }
    }
    best.map(|(c, _)| c)
}

pub fn find_alive_in_lineage(world: &World, lineage: u64) -> Option<&Creature> {
    let mut best: Option<&Creature> = None;
    for c in &world.creatures {
        if !c.alive || c.lineage_id != lineage { continue; }
        if best.map_or(true, |b| c.generation > b.generation) {
            best = Some(c);
        }
    }
    best
}

pub fn draw_brain_inspector(creature: &Creature, x: f32, y: f32, w: f32, h: f32, activations: Option<&[Vec<f32>]>) {
    draw_rectangle(x, y, w, h, Color::new(0.05, 0.06, 0.09, 0.8));
    draw_rectangle_lines(x, y, w, h, 1.0, Color::from_rgba(60, 70, 90, 220));

    let header = format!(
        "id {}  gen {}  age {}  energy {:.0}",
        creature.id, creature.generation, creature.age, creature.energy
    );
    draw_text(&header, x + 8.0, y + 14.0, 13.0, LIGHTGRAY);
    let g = &creature.genome;
    let header2 = format!("mut_rate {:.3}  mut_strength {:.3}", g.mutation_rate, g.mutation_strength);
    draw_text(&header2, x + 8.0, y + 28.0, 12.0, GRAY);

    let layers = &creature.brain.layers;
    let n_layers = layers.len() + 1; // include input column
    let pad_x = 28.0;
    let pad_y = 44.0;
    let area_w = w - 2.0 * pad_x;
    let area_h = h - pad_y - 12.0;
    let col_step = area_w / (n_layers - 1).max(1) as f32;

    // Determine column sizes
    let mut layer_sizes: Vec<usize> = Vec::with_capacity(n_layers);
    layer_sizes.push(layers.first().map(|l| l.inputs).unwrap_or(0));
    for l in layers {
        layer_sizes.push(l.outputs);
    }
    let max_in_col = *layer_sizes.iter().max().unwrap_or(&1) as f32;

    let node_pos = |col: usize, row: usize, count: usize| -> (f32, f32) {
        let cx = x + pad_x + col_step * col as f32;
        let row_step = area_h / max_in_col.max(1.0);
        let total = count as f32 * row_step;
        let start_y = y + pad_y + (area_h - total) * 0.5 + row_step * 0.5;
        let cy = start_y + row_step * row as f32;
        (cx, cy)
    };

    // Draw edges first (so nodes overlay)
    for (li, layer) in layers.iter().enumerate() {
        let max_w = layer.weights.iter().fold(0.0_f32, |m, &v| m.max(v.abs())).max(1e-3);
        for o in 0..layer.outputs {
            for i in 0..layer.inputs {
                let w_val = layer.weights[o * layer.inputs + i];
                let mag = (w_val.abs() / max_w).clamp(0.0, 1.0);
                if mag < 0.08 { continue; } // declutter
                let (x1, y1) = node_pos(li, i, layer.inputs);
                let (x2, y2) = node_pos(li + 1, o, layer.outputs);
                let color = if w_val >= 0.0 {
                    Color::new(0.4, 0.8, 1.0, 0.15 + 0.7 * mag)
                } else {
                    Color::new(1.0, 0.5, 0.4, 0.15 + 0.7 * mag)
                };
                draw_line(x1, y1, x2, y2, 0.5 + 1.8 * mag, color);
            }
        }
    }

    // Draw nodes
    for col in 0..n_layers {
        let count = layer_sizes[col];
        for row in 0..count {
            let (nx, ny) = node_pos(col, row, count);
            let activation = activations
                .and_then(|acts| acts.get(col))
                .and_then(|v| v.get(row))
                .copied()
                .unwrap_or(0.0);
            let intensity = activation.abs().clamp(0.0, 1.0);
            let color = if activation >= 0.0 {
                Color::new(0.5 + 0.5 * intensity, 0.7, 0.4 + 0.6 * intensity, 1.0)
            } else {
                Color::new(0.4 + 0.6 * intensity, 0.4, 0.6 + 0.4 * intensity, 1.0)
            };
            draw_circle(nx, ny, 4.0, color);
        }
    }

    let label_y = y + h - 4.0;
    draw_text("inputs", x + pad_x - 18.0, label_y, 11.0, GRAY);
    draw_text("hidden", x + pad_x + col_step - 22.0, label_y, 11.0, GRAY);
    draw_text("outputs", x + pad_x + col_step * 2.0 - 22.0, label_y, 11.0, GRAY);
}

/// Run a forward pass and capture activations at each layer (including inputs).
pub fn capture_activations(creature: &Creature, world: &World, my_idx: usize) -> Vec<Vec<f32>> {
    let inputs = creature.sense(world, my_idx, 0.0);
    let mut acts: Vec<Vec<f32>> = Vec::with_capacity(creature.brain.layers.len() + 1);
    acts.push(inputs.to_vec());
    let mut current: Vec<f32> = inputs.to_vec();
    for layer in &creature.brain.layers {
        let mut next = vec![0.0; layer.outputs];
        layer.forward(&current, &mut next);
        acts.push(next.clone());
        current = next;
    }
    acts
}
