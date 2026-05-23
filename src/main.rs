use std::path::PathBuf;

use clap::Parser;
use macroquad::prelude::*;

use neuroxidize::config::SimConfig;
use neuroxidize::creature::Creature;
use neuroxidize::persist;
use neuroxidize::render::{
    capture_activations, draw_brain_inspector, draw_population_graph, draw_selection_overlay,
    draw_world, draw_world_bounds, find_alive_in_lineage, pick_creature_at, Camera,
};
use neuroxidize::sim;
use neuroxidize::world::World;

struct Selection {
    id: u64,
    lineage_id: u64,
    snapshot: Creature,
    activations: Vec<Vec<f32>>,
    alive: bool,
}

const SAVE_PATH: &str = "neuroxidize_save.bin";

#[derive(Parser, Debug)]
struct Args {
    /// Seed override.
    #[arg(long)]
    seed: Option<u64>,

    /// Use the visually-tuned demo preset.
    #[arg(long)]
    demo: bool,

    /// Load an existing save at startup.
    #[arg(long)]
    load: Option<PathBuf>,

    /// Initial speed multiplier (defaults to 1).
    #[arg(long, default_value_t = 1)]
    speed: u32,
}

fn default_config(args: &Args) -> SimConfig {
    let mut cfg = if args.demo { SimConfig::demo() } else { SimConfig::default() };
    if let Some(s) = args.seed {
        cfg.seed = s;
    }
    cfg
}

fn window_conf() -> Conf {
    Conf {
        window_title: "Neuroxidize".to_owned(),
        window_width: 1280,
        window_height: 800,
        high_dpi: true,
        ..Default::default()
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let args = Args::parse();

    let mut world = if let Some(path) = &args.load {
        match persist::load(path) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("load failed ({}); falling back to a fresh world", e);
                World::new(default_config(&args))
            }
        }
    } else {
        World::new(default_config(&args))
    };
    let bg = Color::from_rgba(18, 20, 28, 255);

    let mut paused = false;
    let mut speed_mult: u32 = args.speed.max(1);
    let mut selection: Option<Selection> = None;
    let mut save_msg: Option<(String, f32)> = None; // (text, ttl)
    let mut inspector_w: f32 = 360.0;
    let mut dragging_splitter = false;

    const SPLITTER_HITBOX: f32 = 8.0;
    const MIN_INSPECTOR_W: f32 = 220.0;
    const MIN_WORLD_W: f32 = 320.0;

    loop {
        let sw = screen_width();
        let sh = screen_height();
        inspector_w = inspector_w.clamp(MIN_INSPECTOR_W, (sw - MIN_WORLD_W).max(MIN_INSPECTOR_W));
        let world_view_w = sw - inspector_w;
        let cam = Camera::fit_world_in_rect(&world, world_view_w, sh);

        let (mx, my) = mouse_position();
        let over_splitter = (mx - world_view_w).abs() < SPLITTER_HITBOX;

        if is_mouse_button_pressed(MouseButton::Left) && over_splitter {
            dragging_splitter = true;
        }
        if !is_mouse_button_down(MouseButton::Left) {
            dragging_splitter = false;
        }
        if dragging_splitter {
            inspector_w =
                (sw - mx).clamp(MIN_INSPECTOR_W, (sw - MIN_WORLD_W).max(MIN_INSPECTOR_W));
        }

        // Input
        if is_key_pressed(KeyCode::Space) {
            paused = !paused;
        }
        if is_key_pressed(KeyCode::Up) {
            speed_mult = (speed_mult * 2).min(256);
        }
        if is_key_pressed(KeyCode::Down) {
            speed_mult = (speed_mult / 2).max(1);
        }
        if is_key_pressed(KeyCode::R) {
            world = World::new(world.config.clone());
            selection = None;
        }
        if is_key_pressed(KeyCode::F5) {
            match persist::save(&world, SAVE_PATH) {
                Ok(()) => save_msg = Some((format!("saved -> {}", SAVE_PATH), 2.0)),
                Err(e) => save_msg = Some((format!("save failed: {}", e), 3.0)),
            }
        }
        if is_key_pressed(KeyCode::F9) {
            match persist::load(SAVE_PATH) {
                Ok(w) => {
                    world = w;
                    save_msg = Some((format!("loaded <- {}", SAVE_PATH), 2.0));
                }
                Err(e) => save_msg = Some((format!("load failed: {}", e), 3.0)),
            }
        }
        if is_mouse_button_pressed(MouseButton::Left) && !over_splitter && mx < world_view_w {
            let (wx, wy) = cam.unproject(mx, my);
            let pick_r = (world.config.creature_radius * 8.0).max(24.0);
            if let Some(c) = pick_creature_at(&world, wx, wy, pick_r) {
                let idx = world.creatures.iter().position(|x| x.id == c.id).unwrap();
                let activations = capture_activations(&world.creatures[idx], &world, idx);
                selection = Some(Selection {
                    id: c.id,
                    lineage_id: c.lineage_id,
                    snapshot: c.clone(),
                    activations,
                    alive: true,
                });
            } else {
                selection = None;
            }
        }
        let _ = my;
        if is_key_pressed(KeyCode::Escape) {
            break;
        }

        if !paused {
            for _ in 0..speed_mult {
                sim::step(&mut world);
            }
        }

        clear_background(bg);
        draw_world_bounds(&world, &cam);
        draw_world(&world, &cam);

        // Refresh selection from the live world. If the selected creature is gone,
        // try to follow its lineage to a living descendant; otherwise keep the
        // snapshot frozen so the inspector still has something to show.
        if let Some(sel) = selection.as_mut() {
            if let Some(idx) = world.creatures.iter().position(|c| c.alive && c.id == sel.id) {
                sel.snapshot = world.creatures[idx].clone();
                sel.activations = capture_activations(&world.creatures[idx], &world, idx);
                sel.alive = true;
            } else if let Some(descendant) = find_alive_in_lineage(&world, sel.lineage_id) {
                let new_id = descendant.id;
                let idx = world.creatures.iter().position(|c| c.id == new_id).unwrap();
                sel.id = new_id;
                sel.snapshot = world.creatures[idx].clone();
                sel.activations = capture_activations(&world.creatures[idx], &world, idx);
                sel.alive = true;
            } else {
                sel.alive = false;
            }
        }
        if let Some(sel) = &selection {
            if sel.alive {
                draw_selection_overlay(&world, &cam, &sel.snapshot);
            }
        }

        // Population graph (lower-left of world view)
        let graph_w = 240.0_f32.min(world_view_w * 0.35);
        let graph_h = 90.0;
        draw_population_graph(
            &world,
            12.0,
            sh - graph_h - 36.0,
            graph_w,
            graph_h,
        );

        // Right-side inspector panel background
        draw_rectangle(
            world_view_w,
            0.0,
            inspector_w,
            sh,
            Color::new(0.04, 0.05, 0.08, 1.0),
        );
        let splitter_color = if dragging_splitter {
            Color::from_rgba(180, 200, 255, 255)
        } else if over_splitter {
            Color::from_rgba(120, 140, 180, 255)
        } else {
            Color::from_rgba(60, 70, 90, 255)
        };
        let splitter_thickness = if dragging_splitter || over_splitter { 2.5 } else { 1.0 };
        draw_line(world_view_w, 0.0, world_view_w, sh, splitter_thickness, splitter_color);

        // Inspector content
        if let Some(sel) = &selection {
            draw_brain_inspector(
                &sel.snapshot,
                world_view_w + 8.0,
                8.0,
                inspector_w - 16.0,
                sh - 16.0,
                Some(&sel.activations),
            );
            if !sel.alive {
                draw_text(
                    "(lineage extinct — frozen snapshot)",
                    world_view_w + 12.0,
                    sh - 20.0,
                    13.0,
                    Color::new(1.0, 0.5, 0.4, 1.0),
                );
            }
        } else {
            draw_text(
                "click a creature to inspect its brain",
                world_view_w + 16.0,
                28.0,
                14.0,
                GRAY,
            );
        }

        // HUD
        let hud = format!(
            "tick {} | alive {} | food {} | gen {} | speed x{} {}",
            world.tick,
            world.alive_count(),
            world.food.len(),
            world.stats.max_generation,
            speed_mult,
            if paused { "[PAUSED]" } else { "" }
        );
        draw_text(&hud, 16.0, 24.0, 20.0, LIGHTGRAY);
        let counters = format!(
            "births: {} (+{}/tick)  deaths: {} (+{}/tick)  eats: {} (+{}/tick)",
            world.stats.total_births,
            world.stats.births_this_tick,
            world.stats.total_deaths,
            world.stats.deaths_this_tick,
            world.stats.total_eats,
            world.stats.eats_this_tick,
        );
        draw_text(&counters, 16.0, 46.0, 16.0, LIGHTGRAY);
        draw_text(
            "Space=pause  Up/Down=speed  R=reset  Click=inspect  F5=save  F9=load  Esc=quit",
            16.0,
            sh - 14.0,
            14.0,
            GRAY,
        );
        draw_text(&format!("FPS: {}", get_fps()), world_view_w - 110.0, 24.0, 18.0, GRAY);

        if let Some((msg, ttl)) = save_msg.as_mut() {
            draw_text(msg, 16.0, 70.0, 16.0, Color::new(0.8, 0.9, 0.6, *ttl / 3.0));
            *ttl -= get_frame_time();
            if *ttl <= 0.0 {
                save_msg = None;
            }
        }

        next_frame().await;
    }
}
