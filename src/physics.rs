pub fn wrap(v: f32, max: f32) -> f32 {
    let m = v.rem_euclid(max);
    if m.is_finite() { m } else { 0.0 }
}

pub fn toroidal_delta(a: f32, b: f32, size: f32) -> f32 {
    let d = b - a;
    let half = size * 0.5;
    if d > half {
        d - size
    } else if d < -half {
        d + size
    } else {
        d
    }
}

pub fn toroidal_distance(ax: f32, ay: f32, bx: f32, by: f32, w: f32, h: f32) -> f32 {
    let dx = toroidal_delta(ax, bx, w);
    let dy = toroidal_delta(ay, by, h);
    (dx * dx + dy * dy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_handles_negative() {
        assert!((wrap(-1.0, 10.0) - 9.0).abs() < 1e-5);
    }

    #[test]
    fn wrap_handles_overshoot() {
        assert!((wrap(11.0, 10.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn toroidal_delta_picks_short_way() {
        assert!((toroidal_delta(1.0, 9.0, 10.0) - (-2.0)).abs() < 1e-5);
        assert!((toroidal_delta(9.0, 1.0, 10.0) - 2.0).abs() < 1e-5);
    }
}
