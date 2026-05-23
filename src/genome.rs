use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Genome {
    pub params: Vec<f32>,
    pub mutation_rate: f32,
    pub mutation_strength: f32,
}

impl Genome {
    pub fn param_count(input: usize, hidden: usize, output: usize) -> usize {
        input * hidden + hidden + hidden * output + output
    }

    pub fn random<R: Rng>(
        input: usize,
        hidden: usize,
        output: usize,
        mutation_rate: f32,
        mutation_strength: f32,
        rng: &mut R,
    ) -> Self {
        let scale1 = (1.0_f32 / input as f32).sqrt();
        let scale2 = (1.0_f32 / hidden as f32).sqrt();
        let n1 = Normal::new(0.0_f32, scale1).expect("valid normal");
        let n2 = Normal::new(0.0_f32, scale2).expect("valid normal");

        let mut params = Vec::with_capacity(Self::param_count(input, hidden, output));
        for _ in 0..(input * hidden) {
            params.push(n1.sample(rng));
        }
        for _ in 0..hidden {
            params.push(0.0);
        }
        for _ in 0..(hidden * output) {
            params.push(n2.sample(rng));
        }
        for _ in 0..output {
            params.push(0.0);
        }
        Self { params, mutation_rate, mutation_strength }
    }

    pub fn mutated<R: Rng>(&self, rng: &mut R) -> Self {
        let mut new_rate = self.mutation_rate;
        let mut new_strength = self.mutation_strength;

        // Self-mutating meta-parameters (rare, multiplicative noise).
        if rng.gen::<f32>() < 0.01 {
            let n = Normal::new(1.0_f32, 0.1_f32).expect("valid normal");
            new_rate = (self.mutation_rate * n.sample(rng)).clamp(0.001, 0.5);
        }
        if rng.gen::<f32>() < 0.01 {
            let n = Normal::new(1.0_f32, 0.1_f32).expect("valid normal");
            new_strength = (self.mutation_strength * n.sample(rng)).clamp(0.001, 1.0);
        }

        let normal = Normal::new(0.0_f32, new_strength).expect("valid normal");
        let new_params: Vec<f32> = self
            .params
            .iter()
            .map(|&w| {
                if rng.gen::<f32>() < new_rate {
                    (w + normal.sample(rng)).clamp(-10.0, 10.0)
                } else {
                    w
                }
            })
            .collect();

        Self {
            params: new_params,
            mutation_rate: new_rate,
            mutation_strength: new_strength,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn random_has_correct_length() {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let g = Genome::random(10, 16, 4, 0.05, 0.1, &mut rng);
        assert_eq!(g.params.len(), Genome::param_count(10, 16, 4));
    }

    #[test]
    fn mutated_preserves_length() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let g = Genome::random(10, 16, 4, 0.5, 0.1, &mut rng);
        let m = g.mutated(&mut rng);
        assert_eq!(g.params.len(), m.params.len());
    }

    #[test]
    fn mutated_changes_some_weights_at_high_rate() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let g = Genome::random(10, 16, 4, 1.0, 0.5, &mut rng);
        let m = g.mutated(&mut rng);
        let diffs = g.params.iter().zip(m.params.iter()).filter(|(a, b)| (*a - *b).abs() > 1e-6).count();
        assert!(diffs > g.params.len() / 2);
    }
}
