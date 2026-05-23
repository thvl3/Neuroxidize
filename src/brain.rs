use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Activation {
    Tanh,
    ReLU,
    Sigmoid,
    Linear,
}

impl Activation {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::ReLU => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Linear => x,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseLayer {
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
    pub inputs: usize,
    pub outputs: usize,
    pub activation: Activation,
}

impl DenseLayer {
    pub fn new_random<R: Rng>(
        inputs: usize,
        outputs: usize,
        activation: Activation,
        rng: &mut R,
    ) -> Self {
        let scale = (1.0_f32 / inputs as f32).sqrt();
        let normal = Normal::new(0.0_f32, scale).expect("valid normal distribution");
        let weights: Vec<f32> = (0..inputs * outputs).map(|_| normal.sample(rng)).collect();
        let biases = vec![0.0_f32; outputs];
        Self { weights, biases, inputs, outputs, activation }
    }

    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.inputs);
        debug_assert_eq!(output.len(), self.outputs);
        for o in 0..self.outputs {
            let mut sum = self.biases[o];
            let row_start = o * self.inputs;
            for i in 0..self.inputs {
                sum += self.weights[row_start + i] * input[i];
            }
            output[o] = self.activation.apply(sum);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Brain {
    pub layers: Vec<DenseLayer>,
}

impl Brain {
    pub fn new_random<R: Rng>(
        input: usize,
        hidden: usize,
        output: usize,
        rng: &mut R,
    ) -> Self {
        Self {
            layers: vec![
                DenseLayer::new_random(input, hidden, Activation::Tanh, rng),
                DenseLayer::new_random(hidden, output, Activation::Tanh, rng),
            ],
        }
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut current: Vec<f32> = input.to_vec();
        let mut next: Vec<f32> = Vec::new();
        for layer in &self.layers {
            next.clear();
            next.resize(layer.outputs, 0.0);
            layer.forward(&current, &mut next);
            std::mem::swap(&mut current, &mut next);
        }
        current
    }

    pub fn weight_count(&self) -> usize {
        self.layers.iter().map(|l| l.weights.len() + l.biases.len()).sum()
    }

    pub fn from_params(params: &[f32], input: usize, hidden: usize, output: usize) -> Self {
        let need = input * hidden + hidden + hidden * output + output;
        assert_eq!(params.len(), need, "genome param count mismatch");

        let mut off = 0;
        let w1 = params[off..off + input * hidden].to_vec();
        off += input * hidden;
        let b1 = params[off..off + hidden].to_vec();
        off += hidden;
        let w2 = params[off..off + hidden * output].to_vec();
        off += hidden * output;
        let b2 = params[off..off + output].to_vec();

        Self {
            layers: vec![
                DenseLayer { weights: w1, biases: b1, inputs: input, outputs: hidden, activation: Activation::Tanh },
                DenseLayer { weights: w2, biases: b2, inputs: hidden, outputs: output, activation: Activation::Tanh },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_chacha::ChaCha8Rng;
    use rand::SeedableRng;

    #[test]
    fn forward_produces_finite_outputs() {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let brain = Brain::new_random(10, 16, 4, &mut rng);
        let out = brain.forward(&[0.5; 10]);
        assert_eq!(out.len(), 4);
        for v in out {
            assert!(v.is_finite());
            assert!(v >= -1.0 && v <= 1.0);
        }
    }

    #[test]
    fn forward_known_weights() {
        // identity-ish 2->2 linear layer
        let layer = DenseLayer {
            weights: vec![1.0, 0.0, 0.0, 1.0], // row-major: out0=in0, out1=in1
            biases: vec![0.0, 0.0],
            inputs: 2,
            outputs: 2,
            activation: Activation::Linear,
        };
        let mut out = vec![0.0; 2];
        layer.forward(&[3.0, -1.5], &mut out);
        assert!((out[0] - 3.0).abs() < 1e-6);
        assert!((out[1] - (-1.5)).abs() < 1e-6);
    }
}
