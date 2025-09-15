pub mod matrix;
pub mod tensor;

use crate::tensor::{Tensor}; 

fn main() {
    println!("=== Inisialisasi Tensor ===");
    let input = Tensor::new(vec![1.5, 2.0, -1.0], vec![3]);
    let weights = Tensor::new(vec![0.5, -0.2, 0.8], vec![3]);
    let bias = Tensor::new(vec![0.1], vec![1]);

    println!("Input (x):\n{}", input);
    println!("Bobot (w):\n{}", weights);
    println!("Bias (b):\n{}", bias);

    println!("\n=== Operasi Forward Pass ===");

    let weighted_inputs = &input * &weights;
    println!("Langkah 1: Perkalian Input dan Bobot (x * w)");
    println!("Result:\n{}", weighted_inputs);

    let sum_result = weighted_inputs.sum(None);
    println!("Langkah 2: Penjumlahan Hasil Perkalian (sum(x * w))");
    println!("Result:\n{}", sum_result);

    let before_activation = &sum_result + &bias;
    println!("Langkah 3: Penambahan Bias (+ b)");
    println!("Result:\n{}", before_activation);

    let output = before_activation.relu();
    println!("Langkah 4: Aplikasi Fungsi Aktivasi (ReLU)");
    println!("Final Output:\n{}", output);

    println!("\n=== Visualisasi Neuron di Terminal ===");
    println!("     x1 ---[w1]---\\ ");
    println!("     x2 ---[w2]----|>----[Σ]----[f(x)]-----> Output");
    println!("     x3 ---[w3]---/         ^");
    println!("                           | b");
    println!("                   (Penjumlahan berbobot + Bias)");

    println!("\nOperasi Komputasi:");
    println!("(x1 * w1) + (x2 * w2) + (x3 * w3) + b");
    println!("({} * {}) + ({} * {}) + ({} * {}) + {}", 
             input.get(&[0]), weights.get(&[0]), 
             input.get(&[1]), weights.get(&[1]), 
             input.get(&[2]), weights.get(&[2]), 
             bias.get(&[0]));
    println!("({}) + ({}) + ({}) + {}", 
             input.get(&[0]) * weights.get(&[0]), 
             input.get(&[1]) * weights.get(&[1]), 
             input.get(&[2]) * weights.get(&[2]), 
             bias.get(&[0]));
    println!("{} + {}", before_activation.get(&[0]) - bias.get(&[0]), bias.get(&[0]));
    println!("{} (sebelum aktivasi)", before_activation.get(&[0]));
    println!("{} (setelah aktivasi)", output.get(&[0]));
}