use std::fmt;

pub struct Matrix {
    data:  Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Matrix {
    pub fn new(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols, "Data length must match rows * cols");
        Self { data, rows, cols }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        let data = vec![0.0; rows * cols];
        Self { data, rows, cols }
    }

    pub fn random(rows: usize, cols: usize, low: f32, high: f32) -> Self {
        let mut data = vec![0.0; rows*cols];
        
        for i in 0..rows * cols {
            let rnd = rand::random::<u32>();
            data[i] = low + (rnd as f32 / u32::MAX as f32) * (high - low);
        }

        Self { data, rows, cols }
    }

    fn index(&self, row: usize, col: usize) -> usize {
        row * self.cols + col
    }

    pub fn get(&self, row: usize, col: usize) -> f32 {
        assert!(row < self.rows);
        assert!(col < self.cols);

        let index = self.index(row, col);
        self.data[index]
    }

    pub fn set(&mut self, row: usize, col: usize, value: f32) {
        assert!(row < self.rows);
        assert!(col < self.cols);

        let index = self.index(row, col);
        self.data[index] = value;
    }

   
}

pub fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    assert_eq!(a.cols, b.rows, "Matrix dimension mismatch");

        let mut result = Matrix::zeros(a.rows, b.cols);

        for i in 0..a.rows {
            for j in 0..b.cols {
                let mut sum = 0.0;
                for k in 0..a.cols {
                    sum += a.get(i, k) * b.get(k, j);
                }
                result.set(i, j, sum);
            }
        }

        result
}


impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..self.rows {
            for j in 0..self.cols {
                write!(f, "{:8.4} ", self.get(i, j))?; 
            }
            writeln!(f, "")?
        }
        Ok(())
    }
}