use std::fmt;
use rand::{rng, Rng};
use std::ops::{Add, Sub, Mul, Div};


pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>, 
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(data.len(), expected_len, "Data length must match shape product");
        Self { data, shape }
    }

    pub fn zeros(shape: &[usize]) -> Self {
        let size: usize = shape.iter().product();
        Self { data: vec![0.0; size], shape: shape.to_vec() }
    }

    pub fn random_uniform(shape: &[usize], low: f32, high: f32) -> Self {
        let size: usize = shape.iter().product();
        let mut rng = rng();
        let mut data = Vec::with_capacity(size);
        
        for _ in 0..size {
            let rnd = rng.random_range(0.0..1.0);
            data.push(low + rnd * (high - low));
        }
        
        Self { 
            data, 
            shape: shape.to_vec() 
        }
    }

    pub fn random_normal(shape: &[usize], mean: f32, std_dev: f32) -> Self {
        let size: usize = shape.iter().product();
        let mut rng = rng();
        let mut data = Vec::with_capacity(size);
        
        for i in 0..(size + 1) / 2 {
            let u1: f32 = rng.random_range(0.0..1.0);
            let u2: f32 = rng.random_range(0.0..1.0);
            
            let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            let z1 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).sin();
            
            if 2 * i < size {
                data.push(mean + std_dev * z0);
            }
            if 2 * i + 1 < size {
                data.push(mean + std_dev * z1);
            }
        }
        
        Self { 
            data, 
            shape: shape.to_vec() 
        }
    }

    fn index(&self, indices: &[usize]) -> usize {
        assert_eq!(indices.len(), self.shape.len());
        let mut idx = 0;
        let mut stride = 1;
        for (i, &dim_idx) in indices.iter().rev().enumerate() {
            assert!(dim_idx < self.shape[self.shape.len() - 1 - i]);
            idx += dim_idx * stride;
            stride *= self.shape[self.shape.len() - 1 - i];
        }
        idx
    }

    pub fn get(&self, indices: &[usize]) -> f32 {
        self.data[self.index(indices)]
    }

    pub fn set(&mut self, indices: &[usize], value: f32) {
        let idx = self.index(indices);
        self.data[idx] = value;
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }


     pub fn flatten(&self) -> Tensor {
        Tensor::new(self.data.clone(), vec![self.data.len()])
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Tensor {
        assert_eq!(self.size(), new_shape.iter().product::<usize>(), "Shape mismatch");
        Tensor::new(self.data.clone(), new_shape.to_vec())
    }

    pub fn transpose(&self, axes: &[usize]) -> Tensor {
        assert_eq!(axes.len(), self.shape.len(), "Axes length mismatch");
        let new_shape: Vec<_> = axes.iter().map(|&i| self.shape[i]).collect();
        let mut result = Tensor::zeros(&new_shape);

        fn recurse(
            level: usize,
            current_idx: &mut Vec<usize>,
            source: &Tensor,
            dest: &mut Tensor,
            axes: &[usize],
        ) {
            if level == current_idx.len() {
                let src_idx: Vec<_> = axes.iter().map(|&i| current_idx[i]).collect();
                let val = source.get(&src_idx);
                dest.set(current_idx, val);
                return;
            }
            for i in 0..dest.shape[level] {
                current_idx[level] = i;
                recurse(level + 1, current_idx, source, dest, axes);
            }
        }

        let mut idx = vec![0; new_shape.len()];
        recurse(0, &mut idx, self, &mut result, axes);
        result
    }

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        let data = self.data.iter().map(|&x| f(x)).collect();
        Tensor::new(data, self.shape.clone())
    }

    pub fn sum(&self, axes: Option<&[usize]>) -> Tensor {
        match axes {
            Some(axes) => {
                let mut axes_set = axes.to_vec();
                axes_set.sort_unstable();
                let mut out_shape = vec![];
                for (i, &dim) in self.shape.iter().enumerate() {
                    if !axes_set.contains(&i) {
                        out_shape.push(dim);
                    }
                }

                let mut result = Tensor::zeros(&out_shape);
                let mut out_idx = vec![0; out_shape.len()];

                fn recurse_sum(
                    level: usize,
                    src_idx: &mut Vec<usize>,
                    out_idx: &mut Vec<usize>,
                    src: &Tensor,
                    dest: &mut Tensor,
                    axes: &[usize],
                ) {
                    if level == src_idx.len() {
                        let val = src.get(src_idx);
                        let idx = out_idx.clone();
                        let old = dest.get(&idx);
                        dest.set(&idx, old + val);
                        return;
                    }

                    for i in 0..src.shape[level] {
                        src_idx[level] = i;
                        if !axes.contains(&level) {
                            let pos = out_idx.iter().position(|&x| x == level);
                            if let Some(p) = pos {
                                out_idx[p] = i;
                            }
                        }
                        recurse_sum(level + 1, src_idx, out_idx, src, dest, axes);
                    }
                }

                let mut src_idx = vec![0; self.ndim()];
                recurse_sum(0, &mut src_idx, &mut out_idx, self, &mut result, &axes_set);
                result
            }
            None => Tensor::new(vec![self.data.iter().sum::<f32>()], vec![1]),
        }
    }

     pub fn add(&self, other: &Tensor) -> Tensor {
        self.broadcasted_operation(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.broadcasted_operation(other, |a, b| a - b)
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.broadcasted_operation(other, |a, b| a * b)
    }

    pub fn div(&self, other: &Tensor) -> Tensor {
        self.broadcasted_operation(other, |a, b| a / b)
    }

    pub fn relu(&self) -> Tensor {
        self.map(|x| if x > 0.0 { x } else { 0.0 })
    }

    pub fn sigmoid(&self) -> Tensor {
        self.map(|x| 1.0 / (1.0 + (-x).exp()))
    }

    pub fn tanh(&self) -> Tensor {
        self.map(|x| x.tanh())
    }

    pub fn mean(&self, axes: Option<&[usize]>) -> Tensor {
        let result = self.sum(axes);
        if let Some(axes) = axes {
            let reduction_size: usize = axes.iter().map(|&ax| self.shape[ax]).product();
            result.map(|x| x / reduction_size as f32)
        } else {
            result.map(|x| x / self.size() as f32)
        }
    }

    pub fn max(&self, axes: Option<&[usize]>) -> Tensor {
        self.reduce(axes, |max, x| if x > max { x } else { max }, f32::NEG_INFINITY)
    }

    pub fn min(&self, axes: Option<&[usize]>) -> Tensor {
        self.reduce(axes, |min, x| if x < min { x } else { min }, f32::INFINITY)
    }

    fn reduce(&self, axes: Option<&[usize]>, op: impl Fn(f32, f32) -> f32, initial: f32) -> Tensor {
        match axes {
            Some(axes) => {
                let mut axes_set = axes.to_vec();
                axes_set.sort_unstable();
                
                let mut out_shape = Vec::new();
                for (i, &dim) in self.shape.iter().enumerate() {
                    if !axes_set.contains(&i) {
                        out_shape.push(dim);
                    } else {
                        out_shape.push(1);
                    }
                }

                let mut result = Tensor::new(vec![initial; out_shape.iter().product()], out_shape.clone());

                let mut indices = vec![0; self.ndim()];
                let mut out_indices = vec![0; result.ndim()];
                
                fn recurse(
                    level: usize,
                    indices: &mut Vec<usize>,
                    out_indices: &mut Vec<usize>,
                    tensor: &Tensor,
                    result: &mut Tensor,
                    axes: &[usize],
                    op: &impl Fn(f32, f32) -> f32,
                ) {
                    if level == indices.len() {
                        let mut out_idx = 0;
                        for (i, &idx) in indices.iter().enumerate() {
                            if !axes.contains(&i) {
                                out_indices[out_idx] = idx;
                                out_idx += 1;
                            }
                        }
                        
                        let value = tensor.get(indices);
                        let current = result.get(out_indices);
                        result.set(out_indices, op(current, value));
                        return;
                    }
                    
                    for i in 0..tensor.shape[level] {
                        indices[level] = i;
                        recurse(level + 1, indices, out_indices, tensor, result, axes, op);
                    }
                }

                recurse(0, &mut indices, &mut out_indices, self, &mut result, &axes_set, &op);
                result
            }
            None => {
                let result = self.data.iter().fold(initial, |acc, &x| op(acc, x));
                Tensor::new(vec![result], vec![1])
            }
        }
    }

    fn broadcast_shapes(shape1: &[usize], shape2: &[usize]) -> Option<Vec<usize>> {
        let mut result_shape = Vec::new();
        let mut shape1_rev = shape1.iter().rev();
        let mut shape2_rev = shape2.iter().rev();
        
        loop {
            match (shape1_rev.next(), shape2_rev.next()) {
                (Some(&dim1), Some(&dim2)) => {
                    if dim1 == dim2 {
                        result_shape.push(dim1);
                    } else if dim1 == 1 {
                        result_shape.push(dim2);
                    } else if dim2 == 1 {
                        result_shape.push(dim1);
                    } else {
                        return None;
                    }
                }
                (Some(&dim1), None) => {
                    result_shape.push(dim1);
                }
                (None, Some(&dim2)) => {
                    result_shape.push(dim2);
                }
                (None, None) => break,
            }
        }
        
        result_shape.reverse();
        Some(result_shape)
    }

    fn broadcast_to(&self, target_shape: &[usize]) -> Tensor {
        if self.shape == target_shape {
            return self.clone();
        }
        
        let mut result = Tensor::zeros(target_shape);
        let mut indices = vec![0; target_shape.len()];
        
        fn recurse(
            level: usize,
            indices: &mut Vec<usize>,
            source: &Tensor,
            dest: &mut Tensor,
            source_shape: &[usize],
            target_shape: &[usize],
        ) {
            if level == indices.len() {
                let mut source_indices = Vec::new();
                let source_ndim = source_shape.len();
                let target_ndim = target_shape.len();
                
                for i in 0..source_ndim {
                    let target_idx = target_ndim - source_ndim + i;
                    if target_shape[target_idx] == source_shape[i] {
                        source_indices.push(indices[target_idx]);
                    } else {
                        source_indices.push(0);
                    }
                }
                
                let value = source.get(&source_indices);
                dest.set(indices, value);
                return;
            }
            
            for i in 0..target_shape[level] {
                indices[level] = i;
                recurse(level + 1, indices, source, dest, source_shape, target_shape);
            }
        }
        
        recurse(0, &mut indices, self, &mut result, &self.shape, target_shape);
        result
    }

    fn broadcasted_operation(&self, other: &Tensor, op: impl Fn(f32, f32) -> f32) -> Tensor {
        let broadcast_shape = Tensor::broadcast_shapes(&self.shape, &other.shape)
            .expect("Shapes are not broadcastable");
        
        let a_broadcasted = self.broadcast_to(&broadcast_shape);
        let b_broadcasted = other.broadcast_to(&broadcast_shape);
        
        let mut result_data = Vec::with_capacity(broadcast_shape.iter().product());
        
        for i in 0..a_broadcasted.data.len() {
            result_data.push(op(a_broadcasted.data[i], b_broadcasted.data[i]));
        }
        
        Tensor::new(result_data, broadcast_shape)
    }

    pub fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            shape: self.shape.clone(),
        }
    }
}


impl Add for &Tensor {
    type Output = Tensor;
    fn add(self, other: Self) -> Tensor {
        self.add(other)
    }
}

impl Sub for &Tensor {
    type Output = Tensor;
    fn sub(self, other: Self) -> Tensor {
        self.sub(other)
    }
}

impl Mul for &Tensor {
    type Output = Tensor;
    fn mul(self, other: Self) -> Tensor {
        self.mul(other)
    }
}

impl Div for &Tensor {
    type Output = Tensor;
    fn div(self, other: Self) -> Tensor {
        self.div(other)
    }
}

// Implement Clone trait
impl Clone for Tensor {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            shape: self.shape.clone(),
        }
    }
}

pub fn tensordot(a: &Tensor, b: &Tensor, axes_a: &[usize], axes_b: &[usize]) -> Tensor {
    assert_eq!(axes_a.len(), axes_b.len(), "Axes lengths must match");

    for (&ax_a, &ax_b) in axes_a.iter().zip(axes_b.iter()) {
        assert_eq!(a.shape[ax_a], b.shape[ax_b], "Dimension mismatch for contraction");
    }

    let ndim_a = a.shape.len();
    let ndim_b = b.shape.len();

    let mut out_shape = Vec::new();
    let mut keep_a = Vec::new();
    let mut keep_b = Vec::new();

    for i in 0..ndim_a {
        if !axes_a.contains(&i) {
            out_shape.push(a.shape[i]);
            keep_a.push(i);
        }
    }
    for i in 0..ndim_b {
        if !axes_b.contains(&i) {
            out_shape.push(b.shape[i]);
            keep_b.push(i);
        }
    }

    let mut result = Tensor::new(vec![0.0; out_shape.iter().product()], out_shape.clone());

    fn strides(shape: &[usize]) -> Vec<usize> {
        let mut stride = vec![0; shape.len()];
        let mut s = 1;
        for (i, dim) in shape.iter().rev().enumerate() {
            stride[shape.len() - 1 - i] = s;
            s *= *dim;
        }
        stride
    }

    let stride_a = strides(&a.shape);
    let stride_b = strides(&b.shape);
    let stride_out = strides(&result.shape);

    fn recurse(
        level: usize,
        out_idx: &mut Vec<usize>,
        result: &mut Tensor,
        a: &Tensor,
        b: &Tensor,
        keep_a: &[usize],
        keep_b: &[usize],
        axes_a: &[usize],
        axes_b: &[usize],
        stride_a: &[usize],
        stride_b: &[usize],
        stride_out: &[usize],
    ) {
        if level == out_idx.len() {
            let mut sum = 0.0;

            let _contract_size: usize = axes_a.iter().map(|&ax| a.shape[ax]).product();

            let mut contract_idx = vec![0; axes_a.len()];

            loop {
                let mut idx_a = 0;
                let mut idx_b = 0;

                for (i, &ax) in keep_a.iter().enumerate() {
                    idx_a += out_idx[i] * stride_a[ax];
                }
                for (i, &ax) in keep_b.iter().enumerate() {
                    idx_b += out_idx[keep_a.len() + i] * stride_b[ax];
                }
                for (i, &ax) in axes_a.iter().enumerate() {
                    idx_a += contract_idx[i] * stride_a[ax];
                    idx_b += contract_idx[i] * stride_b[axes_b[i]];
                }

                sum += a.data[idx_a] * b.data[idx_b];

                let mut carry = true;
                for i in (0..contract_idx.len()).rev() {
                    if carry {
                        contract_idx[i] += 1;
                        if contract_idx[i] >= a.shape[axes_a[i]] {
                            contract_idx[i] = 0;
                        } else {
                            carry = false;
                        }
                    }
                }
                if carry {
                    break;
                }
            }

            let flat_out_idx: usize = out_idx
                .iter()
                .zip(stride_out.iter())
                .map(|(&i, &s)| i * s)
                .sum();
            result.data[flat_out_idx] = sum;

            return;
        }

        let dim = result.shape[level];
        for i in 0..dim {
            out_idx[level] = i;
            recurse(
                level + 1,
                out_idx,
                result,
                a,
                b,
                keep_a,
                keep_b,
                axes_a,
                axes_b,
                stride_a,
                stride_b,
                stride_out,
            );
        }
    }

    let mut out_idx = vec![0; result.shape.len()];
    recurse(
        0,
        &mut out_idx,
        &mut result,
        a,
        b,
        &keep_a,
        &keep_b,
        axes_a,
        axes_b,
        &stride_a,
        &stride_b,
        &stride_out,
    );

    result
}


impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Tensor shape: {:?}", self.shape)?;
        writeln!(f, "Data: {:?}", self.data)
    }
}