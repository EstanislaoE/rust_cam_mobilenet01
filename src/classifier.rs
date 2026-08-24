use image::imageops::FilterType;
use ndarray::Array4;
use ort::{inputs, session::Session, value::Tensor};
use std::fs::File;
use std::io::{BufRead, BufReader};

pub struct MlClassifier {
    session: Session,
    labels: Vec<String>,
}

impl MlClassifier {
    pub fn new(model_path: &str, label_path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let session = Session::builder()?
            .commit_from_file(model_path)?;

        let file = File::open(label_path)?;
        let reader = BufReader::new(file);
        let labels: Vec<String> = reader.lines().filter_map(|line| line.ok()).collect();

        Ok(Self { session, labels })
    }

    pub fn classify(&mut self, image_bytes: &[u8], target_width: u32, target_height: u32) -> Result<(String, f32), Box<dyn std::error::Error>> {
        let img = image::load_from_memory(image_bytes)?;
        let resized = img.resize_exact(target_width, target_height, FilterType::Triangle);
        let rgb_img = resized.to_rgb8();

        let mut input_array = Array4::<f32>::zeros((1, 3, target_height as usize, target_width as usize));

        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];

        for (x, y, pixel) in rgb_img.enumerate_pixels() {
            let r = pixel[0] as f32 / 255.0;
            let g = pixel[1] as f32 / 255.0;
            let b = pixel[2] as f32 / 255.0;

            input_array[[0, 0, y as usize, x as usize]] = (r - mean[0]) / std[0];
            input_array[[0, 1, y as usize, x as usize]] = (g - mean[1]) / std[1];
            input_array[[0, 2, y as usize, x as usize]] = (b - mean[2]) / std[2];
        }

        let input_tensor = Tensor::from_array(input_array)?;
        let outputs = self.session.run(inputs!["input" => input_tensor])?;

        // Extract shape and slice tuple; .1 gives the &[f32] logits
        let output_tensor = outputs["output"].try_extract_tensor::<f32>()?;
        let logits = output_tensor.1;

        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
        let sum_exps: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&x| x / sum_exps).collect();

        let mut max_idx = 0;
        let mut max_prob = 0.0f32;

        for (i, &prob) in probs.iter().enumerate() {
            if prob > max_prob {
                max_prob = prob;
                max_idx = i;
            }
        }

        let label = self.labels.get(max_idx)
            .cloned()
            .unwrap_or_else(|| format!("Class {}", max_idx));

        Ok((label, max_prob))
    }
}