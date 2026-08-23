use std::sync::Arc;
use tract_onnx::prelude::*;

pub struct MlClassifier {
    model: Arc<TypedSimplePlan>,
    labels: Vec<String>,
}

impl MlClassifier {
    pub fn new(model_path: &str, labels_path: &str) -> TractResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(model_path)?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), [1, 3, 224, 224]))?
            .into_typed()?
            .into_decluttered()?;

        let runnable = model.into_runnable()?;

        let labels_content = std::fs::read_to_string(labels_path)?;
        let labels = labels_content.lines().map(|s| s.to_string()).collect();

        Ok(Self {
            model: runnable,
            labels,
        })
    }

    pub fn classify(&self, _frame_bytes: &[u8], _width: u32, _height: u32) -> TractResult<(String, f32)> {
        let tensor = Tensor::zero::<f32>(&[1, 3, 224, 224])?;
        let outputs = self.model.run(tvec!(tensor.into()))?;

        if let Some(first_output) = outputs.first() {
            // Extract the flat slice from the tensor view
            let scores = first_output.to_plain_array_view::<f32>()?;
            
            let mut best_idx = 0;
            let mut max_score = f32::MIN;

            for (idx, &score) in scores.iter().enumerate() {
                if score > max_score {
                    max_score = score;
                    best_idx = idx;
                }
            }

            let label = self.labels.get(best_idx).cloned().unwrap_or_else(|| "Unknown".to_string());
            Ok((label, max_score))
        } else {
            Ok(("Unknown".to_string(), 0.0))
        }
    }
}