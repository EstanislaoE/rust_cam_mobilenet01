mod action;
mod camera;
mod classifier;

use camera::CameraStream;
use classifier::MlClassifier;
use action::handle_prediction;
use std::thread;
use std::time::Duration;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(">>> ML Engine 001 Starting...");

    // 1. Initialize Classifier
    println!(">>> Loading ONNX model and ImageNet labels...");
    let classifier = MlClassifier::new("mobilenetv2-12.onnx", "imagenet_classes.txt")?;
    println!(">>> Model loaded successfully!");

    // 2. Initialize Camera (device index 0 = /dev/video0)
    println!(">>> Opening V4L2 Camera on /dev/video0...");
    let mut camera = CameraStream::new(0)?;
    println!(">>> Camera initialized successfully!");

    println!(">>> Starting inference loop (Press Ctrl+C to stop)...");

    loop {
        // Capture frame from camera
        match camera.capture_frame() {
            Ok(frame_bytes) => {
                // Classify frame (224x224 resolution expected by MobileNetV2)
                match classifier.classify(&frame_bytes, 224, 224) {
                    Ok((label, confidence)) => {
                        println!("Prediction: {:<20} | Confidence: {:.2}%", label, confidence * 100.0);
                        
                        // Execute trigger/action logic
                        handle_prediction(&label);
                    }
                    Err(e) => eprintln!("Classification error: {}", e),
                }
            }
            Err(e) => eprintln!("Camera capture error: {}", e),
        }

        // Small delay to keep CPU usage balanced on Pi Zero 2 W
        thread::sleep(Duration::from_millis(100));
    }
}
