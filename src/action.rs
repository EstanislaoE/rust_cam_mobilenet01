pub fn handle_prediction(prediction: &str) {
    match prediction {
        "person_detected" => {
            println!("[ACTION] Security alert: Person detected!");
            // e.g., trigger_gpio_alarm();
        }
        "empty" => {
            // Idle state
        }
        _ => println!("[INFO] Label: {}", prediction),
    }
}
