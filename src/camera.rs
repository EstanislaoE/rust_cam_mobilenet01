use std::error::Error;
use v4l::buffer::Type;
use v4l::io::traits::CaptureStream;
use v4l::prelude::*;

pub struct CameraStream {
    stream: MmapStream<'static>,
}

impl CameraStream {
    pub fn new(device_index: usize) -> Result<Self, Box<dyn Error>> {
        let mut dev = Device::new(device_index)?;
        // Request V4L2 Mmap stream
        let stream = MmapStream::with_buffers(&mut dev, Type::VideoCapture, 4)?;
        Ok(Self { stream })
    }

    pub fn capture_frame(&mut self) -> Result<Vec<u8>, Box<dyn Error>> {
        let (buf, _meta) = self.stream.next()?;
        Ok(buf.to_vec()) // Returns raw frame bytes
    }
}