mod app;
mod config;
mod fluid;
mod gpu;
mod layout;
mod render;
mod tool;
mod ui;

use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = app::App::new();
    event_loop
        .run_app(&mut app)
        .expect("event loop exited with error");
}
