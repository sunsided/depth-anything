//! Shows a live webcam image next to its depth map.
//!
//! Run `tools/convert.py` first: the build embeds the model. The optional argument selects a
//! camera, for example `cargo run --release -p depth-demo -- 4` for `/dev/video4`.

#![forbid(unsafe_code)]

mod worker;

use std::sync::mpsc::Receiver;

use eframe::egui::{self, Image, TextureHandle, TextureOptions, vec2};

use crate::worker::{Update, View};

/// The window state.
struct Demo {
    /// New views, or the reason why the camera or the model stopped.
    updates: Receiver<Update>,
    /// The camera image and the depth map, `None` until the first frame.
    textures: Option<[TextureHandle; 2]>,
    /// The line above the images.
    status: String,
}

impl Demo {
    /// Takes over the newest view from the worker.
    fn update(&mut self, ctx: &egui::Context) {
        match self.updates.try_iter().last() {
            Some(Ok(view)) => self.show(ctx, view),
            Some(Err(error)) => self.status = format!("Stopped: {error}"),
            None => {}
        }
    }

    /// Uploads a view to the GPU.
    fn show(&mut self, ctx: &egui::Context, view: View) {
        self.status = format!(
            "Inference: {} ms. Brighter is nearer.",
            view.time.as_millis()
        );
        let images = [("camera", view.camera), ("depth", view.depth)];
        self.textures =
            Some(images.map(|(name, image)| ctx.load_texture(name, image, TextureOptions::LINEAR)));
    }
}

impl eframe::App for Demo {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        self.update(&ui.ctx().clone());

        egui::CentralPanel::default().show(ui, |ui| {
            ui.label(&self.status);

            let Some(textures) = &self.textures else {
                return;
            };

            let [width, height] = textures[0].resolution();
            #[expect(clippy::cast_precision_loss, reason = "camera sizes are exact in f32")]
            let aspect = height as f32 / width as f32;

            ui.columns(2, |columns| {
                for (column, texture) in columns.iter_mut().zip(textures) {
                    let width = column.available_width();
                    let size = vec2(width, width * aspect);
                    column.add(Image::new((texture.id(), size)).fit_to_exact_size(size));
                }
            });
        });
    }
}

/// Opens the window and starts the camera.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let camera = std::env::args()
        .nth(1)
        .map_or(Ok(0), |index| index.parse())?;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 460.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Depth demo",
        options,
        Box::new(move |cc| {
            Ok(Box::new(Demo {
                updates: worker::start(camera, cc.egui_ctx.clone()),
                textures: None,
                status: "Waiting for the camera".to_owned(),
            }))
        }),
    )?;

    Ok(())
}
