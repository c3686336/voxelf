/// Camera basis shared by interactive and validation renderers.
#[derive(Clone, Copy, Debug)]
pub struct CameraView {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
}

impl Default for CameraView {
    fn default() -> Self {
        Self {
            origin: [1.5, 1.5, 3.0],
            direction: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
        }
    }
}

pub use shader::RendererMode;

/// Linear scene-referred material parameters, without display encoding.
#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub albedo: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            albedo: [1.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.5,
        }
    }
}

/// Fixed view and lighting settings for a validation capture.
#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub camera: CameraView,
    pub renderer: RendererMode,
    pub material: Material,
    pub samples_per_pixel: u32,
    pub target_lod: f32,
    pub target_environment: bool,
    pub spatial_radius: f32,
    pub spatial_neighbors: u32,
    pub temporal_reuse: bool,
    pub history_cap: u32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            camera: CameraView::default(),
            renderer: RendererMode::Reference,
            material: Material::default(),
            samples_per_pixel: 16,
            target_lod: 1.5,
            target_environment: true,
            spatial_radius: 16.0,
            spatial_neighbors: 4,
            temporal_reuse: true,
            history_cap: 20,
        }
    }
}

impl RenderSettings {
    /// Builds the uniform packet shared by interactive rendering and GPU tools.
    pub fn shader_params(
        self,
        depth: u32,
        root: shader::SvoIndex,
        encode_srgb: bool,
        seed: u32,
        linear_output: bool,
    ) -> shader::RenderParams {
        let mut params = shader::RenderParams::new(
            depth,
            root,
            self.material.albedo,
            self.material.metallic,
            self.material.roughness,
            encode_srgb,
            self.renderer,
            self.samples_per_pixel,
            seed,
            linear_output,
        );
        params.target_lod = self.target_lod;
        params.target_environment = u32::from(self.target_environment);
        params.spatial_radius = self.spatial_radius;
        params.spatial_neighbors = self.spatial_neighbors;
        params.temporal_reuse = u32::from(self.temporal_reuse);
        params.history_cap = self.history_cap;
        params
    }
}
