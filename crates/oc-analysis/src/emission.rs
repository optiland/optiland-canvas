//! What a dye emits from the light it absorbed: each deposit's share for each
//! dye of its body, the voxels the shares are binned on, and the point sources
//! the emission starts from.
//!
//! One rule, used by the `fluorescence` analysis ([`crate::fluorescence`]) and
//! by the dye light of the live view ([`crate::dye_light`]), so both emit the
//! same light from the same absorption:
//!
//! - of what a body absorbs at `λ`, dye `k` takes `α_k(λ) / α(λ)`
//!   ([`Shares`]);
//! - each voxel sums the flux it absorbed, its first moments, and flux × λ
//!   ([`Cell`], [`Emitter::bin`]);
//! - a lit voxel emits `quantumYield · Σ(P · λ_abs) · Σ_i p_i / λ_i` watts
//!   ([`Emitter::power`]), from the flux-weighted centroid of what it
//!   absorbed, the same into every direction over 4π, with the dye's power
//!   spectrum ([`Emitter::sources`]).

use std::collections::BTreeMap;

use oc_core::geom3::Intersect3;
use oc_core::id::SourceId;
use oc_core::scene::Spectrum;
use oc_core::scene3::{
    AbsorptionModel, AngularDistribution3, EmissionPower, SamplingSequence, Scene3, Source3,
    SourceSampling, SpatialDistribution3,
};
use oc_core::vec3::{Isometry3, Vec3};

/// One voxel's sums: flux, flux × x, y, z, and flux × λ (the photons it
/// absorbed, times `hc`).
pub type Cell = [f64; 5];

/// A body's world bounding box, the box its dyes' voxels span: its low
/// corner and its extent. An error when it has no finite, non-empty extent.
pub fn body_box(scene: &Scene3, body: usize) -> Result<(Vec3, Vec3), String> {
    let b = &scene.bodies[body];
    let bb = b.geometry.aabb_world(&b.common.transform);
    let extent = bb.max - bb.min;
    if !(bb.min.is_finite() && bb.max.is_finite())
        || extent.x <= 0.0
        || extent.y <= 0.0
        || extent.z <= 0.0
    {
        return Err(format!(
            "body {} has no finite bounds to bin on",
            b.common.id.0
        ));
    }
    Ok((bb.min, extent))
}

/// A dye that emits, and the grid of voxels over its body's box that its
/// absorption is binned on.
#[derive(Debug, Clone)]
pub struct Emitter {
    /// Its body's index in the scene, and the body's id.
    pub body: usize,
    pub id: u64,
    /// Its index among its body's dyes: it takes its share `α_k / α` of
    /// what the body absorbs. `None` for a dye whose body's whole absorption
    /// is the dye's.
    pub slot: Option<usize>,
    /// Photons emitted per photon absorbed.
    pub qy: f64,
    /// The emission as power bands, `(λ µm, share of the power)`.
    pub spectrum: Vec<(f64, f64)>,
    /// `Σ p_i / λ_i` of the emission's photon spectrum `p` (normalized),
    /// µm⁻¹: a voxel that absorbed `Σ P · λ` emits `qy · Σ P · λ · per_um`.
    pub per_um: f64,
    /// The grid: its low corner, a voxel's size, and the counts.
    pub lo: Vec3,
    pub size: Vec3,
    pub counts: [u32; 3],
}

impl Emitter {
    /// The dye in slot `slot` of body `body` (see [`Emitter::slot`]), with
    /// quantum yield `qy` and the emission `power`, on a grid of `counts`
    /// voxels over the body's box. An error when the body has no box to bin
    /// on ([`body_box`]).
    pub fn new(
        scene: &Scene3,
        body: usize,
        slot: Option<usize>,
        qy: f64,
        power: EmissionPower,
        counts: [u32; 3],
    ) -> Result<Self, String> {
        let (lo, extent) = body_box(scene, body)?;
        let size = Vec3::new(
            extent.x / counts[0] as f64,
            extent.y / counts[1] as f64,
            extent.z / counts[2] as f64,
        );
        Ok(Self {
            body,
            id: scene.bodies[body].common.id.0,
            slot,
            qy,
            spectrum: power.bands,
            per_um: power.per_um,
            lo,
            size,
            counts,
        })
    }

    /// The voxel `point` is in. A deposit is inside the body, so inside its
    /// box; one a rounding outside is put in the voxel at the edge.
    pub fn voxel(&self, point: Vec3) -> u32 {
        let axis = |x: f64, lo: f64, size: f64, n: u32| -> u32 {
            let i = ((x - lo) / size).floor();
            if i.is_finite() {
                i.clamp(0.0, (n - 1) as f64) as u32
            } else {
                0
            }
        };
        let [nx, ny, nz] = self.counts;
        let ix = axis(point.x, self.lo.x, self.size.x, nx);
        let iy = axis(point.y, self.lo.y, self.size.y, ny);
        let iz = axis(point.z, self.lo.z, self.size.z, nz);
        ix + nx * (iy + ny * iz)
    }

    /// Add `flux` absorbed at `point` and `lambda_um` (this dye's share of a
    /// deposit) to its voxel in `cells`.
    pub fn bin(&self, cells: &mut BTreeMap<u32, Cell>, point: Vec3, lambda_um: f64, flux: f64) {
        let c = cells.entry(self.voxel(point)).or_insert([0.0; 5]);
        c[0] += flux;
        c[1] += flux * point.x;
        c[2] += flux * point.y;
        c[3] += flux * point.z;
        c[4] += flux * lambda_um;
    }

    /// The power a voxel emits: `qy` photons per photon absorbed, each of
    /// energy `hc / λ`, so `qy · Σ(P · λ_abs) · Σ_i p_i / λ_i`.
    pub fn power(&self, cell: &Cell) -> f64 {
        self.qy * cell[4] * self.per_um
    }

    /// The point sources the light of `cells` starts from: one per lit
    /// voxel, at the flux-weighted centroid of what it absorbed, the same
    /// into every direction (a cone of half-angle π), with the dye's power
    /// spectrum and the voxel's [`Emitter::power`]. About `rays` rays in all,
    /// shared by power ([`allocate`]). Voxel `v`'s source has id `v + 1` and
    /// sampling seed `seed(v)`. None when no voxel is lit.
    pub fn sources(
        &self,
        cells: &BTreeMap<u32, Cell>,
        rays: u64,
        seed: impl Fn(u32) -> u64,
    ) -> Vec<Source3> {
        let alloc = allocate(cells, rays);
        if alloc.is_empty() {
            return Vec::new();
        }
        let spectrum = if self.spectrum.len() == 1 {
            Spectrum::Monochromatic(self.spectrum[0].0)
        } else {
            Spectrum::Continuum(self.spectrum.clone())
        };
        alloc
            .into_iter()
            .map(|(v, c, rays)| {
                let at = Vec3::new(c[1] / c[0], c[2] / c[0], c[3] / c[0]);
                Source3 {
                    id: SourceId(v as u64 + 1),
                    transform: Isometry3::from_pos(at),
                    spatial: SpatialDistribution3::Point,
                    angular: AngularDistribution3::UniformConeSolidAngle {
                        half_angle_rad: std::f64::consts::PI,
                    },
                    spectrum: spectrum.clone(),
                    // QY photons per photon absorbed, each of energy hc/λ.
                    flux: self.power(&c),
                    samples: SourceSampling {
                        spatial_samples: 1,
                        angular_samples: rays,
                        seed: seed(v),
                        sequence: SamplingSequence::Stratified,
                    },
                    window: Default::default(),
                }
            })
            .collect()
    }
}

/// Each dye's share of what its body absorbs, `α_k(λ) / α(λ)`
/// ([`AbsorptionModel::dye_shares`]), kept for the body and wavelength last
/// asked for: deposits come in runs of one ray, so of one wavelength.
#[derive(Debug, Clone, Default)]
pub struct Shares {
    last: Option<(usize, u64, Vec<f64>)>,
}

impl Shares {
    /// The share of the dye in slot `slot` of body `body`, whose absorption
    /// is `model`, at `lambda_um`. 0 with no model, for a slot it does not
    /// have, and where the model has no value.
    pub fn of(
        &mut self,
        body: usize,
        model: Option<&AbsorptionModel>,
        slot: usize,
        lambda_um: f64,
    ) -> f64 {
        let key = lambda_um.to_bits();
        if !matches!(&self.last, Some((b, l, _)) if *b == body && *l == key) {
            let shares = model.and_then(|a| a.dye_shares(lambda_um));
            self.last = Some((body, key, shares.unwrap_or_default()));
        }
        self.last
            .as_ref()
            .and_then(|x| x.2.get(slot).copied())
            .unwrap_or(0.0)
    }
}

/// A seed apart from every other, for voxel `v` of emission trace `k`.
pub fn mix(seed: u64, k: u64, v: u64) -> u64 {
    let mut z = seed
        ^ (k + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (v + 1).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The rays each lit voxel of `cells` gets of about `n`: its share of the
/// power, at least one, rounded to a square. Every ray of a trace then
/// carries about the same flux; a voxel's flux is its own, however many rays
/// carry it.
///
/// A square because a voxel's directions are a stratified `m × m` grid of
/// the sphere's unit square, one jittered point per cell: any other count
/// leaves the grid's last row part empty, and the directions it would have
/// held short of light.
pub fn allocate(cells: &BTreeMap<u32, Cell>, n: u64) -> Vec<(u32, Cell, u32)> {
    let total = cells.values().fold(0.0, |a, c| a + c[0]);
    cells
        .iter()
        .filter(|(_, c)| c[0] > 0.0)
        .map(|(&v, c)| {
            let m = (n as f64 * c[0] / total)
                .sqrt()
                .round()
                .clamp(1.0, 65_535.0) as u32;
            (v, *c, m * m)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_go_to_voxels_by_power_and_every_lit_one_gets_one() {
        let mut cells = BTreeMap::new();
        cells.insert(3, [3.0, 0.0, 0.0, 0.0, 0.0]);
        cells.insert(5, [1.0, 0.0, 0.0, 0.0, 0.0]);
        cells.insert(9, [1e-9, 0.0, 0.0, 0.0, 0.0]);
        cells.insert(11, [0.0, 0.0, 0.0, 0.0, 0.0]);
        let a = allocate(&cells, 400);
        let rays: Vec<(u32, u32)> = a.iter().map(|x| (x.0, x.2)).collect();
        // 300 and 100 rays' worth: 17² and 10².
        assert_eq!(rays, vec![(3, 289), (5, 100), (9, 1)]);
    }
}
