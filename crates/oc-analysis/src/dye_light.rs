//! The light the dyes emit, for the live view's picture.
//!
//! The settled live view traces the scene's light sources once (the f64
//! reference, `traceWorld3D` in `oc-wasm`). With the dye light on, that same
//! trace also records where the bodies that hold a fluorescent dye absorb, and
//! each deposit names its light source, so one trace tells what each source
//! puts into each dye ([`DyeLightBins`]). The rule of the `fluorescence`
//! analysis ([`crate::emission`]) then turns each (light source, dye) pair's
//! absorption into point sources: a dye takes its share `α_k / α` of each
//! deposit, each lit voxel emits `quantumYield · Σ(P · λ_abs) · Σ_i p_i / λ_i`
//! from the centroid of its absorption, over 4π, with the dye's spectrum. A few
//! thousand rays of that light are traced for the picture
//! ([`DyeLightBins::trace`]).
//!
//! **A picture, not a number.** No detector is read from the dye light. What
//! a dye absorbs and emits, and what of it reaches each detector, with
//! standard errors, is the `fluorescence` analysis: it traces each source
//! alone, at the rays it is asked for, on a finer grid.
//!
//! **No absorbed light, no dye light.** A source that is off, blocked, or
//! whose spectrum misses a dye's absorption puts nothing into the dye, and the
//! dye gives no light for it; a dye without a quantum yield (a stain) absorbs
//! and gives none. [`DyeLight::notes`] says which.
//!
//! **The picture's choices:**
//!
//! - [`DYE_LIGHT_RAYS`] rays a frame in all, shared out over the (source, dye)
//!   pairs by the power each emits, and within a pair over its lit voxels by
//!   power, at least one each ([`crate::emission::allocate`]);
//! - [`DYE_LIGHT_VOXELS`] voxels along the longest side of a dye body's box,
//!   the other sides in proportion (one across a thin layer): coarser than
//!   the analysis's, which only moves where in a voxel the light starts;
//! - each dye ray is followed for at most [`DYE_LIGHT_MAX_DEPTH`]
//!   interactions: light emitted in a thin layer under a cover glass is held
//!   by total internal reflection and would otherwise zig-zag through the
//!   glass to the scene's depth limit;
//! - a dye segment is drawn when it carries at least [`DYE_LIGHT_FLOOR`] of
//!   the brightest dye segment's flux: dye light is a thousandth of the
//!   excitation or less, so the direct light's floor would drop all of it;
//! - the detectors of the dye light's scene read one cell each, since no
//!   number is read from them: a camera's pixel map, cloned into every block
//!   of the trace, would cost more than the rays. A path does not depend on
//!   it.

use std::collections::BTreeMap;

use oc_core::id::SourceId;
use oc_core::scene3::{AbsorptionModel, DetectorMeasure, Scene3};
use oc_core::vec3::Vec3;
use oc_trace::{Deposit3, DepositLayer, ObjectRef3, Segment3, TraceConfig3, TraceJob3};

use crate::emission::{body_box, mix, Cell, Emitter, Shares};

/// About this many dye rays are traced for a frame, in all.
pub const DYE_LIGHT_RAYS: u64 = 2048;

/// Voxels along the longest side of a dye body's box; the other sides get as
/// many as keeps the voxels about cubic, at least one.
pub const DYE_LIGHT_VOXELS: u32 = 12;

/// The most interactions a dye ray is followed for (and never more than the
/// scene's own depth).
pub const DYE_LIGHT_MAX_DEPTH: u32 = 32;

/// A dye segment is drawn when its flux is at least this share of the
/// brightest dye segment's.
pub const DYE_LIGHT_FLOOR: f64 = 1e-5;

/// A light source's index the tag cannot name.
pub const UNKNOWN_SOURCE: u32 = 0xFFFF;

/// The bits of a picture source's id that number its voxel; the bits above
/// number its (source, dye) pair.
const VOXEL_BITS: u32 = 32;

/// The tag of a segment of the live view. Bits 0–15: the index of its light
/// source in the scene's `sources` list ([`UNKNOWN_SOURCE`] when there is
/// none, or past what 16 bits hold). Bits 16–31: 0 for direct light; for dye
/// light, the dye's index in [`DyeLight::dyes`] plus 1. For dye light the
/// source is the light source that excited the dye.
pub fn light_tag(source: Option<usize>, dye: Option<usize>) -> u32 {
    let s = source
        .filter(|&s| s < UNKNOWN_SOURCE as usize)
        .map_or(UNKNOWN_SOURCE, |s| s as u32);
    let d = dye.map_or(0, |d| (d + 1).min(0xFFFF) as u32);
    s | (d << 16)
}

/// A fluorescent dye of the scene, as the picture names it.
#[derive(Debug, Clone, PartialEq)]
pub struct LightDye {
    /// The id of the body that holds it.
    pub body: u64,
    /// Its name in that body.
    pub name: String,
    /// Where its data came from, for example `fpbase:egfp`.
    pub source: Option<String>,
}

/// What the dyes of a scene absorbed in a trace, by light source and dye,
/// binned as the trace goes ([`DyeLightBins::add`]), until the picture is
/// traced ([`DyeLightBins::trace`]).
#[derive(Debug, Clone)]
pub struct DyeLightBins {
    /// Every dye of the scene that fluoresces, in the scene's order, and
    /// what it emits on the picture's grid.
    dyes: Vec<LightDye>,
    emitters: Vec<Emitter>,
    /// The absorption of each body that holds them, by the body's index.
    models: BTreeMap<usize, AbsorptionModel>,
    /// The scene's light sources, in order.
    sources: Vec<SourceId>,
    /// `[source × dyes + dye]`: each lit voxel's sums, and the power absorbed.
    cells: Vec<BTreeMap<u32, Cell>>,
    absorbed: Vec<f64>,
    shares: Shares,
    /// What a dye body absorbed of light that names no source of the scene.
    unnamed: f64,
    /// What the scene's dyes are, said once.
    notes: Vec<String>,
}

/// The picture's grid over a box of `extent`.
fn picture_counts(extent: Vec3) -> [u32; 3] {
    let longest = extent.x.max(extent.y).max(extent.z);
    let n = |e: f64| {
        ((DYE_LIGHT_VOXELS as f64 * e / longest).round() as u32).clamp(1, DYE_LIGHT_VOXELS)
    };
    [n(extent.x), n(extent.y), n(extent.z)]
}

impl DyeLightBins {
    /// The dyes of `scene` that fluoresce, with nothing absorbed yet. A dye
    /// without a quantum yield, or one this picture cannot place, is left
    /// out, and a note says so.
    pub fn new(scene: &Scene3) -> Self {
        let mut dyes = Vec::new();
        let mut emitters = Vec::new();
        let mut models = BTreeMap::new();
        let mut notes = Vec::new();
        for (i, b) in scene.bodies.iter().enumerate() {
            let id = b.common.id.0;
            for (k, d) in b.absorption.dyes().iter().enumerate() {
                if !d.is_fluorescent() {
                    notes.push(format!(
                        "dye {:?} in body {id} has no quantum yield: it absorbs light but emits none",
                        d.name
                    ));
                    continue;
                }
                // Checked when the scene loads; a scene built in code and
                // never validated is told here rather than trusted.
                let (Some(qy), Some(power)) = (d.quantum_yield, d.emission_power()) else {
                    notes.push(format!(
                        "dye {:?} in body {id} has no valid emission spectrum: it gives no light here",
                        d.name
                    ));
                    continue;
                };
                if !(qy.is_finite() && qy > 0.0 && qy <= 1.0) {
                    notes.push(format!(
                        "dye {:?} in body {id} has a quantum yield of {qy}, not in (0, 1]: it gives no light here",
                        d.name
                    ));
                    continue;
                }
                let emitter = match body_box(scene, i).and_then(|(_, extent)| {
                    Emitter::new(scene, i, Some(k), qy, power, picture_counts(extent))
                }) {
                    Ok(e) => e,
                    Err(e) => {
                        notes.push(format!("{e}: dye {:?} gives no light here", d.name));
                        continue;
                    }
                };
                models.entry(i).or_insert_with(|| b.absorption.clone());
                dyes.push(LightDye {
                    body: id,
                    name: d.name.clone(),
                    source: d.source.clone(),
                });
                emitters.push(emitter);
            }
        }
        let sources: Vec<SourceId> = scene.sources.iter().map(|s| s.id).collect();
        let pairs = sources.len() * dyes.len();
        Self {
            dyes,
            emitters,
            models,
            sources,
            cells: vec![BTreeMap::new(); pairs],
            absorbed: vec![0.0; pairs],
            shares: Shares::default(),
            unnamed: 0.0,
            notes,
        }
    }

    /// The dyes that fluoresce, in the order the tags count them.
    pub fn dyes(&self) -> &[LightDye] {
        &self.dyes
    }

    /// Whether the scene holds no dye that fluoresces.
    pub fn is_empty(&self) -> bool {
        self.dyes.is_empty()
    }

    /// The scene indices `[lo, hi)` a trace records deposits in
    /// ([`TraceConfig3::deposit_bodies`]): every body that holds a dye that
    /// fluoresces, and any body between, whose deposits [`DyeLightBins::add`]
    /// passes over. Empty with no such dye.
    pub fn deposit_bodies(&self) -> [usize; 2] {
        let lo = self.emitters.iter().map(|e| e.body).min().unwrap_or(0);
        let hi = self.emitters.iter().map(|e| e.body + 1).max().unwrap_or(0);
        [lo, hi]
    }

    /// Add deposits of a trace, in the order it traced them. A bulk deposit
    /// in a dye's body gives each of its dyes the share `α_k / α` at the
    /// deposit's wavelength, binned for the deposit's light source.
    pub fn add(&mut self, deposits: &[Deposit3]) {
        let n = self.emitters.len();
        for d in deposits {
            if d.layer != DepositLayer::Bulk {
                continue;
            }
            let ObjectRef3::Body(i, _) = d.object else {
                continue;
            };
            if !self.emitters.iter().any(|e| e.body == i) {
                continue;
            }
            let Some(s) = d
                .source
                .and_then(|id| self.sources.iter().position(|x| *x == id))
            else {
                self.unnamed += d.flux;
                continue;
            };
            for k in 0..n {
                let e = &self.emitters[k];
                if e.body != i {
                    continue;
                }
                let Some(slot) = e.slot else {
                    continue;
                };
                let share = self.shares.of(i, self.models.get(&i), slot, d.lambda_um);
                if share <= 0.0 {
                    continue;
                }
                let flux = d.flux * share;
                self.absorbed[s * n + k] += flux;
                e.bin(&mut self.cells[s * n + k], d.point, d.lambda_um, flux);
            }
        }
    }

    /// Trace the dye light of what was added, through `scene` (the scene the
    /// deposits came from, as drawn) under `cfg` (its settings: profile,
    /// ghosts, depth, bounds). Deterministic: the same bins and scene give
    /// the same segments, to the bit.
    pub fn trace(&self, scene: &Scene3, cfg: TraceConfig3) -> DyeLight {
        let n = self.dyes.len();
        let mut out = DyeLight {
            dyes: self.dyes.clone(),
            sources: self.sources.clone(),
            absorbed: self.absorbed.clone(),
            emitted: vec![0.0; self.absorbed.len()],
            notes: self.notes.clone(),
            ..Default::default()
        };
        if n == 0 {
            out.notes.push("no fluorescent dye in the scene".into());
            return out;
        }
        for (p, cells) in self.cells.iter().enumerate() {
            let e = &self.emitters[p % n];
            out.emitted[p] = cells.values().fold(0.0, |a, c| a + e.power(c));
        }
        for (k, d) in self.dyes.iter().enumerate() {
            if (0..self.sources.len()).all(|s| self.absorbed[s * n + k] <= 0.0) {
                out.notes.push(format!(
                    "dye {:?} in body {} absorbed no light",
                    d.name, d.body
                ));
            }
        }
        for (s, id) in self.sources.iter().enumerate() {
            if (0..n).all(|k| self.absorbed[s * n + k] <= 0.0) {
                out.notes
                    .push(format!("light source {} excites no fluorescent dye", id.0));
            }
        }
        if self.unnamed > 0.0 {
            out.notes.push(
                "a dye absorbed light that names no light source of the scene: that light gives no dye light here"
                    .into(),
            );
        }
        let total = out.emitted.iter().fold(0.0, |a, x| a + x);
        if total.is_nan() || total <= 0.0 {
            return out;
        }

        // The point sources of every pair, in one scene: each source's id
        // names its pair above the voxel's bits.
        let seed = scene
            .sources
            .iter()
            .fold(0x00D7_E11E_u64, |a, s| mix(a, s.id.0, s.samples.seed));
        let mut sources = Vec::new();
        for (p, cells) in self.cells.iter().enumerate() {
            if out.emitted[p].is_nan() || out.emitted[p] <= 0.0 {
                continue;
            }
            let rays = ((DYE_LIGHT_RAYS as f64 * out.emitted[p] / total).round() as u64).max(1);
            let pair = (p as u64) << VOXEL_BITS;
            for mut src in
                self.emitters[p % n].sources(cells, rays, |v| mix(seed, p as u64, v as u64))
            {
                src.id = SourceId(pair | src.id.0);
                sources.push(src);
            }
        }
        let mut picture = scene.clone();
        picture.sources = sources;
        for d in &mut picture.detectors {
            d.bins = [1, 1];
            d.measure = DetectorMeasure::Power;
        }
        let cfg = TraceConfig3 {
            max_depth: cfg.max_depth.min(DYE_LIGHT_MAX_DEPTH),
            record_detector_hits: false,
            record_events: false,
            segment_floor: 0.0,
            object_ledger: false,
            count_bodies: [0, 0],
            deposit_bodies: [0, 0],
            deposit_apertures: false,
            deposit_surfaces: false,
            ..cfg
        };
        let mut job = TraceJob3::new(picture, cfg);
        out.rays = job.progress().1 as u64;
        while !job.step(usize::MAX) {}
        let traced = job.finish();
        let cut = traced.terminations.max_depth;
        if cut > 0 {
            out.notes.push(format!(
                "{cut} branches of dye light stop at the picture's limit of {} interactions",
                cfg.max_depth
            ));
        }
        let brightest = traced
            .segments
            .iter()
            .map(|s| s.flux_end)
            .fold(0.0, f64::max);
        let floor = DYE_LIGHT_FLOOR * brightest;
        for s in traced.segments {
            if s.flux_end < floor {
                continue;
            }
            let pair = s.source.map(|id| (id.0 >> VOXEL_BITS) as usize);
            out.tags.push(match pair {
                Some(p) if p < self.cells.len() => light_tag(Some(p / n), Some(p % n)),
                _ => light_tag(None, None),
            });
            out.segments.push(s);
        }
        out
    }
}

/// The dye light of one frame ([`DyeLightBins::trace`]).
#[derive(Debug, Clone, Default)]
pub struct DyeLight {
    /// The segments drawn, in the order they were traced: those at or above
    /// [`DYE_LIGHT_FLOOR`] of the brightest.
    pub segments: Vec<Segment3>,
    /// One per segment ([`light_tag`]): the light source that excited the
    /// dye, and the dye.
    pub tags: Vec<u32>,
    /// The dyes that fluoresce, in the order the tags count them.
    pub dyes: Vec<LightDye>,
    /// The scene's light sources, in the order the tags count them.
    pub sources: Vec<SourceId>,
    /// The dye rays traced.
    pub rays: u64,
    /// `[source × dyes + dye]`: what each light source put into each dye,
    /// and the power the dye emits of it. The picture's own bookkeeping, at
    /// the reference's rays: the `fluorescence` analysis gives these numbers,
    /// with their errors.
    pub absorbed: Vec<f64>,
    pub emitted: Vec<f64>,
    /// Short facts about what gives no light, and why.
    pub notes: Vec<String>,
}
