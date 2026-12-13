//! The light the dyes emit, in the settled 3D picture.
//!
//! ```text
//! setDyeLight(on)     the switch; off by default
//! dyeLight()          -> the switch
//! traceWorld3D()      -> the direct segments, then the dye light's (flag 8)
//! traceWorld3DTags()  -> one tag per segment of the last traceWorld3D buffer
//! dyeLightJSON()      -> the dyes and light sources the tags count, and what
//!                        the dye light of the last traceWorld3D did
//! ```
//!
//! With the switch on, the settled trace (the f64 reference) also records
//! what the bodies with a dye that fluoresces absorb, by light source; no
//! second excitation trace. Once it is complete, the first `traceWorld3D`
//! emits that light by the rule of the `fluorescence` analysis and traces a
//! display budget of it ([`oc_analysis::dye_light`]), in this worker, and
//! keeps it with the reference. With the switch off nothing of this runs,
//! and every output is what it was.
//!
//! The dye light is a picture. Every detector number (`detectorResultJSON`,
//! the hits, the maps) stays direct light only; what a dye absorbs and emits,
//! and what of it reaches a detector, is the `fluorescence` analysis. The
//! drag preview (`traceWorld3DFast`, the GPU preview) draws no dye light.

use std::rc::Rc;

use oc_analysis::dye_light::{light_tag, DyeLight, DyeLightBins};
use oc_core::id::SourceId;
use oc_core::scene3::Scene3;
use oc_trace::{Segment3, TraceJob3};
use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::Canvas;

/// The flags bit of a dye segment in the [`Canvas::trace_world_3d`] layout
/// (TIR is 2, a ghost 4).
pub(crate) const DYE_FLAG: u32 = 8;

/// Launch rays traced between two takes of a reference's deposits, so what
/// the dyes absorb is binned as the trace goes rather than held to its end.
pub(crate) const DEPOSIT_BATCH: usize = 4096;

/// What a reference's dyes absorbed, binned as it was traced, and the time
/// the binning took, ms.
pub(crate) struct DyeBinning {
    bins: DyeLightBins,
    ms: f64,
}

impl DyeBinning {
    pub(crate) fn new(scene: &Scene3) -> Self {
        Self {
            bins: DyeLightBins::new(scene),
            ms: 0.0,
        }
    }

    /// The bodies whose absorption the trace records.
    pub(crate) fn deposit_bodies(&self) -> [usize; 2] {
        self.bins.deposit_bodies()
    }

    /// Bin the deposits `job` recorded since the last take.
    pub(crate) fn take(&mut self, job: &mut TraceJob3) {
        let t = now_ms();
        self.bins.add(&job.take_deposits());
        self.ms += now_ms() - t;
    }
}

/// A reference's dye light: binned until it is first drawn, then drawn.
pub(crate) enum DyeState {
    Binned(Box<DyeBinning>),
    Traced(Rc<DyeStage>),
}

impl DyeState {
    pub(crate) fn binned(b: DyeBinning) -> Self {
        Self::Binned(Box::new(b))
    }
}

/// The dye light of a settled frame, and what it cost: the binning and the
/// tracing, ms.
pub(crate) struct DyeStage {
    pub(crate) light: DyeLight,
    pub(crate) ms: f64,
}

/// The last [`Canvas::trace_world_3d`] picture: a tag per segment, and its
/// dye light when it drew one.
#[derive(Default)]
pub(crate) struct WorldPicture {
    pub(crate) tags: Vec<u32>,
    pub(crate) dye: Option<Rc<DyeStage>>,
}

/// A direct segment's tag: its light source's index among `sources`.
pub(crate) fn direct_tag(sources: &[SourceId], s: &Segment3) -> u32 {
    light_tag(
        s.source
            .and_then(|id| sources.iter().position(|x| *x == id)),
        None,
    )
}

/// Milliseconds from an arbitrary start: the worker's `performance.now()`
/// in a browser, the system clock elsewhere.
fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        use wasm_bindgen::JsCast;
        let performance =
            js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("performance"))
                .ok()
                .filter(|p| p.is_object());
        if let Some(p) = performance {
            let now = js_sys::Reflect::get(&p, &JsValue::from_str("now"))
                .ok()
                .and_then(|f| f.dyn_into::<js_sys::Function>().ok())
                .and_then(|f| f.call0(&p).ok())
                .and_then(|v| v.as_f64());
            if let Some(t) = now {
                return t;
            }
        }
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64() * 1e3)
    }
}

#[wasm_bindgen]
impl Canvas {
    /// Turn the dye light of the settled picture on or off (off by default):
    /// with it on, [`Canvas::trace_world_3d`] also draws the light the dyes
    /// of the scene emit, from what they absorb of the light sources. It
    /// moves no revision. Turning it off never traces again; turning it on
    /// after a reference traced with it off traces that reference again, to
    /// record what the dyes absorb (its numbers come out the same).
    #[wasm_bindgen(js_name = setDyeLight)]
    pub fn set_dye_light(&mut self, on: bool) {
        self.dye_light = on;
    }

    /// Whether the dye light is on ([`Canvas::set_dye_light`]).
    #[wasm_bindgen(js_name = dyeLight)]
    pub fn dye_light(&self) -> bool {
        self.dye_light
    }

    /// One tag per segment of the last [`Canvas::trace_world_3d`] buffer, in
    /// its order. Bits 0–15: the index of the segment's light source in the
    /// scene's `sources` list (`0xFFFF` when unknown). Bits 16–31: 0 for
    /// direct light; for dye light, the dye's index in
    /// [`Canvas::dye_light_json`]'s `dyes` plus 1, and the light source is
    /// the one that excited the dye. Empty before the first trace.
    #[wasm_bindgen(js_name = traceWorld3DTags)]
    pub fn trace_world_3d_tags(&self) -> Vec<u32> {
        self.world.borrow().tags.clone()
    }

    /// The dye light of the last [`Canvas::trace_world_3d`], as JSON:
    ///
    /// ```json
    /// {"on": true,
    ///  "dyes": [{"index": 0, "body": 26, "name": "EGFP", "source": "fpbase:egfp"}],
    ///  "sources": [{"index": 0, "id": 23}],
    ///  "rays": 2304, "segments": 9121, "ms": 41.7,
    ///  "notes": ["dye \"DAPI\" in body 26 absorbed no light"]}
    /// ```
    ///
    /// `on`: whether that picture drew the dye light. `dyes`: the dyes that
    /// fluoresce, in the order the tags count them (`body` the id of the body
    /// that holds the dye, `source` where its data came from); `sources`: the
    /// scene's light sources, in the order the tags count them. `rays`: the
    /// dye rays traced; `segments`: the dye segments drawn; `ms`: the time
    /// the dye light took, binning and tracing. `notes`: short facts, such as
    /// a dye that fluoresces but absorbed no light, a light source that
    /// excites no dye, a dye without a quantum yield, or no fluorescent dye
    /// in the scene. With the picture drawn without dye light, `on` is false,
    /// the lists are the scene's, and the rest is zero or empty. The dye
    /// light is a picture: its numbers come from the `fluorescence` analysis.
    #[wasm_bindgen(js_name = dyeLightJSON)]
    pub fn dye_light_json(&self) -> String {
        let world = self.world.borrow();
        let (dyes, sources) = match &world.dye {
            Some(stage) => (stage.light.dyes.clone(), stage.light.sources.clone()),
            None => match &self.scene3 {
                Some(scene) => (
                    DyeLightBins::new(scene).dyes().to_vec(),
                    scene.sources.iter().map(|s| s.id).collect(),
                ),
                None => (Vec::new(), Vec::new()),
            },
        };
        let dyes: Vec<_> = dyes
            .iter()
            .enumerate()
            .map(|(i, d)| json!({ "index": i, "body": d.body, "name": d.name, "source": d.source }))
            .collect();
        let sources: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(i, id)| json!({ "index": i, "id": id.0 }))
            .collect();
        let stage = world.dye.as_deref();
        json!({
            "on": stage.is_some(),
            "dyes": dyes,
            "sources": sources,
            "rays": stage.map_or(0, |s| s.light.rays),
            "segments": stage.map_or(0, |s| s.light.segments.len()),
            "ms": stage.map_or(0.0, |s| s.ms),
            "notes": stage.map_or(Vec::new(), |s| s.light.notes.clone()),
        })
        .to_string()
    }
}

impl Canvas {
    /// Whether a trace of `scene` records what its dyes absorb: the dye
    /// light is on and a dye of the scene fluoresces.
    pub(crate) fn wants_dye_deposits(&self, scene: &Scene3) -> bool {
        self.dye_light
            && scene
                .bodies
                .iter()
                .any(|b| b.absorption.dyes().iter().any(|d| d.is_fluorescent()))
    }

    /// The dye light of the reference in hand: traced the first time it is
    /// asked for, from what the reference binned, and kept with it. With
    /// nothing binned (no dye that fluoresces), the notes say why.
    pub(crate) fn dye_stage(&self, scene: &Scene3) -> Rc<DyeStage> {
        let mut slot = self.reference.borrow_mut();
        if let Some(DyeState::Traced(stage)) = slot.as_ref().and_then(|r| r.dye.as_ref()) {
            return Rc::clone(stage);
        }
        let binning = match slot.as_mut().and_then(|r| r.dye.take()) {
            Some(DyeState::Binned(b)) => *b,
            _ => DyeBinning::new(scene),
        };
        let t = now_ms();
        let light = binning.bins.trace(scene, self.cfg3());
        let stage = Rc::new(DyeStage {
            light,
            ms: binning.ms + (now_ms() - t),
        });
        if let Some(r) = slot.as_mut() {
            r.dye = Some(DyeState::Traced(Rc::clone(&stage)));
        }
        stage
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_core::id::LayerId;
    use oc_core::material::Material;
    use oc_core::scene::Spectrum;
    use oc_core::scene3::{
        AbsorptionModel, Body3, Dye, DyeCurve, ObjectCommon, SamplingSequence, SolidGeometry3,
        SurfaceProps3,
    };
    use oc_core::vec3::{Isometry3, Vec3};
    use serde_json::Value;

    /// EGFP-like: 0.4 per mm across 480 to 500 nm, quantum yield 0.6, one
    /// emission line at 520 nm; or, without a yield, a stain.
    fn dye(qy: Option<f64>) -> Dye {
        let conc_um = 10.0;
        Dye {
            name: "EGFP".into(),
            source: Some("fpbase:egfp".into()),
            concentration_um: conc_um,
            epsilon_per_m_cm: 0.4 * 10.0 / (std::f64::consts::LN_10 * conc_um * 1e-6),
            absorption: DyeCurve {
                lambda_um: vec![0.47, 0.48, 0.50, 0.51],
                value: vec![0.0, 1.0, 1.0, 0.0],
            },
            quantum_yield: qy,
            emission: qy.map(|_| DyeCurve {
                lambda_um: vec![0.52],
                value: vec![1.0],
            }),
        }
    }

    /// A 488 nm beam along +X through a 1 mm slab of glass (index 1.5) that
    /// holds the dye, and a camera behind it.
    fn scene(qy: Option<f64>) -> Scene3 {
        let mut s = Scene3::new();
        s.add_collimated_beam(Vec3::ZERO, 1.0, 1.0, 64, Spectrum::Monochromatic(0.488));
        let src = &mut s.sources[0].samples;
        src.sequence = SamplingSequence::Stratified;
        let id = s.alloc_object_id();
        let mut common = ObjectCommon::new(id, LayerId(0));
        common.transform = Isometry3::from_pos(Vec3::new(10.0, 0.0, 0.0));
        s.bodies.push(Body3 {
            common,
            geometry: SolidGeometry3::Box {
                half_extents_mm: Vec3::new(0.5, 4.0, 4.0),
            },
            material: Material::AbbePoint { nd: 1.5, vd: 60.0 },
            absorption: AbsorptionModel::Dyes {
                background: None,
                dyes: vec![dye(qy)],
            },
            surface: SurfaceProps3::default(),
            priority: 0,
        });
        s.add_area_detector(Vec3::new(30.0, 0.0, 0.0), -Vec3::X, 5.0, 5.0, [8, 8]);
        s
    }

    fn canvas(scene: Scene3) -> Canvas {
        let mut c = Canvas::new();
        c.scene3 = Some(scene);
        c.bump();
        c
    }

    fn info(c: &Canvas) -> Value {
        serde_json::from_str(&c.dye_light_json()).unwrap()
    }

    fn flags(buf: &[f32]) -> Vec<u32> {
        buf.chunks(11).map(|s| s[10] as u32).collect()
    }

    fn bits(buf: &[f32]) -> Vec<u32> {
        buf.iter().map(|x| x.to_bits()).collect()
    }

    fn reference(c: &Canvas) -> Rc<oc_trace::TraceResult3> {
        Rc::clone(&c.reference.borrow().as_ref().unwrap().result)
    }

    /// The switch is off by default, and off the picture holds direct light
    /// only, each segment tagged with its light source; the JSON lists the
    /// scene's dyes and sources and nothing traced.
    #[test]
    fn off_by_default_and_off_the_picture_is_direct_light() {
        let c = canvas(scene(Some(0.6)));
        assert!(!c.dye_light());
        assert!(c.trace_world_3d_tags().is_empty(), "no picture yet");
        let off = c.trace_world_3d();
        assert!(!off.is_empty());
        assert!(flags(&off).iter().all(|f| f & DYE_FLAG == 0));
        let tags = c.trace_world_3d_tags();
        assert_eq!(tags.len(), off.len() / 11);
        assert!(tags.iter().all(|&t| t == light_tag(Some(0), None)));
        let body = c.scene3.as_ref().unwrap().bodies[0].common.id.0;
        let src = c.scene3.as_ref().unwrap().sources[0].id.0;
        assert_eq!(
            info(&c),
            json!({"on": false,
                   "dyes": [{"index": 0, "body": body, "name": "EGFP", "source": "fpbase:egfp"}],
                   "sources": [{"index": 0, "id": src}],
                   "rays": 0, "segments": 0, "ms": 0.0, "notes": []})
        );
    }

    /// On, the direct segments come first, to the bit what they are off,
    /// then the dye light's, flagged 8 and tagged with the source and the
    /// dye. Off again draws what off drew without tracing again, and on again
    /// draws the dye light it kept.
    #[test]
    fn on_the_dye_light_follows_the_direct_light() {
        let off = canvas(scene(Some(0.6))).trace_world_3d();
        let mut c = canvas(scene(Some(0.6)));
        c.set_dye_light(true);
        assert!(c.dye_light());
        let on = c.trace_world_3d();
        assert!(on.len() > off.len());
        assert_eq!(bits(&on[..off.len()]), bits(&off));
        let dye = &on[off.len()..];
        assert!(flags(dye)
            .iter()
            .all(|f| f & DYE_FLAG != 0 && f & !(DYE_FLAG | 6) == 0));
        let tags = c.trace_world_3d_tags();
        assert_eq!(tags.len(), on.len() / 11);
        let (direct, light) = tags.split_at(off.len() / 11);
        assert!(direct.iter().all(|&t| t == light_tag(Some(0), None)));
        assert!(light
            .iter()
            .all(|&t| t == light_tag(Some(0), Some(0)) && t == 0x1_0000));
        let i = info(&c);
        assert_eq!(i["on"], true);
        assert_eq!(i["segments"].as_u64().unwrap() as usize, dye.len() / 11);
        assert!(i["rays"].as_u64().unwrap() > 1000);
        assert!(i["ms"].as_f64().unwrap() >= 0.0);
        assert_eq!(i["dyes"][0]["name"], "EGFP");

        let traced = reference(&c);
        c.set_dye_light(false);
        assert_eq!(bits(&c.trace_world_3d()), bits(&off));
        assert!(
            Rc::ptr_eq(&traced, &reference(&c)),
            "off traces nothing again"
        );
        assert_eq!(c.trace_world_3d_tags().len(), off.len() / 11);
        assert_eq!(info(&c)["on"], false);
        c.set_dye_light(true);
        assert_eq!(bits(&c.trace_world_3d()), bits(&on));
        assert!(
            Rc::ptr_eq(&traced, &reference(&c)),
            "on again keeps its dye light"
        );
    }

    /// Every detector number stays direct light, the dye light on or off;
    /// turning it on after a reference traced with it off traces that
    /// reference again, with the same numbers.
    #[test]
    fn detector_numbers_stay_direct_light() {
        let mut c = canvas(scene(Some(0.6)));
        let det = c.scene3.as_ref().unwrap().detectors[0].common.id.0 as f64;
        c.trace_world_3d();
        let off = c.detector_result_json(det);
        let first = reference(&c);
        c.set_dye_light(true);
        c.trace_world_3d();
        assert!(
            !Rc::ptr_eq(&first, &reference(&c)),
            "traced again, to record the dyes"
        );
        assert_eq!(c.detector_result_json(det), off);
        // The drag preview draws no dye light.
        let fast = c.trace_world_3d_fast();
        c.set_dye_light(false);
        assert_eq!(bits(&fast), bits(&c.trace_world_3d_fast()));
    }

    /// A reference stepped with the dye light on bins the dyes as it goes;
    /// the picture then traces nothing again, and is the one a whole trace
    /// draws, to the bit. A job begun with it off is not dropped when it
    /// goes on.
    #[test]
    fn a_stepped_reference_bins_the_dyes_as_it_goes() {
        let whole = {
            let mut c = canvas(scene(Some(0.6)));
            c.set_dye_light(true);
            (c.trace_world_3d(), c.trace_world_3d_tags())
        };
        let mut c = canvas(scene(Some(0.6)));
        c.set_dye_light(true);
        assert!(c.reference_begin() > 0);
        while c.reference_step(37) < 1.0 {}
        let traced = reference(&c);
        assert_eq!(c.reference_begin(), 0, "traced, with the dyes");
        assert_eq!(bits(&c.trace_world_3d()), bits(&whole.0));
        assert_eq!(c.trace_world_3d_tags(), whole.1);
        assert!(Rc::ptr_eq(&traced, &reference(&c)));

        let mut c = canvas(scene(Some(0.6)));
        assert!(c.reference_begin() > 0);
        assert!(c.reference_step(10) > 0.0);
        c.set_dye_light(true);
        let mut f = c.reference_step(10);
        assert!(f > 0.0, "not dropped");
        while f < 1.0 {
            f = c.reference_step(1000);
        }
        assert_eq!(bits(&c.trace_world_3d()), bits(&whole.0));
    }

    /// No dye that fluoresces, no dye light: a stain, or no dye at all. The
    /// picture is the direct light's, and the notes say why.
    #[test]
    fn no_fluorescent_dye_gives_no_dye_light() {
        let off = canvas(scene(None)).trace_world_3d();
        let mut c = canvas(scene(None));
        c.set_dye_light(true);
        assert_eq!(bits(&c.trace_world_3d()), bits(&off));
        let i = info(&c);
        assert_eq!(
            (i["on"].clone(), i["rays"].clone(), i["dyes"].clone()),
            (json!(true), json!(0), json!([]))
        );
        let notes = i["notes"].as_array().unwrap();
        assert!(notes[0].as_str().unwrap().contains("no quantum yield"));
        assert_eq!(notes[1], "no fluorescent dye in the scene");

        let mut c = Canvas::new();
        c.new_default_scene3();
        let off = c.trace_world_3d();
        c.set_dye_light(true);
        assert_eq!(bits(&c.trace_world_3d()), bits(&off));
        assert_eq!(
            info(&c)["notes"],
            json!(["no fluorescent dye in the scene"])
        );
    }

    /// Two light sources: the tags tell their direct light and the dye light
    /// each excites apart. The same scene twice gives the same picture.
    #[test]
    fn two_sources_split_the_tags_and_the_picture_repeats() {
        let two = || {
            let mut s = scene(Some(0.6));
            let mut more = s.sources[0].clone();
            more.id = s.alloc_source_id();
            more.transform = Isometry3::from_pos(Vec3::new(0.0, 2.0, 0.0));
            more.samples.seed += 3;
            s.sources.push(more);
            let mut c = canvas(s);
            c.set_dye_light(true);
            c
        };
        let c = two();
        let buf = c.trace_world_3d();
        let tags = c.trace_world_3d_tags();
        let mut kinds: Vec<u32> = tags.clone();
        kinds.sort_unstable();
        kinds.dedup();
        assert_eq!(kinds, vec![0, 1, 0x1_0000, 0x1_0001]);
        assert_eq!(info(&c)["sources"].as_array().unwrap().len(), 2);
        let again = two();
        assert_eq!(bits(&again.trace_world_3d()), bits(&buf));
        assert_eq!(again.trace_world_3d_tags(), tags);
    }

    #[test]
    fn no_scene_no_picture() {
        let mut c = Canvas::new();
        c.set_dye_light(true);
        assert!(c.trace_world_3d().is_empty() && c.trace_world_3d_tags().is_empty());
        let i = info(&c);
        assert_eq!(
            (i["on"].clone(), i["dyes"].clone(), i["sources"].clone()),
            (json!(false), json!([]), json!([]))
        );
    }
}
