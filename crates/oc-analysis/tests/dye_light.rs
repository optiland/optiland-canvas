//! The live view's dye light (`oc_analysis::dye_light`): the light the dyes
//! emit, from the absorption of one trace of every source, for the picture.
//!
//! What this suite owes:
//!
//! - what a dye absorbed of each light source is the kernel's deposit in its
//!   body from that source alone, to the bit, times the dye's share
//!   `α_k / α`; two dyes in one body split it by their shares;
//! - what a dye emits is `QY · Σ(P · λ_abs) · Σ_i p_i / λ_i`: with one
//!   emission line `λm`, `QY · absorbed · λx / λm`; its segments are at its
//!   own wavelengths;
//! - each dye segment is tagged with the light source that excited the dye
//!   and the dye, and two sources split the tags;
//! - no absorbed light gives no dye light: a source off the dye's band, a
//!   blocked source, a source that is off, a stain, a scene without dyes;
//!   the notes say which;
//! - the dye light has its own floor, so light far dimmer than the
//!   excitation is drawn; a ray held by total internal reflection stops at
//!   the picture's depth;
//! - the same scene gives the same picture, to the bit.

use oc_analysis::dye_light::{DyeLightBins, DYE_LIGHT_FLOOR, DYE_LIGHT_MAX_DEPTH, DYE_LIGHT_RAYS};
use oc_analysis::{light_tag, DyeLight};
use oc_core::id::LayerId;
use oc_core::material::Material;
use oc_core::scene::Spectrum;
use oc_core::scene3::{
    AbsorptionModel, Body3, Dye, DyeCurve, ObjectCommon, SamplingSequence, Scene3, SolidGeometry3,
    SurfaceProps3,
};
use oc_core::vec3::{Isometry3, Vec3};
use oc_trace::{depth_for_scene3, DepositLayer, ObjectRef3, TraceConfig3, TraceJob3};
use std::f64::consts::LN_10;

/// The excitation line the dyes absorb.
const EXCITE: f64 = 0.488;

fn cfg(scene: &Scene3) -> TraceConfig3 {
    TraceConfig3 {
        ghosts: false,
        max_depth: depth_for_scene3(scene, false, 0),
        ..TraceConfig3::default()
    }
}

/// A dye that attenuates `alpha` per mm across 480 to 500 nm and nothing
/// outside 470 to 510 nm: 10 µM, with the ε that gives `alpha`. Its
/// emission, if any, is `(λ µm, photons)`.
fn dye(name: &str, alpha: f64, qy: Option<f64>, emission: &[(f64, f64)]) -> Dye {
    let conc_um = 10.0;
    Dye {
        name: name.into(),
        source: Some(format!("test:{name}")),
        concentration_um: conc_um,
        epsilon_per_m_cm: alpha * 10.0 / (LN_10 * conc_um * 1e-6),
        absorption: DyeCurve {
            lambda_um: vec![0.47, 0.48, 0.50, 0.51],
            value: vec![0.0, 1.0, 1.0, 0.0],
        },
        quantum_yield: qy,
        emission: qy.map(|_| DyeCurve {
            lambda_um: emission.iter().map(|e| e.0).collect(),
            value: emission.iter().map(|e| e.1).collect(),
        }),
    }
}

fn dyes(list: Vec<Dye>) -> AbsorptionModel {
    AbsorptionModel::Dyes {
        background: None,
        dyes: list,
    }
}

/// A box body of index `n` at `center`. Its id.
fn cuboid(
    s: &mut Scene3,
    center: Vec3,
    half: Vec3,
    n: f64,
    priority: i32,
    absorption: AbsorptionModel,
) -> u64 {
    let id = s.alloc_object_id();
    let mut common = ObjectCommon::new(id, LayerId(0));
    common.transform = Isometry3::from_pos(center);
    s.bodies.push(Body3 {
        common,
        geometry: SolidGeometry3::Box {
            half_extents_mm: half,
        },
        material: Material::AbbePoint { nd: n, vd: 50.0 },
        absorption,
        surface: SurfaceProps3::default(),
        priority,
    });
    id.0
}

/// A square beam along +X from `pos`, half-width `half`, `n` × `n` rays.
fn beam(s: &mut Scene3, pos: Vec3, half: f64, n: u32, lambda: f64, seed: u64) -> usize {
    s.add_collimated_beam(pos, half, half, n * n, Spectrum::Monochromatic(lambda));
    let src = &mut s.sources.last_mut().unwrap().samples;
    src.sequence = SamplingSequence::Stratified;
    src.seed = seed;
    s.sources.len() - 1
}

/// A 1 mm slab of index 1 (its faces neither reflect nor bend) across a
/// 2 mm beam at 488 nm, holding `list`; a camera behind it on the axis.
fn slab_scene(list: Vec<Dye>) -> Scene3 {
    let mut s = Scene3::new();
    beam(&mut s, Vec3::ZERO, 1.0, 12, EXCITE, 1);
    cuboid(
        &mut s,
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.5, 3.0, 3.0),
        1.0,
        0,
        dyes(list),
    );
    s.add_area_detector(Vec3::new(30.0, 0.0, 0.0), -Vec3::X, 5.0, 5.0, [4, 4]);
    s
}

/// What the live view does: one trace of every source, the dye bodies'
/// deposits binned as the trace goes, in batches.
fn bins_of(scene: &Scene3) -> DyeLightBins {
    let mut bins = DyeLightBins::new(scene);
    let c = TraceConfig3 {
        deposit_bodies: bins.deposit_bodies(),
        ..cfg(scene)
    };
    let mut job = TraceJob3::new(scene.clone(), c);
    while !job.step(100) {
        bins.add(&job.take_deposits());
    }
    bins.add(&job.take_deposits());
    bins
}

fn light(scene: &Scene3) -> DyeLight {
    bins_of(scene).trace(scene, cfg(scene))
}

/// The kernel's bulk deposits in body `body` from source `source` traced
/// alone, summed in the order traced.
fn deposited(scene: &Scene3, source: usize, body: usize) -> f64 {
    let mut alone = scene.clone();
    alone.sources = vec![scene.sources[source].clone()];
    let c = TraceConfig3 {
        deposit_bodies: [body, body + 1],
        ..cfg(scene)
    };
    let mut job = TraceJob3::new(alone, c);
    while !job.step(usize::MAX) {}
    job.finish()
        .deposits
        .iter()
        .filter(|d| {
            d.layer == DepositLayer::Bulk && matches!(d.object, ObjectRef3::Body(b, _) if b == body)
        })
        .fold(0.0, |a, d| a + d.flux)
}

fn tags_of(l: &DyeLight) -> Vec<(u32, u32)> {
    let mut t: Vec<(u32, u32)> = l.tags.iter().map(|t| (t & 0xFFFF, t >> 16)).collect();
    t.sort_unstable();
    t.dedup();
    t
}

/// One emission line: of `P` absorbed at `λx` a dye emits
/// `QY · P · λx / λm`; a spectrum, `QY · P · λx · Σ p_i / λ_i`. What it
/// absorbed is the kernel's deposit, to the bit, and its light is at its own
/// wavelengths, tagged with the source and the dye.
#[test]
fn a_dye_emits_its_yield_in_photons_of_what_the_kernel_deposits() {
    let (qy, lm) = (0.6, 0.52);
    let s = slab_scene(vec![dye("EGFP", 0.4, Some(qy), &[(lm, 1.0)])]);
    let l = light(&s);
    assert_eq!(l.dyes.len(), 1);
    assert_eq!(
        (l.dyes[0].name.as_str(), l.dyes[0].source.as_deref()),
        ("EGFP", Some("test:EGFP"))
    );
    assert_eq!(l.sources, vec![s.sources[0].id]);
    let want = deposited(&s, 0, 0);
    assert_eq!(
        l.absorbed[0].to_bits(),
        want.to_bits(),
        "the kernel's deposit"
    );
    assert!(
        (want - (1.0 - (-0.4f64).exp())).abs() < 1e-9,
        "Beer–Lambert: {want}"
    );
    let e = qy * l.absorbed[0] * EXCITE / lm;
    assert!(
        (l.emitted[0] - e).abs() < 1e-12 * e,
        "{} vs {e}",
        l.emitted[0]
    );
    assert!(!l.segments.is_empty() && l.segments.len() == l.tags.len());
    assert!(l.segments.iter().all(|s| s.lambda_um == lm));
    assert_eq!(tags_of(&l), vec![(0, 1)]);
    assert!(l.tags.iter().all(|&t| t == light_tag(Some(0), Some(0))));
    assert!(
        l.rays >= DYE_LIGHT_RAYS / 2 && l.rays <= 2 * DYE_LIGHT_RAYS,
        "{} rays",
        l.rays
    );
    assert!(l.notes.is_empty(), "{:?}", l.notes);

    let spectrum = [(0.54, 1.0), (0.55, 2.0), (0.56, 1.0)];
    let s = slab_scene(vec![dye("A", 0.4, Some(qy), &spectrum)]);
    let l = light(&s);
    let e = qy * l.absorbed[0] * EXCITE * (0.25 / 0.54 + 0.5 / 0.55 + 0.25 / 0.56);
    assert!(
        (l.emitted[0] - e).abs() < 1e-12 * e,
        "{} vs {e}",
        l.emitted[0]
    );
    assert!(l
        .segments
        .iter()
        .all(|s| [0.54, 0.55, 0.56].contains(&s.lambda_um)));
}

/// Two dyes in one body take the body's absorption by their shares
/// `α_k / α`, each emits its own light under its own tag, and a stain takes
/// its share and gives none.
#[test]
fn two_dyes_in_one_body_split_the_absorption_by_their_shares() {
    let s = slab_scene(vec![
        dye(
            "A",
            0.3,
            Some(0.6),
            &[(0.54, 1.0), (0.55, 2.0), (0.56, 1.0)],
        ),
        dye("stain", 0.2, None, &[]),
        dye("B", 0.1, Some(0.9), &[(0.60, 1.0)]),
    ]);
    let l = light(&s);
    let names: Vec<&str> = l.dyes.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names, ["A", "B"], "the stain gives no light");
    assert!(
        l.notes
            .iter()
            .any(|n| n.contains("\"stain\"") && n.contains("no quantum yield")),
        "{:?}",
        l.notes
    );
    let all = deposited(&s, 0, 0);
    assert!(
        (l.absorbed[0] - all * 0.5).abs() < 1e-12,
        "A: {}",
        l.absorbed[0]
    );
    assert!(
        (l.absorbed[1] - all / 6.0).abs() < 1e-12,
        "B: {}",
        l.absorbed[1]
    );
    assert!((l.absorbed[0] / l.absorbed[1] - 3.0).abs() < 1e-9);
    assert_eq!(tags_of(&l), vec![(0, 1), (0, 2)]);
    for (seg, tag) in l.segments.iter().zip(&l.tags) {
        match tag >> 16 {
            1 => assert!([0.54, 0.55, 0.56].contains(&seg.lambda_um)),
            2 => assert_eq!(seg.lambda_um, 0.60),
            t => panic!("tag {t}"),
        }
    }
}

/// Two sources that excite the dye split its light: what each put in is what
/// it deposits traced alone, to the bit, and the tags name each. A third
/// source off the dye's band excites nothing, and a note says so.
#[test]
fn two_sources_tag_the_dye_light_they_excite() {
    let mut s = slab_scene(vec![dye("EGFP", 0.4, Some(0.6), &[(0.52, 1.0)])]);
    s.sources[0].transform = Isometry3::from_pos(Vec3::new(0.0, -1.5, 0.0));
    let dim = beam(&mut s, Vec3::new(0.0, 1.5, 0.0), 1.0, 8, EXCITE, 7);
    s.sources[dim].flux = 0.5;
    beam(&mut s, Vec3::ZERO, 1.0, 8, 0.65, 3);
    let l = light(&s);
    assert_eq!(l.sources.len(), 3);
    for (src, absorbed) in l.absorbed.iter().enumerate() {
        assert_eq!(
            absorbed.to_bits(),
            deposited(&s, src, 0).to_bits(),
            "source {src}"
        );
    }
    assert!(l.absorbed[0] > 0.0 && l.absorbed[1] > 0.0 && l.absorbed[2] == 0.0);
    assert_eq!(tags_of(&l), vec![(0, 1), (1, 1)]);
    let red = s.sources[2].id.0;
    assert!(
        l.notes == vec![format!("light source {red} excites no fluorescent dye")],
        "{:?}",
        l.notes
    );
    // The rays go by power: the brighter excitation has more of them.
    let count = |src: u32| l.tags.iter().filter(|t| *t & 0xFFFF == src).count();
    assert!(l.absorbed[0] > l.absorbed[1] && count(0) > count(1));
}

/// No absorbed light gives no dye light: a source off the dye's band, a
/// source a stop blocks, a source that is off, a scene whose only dye is a
/// stain, and a scene with no dye. The notes say why.
#[test]
fn no_absorbed_light_gives_no_dye_light() {
    let egfp = || vec![dye("EGFP", 0.4, Some(0.6), &[(0.52, 1.0)])];
    let none = |l: &DyeLight| l.segments.is_empty() && l.tags.is_empty() && l.rays == 0;

    let mut off_band = slab_scene(egfp());
    off_band.sources[0].spectrum = Spectrum::Monochromatic(0.65);
    let mut blocked = slab_scene(egfp());
    let stop = blocked.add_aperture(Vec3::new(5.0, 0.0, 0.0), 0.2, 0.0);
    let a = blocked
        .apertures
        .iter_mut()
        .find(|a| a.common.id.0 == stop)
        .unwrap();
    // The opening off the beam, the mask across all of it.
    a.common.transform.pos = Vec3::new(5.0, 20.0, 0.0);
    a.shape.outer_extent = Some(oc_core::scene3::PlanarShape2::Disc { radius_mm: 60.0 });
    let mut dark = slab_scene(egfp());
    dark.sources[0].flux = 0.0;
    for (what, s) in [
        ("off its band", off_band),
        ("blocked", blocked),
        ("off", dark),
    ] {
        let l = light(&s);
        assert!(none(&l), "{what}: {} segments", l.segments.len());
        assert_eq!(l.absorbed, vec![0.0], "{what}");
        assert!(
            l.notes
                .iter()
                .any(|n| n.contains("\"EGFP\"") && n.contains("absorbed no light")),
            "{what}: {:?}",
            l.notes
        );
        assert!(
            l.notes
                .iter()
                .any(|n| n.contains("excites no fluorescent dye")),
            "{what}: {:?}",
            l.notes
        );
    }

    let stain = slab_scene(vec![dye("eosin", 0.4, None, &[])]);
    let bins = bins_of(&stain);
    assert!(bins.is_empty() && bins.deposit_bodies() == [0, 0]);
    let l = bins.trace(&stain, cfg(&stain));
    assert!(none(&l) && l.dyes.is_empty());
    assert_eq!(l.notes.len(), 2, "{:?}", l.notes);
    assert!(l.notes[0].contains("\"eosin\"") && l.notes[0].contains("no quantum yield"));
    assert_eq!(l.notes[1], "no fluorescent dye in the scene");

    let mut plain = slab_scene(Vec::new());
    plain.bodies[0].absorption = AbsorptionModel::Constant { alpha_per_mm: 0.4 };
    let l = light(&plain);
    assert!(none(&l));
    assert_eq!(l.notes, vec!["no fluorescent dye in the scene".to_string()]);
}

/// Dye light far dimmer than the excitation is drawn: it has a floor of its
/// own, a share of its brightest segment. The same scene gives the same
/// picture, to the bit.
#[test]
fn dim_dye_light_has_its_own_floor_and_the_picture_repeats() {
    let s = slab_scene(vec![dye("faint", 1e-4, Some(0.6), &[(0.52, 1.0)])]);
    let l = light(&s);
    let ray = 1.0 / 144.0;
    let brightest = l.segments.iter().map(|s| s.flux_end).fold(0.0, f64::max);
    assert!(
        brightest > 0.0 && brightest < 1e-5 * ray,
        "{brightest} against {ray}"
    );
    assert!(l
        .segments
        .iter()
        .all(|s| s.flux_end >= DYE_LIGHT_FLOOR * brightest));
    assert!(l.segments.len() > 1000, "{} segments", l.segments.len());

    let again = light(&s);
    let bits = |l: &DyeLight| -> Vec<[u64; 7]> {
        l.segments
            .iter()
            .map(|s| [s.a.x, s.a.y, s.a.z, s.b.x, s.b.y, s.b.z, s.flux_end].map(f64::to_bits))
            .collect()
    };
    assert_eq!(bits(&l), bits(&again));
    assert_eq!(l.tags, again.tags);
}

/// Light a dye emits inside a glass plate is held there by total internal
/// reflection: each ray stops at the picture's depth, and a note says so.
#[test]
fn light_held_in_a_plate_stops_at_the_pictures_depth() {
    let mut s = Scene3::new();
    beam(&mut s, Vec3::ZERO, 1.0, 12, EXCITE, 1);
    cuboid(
        &mut s,
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.5, 100.0, 100.0),
        1.5,
        0,
        AbsorptionModel::None,
    );
    cuboid(
        &mut s,
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.005, 100.0, 100.0),
        1.5,
        1,
        dyes(vec![dye("EGFP", 40.0, Some(0.6), &[(0.52, 1.0)])]),
    );
    s.add_area_detector(Vec3::new(30.0, 0.0, 0.0), -Vec3::X, 5.0, 5.0, [4, 4]);
    // A scene as deep as a large one, so the picture's own limit is the one
    // that stops the held light.
    let deep = TraceConfig3 {
        max_depth: 200,
        ..cfg(&s)
    };
    let l = bins_of(&s).trace(&s, deep);
    let limit = format!("limit of {DYE_LIGHT_MAX_DEPTH} interactions");
    assert!(l.notes.iter().any(|n| n.contains(&limit)), "{:?}", l.notes);
    // At most the depth's worth of segments per ray, and far fewer than the
    // scene's depth would give.
    assert!(
        (l.segments.len() as u64) <= l.rays * (DYE_LIGHT_MAX_DEPTH as u64 + 1),
        "{} segments of {} rays",
        l.segments.len(),
        l.rays
    );
}
