//! `fluorescence`: what an ideal lens collects of a dye in water under a
//! cover glass.
//!
//! An isotropic emitter in water, just under a cover glass, and an ideal thin
//! lens of numerical aperture `NA` in air above them. The lens takes the light
//! that leaves the glass within `sin θ_air ≤ NA`: in the water that is the
//! cone `sin θ_w ≤ NA / n_w`, whatever the glass, as `n sin θ` is the same in
//! every layer. Without losses the cone holds `½ (1 − cos θ_w)` of the light.
//! Each face passes its Fresnel share at the ray's own angle, s and p apart
//! and kept apart through the parallel faces, so the lens collects
//!
//! ```text
//! ½ ∫₀^θ_w ½ [T_s,wg(θ) · T_s,ga(θ_g) + T_p,wg(θ) · T_p,ga(θ_g)] sin θ dθ
//! ```
//!
//! of what the dye emits, ghosts off (water to glass, glass to air; the ideal
//! lens has no faces). Not the lossless cone times the transmission at normal
//! incidence: the faces pass less at an angle, the more the larger the NA.
//!
//! What this suite owes: the collected share is that integral, within a few
//! Monte Carlo standard errors, at NA 0.5 and 0.8. The water and the D 263
//! cover glass are the glasses the service gives the tracer for a sample file
//! (`canvas/sample.py` through `canvas/materials.py`, 2026-12-12): water at
//! 20 °C (Daimon and Masumura 2007) by its own formula, relative to air, and
//! SCHOTT D 263 T eco (the stand-in for the cover glasses' D 263 M) as a
//! three-term Sellmeier curve. Their indices are the tracer's own, read from
//! the scene's catalogue at the emission line.

use oc_analysis::{AnalysisJob, AnalysisRequest};
use oc_core::id::LayerId;
use oc_core::material::{Glass, Material};
use oc_core::scene::Spectrum;
use oc_core::scene3::{
    AbsorptionModel, Body3, Dye, DyeCurve, ObjectCommon, SamplingSequence, Scene3, SolidGeometry3,
    SurfaceProps3, SurfaceResponse,
};
use oc_core::vec3::{Isometry3, Vec3};
use oc_trace::TraceConfig3;
use serde_json::Value;
use std::f64::consts::LN_10;

/// Water at 20 °C, `main/H2O/Daimon-20.0C.yml`, divided by the index of air.
const WATER: &str = r#"{"name":"main/H2O/Daimon-20.0C.yml","sell":{"b":[0.4118494460372686,0.34905379640002077,0.10470270812776422],"c":[0.0025118864315095803,0.015848931924611134,10.0]},"nd":1.3330339458301501,"vd":55.71294748374772,"formula":{"kind":"sellmeier2","coefficients":[-0.0005540642851735722,0.5680878248330292,0.005101829712,0.1725220977757773,0.01821153936,0.02085033694862729,0.02620722293,0.11301221805364724,10.69792721]}}"#;

/// SCHOTT D 263 T eco, the cover glasses' stand-in for D 263 M.
const D263: &str = r#"{"name":"D263TECO","sell":{"b":[1.23795755,0.0466468888,2.46700556],"c":[0.00863080926,0.0469074501,264.146296]},"nd":1.5233035494653608,"vd":54.51637861250186}"#;

/// The excitation line, and the one line the dye emits.
const EXCITE: f64 = 0.488;
const EMIT: f64 = 0.52;

/// A No. 1.5 cover glass; the dye's depth under it; the air from the glass
/// to the lens.
const COVER_MM: f64 = 0.175;
const DEPTH_MM: f64 = 0.005;
const AIR_MM: f64 = 50.0;

fn glass(scene: &mut Scene3, json: &str) -> Material {
    let g: Glass = serde_json::from_str(json).unwrap();
    Material::Catalog(scene.catalog.intern(&g).expect("a new glass"))
}

fn cuboid(
    s: &mut Scene3,
    center: Vec3,
    half: Vec3,
    material: Material,
    absorption: AbsorptionModel,
    priority: i32,
) -> u64 {
    let id = s.alloc_object_id();
    let mut common = ObjectCommon::new(id, LayerId(0));
    common.transform = Isometry3::from_pos(center);
    s.bodies.push(Body3 {
        common,
        geometry: SolidGeometry3::Box {
            half_extents_mm: half,
        },
        material,
        absorption,
        surface: SurfaceProps3::default(),
        priority,
    });
    id.0
}

/// `tan θ` from `sin θ`.
fn tan_of(sin: f64) -> f64 {
    sin / (1.0 - sin * sin).sqrt()
}

/// The scene, its axis along +X: water below `x = 0` (2 mm deep, 20 mm
/// wide), the cover glass over it, and a 2 µm cube of dye in water with its
/// centre [`DEPTH_MM`] under the glass, lit by a thin beam up the axis at
/// 488 nm. [`AIR_MM`] above the glass an ideal lens (f = 25 mm) of radius
/// such that the ray leaving the glass at `sin θ_air = na` meets its rim,
/// and a detector at the image, 5 mm square: it takes the light through the
/// lens and nothing that passed outside it. The detector's id, and the
/// indices of water and glass at the emission line.
fn scene(na: f64) -> (Scene3, u64, f64, f64) {
    let mut s = Scene3::new();
    let water = glass(&mut s, WATER);
    let d263 = glass(&mut s, D263);
    let nw = water.index_at(EMIT, &s.catalog).unwrap();
    let ng = d263.index_at(EMIT, &s.catalog).unwrap();
    // As the service nests a sample: the dye layer over its medium, the
    // medium over the glass.
    cuboid(
        &mut s,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 10.0, 10.0),
        water.clone(),
        AbsorptionModel::None,
        2,
    );
    cuboid(
        &mut s,
        Vec3::new(COVER_MM / 2.0, 0.0, 0.0),
        Vec3::new(COVER_MM / 2.0, 11.0, 11.0),
        d263,
        AbsorptionModel::None,
        1,
    );
    // 100 per mm across 480 to 500 nm, nothing at its own 520 nm line.
    let (alpha, conc_um) = (100.0, 10.0);
    let dye = Dye {
        name: "dye".into(),
        source: Some("test:dye".into()),
        concentration_um: conc_um,
        epsilon_per_m_cm: alpha * 10.0 / (LN_10 * conc_um * 1e-6),
        absorption: DyeCurve {
            lambda_um: vec![0.47, 0.48, 0.50, 0.51],
            value: vec![0.0, 1.0, 1.0, 0.0],
        },
        quantum_yield: Some(0.8),
        emission: Some(DyeCurve {
            lambda_um: vec![EMIT],
            value: vec![1.0],
        }),
    };
    cuboid(
        &mut s,
        Vec3::new(-DEPTH_MM, 0.0, 0.0),
        Vec3::splat(0.001),
        water,
        AbsorptionModel::Dyes {
            background: None,
            dyes: vec![dye],
        },
        3,
    );
    s.add_collimated_beam(
        Vec3::new(-3.0, 0.0, 0.0),
        4e-4,
        4e-4,
        16,
        Spectrum::Monochromatic(EXCITE),
    );
    let src = &mut s.sources.last_mut().unwrap().samples;
    src.sequence = SamplingSequence::Stratified;
    src.seed = 11;
    let radius = DEPTH_MM * tan_of(na / nw) + COVER_MM * tan_of(na / ng) + AIR_MM * tan_of(na);
    let lens = SurfaceResponse::ThinLens {
        focal_length_mm: 25.0,
    };
    let x_lens = COVER_MM + AIR_MM;
    s.add_planar_element(Vec3::new(x_lens, 0.0, 0.0), radius, 0.0, lens.clone(), lens);
    // At the image of the dye, which the glass puts 50.12 mm before the lens:
    // 1 / (1/25 − 1/50.12) = 49.9 mm past it.
    let camera = s.add_area_detector(
        Vec3::new(x_lens + 49.9, 0.0, 0.0),
        -Vec3::X,
        5.0,
        5.0,
        [4, 4],
    );
    (s, camera.0, nw, ng)
}

/// Power transmittances `(T_s, T_p)` from index `n1` into `n2` at the angle
/// of incidence `theta` (rad).
fn fresnel(n1: f64, n2: f64, theta: f64) -> (f64, f64) {
    let (s1, c1) = theta.sin_cos();
    let s2 = n1 * s1 / n2;
    let c2 = (1.0 - s2 * s2).sqrt();
    let rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2);
    let rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2);
    (1.0 - rs * rs, 1.0 - rp * rp)
}

/// What the lens collects of an isotropic emitter in water (`nw`) under a
/// glass (`ng`), ghosts off: the integral of the suite's head, by Simpson's
/// rule on 4000 steps (exact to far below the noise). With it, the lossless
/// cone `½ (1 − cos θ_w)`, and that cone times the transmission at normal
/// incidence (what a normal-incidence factor would give).
fn expected(nw: f64, ng: f64, na: f64) -> (f64, f64, f64) {
    let top = (na / nw).asin();
    let through = |theta: f64| {
        let (s1, p1) = fresnel(nw, ng, theta);
        let (s2, p2) = fresnel(ng, 1.0, (nw * theta.sin() / ng).asin());
        0.5 * (s1 * s2 + p1 * p2)
    };
    let steps = 4000;
    let h = top / steps as f64;
    let sum: f64 = (0..=steps)
        .map(|i| {
            let w = if i == 0 || i == steps {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let theta = i as f64 * h;
            w * through(theta) * 0.5 * theta.sin()
        })
        .sum();
    let cone = 0.5 * (1.0 - top.cos());
    (sum * h / 3.0, cone, cone * through(0.0))
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// The collected share at NA 0.5 and 0.8 is the integral of the Fresnel
/// transmission over the cone, within four standard errors.
#[test]
fn the_lens_collects_the_cone_of_its_na_in_the_water_times_fresnel_at_each_angle() {
    for na in [0.5, 0.8] {
        let (s, camera, nw, ng) = scene(na);
        let cfg = TraceConfig3 {
            ghosts: false,
            revision: 1,
            ..TraceConfig3::default()
        };
        let req = AnalysisRequest::from_json(
            r#"{"kind":"fluorescence","rays":400000,"passes":8,"params":{"emissionShare":0.9}}"#,
        )
        .unwrap();
        let mut job = AnalysisJob::new(&s, cfg, req).unwrap();
        while !job.step(u64::MAX) {}
        let r = job.result().unwrap();
        let dye = &r["result"]["dyes"][0];
        let emitted = num(&dye["emitted"]["value"]);
        assert!(emitted > 0.0, "the dye emits");
        let det = r["result"]["detectors"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["detector"] == camera)
            .unwrap();
        let (flux, se) = (
            num(&det["emission"]["flux"]["value"]),
            num(&det["emission"]["flux"]["stderr"]),
        );
        let (share, err) = (flux / emitted, se / emitted);
        let (want, cone, normal) = expected(nw, ng, na);
        eprintln!(
            "NA {na}: n_water {nw:.6}, n_D263 {ng:.6} at {EMIT} µm; the lens collects \
             {share:.6} ± {err:.6} of the dye light ({} emission rays); \
             ½(1 − cos θ) × Fresnel at each angle = {want:.6} ({:+.2} σ); lossless cone {cone:.6}; \
             cone × normal-incidence transmission {normal:.6}",
            r["sampling"]["emission"]["rays"],
            (share - want) / err
        );
        assert!(err > 0.0 && err < 0.02 * want, "NA {na}: the noise {err}");
        assert!(
            (share - want).abs() < 4.0 * err,
            "NA {na}: {share} ± {err}, want {want}"
        );
        assert!(want < normal, "the faces pass less at an angle");
    }
}
