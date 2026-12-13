//! Focus shift through a plate: a converging beam that crosses a
//! plane-parallel plate of thickness `t` and index `n` comes to its focus
//! further on.
//!
//! What this suite owes:
//!
//! - a ray aimed at a point `F` crosses the axis after the plate at
//!   `F + t · (1 − cos θ / √(n² − sin² θ))` (Snell at both faces), wherever
//!   the plate stands between the ray's start and `F`; to 1e-9 mm. As
//!   `θ → 0` that is the paraxial `t · (1 − 1/n)`: at `θ ≤ 0.01` rad within
//!   `t · θ² / (2n)`;
//! - a paraxial converging beam, an ideal thin lens at NA 0.007, focuses
//!   `t · (1 − 1/n)` further on: the detector's best focus with and without
//!   the plate, within the plate's own spherical aberration at that NA,
//!   `t · θ² · (1 − 1/n²) / (2n)` at the beam's edge (under 1e-5 mm here);
//!   where the plate stands does not matter, to 1e-9 mm;
//! - a sample's stack of slide, medium and cover glass, faces touching and
//!   nested by priority as the service builds it, shifts the focus by the sum
//!   of its plates' shifts.
//!
//! The glasses are a sample's, as the service gives them to the tracer for a
//! sample file (`canvas/sample.py` through `canvas/materials.py`, library
//! `materials/slides.yml` and `media.yml`, 2026-12-12): the No. 1.5 cover
//! glass, SCHOTT D 263 T eco, as a three-term Sellmeier curve; the slide,
//! soda-lime glass (Rubin, clear), by its own formula; water at 20 °C
//! (Daimon and Masumura 2007) by its own formula, relative to air. Their
//! indices are the tracer's own, read from the scene's catalogue.
#![cfg(feature = "trace3")]

mod common;
use common::*;

use oc_core::id::LayerId;
use oc_core::material::{Glass, Material};
use oc_core::scene::Spectrum;
use oc_core::scene3::{Body3, ObjectCommon, SolidGeometry3, SurfaceProps3};
use oc_core::vec3::{Isometry3, Ray3, Vec3};
use oc_trace::{trace3, trace_scene3};

/// SCHOTT D 263 T eco, the cover glasses' stand-in for D 263 M.
const D263: &str = r#"{"name":"D263TECO","sell":{"b":[1.23795755,0.0466468888,2.46700556],"c":[0.00863080926,0.0469074501,264.146296]},"nd":1.5233035494653608,"vd":54.51637861250186}"#;

/// Soda-lime slide glass, `glass/misc/soda-lime/Rubin-clear.yml`.
const SODA_LIME: &str = r#"{"name":"Rubin-clear","sell":{"b":[-8.238491414440512,9.527615362234608,30.235063767225437],"c":[0.0,0.0012589254117941673,3162.2776601683795]},"nd":1.5233824913712295,"vd":63.967542649207495,"formula":{"kind":"cauchy","coefficients":[1.513,-0.003169,2.0,0.003962,-2.0]}}"#;

/// Water at 20 °C, `main/H2O/Daimon-20.0C.yml`, divided by the index of air.
const WATER: &str = r#"{"name":"main/H2O/Daimon-20.0C.yml","sell":{"b":[0.4118494460372686,0.34905379640002077,0.10470270812776422],"c":[0.0025118864315095803,0.015848931924611134,10.0]},"nd":1.3330339458301501,"vd":55.71294748374772,"formula":{"kind":"sellmeier2","coefficients":[-0.0005540642851735722,0.5680878248330292,0.005101829712,0.1725220977757773,0.01821153936,0.02085033694862729,0.02620722293,0.11301221805364724,10.69792721]}}"#;

/// The wavelength: EGFP's emission peak.
const LAMBDA: f64 = 0.511;

/// The glasses of the tests, with their thicknesses in a sample: a No. 1.5
/// cover glass, a slide, and the 0.01 mm specimen layer of water.
const PLATES: [(&str, &str, f64); 3] = [
    ("cover glass", D263, 0.175),
    ("slide", SODA_LIME, 1.0),
    ("water", WATER, 0.01),
];

/// `json`, a glass as the service writes it, in the scene's catalogue.
fn glass(scene: &mut Scene3, json: &str) -> Material {
    let g: Glass = serde_json::from_str(json).unwrap();
    Material::Catalog(scene.catalog.intern(&g).expect("a new glass"))
}

/// A plate `x ∈ [x0, x0 + t]`, 200 mm square (the steepest ray, at 0.3 rad,
/// meets it within 25 mm of the axis), of the glass `json`, nested at
/// `priority`. Its index at [`LAMBDA`], as the tracer reads it.
fn plate(scene: &mut Scene3, x0: f64, t: f64, json: &str, priority: i32) -> f64 {
    let material = glass(scene, json);
    let n = material.index_at(LAMBDA, &scene.catalog).unwrap();
    let id = scene.alloc_object_id();
    let mut common = ObjectCommon::new(id, LayerId(0));
    common.transform = Isometry3::from_pos(Vec3::new(x0 + t / 2.0, 0.0, 0.0));
    scene.bodies.push(Body3 {
        common,
        geometry: SolidGeometry3::Box {
            half_extents_mm: Vec3::new(t / 2.0, 100.0, 100.0),
        },
        material,
        absorption: Default::default(),
        surface: SurfaceProps3::default(),
        priority,
    });
    n
}

/// The exact shift of the axis crossing of a ray at `theta` to the axis
/// (in air) through a plate: `t · (1 − cos θ / √(n² − sin² θ))`.
fn snell_shift(t: f64, n: f64, theta: f64) -> f64 {
    let (s, c) = theta.sin_cos();
    t * (1.0 - c / (n * n - s * s).sqrt())
}

/// The paraxial focus shift `t · (1 − 1/n)`.
fn paraxial_shift(t: f64, n: f64) -> f64 {
    t * (1.0 - 1.0 / n)
}

// ---------------------------------------------------------------------------
// One ray at a time
// ---------------------------------------------------------------------------

/// The focus the rays are aimed at, and a screen past it that ends them.
const F: f64 = 100.0;

/// A scene with a screen at `x = 150` and, if any, one plate of `json` and
/// thickness `t` from `x0`. The plate's index.
fn ray_scene(plate_at: Option<(f64, &str, f64)>) -> (Scene3, f64) {
    let mut s = Scene3::new();
    let n = plate_at.map_or(1.0, |(x0, json, t)| plate(&mut s, x0, t, json, 1));
    add_rect_detector(
        &mut s,
        Vec3::new(150.0, 0.0, 0.0),
        -Vec3::X,
        80.0,
        80.0,
        [4, 4],
    );
    (s, n)
}

/// Where the ray from `(0, h, 0)` aimed at `(F, 0, 0)` crosses the axis
/// after the last surface: the line of its last segment.
fn crossing(scene: &Scene3, theta: f64) -> f64 {
    let from = Vec3::new(0.0, F * theta.tan(), 0.0);
    let ray = Ray3::new(from, (Vec3::new(F, 0.0, 0.0) - from).normalize()).unwrap();
    let r = trace3(scene, &[launch(ray, LAMBDA, 1.0)], &no_ghosts());
    let last = *primary_segments(&r)
        .last()
        .expect("the ray reaches the screen");
    let (a, b) = (last.a, last.b);
    assert!(
        (b.x - 150.0).abs() < 1e-9,
        "the last segment ends on the screen"
    );
    a.x - a.y * (b.x - a.x) / (b.y - a.y)
}

/// A ray aimed at `F` crosses the axis at `F` with no plate; a plate moves the
/// crossing on by Snell's `t · (1 − cos θ / √(n² − sin² θ))` wherever it
/// stands, which tends to the paraxial `t · (1 − 1/n)` as the angle shrinks.
#[test]
fn a_plate_moves_where_a_converging_ray_crosses_the_axis_by_snell() {
    let angles = [1e-3, 3e-3, 1e-2, 0.05, 0.1, 0.3];
    let (bare, _) = ray_scene(None);
    for theta in angles {
        let x = crossing(&bare, theta);
        assert!((x - F).abs() < 1e-9, "no plate, θ {theta}: crosses at {x}");
    }
    for (name, json, t) in PLATES {
        for x0 in [20.0, 80.0] {
            let (s, n) = ray_scene(Some((x0, json, t)));
            for theta in angles {
                let shift = crossing(&s, theta) - F;
                let exact = snell_shift(t, n, theta);
                assert!(
                    (shift - exact).abs() < 1e-9,
                    "{name} at x = {x0}, θ {theta}: {shift} mm, Snell {exact} mm"
                );
                let paraxial = paraxial_shift(t, n);
                if theta <= 1e-2 {
                    assert!(
                        (shift - paraxial).abs() <= t * theta * theta / (2.0 * n),
                        "{name}, θ {theta}: {shift} mm, paraxially {paraxial} mm"
                    );
                }
            }
            eprintln!(
                "{name} ({t} mm, n {n:.6} at {LAMBDA} µm) at x = {x0}: shift {:.9} mm at θ 0.001, \
                 paraxial t(1 − 1/n) = {:.9} mm, {:.9} mm at θ 0.3",
                crossing(&s, 1e-3) - F,
                paraxial_shift(t, n),
                crossing(&s, 0.3) - F
            );
        }
    }
}

// ---------------------------------------------------------------------------
// A paraxial beam and its best focus
// ---------------------------------------------------------------------------

/// The beam's half-width and the lens's focal length: NA `0.5·√2 / 100` at
/// the beam's corners.
const HALF: f64 = 0.5;
const FOCAL: f64 = 100.0;

/// A collimated beam, 21 × 21 rays over a 1 mm square, through an ideal thin
/// lens of `f = 100` mm at the origin, then `plates` (`x0`, glass, `t`,
/// priority) between the lens and its focus, and a detector at the focus.
/// Where the detector's spot is smallest, past its face, and each plate's
/// index.
fn best_focus(plates: &[(f64, &str, f64, i32)]) -> (f64, Vec<f64>) {
    let mut s = Scene3::new();
    s.add_collimated_beam(
        Vec3::new(-20.0, 0.0, 0.0),
        HALF,
        HALF,
        21 * 21,
        Spectrum::Monochromatic(LAMBDA),
    );
    add_thin_lens(&mut s, Vec3::ZERO, Vec3::X, 10.0, FOCAL);
    let n = plates
        .iter()
        .map(|&(x0, json, t, priority)| plate(&mut s, x0, t, json, priority))
        .collect();
    add_rect_detector(
        &mut s,
        Vec3::new(FOCAL, 0.0, 0.0),
        -Vec3::X,
        2.0,
        2.0,
        [8, 8],
    );
    let r = trace_scene3(&s, &no_ghosts());
    let line = r.detectors[0].spectral[0];
    assert_eq!(line.hits, 21 * 21, "every ray lands");
    (line.best_focus_mm().unwrap(), n)
}

/// The plate's spherical aberration at the beam's edge: how far its marginal
/// ray crosses past the paraxial focus, to the first order in `θ²`. The best
/// focus lies between the two.
fn aberration(t: f64, n: f64) -> f64 {
    let theta = (HALF * 2f64.sqrt() / FOCAL).atan();
    t * theta * theta * (1.0 - 1.0 / (n * n)) / (2.0 * n)
}

/// An ideal lens focuses a paraxial beam on the detector; a plate between
/// them moves the best focus on by `t · (1 − 1/n)` wherever it stands.
#[test]
fn a_plate_moves_the_focus_of_a_paraxial_beam_by_t_times_one_minus_one_over_n() {
    let (none, _) = best_focus(&[]);
    assert!(
        none.abs() < 1e-9,
        "no plate: the focus is on the face, {none}"
    );
    for (name, json, t) in PLATES {
        let (at_30, n) = best_focus(&[(30.0, json, t, 1)]);
        let (at_90, _) = best_focus(&[(90.0, json, t, 1)]);
        let want = paraxial_shift(t, n[0]);
        let tol = aberration(t, n[0]);
        eprintln!(
            "{name} ({t} mm, n {:.6}): best focus {at_30:.9} mm on (plate at 30 mm), \
             {at_90:.9} mm (at 90 mm); t(1 − 1/n) = {want:.9} mm; aberration bound {tol:.2e} mm",
            n[0]
        );
        assert!(tol < 1e-5, "{name}: the beam is paraxial");
        for got in [at_30, at_90] {
            assert!(
                got >= want - 1e-12 && got <= want + tol,
                "{name}: best focus {got} mm on, paraxially {want} mm (+{tol})"
            );
        }
        assert!(
            (at_30 - at_90).abs() < 1e-9,
            "{name}: where the plate stands does not matter"
        );
    }
}

/// A sample: a 1 mm slide, a 0.01 mm water layer and a No. 1.5 cover glass,
/// faces touching, the water nested over the glasses by priority, as the
/// service builds them. The focus moves by the sum of the three shifts.
#[test]
fn a_sample_stack_moves_the_focus_by_the_sum_of_its_plates() {
    let x0 = 60.0;
    let (slide, water, cover) = (1.0, 0.01, 0.175);
    let (got, n) = best_focus(&[
        (x0, SODA_LIME, slide, 1),
        (x0 + slide, WATER, water, 2),
        (x0 + slide + water, D263, cover, 1),
    ]);
    let parts = [slide, water, cover];
    let want: f64 = parts
        .iter()
        .zip(&n)
        .map(|(&t, &n)| paraxial_shift(t, n))
        .sum();
    let tol: f64 = parts.iter().zip(&n).map(|(&t, &n)| aberration(t, n)).sum();
    eprintln!(
        "slide + water + cover glass (n {:.6}, {:.6}, {:.6}): best focus {got:.9} mm on, \
         Σ t(1 − 1/n) = {want:.9} mm; aberration bound {tol:.2e} mm",
        n[0], n[1], n[2]
    );
    assert!(
        got >= want - 1e-12 && got <= want + tol,
        "the stack: best focus {got} mm on, paraxially {want} mm (+{tol})"
    );
}
