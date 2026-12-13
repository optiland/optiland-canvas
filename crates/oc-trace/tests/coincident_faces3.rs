//! Faces at one point (§9.3, §9.4).
//!
//! A sample's dye layer sits in a medium body of the same thickness, and both
//! touch the cover glass on one side and the slide on the other: at each face
//! of the layer, three bodies have a face at the same point, and which of them
//! the event search meets first is a matter of rounding. A cemented pair is
//! the same with two bodies. Whichever face it meets, the light then runs
//! through the material of the highest-priority body that holds the points
//! just past the crossing, and that body is the one that absorbs: its bulk
//! deposits and its row of the object ledger must carry the Beer–Lambert
//! share of what the faces before it let through, at every thickness and
//! every position of the stack.
#![cfg(feature = "trace3")]

mod common;

use common::*;
use oc_core::id::LayerId;
use oc_core::material::Material;
use oc_core::scene3::{AbsorptionModel, Body3, ObjectCommon, SolidGeometry3, SurfaceProps3};
use oc_core::vec3::{Isometry3, Ray3, Vec3};
use oc_trace::{trace3, DepositLayer, LaunchRay3, ObjectRef3, TraceConfig3};

const LAMBDA_UM: f64 = 0.488;
/// The absorbing body's attenuation, per mm.
const ALPHA: f64 = 3.0;
const GLASS: f64 = 1.523;
const FLINT: f64 = 1.62;
const GLYCEROL: f64 = 1.473;
const COVER_MM: f64 = 0.17;
const SLIDE_MM: f64 = 1.0;
/// The doublet's first glass, which does not absorb.
const FIRST_MM: f64 = 2.0;

/// Where a stack stands: its origin, and the rotation that takes each body's
/// local +X, the axis the bodies are stacked along, onto the world.
#[derive(Clone, Copy)]
struct Frame {
    name: &'static str,
    origin: Vec3,
    rot_xyzw: [f64; 4],
}

impl Frame {
    fn rotation(&self) -> Isometry3 {
        Isometry3::new(Vec3::ZERO, self.rot_xyzw).unwrap()
    }
    fn axis(&self) -> Vec3 {
        self.rotation().rotate(Vec3::X)
    }
}

/// One body of a stack: centred `z` mm along the stack's axis, `half` mm
/// half-thick, `across` mm half-wide in its local y and z.
struct Slab {
    z: f64,
    half: f64,
    across: [f64; 2],
    nd: f64,
    alpha: f64,
    priority: i32,
}

fn material(nd: f64) -> Material {
    Material::AbbePoint { nd, vd: 60.0 }
}

fn add(scene: &mut Scene3, f: &Frame, s: &Slab) -> usize {
    let id = scene.alloc_object_id();
    let mut common = ObjectCommon::new(id, LayerId(0));
    // As the service places a sample's bodies: the origin plus the centre's
    // distance along the axis.
    common.transform = Isometry3::new(f.origin + f.axis() * s.z, f.rot_xyzw).unwrap();
    scene.bodies.push(Body3 {
        common,
        geometry: SolidGeometry3::Box {
            half_extents_mm: Vec3::new(s.half, s.across[0], s.across[1]),
        },
        material: material(s.nd),
        absorption: if s.alpha > 0.0 {
            AbsorptionModel::Constant {
                alpha_per_mm: s.alpha,
            }
        } else {
            AbsorptionModel::None
        },
        surface: SurfaceProps3::default(),
        priority: s.priority,
    });
    scene.bodies.len() - 1
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stack {
    /// As the service builds a sample: the layer (priority 3, made first) in
    /// a medium body of its thickness (2), between a cover glass and a slide
    /// (1).
    Sample,
    /// The same, the layer made last, so it loses every exact tie of ids.
    SampleLayerLast,
    /// The layer between the two glasses, with no medium body.
    NoMedium,
    /// The layer half as thick as the medium it sits in: no shared face.
    ThinLayer,
    /// Two glasses that touch, as a cemented doublet: the light crosses the
    /// one that does not absorb, then the one that does.
    Cemented,
}

/// A stack, the index of its absorbing body, the indices the light crosses
/// into before it (the ambient first), and the absorbing body's thickness.
struct Case {
    scene: Scene3,
    body: usize,
    chain: Vec<f64>,
    thickness: f64,
    /// Along the axis, the absorbing body's middle.
    z_mid: f64,
}

fn build(stack: Stack, t: f64, f: &Frame) -> Case {
    let mut scene = Scene3::new();
    let layer_half = if stack == Stack::ThinLayer {
        t / 4.0
    } else {
        t / 2.0
    };
    let layer = Slab {
        z: 0.0,
        half: layer_half,
        across: [0.75, 0.5],
        nd: GLYCEROL,
        alpha: ALPHA,
        priority: 3,
    };
    let cover = Slab {
        z: (t + COVER_MM) / 2.0,
        half: COVER_MM / 2.0,
        across: [11.0, 11.0],
        nd: GLASS,
        alpha: 0.0,
        priority: 1,
    };
    let slide = Slab {
        z: -(t + SLIDE_MM) / 2.0,
        half: SLIDE_MM / 2.0,
        across: [38.0, 13.0],
        nd: GLASS,
        alpha: 0.0,
        priority: 1,
    };
    let medium = Slab {
        z: 0.0,
        half: t / 2.0,
        across: [11.0, 11.0],
        nd: GLYCEROL,
        alpha: 0.0,
        priority: 2,
    };
    let body = match stack {
        Stack::Sample | Stack::ThinLayer => {
            let body = add(&mut scene, f, &layer);
            add(&mut scene, f, &cover);
            add(&mut scene, f, &slide);
            add(&mut scene, f, &medium);
            body
        }
        Stack::SampleLayerLast => {
            add(&mut scene, f, &cover);
            add(&mut scene, f, &slide);
            add(&mut scene, f, &medium);
            add(&mut scene, f, &layer)
        }
        Stack::NoMedium => {
            let body = add(&mut scene, f, &layer);
            add(&mut scene, f, &cover);
            add(&mut scene, f, &slide);
            body
        }
        Stack::Cemented => {
            // The light comes down the axis: the first glass over [0, 2],
            // the absorbing one over [-t, 0], made after it.
            add(
                &mut scene,
                f,
                &Slab {
                    z: FIRST_MM / 2.0,
                    half: FIRST_MM / 2.0,
                    across: [5.0, 5.0],
                    nd: FLINT,
                    alpha: 0.0,
                    priority: 0,
                },
            );
            add(
                &mut scene,
                f,
                &Slab {
                    z: -t / 2.0,
                    half: t / 2.0,
                    across: [5.0, 5.0],
                    nd: GLASS,
                    alpha: ALPHA,
                    priority: 0,
                },
            )
        }
    };
    scene.validate().expect("valid");
    let index = |nd: f64| material(nd).index_at(LAMBDA_UM, &scene.catalog).unwrap();
    let (chain, z_mid) = match stack {
        Stack::Cemented => (vec![1.0, index(FLINT), index(GLASS)], -t / 2.0),
        _ => (vec![1.0, index(GLASS), index(GLYCEROL)], 0.0),
    };
    let thickness = if stack == Stack::ThinLayer {
        t / 2.0
    } else {
        t
    };
    Case {
        scene,
        body,
        chain,
        thickness,
        z_mid,
    }
}

/// Power transmittances `(s, p)` of the face from index `n1` into `n2`, for
/// light whose invariant `n sin θ` is `sin0`.
fn fresnel_t(n1: f64, n2: f64, sin0: f64) -> (f64, f64) {
    let c1 = (1.0 - (sin0 / n1).powi(2)).sqrt();
    let c2 = (1.0 - (sin0 / n2).powi(2)).sqrt();
    let rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2);
    let rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2);
    (1.0 - rs * rs, 1.0 - rp * rp)
}

/// What the absorbing body takes of a unit ray: what the faces before it let
/// through, unpolarized light carried as its s and p parts, times
/// `1 − e^(−αL)` along its slanted path.
fn expected(case: &Case, theta0: f64) -> f64 {
    let sin0 = theta0.sin();
    let (mut ts, mut tp) = (1.0, 1.0);
    for w in case.chain.windows(2) {
        let (s, p) = fresnel_t(w[0], w[1], sin0);
        ts *= s;
        tp *= p;
    }
    let n_abs = *case.chain.last().unwrap();
    let cos_abs = (1.0 - (sin0 / n_abs).powi(2)).sqrt();
    0.5 * (ts + tp) * (1.0 - (-ALPHA * case.thickness / cos_abs).exp())
}

/// A collimated beam down the stack's axis, tilted by `theta0` toward the
/// frame's local y: 5 × 5 rays of 1 W aimed at the absorbing body's middle
/// plane, inside its face.
fn beam(f: &Frame, case: &Case, theta0: f64) -> Vec<LaunchRay3> {
    let rot = f.rotation();
    let (axis, u, v) = (
        rot.rotate(Vec3::X),
        rot.rotate(Vec3::Y),
        rot.rotate(Vec3::Z),
    );
    let dir = -axis * theta0.cos() + u * theta0.sin();
    let mut rays = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let a = -0.5 + 0.25 * i as f64;
            let b = -0.3 + 0.15 * j as f64;
            let target = f.origin + axis * case.z_mid + u * a + v * b;
            rays.push(launch(
                Ray3::new(target - dir * 6.0, dir).unwrap(),
                LAMBDA_UM,
                1.0,
            ));
        }
    }
    rays
}

fn frames() -> Vec<Frame> {
    let half_turn_y = [0.0, 1.0, 0.0, 0.0];
    // 30° about z.
    let (s15, c15) = (15f64.to_radians().sin(), 15f64.to_radians().cos());
    let (s45, c45) = (
        std::f64::consts::FRAC_PI_4.sin(),
        std::f64::consts::FRAC_PI_4.cos(),
    );
    vec![
        // The fluorescence test design's specimen, and the same stack moved.
        Frame {
            name: "design",
            origin: Vec3::new(72.22, 0.0, 0.0),
            rot_xyzw: half_turn_y,
        },
        Frame {
            name: "x72.00",
            origin: Vec3::new(72.0, 0.0, 0.0),
            rot_xyzw: half_turn_y,
        },
        Frame {
            name: "x72.50",
            origin: Vec3::new(72.5, 0.0, 0.0),
            rot_xyzw: half_turn_y,
        },
        Frame {
            name: "x13.37",
            origin: Vec3::new(13.37, 0.0, 0.0),
            rot_xyzw: half_turn_y,
        },
        Frame {
            name: "x-41.3",
            origin: Vec3::new(-41.3, 0.6, -0.2),
            rot_xyzw: half_turn_y,
        },
        Frame {
            name: "x150.07",
            origin: Vec3::new(150.07, 0.0, 0.0),
            rot_xyzw: half_turn_y,
        },
        Frame {
            name: "id-x72.22",
            origin: Vec3::new(72.22, 0.0, 0.0),
            rot_xyzw: [0.0, 0.0, 0.0, 1.0],
        },
        Frame {
            name: "id-x5.5",
            origin: Vec3::new(5.5, 0.0, 0.0),
            rot_xyzw: [0.0, 0.0, 0.0, 1.0],
        },
        // The stack along world z, and along a slanted axis.
        Frame {
            name: "z72.22",
            origin: Vec3::new(0.0, 0.0, 72.22),
            rot_xyzw: [0.0, -s45, 0.0, c45],
        },
        Frame {
            name: "slant",
            origin: Vec3::new(20.3, -7.1, 3.3),
            rot_xyzw: [0.0, 0.0, s15, c15],
        },
    ]
}

const THICKNESSES: [f64; 13] = [
    0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.13, 0.17, 0.2,
];

/// Every stack, thickness, position and angle: the absorbing body's bulk
/// deposits, its rows of the object ledger, the ledger's whole volume
/// absorption, and the bulk deposits of every body together each equal the
/// Beer–Lambert share of what the faces before it let through. The trace is
/// deterministic, so the match is to rounding.
#[test]
fn the_absorbing_body_takes_beer_lambert_whatever_face_is_met_first() {
    let mut failures = Vec::new();
    for stack in [
        Stack::Sample,
        Stack::SampleLayerLast,
        Stack::NoMedium,
        Stack::ThinLayer,
        Stack::Cemented,
    ] {
        let mut cases = 0;
        let mut bad = [0usize; 4];
        for f in frames() {
            for &t in &THICKNESSES {
                for theta_deg in [0.0f64, 25.0] {
                    let theta0 = theta_deg.to_radians();
                    let case = build(stack, t, &f);
                    let rays = beam(&f, &case, theta0);
                    let cfg = TraceConfig3 {
                        ghosts: false,
                        object_ledger: true,
                        deposit_bodies: [0, case.scene.bodies.len()],
                        ..TraceConfig3::default()
                    };
                    let r = trace3(&case.scene, &rays, &cfg);
                    let want = expected(&case, theta0) * rays.len() as f64;
                    let deposited: f64 = r
                        .deposits
                        .iter()
                        .filter(|d| {
                            d.layer == DepositLayer::Bulk
                                && matches!(d.object, ObjectRef3::Body(i, _) if i == case.body)
                        })
                        .map(|d| d.flux)
                        .sum();
                    let booked: f64 = r
                        .objects
                        .iter()
                        .filter(|e| matches!(e.object, ObjectRef3::Body(i, _) if i == case.body))
                        .map(|e| e.ledger.absorbed_volume)
                        .sum();
                    let total = r.ledger.absorbed_volume;
                    // Every body is recorded, and only the absorbing one absorbs.
                    let all: f64 = r
                        .deposits
                        .iter()
                        .filter(|d| d.layer == DepositLayer::Bulk)
                        .map(|d| d.flux)
                        .sum();
                    cases += 1;
                    let mut line = String::new();
                    for (k, (what, got)) in [
                        ("deposited", deposited),
                        ("booked", booked),
                        ("ledger", total),
                        ("all deposits", all),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if (got - want).abs() > 1e-9 * want {
                            bad[k] += 1;
                            line += &format!(" {what} {:.4}", got / want);
                        }
                    }
                    if !line.is_empty() {
                        failures.push(format!(
                            "{stack:?} t {t} mm at {} {theta_deg}°:{line} of Beer–Lambert",
                            f.name
                        ));
                    }
                    assert!(
                        r.ledger.residual() < 1e-12,
                        "{stack:?} t {t} at {}: {:?}",
                        f.name,
                        r.ledger
                    );
                }
            }
        }
        eprintln!(
            "{stack:?}: {cases} cases; off Beer–Lambert: deposited {}, booked {}, ledger {}, all deposits {}",
            bad[0], bad[1], bad[2], bad[3]
        );
    }
    assert!(
        failures.is_empty(),
        "{} cases off:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Normal-incidence power transmittance of the face from `n1` into `n2`.
fn t_normal(n1: f64, n2: f64) -> f64 {
    1.0 - ((n1 - n2) / (n1 + n2)).powi(2)
}

fn body(scene: &mut Scene3, x: f64, half: f64, nd: f64, alpha: f64, priority: i32) -> usize {
    let f = Frame {
        name: "",
        origin: Vec3::new(x, 0.0, 0.0),
        rot_xyzw: [0.0, 0.0, 0.0, 1.0],
    };
    add(
        scene,
        &f,
        &Slab {
            z: 0.0,
            half,
            across: [half + 1.0, half + 1.0],
            nd,
            alpha,
            priority,
        },
    )
}

/// Bulk deposits of body `i`, and its rows of the object ledger.
fn taken(r: &oc_trace::TraceResult3, i: usize) -> (f64, f64) {
    let deposited = r
        .deposits
        .iter()
        .filter(|d| {
            d.layer == DepositLayer::Bulk && matches!(d.object, ObjectRef3::Body(b, _) if b == i)
        })
        .map(|d| d.flux)
        .sum();
    let booked = r
        .objects
        .iter()
        .filter(|e| matches!(e.object, ObjectRef3::Body(b, _) if b == i))
        .map(|e| e.ledger.absorbed_volume)
        .sum();
    (deposited, booked)
}

/// A body nested in an absorbing one, with no shared face: the light leaves
/// the inner body and runs on in the outer one's material, which takes that
/// absorption, not the inner body whose face the light last crossed.
#[test]
fn a_body_around_another_takes_its_own_absorption() {
    let (a_out, a_in) = (0.8, 2.0);
    let mut scene = Scene3::new();
    let outer = body(&mut scene, 0.0, 2.0, GLYCEROL, a_out, 1);
    let inner = body(&mut scene, 0.0, 0.5, GLASS, a_in, 2);
    scene.validate().expect("valid");
    let n = |nd: f64| material(nd).index_at(LAMBDA_UM, &scene.catalog).unwrap();
    let (n_out, n_in) = (n(GLYCEROL), n(GLASS));
    let rays = vec![launch(
        Ray3::new(Vec3::new(-5.0, 0.3, -0.2), Vec3::X).unwrap(),
        LAMBDA_UM,
        1.0,
    )];
    let cfg = TraceConfig3 {
        ghosts: false,
        object_ledger: true,
        deposit_bodies: [0, 2],
        ..TraceConfig3::default()
    };
    let r = trace3(&scene, &rays, &cfg);
    // In: 1.5 mm of the outer body, 1 mm of the inner, 1.5 mm of the outer.
    let into_outer = t_normal(1.0, n_out);
    let first = into_outer * (1.0 - (-a_out * 1.5).exp());
    let into_inner = into_outer * (-a_out * 1.5).exp() * t_normal(n_out, n_in);
    let middle = into_inner * (1.0 - (-a_in).exp());
    let back_out = into_inner * (-a_in).exp() * t_normal(n_in, n_out);
    let last = back_out * (1.0 - (-a_out * 1.5).exp());
    for (what, i, want) in [("outer", outer, first + last), ("inner", inner, middle)] {
        let (deposited, booked) = taken(&r, i);
        assert!(
            (deposited - want).abs() <= 1e-12,
            "{what}: deposited {deposited}, Beer–Lambert {want}"
        );
        assert!(
            (booked - want).abs() <= 1e-12,
            "{what}: booked {booked}, Beer–Lambert {want}"
        );
    }
    // The outer body took the last stretch as a whole, not through a face.
    let bulk: f64 = r
        .objects
        .iter()
        .filter(|e| e.object == ObjectRef3::Body(outer, ObjectRef3::BULK))
        .map(|e| e.ledger.absorbed_volume)
        .sum();
    assert!((bulk - last).abs() <= 1e-12, "{bulk} vs {last}");
    assert!((r.ledger.absorbed_volume - (first + middle + last)).abs() <= 1e-12);
    assert!(r.ledger.residual() < 1e-12, "{:?}", r.ledger);
}

/// Light launched inside an absorbing body is absorbed by that body, and the
/// deposits say so.
#[test]
fn light_launched_inside_a_body_is_its_absorption() {
    let mut scene = Scene3::new();
    let b = body(&mut scene, 0.0, 1.0, GLASS, ALPHA, 0);
    scene.validate().expect("valid");
    let rays = vec![launch(
        Ray3::new(Vec3::new(0.25, 0.0, 0.0), Vec3::X).unwrap(),
        LAMBDA_UM,
        1.0,
    )];
    let cfg = TraceConfig3 {
        ghosts: false,
        object_ledger: true,
        deposit_bodies: [0, 1],
        ..TraceConfig3::default()
    };
    let r = trace3(&scene, &rays, &cfg);
    let want = 1.0 - (-ALPHA * 0.75).exp();
    let (deposited, booked) = taken(&r, b);
    assert!(
        (deposited - want).abs() <= 1e-12,
        "deposited {deposited}, Beer–Lambert {want}"
    );
    assert!(
        (booked - want).abs() <= 1e-12,
        "booked {booked}, Beer–Lambert {want}"
    );
    assert!(r
        .objects
        .iter()
        .all(|e| e.object != ObjectRef3::Source || e.ledger.absorbed_volume == 0.0));
}
