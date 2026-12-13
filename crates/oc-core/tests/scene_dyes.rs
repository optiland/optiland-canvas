//! Dyes in a body: `AbsorptionModel::Dyes`.
//!
//! What this suite owes:
//!
//! - one dye at its peak attenuates `ln 10 · ε · c / 10` per mm;
//! - two dyes and a background add, and a dye reads zero outside its curve;
//! - each dye's share of what the body absorbs is `α_k / α`;
//! - a dye without a quantum yield absorbs and has no emission;
//! - a photon spectrum turns into power bands `p_i / λ_i` and the factor
//!   `Σ p_i / λ_i`, `1 / λ` for one line;
//! - the JSON form round-trips, and a body with dyes loads;
//! - bad dyes are refused, each with a reason that names the field;
//! - the v2 writer gives the summed attenuation as one table that reads
//!   exactly as the dyes do, and says what it dropped.
#![cfg(feature = "scene3")]

use oc_core::id::LayerId;
use oc_core::material::Material;
use oc_core::scene3::{
    emission_power_bands, AbsorptionModel, Body3, Dye, DyeCurve, Interpolation, ObjectCommon,
    OutOfRangePolicy, Scene3, SceneError, SolidGeometry3, SurfaceProps3,
};
use oc_core::vec3::Vec3;
use std::f64::consts::LN_10;

fn curve(lambda_um: &[f64], value: &[f64]) -> DyeCurve {
    DyeCurve {
        lambda_um: lambda_um.to_vec(),
        value: value.to_vec(),
    }
}

/// A dye that peaks at 1 at `peak` µm, a triangle 20 nm either side.
fn dye(name: &str, peak: f64, epsilon: f64, conc_um: f64, qy: Option<f64>) -> Dye {
    Dye {
        name: name.into(),
        source: Some(format!("test:{name}")),
        concentration_um: conc_um,
        epsilon_per_m_cm: epsilon,
        absorption: curve(&[peak - 0.02, peak, peak + 0.02], &[0.0, 1.0, 0.0]),
        quantum_yield: qy,
        emission: qy.map(|_| curve(&[peak + 0.03, peak + 0.04], &[1.0, 1.0])),
    }
}

fn dyes(background: Option<AbsorptionModel>, list: Vec<Dye>) -> AbsorptionModel {
    AbsorptionModel::Dyes {
        background: background.map(Box::new),
        dyes: list,
    }
}

/// `ln 10 · ε · c / 10` per mm, `c` in µM.
fn peak_alpha(epsilon: f64, conc_um: f64) -> f64 {
    LN_10 * epsilon * conc_um * 1e-6 / 10.0
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1e-300)
}

/// A scene with one box body holding `absorption`, its id.
fn scene_with(absorption: AbsorptionModel) -> (Scene3, u64) {
    let mut s = Scene3::new();
    let id = s.alloc_object_id();
    s.bodies.push(Body3 {
        common: ObjectCommon::new(id, LayerId(0)),
        geometry: SolidGeometry3::Box {
            half_extents_mm: Vec3::new(0.005, 1.0, 1.0),
        },
        material: Material::AbbePoint {
            nd: 1.333,
            vd: 55.8,
        },
        absorption,
        surface: SurfaceProps3::default(),
        priority: 1,
    });
    (s, id.0)
}

#[test]
fn one_dye_at_its_peak_attenuates_ln10_epsilon_c_over_10_per_mm() {
    // EGFP-like: ε 55,900 M⁻¹ cm⁻¹ at 488 nm, 10 µM.
    let m = dyes(None, vec![dye("EGFP", 0.488, 55_900.0, 10.0, Some(0.6))]);
    let want = LN_10 * 55_900.0 * 10e-6 / 10.0;
    assert!((want - 0.128_714_5).abs() < 1e-6, "{want}");
    assert!(close(m.sample(0.488).unwrap(), want));
    // Halfway down the triangle, half of it; outside the curve, nothing.
    assert!(close(m.sample(0.478).unwrap(), want / 2.0));
    assert_eq!(m.sample(0.400), Some(0.0));
    assert_eq!(m.sample(0.600), Some(0.0));
    assert!(close(m.dyes()[0].peak_alpha_per_mm(), want));
}

#[test]
fn two_dyes_and_a_background_add() {
    let a = dye("A", 0.40, 30_000.0, 5.0, Some(0.5));
    let b = dye("B", 0.41, 80_000.0, 2.0, None);
    let (pa, pb) = (peak_alpha(30_000.0, 5.0), peak_alpha(80_000.0, 2.0));
    let m = dyes(
        Some(AbsorptionModel::Constant { alpha_per_mm: 0.01 }),
        vec![a.clone(), b.clone()],
    );
    // 0.40: A at its peak, B halfway up its rise (0.39 to 0.41).
    let want = 0.01 + pa + pb * 0.5;
    assert!(
        close(m.sample(0.40).unwrap(), want),
        "{:?} vs {want}",
        m.sample(0.40)
    );
    for l in [0.37, 0.385, 0.395, 0.405, 0.415, 0.43, 0.5] {
        let sum = 0.01 + a.alpha_per_mm(l) + b.alpha_per_mm(l);
        assert!(close(m.sample(l).unwrap(), sum), "{l}");
    }
    // Far from both, the background alone.
    assert_eq!(m.sample(0.6), Some(0.01));
    let (bg, each) = m.dye_alphas(0.40).unwrap();
    assert_eq!(bg, 0.01);
    assert!(close(each[0], pa) && close(each[1], pb * 0.5));
    // A tabulated background out of its range under Error has no value.
    let strict = dyes(
        Some(AbsorptionModel::Tabulated {
            lambda_um: vec![0.35, 0.45],
            alpha_per_mm: vec![0.0, 0.02],
            interpolation: Interpolation::Linear,
            out_of_range: OutOfRangePolicy::Error,
        }),
        vec![a],
    );
    assert!(close(strict.sample(0.40).unwrap(), 0.01 + pa));
    assert_eq!(strict.sample(0.5), None);
    assert_eq!(strict.dye_shares(0.5), None);
}

#[test]
fn each_dye_takes_its_share_of_what_the_body_absorbs() {
    let a = dye("A", 0.40, 30_000.0, 5.0, Some(0.5));
    let b = dye("B", 0.41, 80_000.0, 2.0, Some(0.9));
    let m = dyes(
        Some(AbsorptionModel::Constant { alpha_per_mm: 0.01 }),
        vec![a.clone(), b.clone()],
    );
    for l in [0.395, 0.40, 0.405, 0.41, 0.42] {
        let (aa, ab) = (a.alpha_per_mm(l), b.alpha_per_mm(l));
        let total = 0.01 + aa + ab;
        let s = m.dye_shares(l).unwrap();
        assert!(
            close(s[0], aa / total) && close(s[1], ab / total),
            "{l}: {s:?}"
        );
        // The background takes the rest.
        assert!((1.0 - s[0] - s[1] - 0.01 / total).abs() < 1e-14);
    }
    // Where nothing absorbs, nothing is shared.
    let alone = dyes(None, vec![a]);
    assert_eq!(alone.dye_shares(0.6), Some(vec![0.0]));
    // Only a dyes model has shares.
    assert_eq!(
        AbsorptionModel::Constant { alpha_per_mm: 1.0 }.dye_shares(0.5),
        None
    );
    assert!(AbsorptionModel::None.dyes().is_empty());
}

#[test]
fn a_dye_without_a_quantum_yield_absorbs_only() {
    let stain = dye("eosin", 0.52, 90_000.0, 3.0, None);
    assert!(!stain.is_fluorescent());
    assert_eq!(stain.emission_power(), None);
    let m = dyes(None, vec![stain]);
    assert!(close(m.sample(0.52).unwrap(), peak_alpha(90_000.0, 3.0)));
    let (s, _) = scene_with(m);
    s.validate().unwrap();
}

#[test]
fn a_photon_spectrum_becomes_power_bands() {
    // One line: the factor is 1 / λ, and all the power is there.
    let one = emission_power_bands(&[0.52], &[3.0]).unwrap();
    assert_eq!(one.bands, vec![(0.52, 1.0)]);
    assert!(close(one.per_um, 1.0 / 0.52));
    // Two bands of equal photons: the shorter wavelength carries more power.
    let two = emission_power_bands(&[0.5, 0.6], &[1.0, 1.0]).unwrap();
    let s = 0.5 / 0.5 + 0.5 / 0.6;
    assert!(close(two.per_um, s));
    assert!(close(two.bands[0].1, 1.0 / s) && close(two.bands[1].1, (0.5 / 0.6) / s));
    assert!(close(two.bands.iter().map(|b| b.1).sum::<f64>(), 1.0));
    // So a dye absorbing P at 488 nm with quantum yield q emits q · P · 0.488 · Σ p / λ.
    let d = dye("EGFP", 0.488, 55_900.0, 10.0, Some(0.6));
    let e = d.emission_power().unwrap();
    assert!(close(e.per_um, 0.5 / 0.518 + 0.5 / 0.528));
    assert!(emission_power_bands(&[], &[]).is_none());
    assert!(emission_power_bands(&[0.5], &[0.0]).is_none());
    assert!(emission_power_bands(&[0.5, 0.4], &[1.0, 1.0]).is_none());
}

/// The documented JSON shape (docs/ocanvas-format-v3.md).
const DYES_JSON: &str = r#"{"Dyes": {
  "background": {"Constant": {"alpha_per_mm": 0.0005}},
  "dyes": [
    {"name": "EGFP", "source": "fpbase:egfp", "concentration_um": 10.0,
     "epsilon_per_m_cm": 55900.0,
     "absorption": {"lambda_um": [0.40, 0.45, 0.488, 0.52], "value": [0.1, 0.4, 1.0, 0.05]},
     "quantum_yield": 0.6,
     "emission": {"lambda_um": [0.50, 0.51, 0.52, 0.53], "value": [0.3, 1.0, 0.8, 0.4]}},
    {"name": "eosin", "concentration_um": 2.0, "epsilon_per_m_cm": 90000.0,
     "absorption": {"lambda_um": [0.48, 0.525, 0.56], "value": [0.2, 1.0, 0.1]}}
  ]
}}"#;

#[test]
fn the_json_form_round_trips_and_a_body_with_dyes_loads() {
    let m: AbsorptionModel = serde_json::from_str(DYES_JSON).unwrap();
    let list = m.dyes();
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].source.as_deref(), Some("fpbase:egfp"));
    assert_eq!(
        (
            list[1].source.as_ref(),
            list[1].quantum_yield,
            list[1].emission.as_ref()
        ),
        (None, None, None)
    );
    // Optional fields that are absent stay absent.
    let text = serde_json::to_string(&m).unwrap();
    assert!(
        !text.contains("\"quantum_yield\":null") && !text.contains("\"source\":null"),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<AbsorptionModel>(&text).unwrap(), m);
    // Without a background, none is written.
    let bare = dyes(None, vec![list[1].clone()]);
    assert!(!serde_json::to_string(&bare).unwrap().contains("background"));

    let (s, id) = scene_with(m.clone());
    let back = Scene3::from_json(&s.to_json()).unwrap();
    assert_eq!(back.bodies[0].absorption, m);
    assert_eq!(back.bodies[0].common.id.0, id);
}

#[test]
fn bad_dyes_are_refused_with_the_reason() {
    let good = || dye("EGFP", 0.488, 55_900.0, 10.0, Some(0.6));
    let refuse = |d: Dye| -> String {
        let (s, _) = scene_with(dyes(None, vec![d]));
        s.validate().unwrap_err().to_string()
    };
    let msg = refuse(Dye {
        epsilon_per_m_cm: 0.0,
        ..good()
    });
    assert!(
        msg.contains("epsilon_per_m_cm") && msg.contains("above 0"),
        "{msg}"
    );
    let msg = refuse(Dye {
        epsilon_per_m_cm: f64::NAN,
        ..good()
    });
    assert!(
        msg.contains("epsilon_per_m_cm") && msg.contains("not finite"),
        "{msg}"
    );
    let msg = refuse(Dye {
        concentration_um: -1.0,
        ..good()
    });
    assert!(
        msg.contains("concentration_um") && msg.contains("at least 0"),
        "{msg}"
    );
    // Zero concentration is a dye that is not there: allowed.
    scene_with(dyes(
        None,
        vec![Dye {
            concentration_um: 0.0,
            ..good()
        }],
    ))
    .0
    .validate()
    .unwrap();
    let msg = refuse(Dye {
        absorption: curve(&[0.5, 0.4], &[1.0, 0.5]),
        ..good()
    });
    assert!(
        msg.contains("absorption") && msg.contains("increasing"),
        "{msg}"
    );
    let msg = refuse(Dye {
        absorption: curve(&[0.4, 0.5], &[1.0, -0.5]),
        ..good()
    });
    assert!(
        msg.contains("absorption") && msg.contains("negative"),
        "{msg}"
    );
    let msg = refuse(Dye {
        absorption: curve(&[0.4], &[1.0]),
        ..good()
    });
    assert!(
        msg.contains("absorption") && msg.contains("two samples"),
        "{msg}"
    );
    let msg = refuse(Dye {
        absorption: curve(&[0.4, 0.5], &[0.0, 0.0]),
        ..good()
    });
    assert!(msg.contains("absorb nothing"), "{msg}");
    for q in [0.0, -0.2, 1.5, f64::NAN] {
        let msg = refuse(Dye {
            quantum_yield: Some(q),
            ..good()
        });
        assert!(
            msg.contains("quantum_yield") && msg.contains("(0, 1]"),
            "{q}: {msg}"
        );
    }
    let msg = refuse(Dye {
        emission: None,
        ..good()
    });
    assert!(msg.contains("emission") && msg.contains("missing"), "{msg}");
    let msg = refuse(Dye {
        quantum_yield: None,
        ..good()
    });
    assert!(
        msg.contains("quantum_yield") && msg.contains("missing"),
        "{msg}"
    );
    let msg = refuse(Dye {
        emission: Some(curve(&[0.52, 0.51], &[1.0, 1.0])),
        ..good()
    });
    assert!(
        msg.contains("emission") && msg.contains("increasing"),
        "{msg}"
    );
    let msg = refuse(Dye {
        emission: Some(curve(&[0.52], &[0.0])),
        ..good()
    });
    assert!(
        msg.contains("emission") && msg.contains("emit nothing"),
        "{msg}"
    );
    let msg = refuse(Dye {
        name: " ".into(),
        ..good()
    });
    assert!(msg.contains("name") && msg.contains("empty"), "{msg}");
    // The error names the body.
    let (s, id) = scene_with(dyes(
        None,
        vec![Dye {
            epsilon_per_m_cm: -1.0,
            ..good()
        }],
    ));
    assert!(
        matches!(s.validate().unwrap_err(), SceneError::OutOfRange { object: Some(o), .. } if o == id)
    );

    // Two dyes of one name in a body.
    let (s, _) = scene_with(dyes(None, vec![good(), good()]));
    let msg = s.validate().unwrap_err().to_string();
    assert!(msg.contains("names two dyes"), "{msg}");
    // A background that holds dyes.
    let (s, _) = scene_with(dyes(Some(dyes(None, vec![good()])), vec![]));
    let msg = s.validate().unwrap_err().to_string();
    assert!(
        msg.contains("background") && msg.contains("Constant or Tabulated"),
        "{msg}"
    );
    // A background's own check still runs.
    let (s, _) = scene_with(dyes(
        Some(AbsorptionModel::Constant { alpha_per_mm: -1.0 }),
        vec![good()],
    ));
    assert!(s.validate().unwrap_err().to_string().contains("negative"));
    // The ambient medium holds no dyes.
    let (mut s, _) = scene_with(AbsorptionModel::None);
    s.env.ambient_absorption = dyes(None, vec![good()]);
    let msg = s.validate().unwrap_err().to_string();
    assert!(
        msg.contains("env.ambient_absorption") && msg.contains("only a body"),
        "{msg}"
    );
    // No dyes at all is a medium: allowed.
    scene_with(dyes(
        Some(AbsorptionModel::Constant {
            alpha_per_mm: 0.001,
        }),
        vec![],
    ))
    .0
    .validate()
    .unwrap();
}

#[test]
fn the_v2_writer_sums_the_dyes_into_one_exact_table() {
    let backgrounds = [
        None,
        Some(AbsorptionModel::Constant {
            alpha_per_mm: 0.002,
        }),
        Some(AbsorptionModel::Tabulated {
            lambda_um: vec![0.45, 0.50, 0.55],
            alpha_per_mm: vec![0.001, 0.003, 0.002],
            interpolation: Interpolation::Linear,
            out_of_range: OutOfRangePolicy::Clamp,
        }),
        Some(AbsorptionModel::Tabulated {
            lambda_um: vec![0.45, 0.50, 0.55],
            alpha_per_mm: vec![0.001, 0.003, 0.002],
            interpolation: Interpolation::Linear,
            out_of_range: OutOfRangePolicy::Zero,
        }),
        Some(AbsorptionModel::Tabulated {
            lambda_um: vec![0.47, 0.50, 0.55],
            alpha_per_mm: vec![0.001, 0.003, 0.002],
            interpolation: Interpolation::Linear,
            out_of_range: OutOfRangePolicy::Error,
        }),
    ];
    let m: AbsorptionModel = serde_json::from_str(DYES_JSON).unwrap();
    let list = m.dyes().to_vec();
    for bg in backgrounds {
        let model = dyes(bg.clone(), list.clone());
        let table = model.summed();
        assert!(
            matches!(table, AbsorptionModel::Tabulated { .. }),
            "{table:?}"
        );
        // Dense, through every end of every curve and past them.
        for i in 0..=4000 {
            let l = 0.35 + 0.3 * i as f64 / 4000.0;
            match (model.sample(l), table.sample(l)) {
                (Some(a), Some(b)) => assert!(
                    (a - b).abs() <= 1e-15 + 1e-12 * a,
                    "{bg:?} at {l}: {a} vs {b}"
                ),
                (a, b) => assert_eq!(a, b, "{bg:?} at {l}"),
            }
        }
        for d in &list {
            for &l in &d.absorption.lambda_um {
                assert!(
                    (model.sample(l).unwrap_or(0.0) - table.sample(l).unwrap_or(0.0)).abs() < 1e-15
                );
            }
        }
    }
    // Without dyes, the background is what remains.
    assert_eq!(dyes(None, vec![]).summed(), AbsorptionModel::None);

    let (s, id) = scene_with(m);
    let (v2, losses) = s.to_json_v2();
    assert!(!v2.contains("Dyes") && v2.contains("Tabulated"));
    assert!(
        losses
            .iter()
            .any(|l| l.contains(&format!("body {id}")) && l.contains("2 dye(s)")),
        "{losses:?}"
    );
    let back = Scene3::from_json(&v2).unwrap();
    for l in [0.42, 0.488, 0.5, 0.525, 0.6] {
        assert!(
            (back.bodies[0].absorption.sample(l).unwrap()
                - s.bodies[0].absorption.sample(l).unwrap())
            .abs()
                < 1e-15
        );
    }
}
