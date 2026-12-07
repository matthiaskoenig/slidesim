//! The signals of a voxel from the relaxation rates and the concentrations of its compartments:
//! the spoiled gradient echo of the MRI ([`spgr`]) and the linear attenuation of the CT
//! ([`hounsfield`]), in double. The terms of a voxel come in a fixed order, per agent its blood,
//! its lumen and its cells, so the CPU and a device add them alike.

use contracts::MriProtocol;

/// The constants of a spoiled gradient echo protocol, the flip's sine and cosine taken once on
/// the host.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MriConstants {
    /// The proton density.
    pub m0: f64,
    /// The sine of the flip angle.
    pub sin_a: f64,
    /// The cosine of the flip angle.
    pub cos_a: f64,
    /// The repetition time in s.
    pub tr: f64,
    /// The echo time in s.
    pub te: f64,
    /// The longitudinal relaxation rate of the tissue without agent, `1 / T1`, in 1/s.
    pub r1_0: f64,
    /// The transverse relaxation rate of the tissue without agent, `1 / T2*`, in 1/s.
    pub r2s_0: f64,
}

impl MriConstants {
    /// The constants of `protocol`.
    pub fn of(protocol: &MriProtocol) -> MriConstants {
        let a = protocol.flip_deg.to_radians();
        MriConstants {
            m0: protocol.m0,
            sin_a: a.sin(),
            cos_a: a.cos(),
            tr: protocol.tr_s,
            te: protocol.te_s,
            r1_0: 1.0 / protocol.t1_s,
            r2s_0: 1.0 / protocol.t2s_s,
        }
    }
}

/// The signal of the spoiled gradient echo of `c` at the relaxation rates `r1` and `r2s` (1/s):
/// `m0 sin_a (1 - E1) / (1 - cos_a E1) exp(-te r2s)`, `E1 = exp(-tr r1)`.
pub fn spgr(c: &MriConstants, r1: f64, r2s: f64) -> f64 {
    let e1 = (-c.tr * r1).exp();
    c.m0 * c.sin_a * (1.0 - e1) / (1.0 - c.cos_a * e1) * (-c.te * r2s).exp()
}

/// A relaxation rate: `base` and the sum of `r v C` over `terms`, each `(r, v, C)` a relaxivity
/// (1/(mM s)), a volume share and a concentration (mM), added one after the other in their
/// order (per agent its blood, lumen and cells), each `(r v) C`.
pub fn rate(base: f64, terms: &[(f64, f64, f64)]) -> f64 {
    terms.iter().fold(base, |sum, &(r, v, c)| sum + r * v * c)
}

/// An attenuation in HU: `hu0` and the sum of `k v C` over `terms`, each `(k, v, C)` an
/// attenuation per concentration (HU/mM), a volume share and a concentration (mM), added as
/// [`rate`] adds them.
pub fn hounsfield(hu0: f64, terms: &[(f64, f64, f64)]) -> f64 {
    rate(hu0, terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_signal_without_agent_is_the_tissues_own() {
        let protocol = MriProtocol::default();
        let c = MriConstants::of(&protocol);
        let r1 = rate(c.r1_0, &[(14.6, 0.5, 0.0), (6.4, 0.2, 0.0)]);
        assert_eq!(r1, c.r1_0);
        let s = spgr(&c, r1, c.r2s_0);
        let a = 80f64.to_radians();
        let e1 = (-0.1f64 / 0.55).exp();
        let expected = a.sin() * (1.0 - e1) / (1.0 - a.cos() * e1) * (-0.005f64 / 0.045).exp();
        assert!((s - expected).abs() <= 1e-15 * expected, "{s} {expected}");
        // An agent shortens T1: the T1-weighted signal rises.
        assert!(spgr(&c, rate(c.r1_0, &[(14.6, 0.5, 1.0)]), c.r2s_0) > s);
        assert_eq!(
            hounsfield(40.0, &[(25.0, 0.5, 2.0), (31.0, 0.25, 4.0)]),
            40.0 + 25.0 + 31.0
        );
    }
}
