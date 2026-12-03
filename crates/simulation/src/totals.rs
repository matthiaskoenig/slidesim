//! The totals of a simulation over time ([`Total`], [`totals`]): `totals/<name>` of `result/2`,
//! the numbers of the summary per output time, and what the browser build serves.
//!
//! One value per output time, NaN where it is not reached, or where the summary has none (the
//! balance of output 0, over no interval). Per field `<f>` of the study, in its order:
//!
//! - `<f>.amount`: the amount of substance in the domain, `int phi c` (`total_mass` of the
//!   summary), mM*um^2 in 2D, mM*um^3 in 3D.
//! - Its mass balance over the interval up to the output time (the summary's `mass_balance`), each
//!   term a mean rate (the amount over s): `<f>.storage_rate`, `<f>.source`, `<f>.exchange` (what
//!   the cells gave to the field: negative where they take up), `<f>.positivity`,
//!   `<f>.advection_defect`, `<f>.inflow.<tag>` for each tag of the boundary of the balance
//!   (advective, diffusive and resupply together, positive into the domain, negative out), and
//!   `<f>.residual`, `storage_rate - (source + sum of the inflows + exchange + positivity -
//!   advection_defect)`, which the linear solves leave.
//! - With cells, `<f>.from_cells`: the amount the field received from the cells since t = 0
//!   (negative: taken up), and per species `<s>` of the cell compartment `cells.<s>.amount`, its
//!   amount in all cells.

use std::collections::BTreeSet;

use contracts::{BalanceSummary, Study, Summary};

/// A term of a balance.
type Term = fn(&BalanceSummary) -> f64;

/// A time course of the run (see the module): `totals/<name>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Total {
    pub name: String,
    pub units: String,
    pub description: String,
    /// One value per output time.
    pub values: Vec<f64>,
}

/// The totals of the summary `summary` of a run of `study` on a mesh of dimension `dimension`,
/// with `times` output times (see the module). Not collective.
pub fn totals(summary: &Summary, study: &Study, dimension: usize, times: usize) -> Vec<Total> {
    let amount = format!("mM*um^{dimension}");
    let rate = format!("{amount}/s");
    let mut out = Vec::new();
    let course = |values: &mut dyn Iterator<Item = f64>| -> Vec<f64> {
        let mut row: Vec<f64> = values.take(times).collect();
        row.resize(times, f64::NAN);
        row
    };
    for field in &study.fields {
        let f = &field.id;
        let Some(fs) = summary.fields.get(f) else {
            continue;
        };
        out.push(Total {
            name: format!("{f}.amount"),
            units: amount.clone(),
            description: format!("the amount of {f} in the domain, int phi c"),
            values: course(&mut fs.total_mass.iter().copied()),
        });
        let balance = |term: &dyn Fn(&BalanceSummary) -> f64| -> Vec<f64> {
            course(
                &mut fs
                    .mass_balance
                    .iter()
                    .map(|b| b.as_ref().map_or(f64::NAN, term)),
            )
        };
        let terms: [(&str, &str, Term); 5] = [
            ("storage_rate", "the rate of change of the amount", |b| {
                b.storage_rate
            }),
            ("source", "the rate of the source term", |b| b.source),
            (
                "exchange",
                "what the cells gave to the field per s (negative: uptake)",
                |b| b.exchange,
            ),
            (
                "positivity",
                "what setting values below zero to zero added per s",
                |b| b.positivity,
            ),
            (
                "advection_defect",
                "the defect of the advecting velocity per s",
                |b| b.advection_defect,
            ),
        ];
        for (term, what, value) in terms {
            out.push(Total {
                name: format!("{f}.{term}"),
                units: rate.clone(),
                description: format!(
                    "{what}, the mean over the interval up to the output time, of {f}"
                ),
                values: balance(&value),
            });
        }
        let tags: BTreeSet<&String> = (fs.mass_balance.iter().flatten())
            .flat_map(|b| b.boundary.keys())
            .collect();
        for tag in tags {
            out.push(Total {
                name: format!("{f}.inflow.{tag}"),
                units: rate.clone(),
                description: format!(
                    "the inflow of {f} through the boundary tag {tag} (advective, diffusive and \
                     resupply; negative: outflow), the mean over the interval up to the output \
                     time"
                ),
                values: balance(&|b| {
                    b.boundary
                        .get(tag)
                        .map_or(0.0, |i| i.advective + i.diffusive + i.resupply)
                }),
            });
        }
        out.push(Total {
            name: format!("{f}.residual"),
            units: rate.clone(),
            description: format!(
                "the residual of the mass balance of {f}: storage_rate - (source + the inflows \
                 + exchange + positivity - advection_defect), what the linear solves leave"
            ),
            values: balance(&|b| {
                let inflow: f64 = (b.boundary.values())
                    .map(|i| i.advective + i.diffusive + i.resupply)
                    .sum();
                b.storage_rate
                    - (b.source + inflow + b.exchange + b.positivity - b.advection_defect)
            }),
        });
        if let Some(exchanged) = summary.cells.as_ref().and_then(|c| c.exchanged.get(f)) {
            out.push(Total {
                name: format!("{f}.from_cells"),
                units: amount.clone(),
                description: format!(
                    "the amount {f} received from the cells since t = 0 (negative: taken up)"
                ),
                values: course(&mut exchanged.iter().copied()),
            });
        }
    }
    if let Some(cells) = &summary.cells {
        for (species, amounts) in &cells.amounts {
            out.push(Total {
                name: format!("cells.{species}.amount"),
                units: amount.clone(),
                description: format!("the amount of {species} in all cells"),
                values: course(&mut amounts.iter().copied()),
            });
        }
    }
    out
}
