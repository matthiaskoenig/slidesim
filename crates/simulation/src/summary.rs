//! The writer of the summary of a simulation ([`contracts::Summary`], `summary.json` of `slidesim
//! run`, documented with the contract): the values of the problems of the fields in the types of
//! the contract.

use contracts::{BalanceSummary, BuildsSummary, InflowSummary};
use pde::{BuildReasons, MassBalance};

/// [`MassBalance`] in `summary.json`: mM*um^2/s.
pub(crate) fn balance(balance: MassBalance) -> BalanceSummary {
    BalanceSummary {
        storage_rate: balance.storage_rate,
        source: balance.source,
        advection_defect: balance.advection_defect,
        exchange: balance.exchange,
        positivity: balance.positivity,
        boundary: balance
            .boundary
            .into_iter()
            .map(|b| {
                let inflow = InflowSummary {
                    advective: b.advective,
                    diffusive: b.diffusive,
                    resupply: b.resupply,
                };
                (b.tag, inflow)
            })
            .collect(),
    }
}

/// [`BuildReasons`] in `summary.json`.
pub(crate) fn builds(reasons: BuildReasons) -> BuildsSummary {
    let BuildReasons {
        initial,
        out_of_range,
        repeated_shift,
        sink,
    } = reasons;
    BuildsSummary {
        initial,
        out_of_range,
        repeated_shift,
        sink,
    }
}
