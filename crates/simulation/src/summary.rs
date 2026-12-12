//! The writer of the summary of a simulation ([`contracts::Summary`], `summary.json` of `voxstrata
//! run`, documented with the contract): the values of the problems of the fields, the threads of
//! the run ([`Threads`]) and the partition of its mesh ([`Partition`]) in the types of the
//! contract.

use contracts::{
    BalanceSummary, BuildsSummary, ImbalanceSummary, InflowSummary, PartitionSummary,
    ThreadsSummary,
};
use mesh::Partition;
use pde::{BuildReasons, MassBalance};

use crate::Threads;

/// [`Threads`] in `summary.json`: the threads of this process (of process 0 in the file).
pub(crate) fn threads(threads: &Threads) -> ThreadsSummary {
    ThreadsSummary {
        count: threads.parallel.threads(),
        source: threads.source,
    }
}

/// [`Partition`] in `summary.json`: the partitioner and the imbalance of the owned vertices and
/// of the halo.
pub(crate) fn partition(partition: &Partition) -> PartitionSummary {
    let [owned_vertices, halo] = partition.imbalance();
    PartitionSummary {
        partitioner: partition.partitioner.clone(),
        imbalance: ImbalanceSummary {
            owned_vertices,
            halo,
        },
    }
}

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
