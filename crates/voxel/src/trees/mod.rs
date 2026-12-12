//! The vessel trees as pure delays: each tree's routes from its inlets to its outlets along the
//! perfusion's flows, each route a plug flow that carries an inlet's packets to an outlet after
//! the delay `tau = sum S / q` of its pieces, the packets split among an inlet's routes by
//! fixed-point prefix weights (docs/superpowers/specs/2026-12-12-voxel-delay-trees-design.md).
//!
//! [`TreeGraph`] takes the pieces, the edges, the roots and the wells' balls with their flows
//! from a perfusion; [`Routes::build`] walks them into the routes, their shares, prefixes and
//! delays, and each piece's blocks of the routes through it. [`Delays`] carries the packets
//! along the routes, in double (`f64`) or in fixed point (`i64`, split exactly by [`part`],
//! [`fraction`] and [`left_by`]); [`Delays::piece_amounts`] and [`Delays::piece_values`] give
//! each piece's part of the packets in transit and its mean concentration.

mod delay;
mod graph;
mod pieces;
mod routes;
mod split;

pub use delay::{Delays, Packet, StepBooks};
pub use graph::{GraphEdge, GraphPiece, GraphRoot, GraphWell, TreeGraph};
pub use routes::{
    End, Inlet, Outlet, PREFIX_ONE, PieceBlock, Route, RoutePiece, Routes, TreeStats, Window,
};
pub use split::{FRACTION_ONE, fraction, left_by, part, value_of};
