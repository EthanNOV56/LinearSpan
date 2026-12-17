//! Non-layout-generic strided matrix views ([`MatRef`], [`MatMut`]) and dual-layout owned
//! matrices ([`Mat`]).
//!
//! All views and owned containers in this module are 100% pure safe Rust.

mod owned;
mod view;

pub use owned::Mat;
pub use view::{MatMut, MatRef};
