//! Non-layout-generic strided matrix views ([`MatRef`], [`MatMut`]) and dual-layout owned
//! matrices ([`Mat`]).
//!
//! All views and owned containers in this module are 100% pure safe Rust.

mod iter;
mod owned;
mod view;

pub use iter::{ColIter, RowIter};
pub use owned::Mat;
pub use view::{MatMut, MatRef};
