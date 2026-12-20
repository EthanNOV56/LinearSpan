//! Serde wire-format hygiene, canonical round-trip, and fail-closed deserialization tests
//! for `Mat<f64>`.
#![forbid(unsafe_code)]

#[cfg(not(feature = "serde"))]
use linearspan_core as _;
#[cfg(feature = "rayon")]
use rayon as _;

#[cfg(feature = "serde")]
mod serde_tests {
    use core::fmt;

    use linearspan_core::{Layout, Mat};
    use serde::de::{self, MapAccess, SeqAccess, Visitor};
    use serde::ser::{self, SerializeSeq, SerializeTuple};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Debug, Clone)]
    struct WireError(String);

    impl fmt::Display for WireError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for WireError {}

    impl ser::Error for WireError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    impl de::Error for WireError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    /// Self-contained in-memory wire value supporting malformed type injection without external deps.
    #[derive(Debug, Clone, PartialEq)]
    enum WireVal {
        Unit,
        Bool(bool),
        I64(i64),
        U64(u64),
        F64(f64),
        Str(String),
        Seq(Vec<WireVal>),
        Map(Vec<(WireVal, WireVal)>),
    }

    struct WireSerializer;

    struct WireSeqSerializer {
        items: Vec<WireVal>,
    }

    impl SerializeSeq for WireSeqSerializer {
        type Ok = WireVal;
        type Error = WireError;

        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), Self::Error> {
            self.items.push(value.serialize(WireSerializer)?);
            Ok(())
        }

        fn end(self) -> Result<Self::Ok, Self::Error> {
            Ok(WireVal::Seq(self.items))
        }
    }

    impl SerializeTuple for WireSeqSerializer {
        type Ok = WireVal;
        type Error = WireError;

        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), Self::Error> {
            self.items.push(value.serialize(WireSerializer)?);
            Ok(())
        }

        fn end(self) -> Result<Self::Ok, Self::Error> {
            Ok(WireVal::Seq(self.items))
        }
    }

    impl Serializer for WireSerializer {
        type Ok = WireVal;
        type Error = WireError;
        type SerializeSeq = WireSeqSerializer;
        type SerializeTuple = WireSeqSerializer;
        type SerializeTupleStruct = ser::Impossible<WireVal, WireError>;
        type SerializeTupleVariant = ser::Impossible<WireVal, WireError>;
        type SerializeMap = ser::Impossible<WireVal, WireError>;
        type SerializeStruct = ser::Impossible<WireVal, WireError>;
        type SerializeStructVariant = ser::Impossible<WireVal, WireError>;

        fn serialize_bool(self, v: bool) -> Result<WireVal, WireError> {
            Ok(WireVal::Bool(v))
        }

        fn serialize_i8(self, v: i8) -> Result<WireVal, WireError> {
            Ok(WireVal::I64(i64::from(v)))
        }

        fn serialize_i16(self, v: i16) -> Result<WireVal, WireError> {
            Ok(WireVal::I64(i64::from(v)))
        }

        fn serialize_i32(self, v: i32) -> Result<WireVal, WireError> {
            Ok(WireVal::I64(i64::from(v)))
        }

        fn serialize_i64(self, v: i64) -> Result<WireVal, WireError> {
            Ok(WireVal::I64(v))
        }

        fn serialize_u8(self, v: u8) -> Result<WireVal, WireError> {
            Ok(WireVal::U64(u64::from(v)))
        }

        fn serialize_u16(self, v: u16) -> Result<WireVal, WireError> {
            Ok(WireVal::U64(u64::from(v)))
        }

        fn serialize_u32(self, v: u32) -> Result<WireVal, WireError> {
            Ok(WireVal::U64(u64::from(v)))
        }

        fn serialize_u64(self, v: u64) -> Result<WireVal, WireError> {
            Ok(WireVal::U64(v))
        }

        fn serialize_f32(self, v: f32) -> Result<WireVal, WireError> {
            Ok(WireVal::F64(f64::from(v)))
        }

        fn serialize_f64(self, v: f64) -> Result<WireVal, WireError> {
            Ok(WireVal::F64(v))
        }

        fn serialize_char(self, _v: char) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_str(self, v: &str) -> Result<WireVal, WireError> {
            Ok(WireVal::Str(v.to_owned()))
        }

        fn serialize_bytes(self, _v: &[u8]) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_none(self) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_unit(self) -> Result<WireVal, WireError> {
            Ok(WireVal::Unit)
        }

        fn serialize_unit_struct(self, _name: &'static str) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _idx: u32,
            _var: &'static str,
        ) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _v: &T,
        ) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _idx: u32,
            _var: &'static str,
            _v: &T,
        ) -> Result<WireVal, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, WireError> {
            Ok(WireSeqSerializer {
                items: Vec::with_capacity(len.unwrap_or(0)),
            })
        }

        fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, WireError> {
            Ok(WireSeqSerializer {
                items: Vec::with_capacity(len),
            })
        }

        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _idx: u32,
            _var: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_struct(
            self,
            _name: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStruct, WireError> {
            Err(ser::Error::custom("unsupported"))
        }

        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _idx: u32,
            _var: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant, WireError> {
            Err(ser::Error::custom("unsupported"))
        }
    }

    struct WireSeqAccess {
        iter: std::vec::IntoIter<WireVal>,
    }

    impl<'de> SeqAccess<'de> for WireSeqAccess {
        type Error = WireError;

        fn next_element_seed<T: de::DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            match self.iter.next() {
                Some(v) => seed.deserialize(v).map(Some),
                None => Ok(None),
            }
        }
    }

    struct WireMapAccess {
        iter: std::vec::IntoIter<(WireVal, WireVal)>,
        pending_value: Option<WireVal>,
    }

    impl<'de> MapAccess<'de> for WireMapAccess {
        type Error = WireError;

        fn next_key_seed<K: de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            match self.iter.next() {
                Some((k, v)) => {
                    self.pending_value = Some(v);
                    seed.deserialize(k).map(Some)
                }
                None => Ok(None),
            }
        }

        fn next_value_seed<V: de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            let value = self
                .pending_value
                .take()
                .ok_or_else(|| de::Error::custom("missing map value"))?;
            seed.deserialize(value)
        }
    }

    impl<'de> Deserializer<'de> for WireVal {
        type Error = WireError;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            match self {
                Self::Unit => visitor.visit_unit(),
                Self::Bool(b) => visitor.visit_bool(b),
                Self::I64(n) => visitor.visit_i64(n),
                Self::U64(n) => visitor.visit_u64(n),
                Self::F64(x) => visitor.visit_f64(x),
                Self::Str(s) => visitor.visit_string(s),
                Self::Seq(items) => visitor.visit_seq(WireSeqAccess {
                    iter: items.into_iter(),
                }),
                Self::Map(entries) => visitor.visit_map(WireMapAccess {
                    iter: entries.into_iter(),
                    pending_value: None,
                }),
            }
        }

        fn deserialize_tuple<V: Visitor<'de>>(
            self,
            len: usize,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self {
                Self::Seq(items) => {
                    if items.len() != len {
                        return Err(de::Error::custom(format!(
                            "expected tuple of length {len}, got {}",
                            items.len()
                        )));
                    }
                    visitor.visit_seq(WireSeqAccess {
                        iter: items.into_iter(),
                    })
                }
                other => other.deserialize_any(visitor),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq
            tuple_struct map struct enum identifier ignored_any
        }
    }

    fn wire_mat(nrows: u64, ncols: u64, data: &[f64]) -> WireVal {
        WireVal::Seq(vec![
            WireVal::U64(nrows),
            WireVal::U64(ncols),
            WireVal::Seq(data.iter().copied().map(WireVal::F64).collect()),
        ])
    }

    #[test]
    fn mat_f64_roundtrip_is_canonical_aligned_and_bitwise_faithful() {
        let shapes = [(1, 1), (1, 7), (7, 1), (3, 5), (4, 4), (9, 6)];
        for (m, n) in shapes {
            let cm = Mat::from_fn(m, n, |i, j| {
                let idx = i * n + j;
                match idx % 6 {
                    0 => -0.0_f64,
                    1 => f64::from_bits(1),
                    2 => f64::MIN_POSITIVE,
                    3 => -f64::MAX,
                    4 => f64::MAX,
                    _ => (i as f64 + 0.25) * (j as f64 - 1.5),
                }
            });
            let rm = cm.to_row_major();
            let vec_cm = Mat::from_col_major_vec(cm.clone().into_vec(), m, n).unwrap();
            let vec_rm = Mat::from_row_major_vec(rm.clone().into_vec(), m, n).unwrap();

            let wire_cm = cm.serialize(WireSerializer).unwrap();
            let wire_rm = rm.serialize(WireSerializer).unwrap();
            let wire_vcm = vec_cm.serialize(WireSerializer).unwrap();
            let wire_vrm = vec_rm.serialize(WireSerializer).unwrap();

            assert_eq!(wire_cm, wire_rm);
            assert_eq!(wire_cm, wire_vcm);
            assert_eq!(wire_cm, wire_vrm);

            // Verify canonical row-major wire order: (nrows, ncols, row_major_data).
            let mut expected_row_major = Vec::with_capacity(m * n);
            for i in 0..m {
                for j in 0..n {
                    expected_row_major.push(cm[(i, j)]);
                }
            }
            assert_eq!(wire_cm, wire_mat(m as u64, n as u64, &expected_row_major));

            let restored = Mat::<f64>::deserialize(wire_cm).unwrap();
            assert_eq!(restored.shape(), (m, n));
            assert_eq!(restored.layout(), Layout::ColMajor);
            let col_slice = restored.try_as_col_major_slice().unwrap();
            assert_eq!(col_slice.as_ptr().addr() % 64, 0);
            for i in 0..m {
                for j in 0..n {
                    assert_eq!(
                        restored[(i, j)].to_bits(),
                        cm[(i, j)].to_bits(),
                        "bitwise mismatch at ({i}, {j}) for {m}x{n}"
                    );
                }
            }
        }
    }

    #[test]
    fn mat_f64_empty_shapes_roundtrip_cleanly() {
        for (m, n) in [(0, 0), (0, 5), (5, 0), (0, usize::MAX), (usize::MAX, 0)] {
            let empty = Mat::<f64>::try_zeros(m, n).unwrap();
            assert!(empty.is_empty());
            let wire = empty.serialize(WireSerializer).unwrap();
            assert_eq!(wire, wire_mat(m as u64, n as u64, &[]));
            let restored = Mat::<f64>::deserialize(wire).unwrap();
            assert_eq!(restored.shape(), (m, n));
            assert!(restored.is_empty());
            assert_eq!(restored.layout(), Layout::ColMajor);
        }
    }

    #[test]
    fn mat_f64_serialize_rejects_nonfinite_at_every_position() {
        let positions = [(0, 0), (1, 1), (2, 2)];
        let bad_vals = [
            f64::NAN,
            f64::from_bits(0x7ff8_1234_5678_9abc),
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &(r, c) in &positions {
            for &val in &bad_vals {
                let mut cm = Mat::<f64>::zeros(3, 3);
                cm[(r, c)] = val;
                assert!(
                    cm.serialize(WireSerializer).is_err(),
                    "col-major serialize must reject {val:?} at ({r}, {c})"
                );

                let mut rm = Mat::<f64>::zeros_row_major(3, 3);
                rm[(r, c)] = val;
                assert!(
                    rm.serialize(WireSerializer).is_err(),
                    "row-major serialize must reject {val:?} at ({r}, {c})"
                );
            }
        }
    }

    #[test]
    fn mat_f64_deserialize_rejects_mismatched_shapes_and_overflow() {
        let half_plus_one = (usize::MAX / 2) + 1;
        let corrupted_cases = [
            // Too few elements for declared shape.
            wire_mat(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0]),
            wire_mat(1, 1, &[]),
            // Too many elements for declared shape.
            wire_mat(2, 2, &[1.0, 2.0, 3.0, 4.0, 5.0]),
            // Non-empty data paired with zero-sized shape.
            wire_mat(0, 0, &[1.0]),
            wire_mat(0, 4, &[1.0]),
            wire_mat(4, 0, &[1.0]),
            // `usize` multiplication overflow.
            wire_mat(usize::MAX as u64, 2, &[]),
            wire_mat(2, usize::MAX as u64, &[]),
            wire_mat(usize::MAX as u64, usize::MAX as u64, &[]),
            wire_mat(half_plus_one as u64, 2, &[]),
            wire_mat(usize::MAX as u64, 2, &[1.0, 2.0]),
            // Non-overflow huge dimension with empty data must fail shape check before allocation.
            wire_mat(usize::MAX as u64, 1, &[]),
            wire_mat(1, usize::MAX as u64, &[]),
        ];

        for (idx, payload) in corrupted_cases.into_iter().enumerate() {
            assert!(
                Mat::<f64>::deserialize(payload).is_err(),
                "corrupted shape/overflow case #{idx} must be rejected"
            );
        }
    }

    #[test]
    fn mat_f64_deserialize_rejects_nonfinite_data_at_first_middle_last() {
        let bad_vals = [
            f64::NAN,
            f64::from_bits(0x7ff8_dead_beef_0001),
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &pos in &[0_usize, 4, 8] {
            for &bad in &bad_vals {
                let mut data = vec![1.0_f64; 9];
                data[pos] = bad;
                assert!(
                    Mat::<f64>::deserialize(wire_mat(3, 3, &data)).is_err(),
                    "deserialize must reject {bad:?} at index {pos}"
                );
            }
        }
    }

    #[test]
    fn mat_f64_deserialize_rejects_malformed_types_and_tuple_arity() {
        let malformed_cases = [
            // Wrong top-level types (unit, scalar, string, map).
            WireVal::Unit,
            WireVal::Bool(true),
            WireVal::U64(4),
            WireVal::F64(1.0),
            WireVal::Str("2x2".to_owned()),
            WireVal::Map(vec![
                (WireVal::Str("nrows".to_owned()), WireVal::U64(1)),
                (WireVal::Str("ncols".to_owned()), WireVal::U64(1)),
                (
                    WireVal::Str("data".to_owned()),
                    WireVal::Seq(vec![WireVal::F64(1.0)]),
                ),
            ]),
            // Truncated tuple payloads.
            WireVal::Seq(vec![]),
            WireVal::Seq(vec![WireVal::U64(1)]),
            WireVal::Seq(vec![WireVal::U64(1), WireVal::U64(1)]),
            // Extra trailing tuple element.
            WireVal::Seq(vec![
                WireVal::U64(1),
                WireVal::U64(1),
                WireVal::Seq(vec![WireVal::F64(1.0)]),
                WireVal::U64(0),
            ]),
            // Invalid dimension field types (negative int, float, string, bool, unit).
            WireVal::Seq(vec![
                WireVal::I64(-1),
                WireVal::U64(1),
                WireVal::Seq(vec![]),
            ]),
            WireVal::Seq(vec![
                WireVal::U64(1),
                WireVal::I64(-2),
                WireVal::Seq(vec![]),
            ]),
            WireVal::Seq(vec![
                WireVal::F64(1.0),
                WireVal::U64(1),
                WireVal::Seq(vec![WireVal::F64(1.0)]),
            ]),
            WireVal::Seq(vec![
                WireVal::Str("1".to_owned()),
                WireVal::U64(1),
                WireVal::Seq(vec![WireVal::F64(1.0)]),
            ]),
            WireVal::Seq(vec![
                WireVal::Bool(true),
                WireVal::U64(1),
                WireVal::Seq(vec![WireVal::F64(1.0)]),
            ]),
            WireVal::Seq(vec![WireVal::Unit, WireVal::U64(1), WireVal::Seq(vec![])]),
            // Invalid data container type or element types.
            WireVal::Seq(vec![WireVal::U64(1), WireVal::U64(1), WireVal::Unit]),
            WireVal::Seq(vec![
                WireVal::U64(1),
                WireVal::U64(1),
                WireVal::Str("1.0".to_owned()),
            ]),
            WireVal::Seq(vec![
                WireVal::U64(1),
                WireVal::U64(2),
                WireVal::Seq(vec![WireVal::F64(1.0), WireVal::Str("nan".to_owned())]),
            ]),
            WireVal::Seq(vec![
                WireVal::U64(1),
                WireVal::U64(2),
                WireVal::Seq(vec![WireVal::F64(1.0), WireVal::Unit]),
            ]),
            WireVal::Seq(vec![
                WireVal::U64(1),
                WireVal::U64(1),
                WireVal::Seq(vec![WireVal::Map(vec![])]),
            ]),
        ];

        for (idx, payload) in malformed_cases.into_iter().enumerate() {
            assert!(
                Mat::<f64>::deserialize(payload).is_err(),
                "malformed wire payload #{idx} must fail closed"
            );
        }
    }
}
