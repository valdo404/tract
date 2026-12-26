pub mod attention;
pub mod de_block_quant;
pub mod optimized;
pub mod pack;
pub mod quant;
pub(crate) mod sum_i8;

use crate::internal::*;

pub fn output_type(input: DatumType) -> DatumType {
    if input.is_float() { input } else { i32::datum_type() }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum ModePicker {
    Single,
    VecVsMat,
    /// A kernel for one column, one for more of them up to `few`, one beyond.
    VecVsFewVsMat {
        few: usize,
    },
}

impl ModePicker {
    /// How many kernels there are to pick from.
    pub fn modes(&self) -> usize {
        match self {
            ModePicker::Single => 1,
            ModePicker::VecVsMat => 2,
            ModePicker::VecVsFewVsMat { .. } => 3,
        }
    }

    #[inline]
    pub fn pick(&self, n: usize) -> TractResult<usize> {
        match self {
            ModePicker::Single => Ok(0),
            ModePicker::VecVsMat => Ok((n > 1) as usize),
            ModePicker::VecVsFewVsMat { few } => Ok((n > 1) as usize + (n > *few) as usize),
        }
    }
}
