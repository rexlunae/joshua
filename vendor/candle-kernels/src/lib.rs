mod ptx {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Id {
    Affine,
    Argmax,
    Binary,
    Cast,
    Conv,
    Fill,
    FlashAttn,
    FlashAttnTc,
    GatedDelta,
    Indexing,
    MlpOps,
    RoutingWeights,
    Quantized,
    Qwen4Delta,
    Qwen4Hc,
    Reduce,
    Sort,
    Swiglu,
    Ternary,
    Unary,
}

pub const ALL_IDS: [Id; 20] = [
    Id::Affine,
    Id::Argmax,
    Id::Binary,
    Id::Cast,
    Id::Conv,
    Id::Fill,
    Id::FlashAttn,
    Id::FlashAttnTc,
    Id::GatedDelta,
    Id::Indexing,
    Id::MlpOps,
    Id::RoutingWeights,
    Id::Quantized,
    Id::Qwen4Delta,
    Id::Qwen4Hc,
    Id::Reduce,
    Id::Sort,
    Id::Swiglu,
    Id::Ternary,
    Id::Unary,
];

pub struct Module {
    index: usize,
    ptx: &'static str,
}

impl Module {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn ptx(&self) -> &'static str {
        self.ptx
    }
}

const fn module_index(id: Id) -> usize {
    let mut i = 0;
    while i < ALL_IDS.len() {
        if ALL_IDS[i] as u32 == id as u32 {
            return i;
        }
        i += 1;
    }
    panic!("id not found")
}

macro_rules! mdl {
    ($cst:ident, $id:ident) => {
        pub const $cst: Module = Module {
            index: module_index(Id::$id),
            ptx: ptx::$cst,
        };
    };
}

mdl!(AFFINE, Affine);
mdl!(ARGMAX, Argmax);
mdl!(BINARY, Binary);
mdl!(CAST, Cast);
mdl!(CONV, Conv);
mdl!(FILL, Fill);
mdl!(FLASH_ATTN, FlashAttn);
mdl!(FLASH_ATTN_TC, FlashAttnTc);
mdl!(GATED_DELTA, GatedDelta);
mdl!(INDEXING, Indexing);
mdl!(MLP_OPS, MlpOps);
mdl!(ROUTING_WEIGHTS, RoutingWeights);
mdl!(QUANTIZED, Quantized);
mdl!(QWEN4DELTA, Qwen4Delta);
mdl!(QWEN4HC, Qwen4Hc);
mdl!(REDUCE, Reduce);
mdl!(SORT, Sort);
mdl!(SWIGLU, Swiglu);
mdl!(TERNARY, Ternary);
mdl!(UNARY, Unary);

pub mod ffi;
