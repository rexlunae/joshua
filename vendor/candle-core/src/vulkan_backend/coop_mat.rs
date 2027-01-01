//! Pure-Rust SPIR-V 1.6 emitter for `VK_KHR_cooperative_matrix` prefill GEMM
//! and fused tile-dequantizing quantized matrix multiplication.
//!
//! Zero external compiler or crate dependencies: constructs valid SPIR-V 1.6
//! binary words directly with `OpCapability CooperativeMatrixKHR`,
//! `OpCapability VulkanMemoryModel`, `OpCapability Float16`, and
//! `OpExtension "SPV_KHR_cooperative_matrix"`.
//!
//! Kernels stage `A` (`f32 → f16`) and `B` (`F16`, `BF16`, `Q8_0`, `Q4K`,
//! `Q6K`, or `Q2K` → `f16`) through workgroup shared memory with bounds checks
//! on every edge load/store, accumulate in `f32` via
//! `OpCooperativeMatrixMulAddKHR`, and stage `C` back through shared memory
//! so non-multiple `M`, `N`, `K` never issue out-of-bounds cooperative loads
//! or stores (even when `cooperativeMatrixRobustBufferAccess` is `false`).
//!
//! Any activation or dequantized weight outside finite FP16 range
//! (`|v| > 65504.0`, `±Inf`, or `NaN`) sets `flag[0] = 1u` via relaxed queue-family
//! `OpAtomicStore` and clamps the staged `f16` value to `0.0`, signaling the
//! paired conditional `f32` fallback dispatch in the same command buffer.

use super::CoopMatConfig;
use crate::quantized::GgmlDType;
use std::collections::HashMap;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

/// Bit pattern of `65504.0f32` (largest finite IEEE-754 binary16 value).
const F16_MAX_BITS: u32 = 0x477F_E000;
/// Contraction tile width matching GGUF's 32-element sub-block size.
pub const COOP_BK: u32 = 32;
/// Guaranteed minimum Vulkan `maxComputeSharedMemorySize` in bytes.
const MIN_SHARED_BYTES: u32 = 16_384;

/// Maximum work-group invocations used for emitted cooperative-matrix kernels.
const MAX_COOP_WG: u32 = 256;

// ─── SPIR-V opcodes & constants (verified against SPIR-V 1.6 / SDK 1.4.341) ──

mod op {
    pub const EXTENSION: u32 = 10;
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_STOF: u32 = 111;
    pub const CONVERT_UTOF: u32 = 112;
    pub const FCONVERT: u32 = 115;
    pub const BITCAST: u32 = 124;
    pub const IADD: u32 = 128;
    pub const FADD: u32 = 129;
    pub const ISUB: u32 = 130;
    pub const FSUB: u32 = 131;
    pub const IMUL: u32 = 132;
    pub const FMUL: u32 = 133;
    pub const UDIV: u32 = 134;
    pub const UMOD: u32 = 137;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const IEQUAL: u32 = 170;
    pub const UGREATER_THAN: u32 = 172;
    pub const ULESS_THAN: u32 = 176;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    pub const SHIFT_LEFT_LOGICAL: u32 = 196;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_AND: u32 = 199;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const ATOMIC_STORE: u32 = 228;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const TYPE_COOP_MATRIX_KHR: u32 = 4456;
    pub const COOP_MATRIX_LOAD_KHR: u32 = 4457;
    pub const COOP_MATRIX_STORE_KHR: u32 = 4458;
    pub const COOP_MATRIX_MUL_ADD_KHR: u32 = 4459;
}

mod spv {
    pub const CAP_SHADER: u32 = 1;
    pub const CAP_FLOAT16: u32 = 9;
    pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
    pub const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const CAP_COOP_MATRIX_KHR: u32 = 6022;

    pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    pub const ADDR_LOGICAL: u32 = 0;
    pub const MEM_MODEL_VULKAN: u32 = 3;
    pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;

    pub const SC_WORKGROUP: u32 = 4;
    pub const SC_FUNCTION: u32 = 7;
    pub const SC_PUSH_CONSTANT: u32 = 9;
    pub const SC_STORAGE_BUFFER: u32 = 12;
    pub const SC_INPUT: u32 = 1;

    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_ARRAY_STRIDE: u32 = 6;
    pub const DEC_BUILTIN: u32 = 11;
    pub const DEC_NON_WRITABLE: u32 = 24;
    pub const DEC_BINDING: u32 = 33;
    pub const DEC_DESCRIPTOR_SET: u32 = 34;
    pub const DEC_OFFSET: u32 = 35;

    pub const BUILTIN_WORKGROUP_ID: u32 = 26;
    pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
    pub const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const BUILTIN_NUM_SUBGROUPS: u32 = 38;
    pub const BUILTIN_SUBGROUP_ID: u32 = 40;

    pub const MEM_ACCESS_NON_PRIVATE_POINTER: u32 = 0x20;

    pub const SCOPE_WORKGROUP: u32 = 2;
    pub const SCOPE_SUBGROUP: u32 = 3;
    pub const SCOPE_QUEUE_FAMILY: u32 = 5;

    pub const SEM_RELAXED: u32 = 0;
    pub const SEM_ACQUIRE_RELEASE_WG: u32 = 8 | 256;

    pub const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
    pub const COOP_LAYOUT_COL_MAJOR: u32 = 1;
    pub const COOP_USE_MATRIX_A: u32 = 0;
    pub const COOP_USE_MATRIX_B: u32 = 1;
    pub const COOP_USE_MATRIX_ACC: u32 = 2;

    pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
}

/// Work-group tiling geometry derived from a device's cooperative-matrix tile
/// shape and subgroup size.  Always fits within Vulkan's guaranteed 16 KiB
/// minimum `maxComputeSharedMemorySize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileLayout {
    pub tm: u32,
    pub tn: u32,
    pub tk: u32,
    pub sg: u32,
    pub sg_m: u32,
    pub sg_n: u32,
    pub reg_m: u32,
    pub reg_n: u32,
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub wg: u32,
}

/// Compute the register-blocked work-group tile layout for `cfg` and
/// `subgroup_size`, targeting `64×64×32` while keeping shared memory `<= 16 KiB`.
pub fn tile_layout(cfg: CoopMatConfig, subgroup_size: u32) -> TileLayout {
    assert!(
        matches!(cfg.m_tile, 8 | 16 | 32)
            && matches!(cfg.n_tile, 8 | 16 | 32)
            && matches!(cfg.k_tile, 8 | 16 | 32),
        "unsupported cooperative matrix tile shape: {cfg:?}"
    );
    let tm = cfg.m_tile;
    let tn = cfg.n_tile;
    let tk = cfg.k_tile;
    let bk = COOP_BK;
    let sg = if subgroup_size == 0 {
        32
    } else {
        subgroup_size.clamp(8, 128).next_power_of_two()
    };
    let fits = |sm: u32, sn: u32, rm: u32, rn: u32| {
        let bm = sm * rm * tm;
        let bn = sn * rn * tn;
        let wg = sm * sn * sg;
        let shared = (bm * bk + bn * bk) * 2 + (sm * sn) * (tm * tn) * 4;
        wg <= MAX_COOP_WG && shared <= MIN_SHARED_BYTES && bm <= 64 && bn <= 64 && rm * rn <= 8
    };
    // Pick the largest BM*BN tile that fits 16 KiB shared memory and <= 8
    // register-blocked accumulators per subgroup; prefer balanced 2x2 subgroups.
    let candidates: &[(u32, u32, u32, u32)] = &[
        (2, 2, 2, 2),
        (2, 2, 4, 2),
        (2, 2, 2, 4),
        (2, 2, 2, 1),
        (2, 2, 1, 2),
        (2, 2, 1, 1),
        (1, 2, 2, 2),
        (1, 2, 1, 1),
        (1, 1, 1, 1),
    ];
    let (sg_m, sg_n, reg_m, reg_n) = candidates
        .iter()
        .copied()
        .filter(|&(sm, sn, rm, rn)| fits(sm, sn, rm, rn))
        .max_by_key(|&(sm, sn, rm, rn)| {
            let bm = sm * rm * tm;
            let bn = sn * rn * tn;
            (bm * bn, sm * sn, u32::from(rm == rn))
        })
        .unwrap_or((1, 1, 1, 1));
    TileLayout {
        tm,
        tn,
        tk,
        sg,
        sg_m,
        sg_n,
        reg_m,
        reg_n,
        bm: sg_m * reg_m * tm,
        bn: sg_n * reg_n * tn,
        bk,
        wg: sg_m * sg_n * sg,
    }
}

/// Format specialization for the cooperative-matrix emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightFmt {
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q4K,
    Q5K,
    Q6K,
    Q2K,
    Q3K,
}

// ─── Minimal SPIR-V 1.6 instruction builder ──────────────────────────────────

fn push_inst(dst: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    dst.push((word_count << 16) | opcode);
    dst.extend_from_slice(operands);
}

fn push_string(dst: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let words = total.div_ceil(4);
    for w in 0..words {
        let mut word = 0u32;
        for b in 0..4 {
            let idx = w * 4 + b;
            let byte = if idx < bytes.len() { bytes[idx] } else { 0 };
            word |= (byte as u32) << (b * 8);
        }
        dst.push(word);
    }
}

struct SpirvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    ext_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    func_vars: Vec<u32>,
    func_body: Vec<u32>,
    interface_ids: Vec<u32>,
    // Cached scalar / pointer / constant IDs
    ty_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: u32,
    ty_f32: u32,
    ty_f16: Option<u32>,
    ty_vec2_f32: u32,
    ty_vec3_u32: u32,
    glsl_ext: u32,
    u32_consts: HashMap<u32, u32>,
    f32_consts: HashMap<u32, u32>,
    ptr_types: HashMap<(u32, u32), u32>,
    f16_zero: Option<u32>,
    cur_label: u32,
}

impl SpirvBuilder {
    fn new(use_coop_mat: bool) -> Self {
        let mut b = Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            ext_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_consts_globals: Vec::new(),
            func_vars: Vec::new(),
            func_body: Vec::new(),
            interface_ids: Vec::new(),
            ty_void: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_i32: 0,
            ty_f32: 0,
            ty_f16: None,
            ty_vec2_f32: 0,
            ty_vec3_u32: 0,
            glsl_ext: 0,
            u32_consts: HashMap::new(),
            f32_consts: HashMap::new(),
            ptr_types: HashMap::new(),
            f16_zero: None,
            cur_label: 0,
        };
        push_inst(&mut b.caps, op::CAPABILITY, &[spv::CAP_SHADER]);
        push_inst(&mut b.caps, op::CAPABILITY, &[spv::CAP_VULKAN_MEMORY_MODEL]);
        if use_coop_mat {
            push_inst(&mut b.caps, op::CAPABILITY, &[spv::CAP_FLOAT16]);
            push_inst(&mut b.caps, op::CAPABILITY, &[spv::CAP_GROUP_NON_UNIFORM]);
            push_inst(&mut b.caps, op::CAPABILITY, &[spv::CAP_COOP_MATRIX_KHR]);
            let mut ext_ops = Vec::new();
            push_string(&mut ext_ops, "SPV_KHR_cooperative_matrix");
            push_inst(&mut b.exts, op::EXTENSION, &ext_ops);
        }
        let glsl_id = b.id();
        let mut imp = vec![glsl_id];
        push_string(&mut imp, "GLSL.std.450");
        push_inst(&mut b.ext_imports, op::EXT_INST_IMPORT, &imp);
        b.glsl_ext = glsl_id;

        push_inst(&mut b.memory_model, op::MEMORY_MODEL, &[spv::ADDR_LOGICAL, spv::MEM_MODEL_VULKAN]);

        b.ty_void = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_VOID, &[b.ty_void]);
        b.ty_bool = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_BOOL, &[b.ty_bool]);
        b.ty_u32 = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_INT, &[b.ty_u32, 32, 0]);
        b.ty_i32 = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_INT, &[b.ty_i32, 32, 1]);
        b.ty_f32 = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_FLOAT, &[b.ty_f32, 32]);
        if use_coop_mat {
            let f16 = b.id();
            push_inst(&mut b.types_consts_globals, op::TYPE_FLOAT, &[f16, 16]);
            b.ty_f16 = Some(f16);
        }
        b.ty_vec2_f32 = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_VECTOR, &[b.ty_vec2_f32, b.ty_f32, 2]);
        b.ty_vec3_u32 = b.id();
        push_inst(&mut b.types_consts_globals, op::TYPE_VECTOR, &[b.ty_vec3_u32, b.ty_u32, 3]);
        b
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn cu32(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&v) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts_globals, op::CONSTANT, &[self.ty_u32, id, v]);
        self.u32_consts.insert(v, id);
        id
    }

    fn cf32(&mut self, v: f32) -> u32 {
        let bits = v.to_bits();
        if let Some(&id) = self.f32_consts.get(&bits) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts_globals, op::CONSTANT, &[self.ty_f32, id, bits]);
        self.f32_consts.insert(bits, id);
        id
    }

    fn cf16_zero(&mut self) -> u32 {
        if let Some(id) = self.f16_zero {
            return id;
        }
        let ty = self.ty_f16.expect("f16 type not initialized");
        let id = self.id();
        push_inst(&mut self.types_consts_globals, op::CONSTANT_NULL, &[ty, id]);
        self.f16_zero = Some(id);
        id
    }

    fn ptr_ty(&mut self, sc: u32, elem: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(sc, elem)) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts_globals, op::TYPE_POINTER, &[id, sc, elem]);
        self.ptr_types.insert((sc, elem), id);
        id
    }

    fn ty_coop_mat(&mut self, comp: u32, rows: u32, cols: u32, use_kind: u32) -> u32 {
        let scope_id = self.cu32(spv::SCOPE_SUBGROUP);
        let rows_id = self.cu32(rows);
        let cols_id = self.cu32(cols);
        let use_id = self.cu32(use_kind);
        let id = self.id();
        push_inst(
            &mut self.types_consts_globals,
            op::TYPE_COOP_MATRIX_KHR,
            &[id, comp, scope_id, rows_id, cols_id, use_id],
        );
        id
    }

    fn const_null(&mut self, ty: u32) -> u32 {
        let id = self.id();
        push_inst(&mut self.types_consts_globals, op::CONSTANT_NULL, &[ty, id]);
        id
    }

    fn add_storage_buf(&mut self, elem_ty: u32, stride: u32, binding: u32, readonly: bool) -> u32 {
        let rarr = self.id();
        push_inst(&mut self.types_consts_globals, op::TYPE_RUNTIME_ARRAY, &[rarr, elem_ty]);
        push_inst(&mut self.decorations, op::DECORATE, &[rarr, spv::DEC_ARRAY_STRIDE, stride]);
        let st = self.id();
        push_inst(&mut self.types_consts_globals, op::TYPE_STRUCT, &[st, rarr]);
        push_inst(&mut self.decorations, op::DECORATE, &[st, spv::DEC_BLOCK]);
        push_inst(&mut self.decorations, op::MEMBER_DECORATE, &[st, 0, spv::DEC_OFFSET, 0]);
        if readonly {
            push_inst(&mut self.decorations, op::MEMBER_DECORATE, &[st, 0, spv::DEC_NON_WRITABLE]);
        }
        let ptr = self.ptr_ty(spv::SC_STORAGE_BUFFER, st);
        let var = self.id();
        push_inst(&mut self.types_consts_globals, op::VARIABLE, &[ptr, var, spv::SC_STORAGE_BUFFER]);
        push_inst(&mut self.decorations, op::DECORATE, &[var, spv::DEC_DESCRIPTOR_SET, 0]);
        push_inst(&mut self.decorations, op::DECORATE, &[var, spv::DEC_BINDING, binding]);
        self.interface_ids.push(var);
        var
    }

    fn add_push_constants_u32(&mut self, count: u32) -> u32 {
        let members: Vec<u32> = std::iter::repeat_n(self.ty_u32, count as usize).collect();
        let st = self.id();
        let mut ops = vec![st];
        ops.extend_from_slice(&members);
        push_inst(&mut self.types_consts_globals, op::TYPE_STRUCT, &ops);
        push_inst(&mut self.decorations, op::DECORATE, &[st, spv::DEC_BLOCK]);
        for i in 0..count {
            push_inst(&mut self.decorations, op::MEMBER_DECORATE, &[st, i, spv::DEC_OFFSET, i * 4]);
        }
        let ptr = self.ptr_ty(spv::SC_PUSH_CONSTANT, st);
        let var = self.id();
        push_inst(&mut self.types_consts_globals, op::VARIABLE, &[ptr, var, spv::SC_PUSH_CONSTANT]);
        self.interface_ids.push(var);
        var
    }

    fn add_input_builtin(&mut self, ty: u32, builtin: u32) -> u32 {
        let ptr = self.ptr_ty(spv::SC_INPUT, ty);
        let var = self.id();
        push_inst(&mut self.types_consts_globals, op::VARIABLE, &[ptr, var, spv::SC_INPUT]);
        push_inst(&mut self.decorations, op::DECORATE, &[var, spv::DEC_BUILTIN, builtin]);
        self.interface_ids.push(var);
        var
    }

    fn add_workgroup_array(&mut self, elem_ty: u32, len: u32) -> u32 {
        let len_id = self.cu32(len);
        let arr_ty = self.id();
        push_inst(&mut self.types_consts_globals, op::TYPE_ARRAY, &[arr_ty, elem_ty, len_id]);
        let ptr = self.ptr_ty(spv::SC_WORKGROUP, arr_ty);
        let var = self.id();
        push_inst(&mut self.types_consts_globals, op::VARIABLE, &[ptr, var, spv::SC_WORKGROUP]);
        self.interface_ids.push(var);
        var
    }

    fn local_u32(&mut self) -> u32 {
        let ptr = self.ptr_ty(spv::SC_FUNCTION, self.ty_u32);
        let var = self.id();
        push_inst(&mut self.func_vars, op::VARIABLE, &[ptr, var, spv::SC_FUNCTION]);
        var
    }

    fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, op::LOAD, &[ty, r, ptr]);
        r
    }

    fn load_np(&mut self, ty: u32, ptr: u32) -> u32 {
        let r = self.id();
        push_inst(
            &mut self.func_body,
            op::LOAD,
            &[ty, r, ptr, spv::MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        r
    }

    fn store(&mut self, ptr: u32, val: u32) {
        push_inst(&mut self.func_body, op::STORE, &[ptr, val]);
    }

    fn store_np(&mut self, ptr: u32, val: u32) {
        push_inst(
            &mut self.func_body,
            op::STORE,
            &[ptr, val, spv::MEM_ACCESS_NON_PRIVATE_POINTER],
        );
    }

    fn access_chain(&mut self, ptr_ty: u32, base: u32, indices: &[u32]) -> u32 {
        let r = self.id();
        let mut ops = vec![ptr_ty, r, base];
        ops.extend_from_slice(indices);
        push_inst(&mut self.func_body, op::ACCESS_CHAIN, &ops);
        r
    }

    fn sb_ptr(&mut self, buf_var: u32, elem_ty: u32, idx: u32) -> u32 {
        let zero = self.cu32(0);
        let pty = self.ptr_ty(spv::SC_STORAGE_BUFFER, elem_ty);
        self.access_chain(pty, buf_var, &[zero, idx])
    }

    fn wg_ptr(&mut self, arr_var: u32, elem_ty: u32, idx: u32) -> u32 {
        let pty = self.ptr_ty(spv::SC_WORKGROUP, elem_ty);
        self.access_chain(pty, arr_var, &[idx])
    }

    fn pc_load(&mut self, pc_var: u32, field: u32) -> u32 {
        let f_id = self.cu32(field);
        let pty = self.ptr_ty(spv::SC_PUSH_CONSTANT, self.ty_u32);
        let p = self.access_chain(pty, pc_var, &[f_id]);
        self.load(self.ty_u32, p)
    }

    fn binop(&mut self, opcode: u32, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, opcode, &[ty, r, a, b]);
        r
    }

    fn iadd(&mut self, a: u32, b: u32) -> u32 { self.binop(op::IADD, self.ty_u32, a, b) }
    fn isub(&mut self, a: u32, b: u32) -> u32 { self.binop(op::ISUB, self.ty_u32, a, b) }
    fn imul(&mut self, a: u32, b: u32) -> u32 { self.binop(op::IMUL, self.ty_u32, a, b) }
    fn udiv(&mut self, a: u32, b: u32) -> u32 { self.binop(op::UDIV, self.ty_u32, a, b) }
    fn umod(&mut self, a: u32, b: u32) -> u32 { self.binop(op::UMOD, self.ty_u32, a, b) }
    fn shr(&mut self, a: u32, b: u32) -> u32 { self.binop(op::SHIFT_RIGHT_LOGICAL, self.ty_u32, a, b) }
    fn shl(&mut self, a: u32, b: u32) -> u32 { self.binop(op::SHIFT_LEFT_LOGICAL, self.ty_u32, a, b) }
    fn band(&mut self, a: u32, b: u32) -> u32 { self.binop(op::BITWISE_AND, self.ty_u32, a, b) }
    fn bor(&mut self, a: u32, b: u32) -> u32 { self.binop(op::BITWISE_OR, self.ty_u32, a, b) }
    fn ult(&mut self, a: u32, b: u32) -> u32 { self.binop(op::ULESS_THAN, self.ty_bool, a, b) }
    fn ugt(&mut self, a: u32, b: u32) -> u32 { self.binop(op::UGREATER_THAN, self.ty_bool, a, b) }
    fn land(&mut self, a: u32, b: u32) -> u32 { self.binop(op::LOGICAL_AND, self.ty_bool, a, b) }
    fn fadd(&mut self, a: u32, b: u32) -> u32 { self.binop(op::FADD, self.ty_f32, a, b) }
    fn fsub(&mut self, a: u32, b: u32) -> u32 { self.binop(op::FSUB, self.ty_f32, a, b) }
    fn fmul(&mut self, a: u32, b: u32) -> u32 { self.binop(op::FMUL, self.ty_f32, a, b) }

    fn select(&mut self, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, op::SELECT, &[ty, r, cond, t, f]);
        r
    }

    fn bitcast(&mut self, ty: u32, v: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, op::BITCAST, &[ty, r, v]);
        r
    }

    fn utof(&mut self, v: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, op::CONVERT_UTOF, &[self.ty_f32, r, v]);
        r
    }

    fn stof(&mut self, v: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, op::CONVERT_STOF, &[self.ty_f32, r, v]);
        r
    }

    fn f32_to_f16(&mut self, v: u32) -> u32 {
        let ty = self.ty_f16.expect("f16 type not initialized");
        let r = self.id();
        push_inst(&mut self.func_body, op::FCONVERT, &[ty, r, v]);
        r
    }

    fn extract(&mut self, ty: u32, composite: u32, index: u32) -> u32 {
        let r = self.id();
        push_inst(&mut self.func_body, op::COMPOSITE_EXTRACT, &[ty, r, composite, index]);
        r
    }

    fn wg_barrier(&mut self) {
        let scope = self.cu32(spv::SCOPE_WORKGROUP);
        let sem = self.cu32(spv::SEM_ACQUIRE_RELEASE_WG);
        push_inst(&mut self.func_body, op::CONTROL_BARRIER, &[scope, scope, sem]);
    }

    fn atomic_flag_set(&mut self, flag_var: u32) {
        let zero = self.cu32(0);
        let one = self.cu32(1);
        let qf = self.cu32(spv::SCOPE_QUEUE_FAMILY);
        let sem = self.cu32(spv::SEM_RELAXED);
        let ptr = self.sb_ptr(flag_var, self.ty_u32, zero);
        push_inst(&mut self.func_body, op::ATOMIC_STORE, &[ptr, qf, sem, one]);
    }

    fn label(&mut self, id: u32) {
        push_inst(&mut self.func_body, op::LABEL, &[id]);
        self.cur_label = id;
    }

    fn branch(&mut self, target: u32) {
        push_inst(&mut self.func_body, op::BRANCH, &[target]);
    }

    fn branch_cond(&mut self, cond: u32, t: u32, f: u32) {
        push_inst(&mut self.func_body, op::BRANCH_CONDITIONAL, &[cond, t, f]);
    }

    fn if_then(&mut self, cond: u32, body: impl FnOnce(&mut Self)) {
        let then_lbl = self.id();
        let merge_lbl = self.id();
        push_inst(&mut self.func_body, op::SELECTION_MERGE, &[merge_lbl, 0]);
        self.branch_cond(cond, then_lbl, merge_lbl);
        self.label(then_lbl);
        body(self);
        self.branch(merge_lbl);
        self.label(merge_lbl);
    }

    fn if_else(&mut self, cond: u32, then_fn: impl FnOnce(&mut Self), else_fn: impl FnOnce(&mut Self)) {
        let then_lbl = self.id();
        let else_lbl = self.id();
        let merge_lbl = self.id();
        push_inst(&mut self.func_body, op::SELECTION_MERGE, &[merge_lbl, 0]);
        self.branch_cond(cond, then_lbl, else_lbl);
        self.label(then_lbl);
        then_fn(self);
        self.branch(merge_lbl);
        self.label(else_lbl);
        else_fn(self);
        self.branch(merge_lbl);
        self.label(merge_lbl);
    }

    fn for_u32(&mut self, start: u32, limit: u32, step: u32, body: impl FnOnce(&mut Self, u32)) {
        let idx_var = self.local_u32();
        self.store(idx_var, start);
        let header = self.id();
        let body_lbl = self.id();
        let cont = self.id();
        let merge = self.id();
        self.branch(header);
        self.label(header);
        let cur = self.load(self.ty_u32, idx_var);
        let cond = self.ult(cur, limit);
        push_inst(&mut self.func_body, op::LOOP_MERGE, &[merge, cont, 0]);
        self.branch_cond(cond, body_lbl, merge);
        self.label(body_lbl);
        body(self, cur);
        self.branch(cont);
        self.label(cont);
        let next = self.iadd(cur, step);
        self.store(idx_var, next);
        self.branch(header);
        self.label(merge);
    }

    fn byte_at(&mut self, w_var: u32, byte_off: u32) -> u32 {
        let c2 = self.cu32(2);
        let c3 = self.cu32(3);
        let cff = self.cu32(0xFF);
        let widx = self.shr(byte_off, c2);
        let wp = self.sb_ptr(w_var, self.ty_u32, widx);
        let w = self.load_np(self.ty_u32, wp);
        let bo = self.band(byte_off, c3);
        let shift = self.shl(bo, c3);
        let shifted = self.shr(w, shift);
        self.band(shifted, cff)
    }

    /// Read 4 little-endian bytes starting at arbitrary byte offset `byte_off`.
    fn word_at(&mut self, w_var: u32, byte_off: u32) -> u32 {
        let c0 = self.cu32(0);
        let c1 = self.cu32(1);
        let c2 = self.cu32(2);
        let c3 = self.cu32(3);
        let c32 = self.cu32(32);
        let bo = self.band(byte_off, c3);
        let widx = self.shr(byte_off, c2);
        let wp0 = self.sb_ptr(w_var, self.ty_u32, widx);
        let w0 = self.load_np(self.ty_u32, wp0);
        let aligned = self.binop(op::IEQUAL, self.ty_bool, bo, c0);
        let out = self.local_u32();
        self.if_else(
            aligned,
            |b| b.store(out, w0),
            |b| {
                let shift = b.shl(bo, c3);
                let widx1 = b.iadd(widx, c1);
                let wp1 = b.sb_ptr(w_var, b.ty_u32, widx1);
                let w1 = b.load_np(b.ty_u32, wp1);
                let lo = b.shr(w0, shift);
                let rshift = b.isub(c32, shift);
                let hi = b.shl(w1, rshift);
                let combined = b.bor(lo, hi);
                b.store(out, combined);
            },
        );
        self.load(self.ty_u32, out)
    }

    fn i8_at(&mut self, w_var: u32, byte_off: u32) -> u32 {
        let c24 = self.cu32(24);
        let b = self.byte_at(w_var, byte_off);
        let s_u = self.shl(b, c24);
        let s_i = self.bitcast(self.ty_i32, s_u);
        self.binop(op::SHIFT_RIGHT_ARITHMETIC, self.ty_i32, s_i, c24)
    }

    fn u16_at(&mut self, w_var: u32, byte_off: u32) -> u32 {
        let c1 = self.cu32(1);
        let c8 = self.cu32(8);
        let lo = self.byte_at(w_var, byte_off);
        let b1 = self.iadd(byte_off, c1);
        let hi = self.byte_at(w_var, b1);
        let hi_s = self.shl(hi, c8);
        self.bor(lo, hi_s)
    }

    fn f16_at(&mut self, w_var: u32, byte_off: u32) -> u32 {
        let packed = self.u16_at(w_var, byte_off);
        let v2 = self.id();
        push_inst(
            &mut self.func_body,
            op::EXT_INST,
            &[self.ty_vec2_f32, v2, self.glsl_ext, spv::GLSL_UNPACK_HALF_2X16, packed],
        );
        self.extract(self.ty_f32, v2, 0)
    }

    fn bf16_at(&mut self, w_var: u32, byte_off: u32) -> u32 {
        let c16 = self.cu32(16);
        let packed = self.u16_at(w_var, byte_off);
        let bits = self.shl(packed, c16);
        self.bitcast(self.ty_f32, bits)
    }

    /// Branchlessly record FP16 overflow into thread-local `ov_var` (no atomic
    /// or branch inside the K-loop) and clamp out-of-range values to `0.0`.
    fn stage_f16(&mut self, ov_var: u32, v: u32) -> u32 {
        let mask = self.cu32(0x7FFF_FFFF);
        let max_bits = self.cu32(F16_MAX_BITS);
        let bits = self.bitcast(self.ty_u32, v);
        let abs_bits = self.band(bits, mask);
        let ov = self.ugt(abs_bits, max_bits);
        let c0 = self.cu32(0);
        let c1 = self.cu32(1);
        let ov_bit = self.select(self.ty_u32, ov, c1, c0);
        let prev = self.load(self.ty_u32, ov_var);
        let next = self.bor(prev, ov_bit);
        self.store(ov_var, next);
        let zero = self.cf32(0.0);
        let safe = self.select(self.ty_f32, ov, zero, v);
        self.f32_to_f16(safe)
    }

    fn k4_scale(&mut self, w_var: u32, sc: u32, is: u32) -> (u32, u32) {
        let c4 = self.cu32(4);
        let c6 = self.cu32(6);
        let c0f = self.cu32(0x0F);
        let c3f = self.cu32(63);
        let sm_x = self.local_u32();
        let sm_y = self.local_u32();
        let lt4 = self.ult(is, c4);
        self.if_else(
            lt4,
            |b| {
                let a0 = b.iadd(sc, is);
                let b0 = b.byte_at(w_var, a0);
                let x = b.band(b0, c3f);
                let a1 = b.iadd(a0, c4);
                let b1 = b.byte_at(w_var, a1);
                let y = b.band(b1, c3f);
                b.store(sm_x, x);
                b.store(sm_y, y);
            },
            |b| {
                let is_p4 = b.iadd(is, c4);
                let a_p4 = b.iadd(sc, is_p4);
                let bp4 = b.byte_at(w_var, a_p4);
                let is_m4 = b.isub(is, c4);
                let a_m4 = b.iadd(sc, is_m4);
                let bm4 = b.byte_at(w_var, a_m4);
                let a_is = b.iadd(sc, is);
                let bis = b.byte_at(w_var, a_is);
                let x_lo = b.band(bp4, c0f);
                let bm4_s = b.shr(bm4, c6);
                let x_hi = b.shl(bm4_s, c4);
                let y_lo = b.shr(bp4, c4);
                let bis_s = b.shr(bis, c6);
                let y_hi = b.shl(bis_s, c4);
                let xv = b.bor(x_lo, x_hi);
                let yv = b.bor(y_lo, y_hi);
                b.store(sm_x, xv);
                b.store(sm_y, yv);
            },
        );
        let x = self.load(self.ty_u32, sm_x);
        let y = self.load(self.ty_u32, sm_y);
        (x, y)
    }

    fn finish(mut self, entry_fn: u32, wg_xyz: [u32; 3], body_entry_label: u32) -> Vec<u32> {
        let mut ep = vec![spv::EXEC_MODEL_GL_COMPUTE, entry_fn];
        push_string(&mut ep, "main");
        ep.extend_from_slice(&self.interface_ids);
        push_inst(&mut self.entry_points, op::ENTRY_POINT, &ep);
        push_inst(
            &mut self.exec_modes,
            op::EXECUTION_MODE,
            &[entry_fn, spv::EXEC_MODE_LOCAL_SIZE, wg_xyz[0], wg_xyz[1], wg_xyz[2]],
        );

        let fn_ty = self.id();
        push_inst(&mut self.types_consts_globals, op::TYPE_FUNCTION, &[fn_ty, self.ty_void]);

        let mut words = Vec::with_capacity(512);
        words.push(SPIRV_MAGIC);
        words.push(SPIRV_VERSION_1_6);
        words.push(0); // generator
        words.push(self.next_id);
        words.push(0); // schema
        words.extend_from_slice(&self.caps);
        words.extend_from_slice(&self.exts);
        words.extend_from_slice(&self.ext_imports);
        words.extend_from_slice(&self.memory_model);
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts_globals);
        push_inst(&mut words, op::FUNCTION, &[self.ty_void, entry_fn, 0, fn_ty]);
        push_inst(&mut words, op::LABEL, &[body_entry_label]);
        words.extend_from_slice(&self.func_vars);
        words.extend_from_slice(&self.func_body);
        push_inst(&mut words, op::FUNCTION_END, &[]);
        words
    }
}

/// Emit one 16-weight half of a GGUF sub-block decode straight into shared
/// `Bs[bs_base .. bs_base + 16]` using 4-byte `word_at` loads (100% thread
/// utilization across `BN = 64` rows with `WG = 128`).
#[allow(clippy::too_many_arguments)]
fn emit_dequant_half_to_bs(
    b: &mut SpirvBuilder,
    fmt: WeightFmt,
    w_var: u32,
    bs_var: u32,
    ov_var: u32,
    p: u32,
    jj: u32,
    half: u32,
    bs_base: u32,
) {
    let f16_ty = b.ty_f16.unwrap();
    let c0 = b.cu32(0);
    let c1 = b.cu32(1);
    let c2 = b.cu32(2);
    let c3 = b.cu32(3);
    let c4 = b.cu32(4);
    let c8 = b.cu32(8);
    let c16 = b.cu32(16);
    let c24 = b.cu32(24);
    let c32 = b.cu32(32);
    let cff = b.cu32(0xFF);
    let c0f = b.cu32(0x0F);
    let half16 = b.shl(half, c4);

    match fmt {
        WeightFmt::Q8_0 => {
            let d = b.f16_at(w_var, p);
            let q0 = b.iadd(p, c2);
            let qh = b.iadd(q0, half16);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let addr = b.iadd(qh, woff);
                let word = b.word_at(w_var, addr);
                for byte in 0..4u32 {
                    let sh = b.cu32(24 - 8 * byte);
                    let s_u = b.shl(word, sh);
                    let s_i = b.bitcast(b.ty_i32, s_u);
                    let q_i = b.binop(op::SHIFT_RIGHT_ARITHMETIC, b.ty_i32, s_i, c24);
                    let qf = b.stof(q_i);
                    let wv = b.fmul(d, qf);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::Q4_0 => {
            let d = b.f16_at(w_var, p);
            let q0 = b.iadd(p, c2);
            let nshift = b.shl(half, c2);
            let c8_f = b.cf32(8.0);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let addr = b.iadd(q0, woff);
                let word = b.word_at(w_var, addr);
                let shifted = b.shr(word, nshift);
                for byte in 0..4u32 {
                    let bsh = b.cu32(8 * byte);
                    let bv = b.shr(shifted, bsh);
                    let q = b.band(bv, c0f);
                    let qf = b.utof(q);
                    let qs = b.fsub(qf, c8_f);
                    let wv = b.fmul(d, qs);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::Q4K => {
            let g = b.shr(jj, c1);
            let hf = b.band(jj, c1);
            let g2 = b.shl(g, c1);
            let is = b.iadd(g2, hf);
            let sc_addr = b.iadd(p, c4);
            let (sc, mn) = b.k4_scale(w_var, sc_addr, is);
            let d_base = b.f16_at(w_var, p);
            let dmin_addr = b.iadd(p, c2);
            let dmin_base = b.f16_at(w_var, dmin_addr);
            let scf = b.utof(sc);
            let mnf = b.utof(mn);
            let d1 = b.fmul(d_base, scf);
            let m1 = b.fmul(dmin_base, mnf);
            let g32 = b.imul(g, c32);
            let ql_off = b.iadd(c16, g32);
            let ql_base = b.iadd(p, ql_off);
            let ql = b.iadd(ql_base, half16);
            let nshift = b.shl(hf, c2);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let addr = b.iadd(ql, woff);
                let word = b.word_at(w_var, addr);
                let shifted = b.shr(word, nshift);
                for byte in 0..4u32 {
                    let bsh = b.cu32(8 * byte);
                    let bv = b.shr(shifted, bsh);
                    let q = b.band(bv, c0f);
                    let qf = b.utof(q);
                    let prod = b.fmul(d1, qf);
                    let wv = b.fsub(prod, m1);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::Q5K => {
            let c48 = b.cu32(48);
            let g = b.shr(jj, c1);
            let hf = b.band(jj, c1);
            let g2 = b.shl(g, c1);
            let is = b.iadd(g2, hf);
            let sc_addr = b.iadd(p, c4);
            let (sc, mn) = b.k4_scale(w_var, sc_addr, is);
            let d_base = b.f16_at(w_var, p);
            let dmin_addr = b.iadd(p, c2);
            let dmin_base = b.f16_at(w_var, dmin_addr);
            let scf = b.utof(sc);
            let mnf = b.utof(mn);
            let d1 = b.fmul(d_base, scf);
            let m1 = b.fmul(dmin_base, mnf);
            let qh_base = b.iadd(p, c16);
            let qh = b.iadd(qh_base, half16);
            let g32 = b.imul(g, c32);
            let ql_off = b.iadd(c48, g32);
            let ql_base = b.iadd(p, ql_off);
            let ql = b.iadd(ql_base, half16);
            let nshift = b.shl(hf, c2);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let ql_addr = b.iadd(ql, woff);
                let qh_addr = b.iadd(qh, woff);
                let ql_w = b.word_at(w_var, ql_addr);
                let qh_w = b.word_at(w_var, qh_addr);
                let ql_s = b.shr(ql_w, nshift);
                let qh_s = b.shr(qh_w, is);
                for byte in 0..4u32 {
                    let bsh = b.cu32(8 * byte);
                    let nib_v = b.shr(ql_s, bsh);
                    let nib = b.band(nib_v, c0f);
                    let hb_v = b.shr(qh_s, bsh);
                    let hb = b.band(hb_v, c1);
                    let hi = b.shl(hb, c4);
                    let q = b.bor(nib, hi);
                    let qf = b.utof(q);
                    let prod = b.fmul(d1, qf);
                    let wv = b.fsub(prod, m1);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::Q6K => {
            let c64 = b.cu32(64);
            let c128 = b.cu32(128);
            let c192 = b.cu32(192);
            let c208 = b.cu32(208);
            let c32_f = b.cf32(32.0);
            let hh = b.shr(jj, c2);
            let qq = b.band(jj, c3);
            let hh64 = b.imul(hh, c64);
            let qq_lo = b.band(qq, c1);
            let qq32 = b.imul(qq_lo, c32);
            let ql_off = b.iadd(hh64, qq32);
            let ql_base = b.iadd(p, ql_off);
            let ql = b.iadd(ql_base, half16);
            let hh32 = b.imul(hh, c32);
            let qh_off = b.iadd(c128, hh32);
            let qh_base = b.iadd(p, qh_off);
            let qh = b.iadd(qh_base, half16);
            let hh8 = b.imul(hh, c8);
            let qq2 = b.shl(qq, c1);
            let sc_in = b.iadd(hh8, qq2);
            let sc_off = b.iadd(c192, sc_in);
            let sc_base = b.iadd(p, sc_off);
            let sc_addr = b.iadd(sc_base, half);
            let d_addr = b.iadd(p, c208);
            let d = b.f16_at(w_var, d_addr);
            let s_i = b.i8_at(w_var, sc_addr);
            let s_f = b.stof(s_i);
            let dl = b.fmul(d, s_f);
            let qq_hi = b.shr(qq, c1);
            let ql_shift = b.shl(qq_hi, c2);
            let qh_shift = b.shl(qq, c1);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let ql_addr = b.iadd(ql, woff);
                let qh_addr = b.iadd(qh, woff);
                let ql_w = b.word_at(w_var, ql_addr);
                let qh_w = b.word_at(w_var, qh_addr);
                let ql_s = b.shr(ql_w, ql_shift);
                let qh_s = b.shr(qh_w, qh_shift);
                for byte in 0..4u32 {
                    let bsh = b.cu32(8 * byte);
                    let nib_v = b.shr(ql_s, bsh);
                    let nib = b.band(nib_v, c0f);
                    let hb_v = b.shr(qh_s, bsh);
                    let hb = b.band(hb_v, c3);
                    let hi = b.shl(hb, c4);
                    let q = b.bor(nib, hi);
                    let qf = b.utof(q);
                    let qs = b.fsub(qf, c32_f);
                    let wv = b.fmul(dl, qs);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::Q2K => {
            let c80 = b.cu32(80);
            let c82 = b.cu32(82);
            let hh = b.shr(jj, c2);
            let m = b.band(jj, c3);
            let hh8 = b.imul(hh, c8);
            let m2 = b.shl(m, c1);
            let sc_off = b.iadd(hh8, m2);
            let sc_base = b.iadd(p, sc_off);
            let sc_addr = b.iadd(sc_base, half);
            let hh32 = b.imul(hh, c32);
            let qs_off = b.iadd(c16, hh32);
            let qs_base = b.iadd(p, qs_off);
            let qs = b.iadd(qs_base, half16);
            let d_addr = b.iadd(p, c80);
            let d = b.f16_at(w_var, d_addr);
            let dm_addr = b.iadd(p, c82);
            let dmin = b.f16_at(w_var, dm_addr);
            let f0 = b.cf32(0.0);
            let neg_dmin = b.fsub(f0, dmin);
            let sb = b.byte_at(w_var, sc_addr);
            let s_lo = b.band(sb, c0f);
            let s_hi = b.shr(sb, c4);
            let s_lof = b.utof(s_lo);
            let s_hif = b.utof(s_hi);
            let a = b.fmul(d, s_lof);
            let off_v = b.fmul(neg_dmin, s_hif);
            let q_shift = b.shl(m, c1);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let qs_addr = b.iadd(qs, woff);
                let qb_w = b.word_at(w_var, qs_addr);
                let qb_s = b.shr(qb_w, q_shift);
                for byte in 0..4u32 {
                    let bsh = b.cu32(8 * byte);
                    let qv = b.shr(qb_s, bsh);
                    let q = b.band(qv, c3);
                    let qf = b.utof(q);
                    let prod = b.fmul(a, qf);
                    let wv = b.fadd(prod, off_v);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::Q3K => {
            let c6 = b.cu32(6);
            let c96 = b.cu32(96);
            let c100 = b.cu32(100);
            let c104 = b.cu32(104);
            let c108 = b.cu32(108);
            let km1 = b.cu32(0x0303_0303);
            let km2 = b.cu32(0x0F0F_0F0F);
            let c32_i = b.cu32(32);
            let c4_f = b.cf32(4.0);
            let aux0_p = b.iadd(p, c96);
            let aux1_p = b.iadd(p, c100);
            let aux2_p = b.iadd(p, c104);
            let aux0 = b.word_at(w_var, aux0_p);
            let aux1 = b.word_at(w_var, aux1_p);
            let aux2 = b.word_at(w_var, aux2_p);
            let aux0_lo = b.band(aux0, km2);
            let aux2_s0 = b.band(aux2, km1);
            let aux2_s0h = b.shl(aux2_s0, c4);
            let a0 = b.bor(aux0_lo, aux2_s0h);
            let aux1_lo = b.band(aux1, km2);
            let aux2_r2 = b.shr(aux2, c2);
            let aux2_s1 = b.band(aux2_r2, km1);
            let aux2_s1h = b.shl(aux2_s1, c4);
            let a1 = b.bor(aux1_lo, aux2_s1h);
            let aux0_r4 = b.shr(aux0, c4);
            let aux0_hi = b.band(aux0_r4, km2);
            let aux2_r4 = b.shr(aux2, c4);
            let aux2_s2 = b.band(aux2_r4, km1);
            let aux2_s2h = b.shl(aux2_s2, c4);
            let a2 = b.bor(aux0_hi, aux2_s2h);
            let aux1_r4 = b.shr(aux1, c4);
            let aux1_hi = b.band(aux1_r4, km2);
            let aux2_r6 = b.shr(aux2, c6);
            let aux2_s3 = b.band(aux2_r6, km1);
            let aux2_s3h = b.shl(aux2_s3, c4);
            let a3 = b.bor(aux1_hi, aux2_s3h);

            let hh = b.shr(jj, c2);
            let m = b.band(jj, c3);
            let hh8 = b.imul(hh, c8);
            let m2 = b.shl(m, c1);
            let is_base = b.iadd(hh8, m2);
            let is = b.iadd(is_base, half);
            let lt8 = b.ult(is, c8);
            let lt4 = b.ult(is, c4);
            let c12 = b.cu32(12);
            let lt12 = b.ult(is, c12);
            let w01 = b.select(b.ty_u32, lt4, a0, a1);
            let w23 = b.select(b.ty_u32, lt12, a2, a3);
            let scw = b.select(b.ty_u32, lt8, w01, w23);
            let sc_byte_idx = b.band(is, c3);
            let sc_sh = b.shl(sc_byte_idx, c3);
            let sc_shifted = b.shr(scw, sc_sh);
            let sc_u8 = b.band(sc_shifted, cff);
            let sc_s_u = b.shl(sc_u8, c24);
            let sc_s_i = b.bitcast(b.ty_i32, sc_s_u);
            let sc_i8 = b.binop(op::SHIFT_RIGHT_ARITHMETIC, b.ty_i32, sc_s_i, c24);
            let c32_si = b.bitcast(b.ty_i32, c32_i);
            let s_val = b.binop(op::ISUB, b.ty_i32, sc_i8, c32_si);
            let d_addr = b.iadd(p, c108);
            let d = b.f16_at(w_var, d_addr);
            let sf = b.stof(s_val);
            let dl = b.fmul(d, sf);

            let hh32 = b.imul(hh, c32);
            let qs_off = b.iadd(c32, hh32);
            let qs_base = b.iadd(p, qs_off);
            let qs = b.iadd(qs_base, half16);
            let hm = b.iadd(p, half16);
            let hh4 = b.shl(hh, c2);
            let hm_bit = b.iadd(hh4, m);
            let q_shift = b.shl(m, c1);
            let f0 = b.cf32(0.0);
            b.for_u32(c0, c4, c1, |b, w| {
                let woff = b.shl(w, c2);
                let qs_addr = b.iadd(qs, woff);
                let hm_addr = b.iadd(hm, woff);
                let qb_w = b.word_at(w_var, qs_addr);
                let hb_w = b.word_at(w_var, hm_addr);
                let qb_s = b.shr(qb_w, q_shift);
                let hb_s = b.shr(hb_w, hm_bit);
                for byte in 0..4u32 {
                    let bsh = b.cu32(8 * byte);
                    let qv = b.shr(qb_s, bsh);
                    let q = b.band(qv, c3);
                    let hv = b.shr(hb_s, bsh);
                    let hbit = b.band(hv, c1);
                    let is_zero = b.binop(op::IEQUAL, b.ty_bool, hbit, c0);
                    let qf = b.utof(q);
                    let bias = b.select(b.ty_f32, is_zero, c4_f, f0);
                    let qs_v = b.fsub(qf, bias);
                    let wv = b.fmul(dl, qs_v);
                    let h = b.stage_f16(ov_var, wv);
                    let bo = b.cu32(byte);
                    let off = b.iadd(woff, bo);
                    let dst = b.iadd(bs_base, off);
                    let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                    b.store_np(ptr, h);
                }
            });
        }
        WeightFmt::F16 | WeightFmt::BF16 => unreachable!("handled by flat half loader"),
    }
}

/// Core cooperative-matrix SPIR-V 1.6 module emitter shared by
/// [`build_coop_gemm_f16_f32`] and [`build_coop_qmm_f16_f32`].
///
/// Bindings: `0: X (f32[])`, `1: W (u32[])`, `2: C (f32[])`, `3: flag (u32[])`.
/// Push constants (`u32[9]`): `M, N, K, qt, qk, bsz, xoff, coff, w_byte_off`.
fn build_coop_kernel(cfg: CoopMatConfig, subgroup_size: u32, fmt: WeightFmt) -> Vec<u32> {
    let tl = tile_layout(cfg, subgroup_size);
    let mut b = SpirvBuilder::new(true);
    let f16_ty = b.ty_f16.unwrap();

    // Cooperative matrix types (Subgroup scope: F16 × F16 → F32).
    let coop_a_ty = b.ty_coop_mat(f16_ty, tl.tm, tl.tk, spv::COOP_USE_MATRIX_A);
    let coop_b_ty = b.ty_coop_mat(f16_ty, tl.tk, tl.tn, spv::COOP_USE_MATRIX_B);
    let coop_c_ty = b.ty_coop_mat(b.ty_f32, tl.tm, tl.tn, spv::COOP_USE_MATRIX_ACC);
    let null_c = b.const_null(coop_c_ty);

    // Storage buffers, push constants, built-ins, and workgroup shared tiles.
    let x_var = b.add_storage_buf(b.ty_f32, 4, 0, true);
    let w_var = b.add_storage_buf(b.ty_u32, 4, 1, true);
    let c_var = b.add_storage_buf(b.ty_f32, 4, 2, false);
    let flag_var = b.add_storage_buf(b.ty_u32, 4, 3, false);
    let pc_var = b.add_push_constants_u32(9);

    let wid_var = b.add_input_builtin(b.ty_vec3_u32, spv::BUILTIN_WORKGROUP_ID);
    let tid_var = b.add_input_builtin(b.ty_u32, spv::BUILTIN_LOCAL_INVOCATION_INDEX);
    let sg_id_var = b.add_input_builtin(b.ty_u32, spv::BUILTIN_SUBGROUP_ID);
    let num_sg_var = b.add_input_builtin(b.ty_u32, spv::BUILTIN_NUM_SUBGROUPS);

    let as_var = b.add_workgroup_array(f16_ty, tl.bm * tl.bk);
    let bs_var = b.add_workgroup_array(f16_ty, tl.bn * tl.bk);
    let cs_var = b.add_workgroup_array(b.ty_f32, (tl.sg_m * tl.sg_n) * (tl.tm * tl.tn));

    let entry_fn = b.id();
    let entry_lbl = b.id();
    b.cur_label = entry_lbl;

    // Load push constants.
    let m_dim = b.pc_load(pc_var, 0);
    let n_dim = b.pc_load(pc_var, 1);
    let k_dim = b.pc_load(pc_var, 2);
    let qk = b.pc_load(pc_var, 4);
    let bsz = b.pc_load(pc_var, 5);
    let xoff = b.pc_load(pc_var, 6);
    let coff = b.pc_load(pc_var, 7);
    let w_byte_off = b.pc_load(pc_var, 8);

    let tid = b.load(b.ty_u32, tid_var);
    let sg_id = b.load(b.ty_u32, sg_id_var);
    let num_sg_rt = b.load(b.ty_u32, num_sg_var);
    let wid = b.load(b.ty_vec3_u32, wid_var);
    let wid_x = b.extract(b.ty_u32, wid, 0);
    let wid_y = b.extract(b.ty_u32, wid, 1);

    let c_bm = b.cu32(tl.bm);
    let c_bn = b.cu32(tl.bn);
    let c_bk = b.cu32(tl.bk);
    let c_wg = b.cu32(tl.wg);
    let c_tn = b.cu32(tl.tn);
    let c_sg_m_tile = b.cu32(tl.reg_m * tl.tm);
    let c_sg_n_tile = b.cu32(tl.reg_n * tl.tn);
    let c_sg_n = b.cu32(tl.sg_n);
    let c_num_sg = b.cu32(tl.sg_m * tl.sg_n);
    let c_tile_elems = b.cu32(tl.tm * tl.tn);
    let c0 = b.cu32(0);
    let c1 = b.cu32(1);
    let c_f16_0 = b.cf16_zero();

    // Thread-local overflow flag accumulated branchlessly across the K-loop.
    let ov_var = b.local_u32();
    b.store(ov_var, c0);

    let m0 = b.imul(wid_y, c_bm);
    let n0 = b.imul(wid_x, c_bn);

    let layout_row = b.cu32(spv::COOP_LAYOUT_ROW_MAJOR);
    let layout_col = b.cu32(spv::COOP_LAYOUT_COL_MAJOR);

    let num_tiles = (tl.reg_m * tl.reg_n) as usize;

    // Uniform outer loop over subgroup tiles handles any runtime subgroup size.
    b.for_u32(c0, c_num_sg, num_sg_rt, |b, tile_base| {
        let tile_idx = b.iadd(tile_base, sg_id);
        let active_sg = b.ult(tile_idx, c_num_sg);
        let sg_row = b.udiv(tile_idx, c_sg_n);
        let sg_col = b.umod(tile_idx, c_sg_n);
        let sg_m_base = b.imul(sg_row, c_sg_m_tile);
        let sg_n_base = b.imul(sg_col, c_sg_n_tile);

        // K-tile loop with pure SSA OpPhi accumulators for all reg_m * reg_n tiles.
        let preheader = b.cur_label;
        let k_header = b.id();
        let k_body = b.id();
        let k_cont = b.id();
        let k_merge = b.id();

        b.branch(k_header);
        b.label(k_header);
        let k0 = b.id();
        let k_next_id = b.id();
        push_inst(&mut b.func_body, op::PHI, &[b.ty_u32, k0, c0, preheader, k_next_id, k_cont]);
        let mut acc_phis = Vec::with_capacity(num_tiles);
        let mut acc_phi_word_pos = Vec::with_capacity(num_tiles);
        for _ in 0..num_tiles {
            let phi_id = b.id();
            let pos = b.func_body.len() + 5;
            push_inst(&mut b.func_body, op::PHI, &[coop_c_ty, phi_id, null_c, preheader, 0, k_cont]);
            acc_phis.push(phi_id);
            acc_phi_word_pos.push(pos);
        }

        let k_cond = b.ult(k0, k_dim);
        push_inst(&mut b.func_body, op::LOOP_MERGE, &[k_merge, k_cont, 0]);
        b.branch_cond(k_cond, k_body, k_merge);

        b.label(k_body);
        // 1. Load A[m0..m0+BM, k0..k0+BK] (f32) -> As[BM, BK] (f16).
        let a_elems = b.cu32(tl.bm * tl.bk);
        b.for_u32(tid, a_elems, c_wg, |b, i| {
            let mm = b.udiv(i, c_bk);
            let kk = b.umod(i, c_bk);
            let gm = b.iadd(m0, mm);
            let gk = b.iadd(k0, kk);
            let in_m = b.ult(gm, m_dim);
            let in_k = b.ult(gk, k_dim);
            let in_b = b.land(in_m, in_k);
            let as_ptr = b.wg_ptr(as_var, f16_ty, i);
            b.if_else(
                in_b,
                |b| {
                    let gm_k = b.imul(gm, k_dim);
                    let x_rel = b.iadd(gm_k, gk);
                    let x_idx = b.iadd(xoff, x_rel);
                    let xp = b.sb_ptr(x_var, b.ty_f32, x_idx);
                    let xv = b.load_np(b.ty_f32, xp);
                    let h = b.stage_f16(ov_var, xv);
                    b.store_np(as_ptr, h);
                },
                |b| {
                    b.store_np(as_ptr, c_f16_0);
                },
            );
        });

        // 2. Load/dequantize B[n0..n0+BN, k0..k0+BK] -> Bs[BN, BK] (f16).
        match fmt {
            WeightFmt::F16 | WeightFmt::BF16 => {
                let b_elems = b.cu32(tl.bn * tl.bk);
                b.for_u32(tid, b_elems, c_wg, |b, i| {
                    let nn = b.udiv(i, c_bk);
                    let kk = b.umod(i, c_bk);
                    let gn = b.iadd(n0, nn);
                    let gk = b.iadd(k0, kk);
                    let in_n = b.ult(gn, n_dim);
                    let in_k = b.ult(gk, k_dim);
                    let in_b = b.land(in_n, in_k);
                    let bs_ptr = b.wg_ptr(bs_var, f16_ty, i);
                    b.if_else(
                        in_b,
                        |b| {
                            let gn_k = b.imul(gn, k_dim);
                            let elem = b.iadd(gn_k, gk);
                            let byte_rel = b.shl(elem, c1);
                            let addr = b.iadd(w_byte_off, byte_rel);
                            let wv = if fmt == WeightFmt::BF16 {
                                b.bf16_at(w_var, addr)
                            } else {
                                b.f16_at(w_var, addr)
                            };
                            let h = b.stage_f16(ov_var, wv);
                            b.store_np(bs_ptr, h);
                        },
                        |b| {
                            b.store_np(bs_ptr, c_f16_0);
                        },
                    );
                });
            }
            qfmt => {
                let c16 = b.cu32(16);
                let spb = b.udiv(qk, c_bk);
                let bpr = b.udiv(k_dim, qk);
                let s = b.udiv(k0, c_bk);
                let blk = b.udiv(s, spb);
                let blk_spb = b.imul(blk, spb);
                let jj = b.isub(s, blk_spb);
                // 2 halves per row (16 weights per half) -> 128 threads cover BN=64 rows at 100% utilization.
                let total_halves = b.cu32(tl.bn * 2);
                b.for_u32(tid, total_halves, c_wg, |b, hid| {
                    let nn = b.shr(hid, c1);
                    let half = b.band(hid, c1);
                    let gn = b.iadd(n0, nn);
                    let in_n = b.ult(gn, n_dim);
                    let nn_bk = b.imul(nn, c_bk);
                    let h16 = b.imul(half, c16);
                    let bs_base = b.iadd(nn_bk, h16);
                    b.if_else(
                        in_n,
                        |b| {
                            let gn_bpr = b.imul(gn, bpr);
                            let b_idx = b.iadd(gn_bpr, blk);
                            let b_off = b.imul(b_idx, bsz);
                            let p = b.iadd(w_byte_off, b_off);
                            emit_dequant_half_to_bs(b, qfmt, w_var, bs_var, ov_var, p, jj, half, bs_base);
                        },
                        |b| {
                            b.for_u32(c0, c16, c1, |b, kk| {
                                let dst = b.iadd(bs_base, kk);
                                let ptr = b.wg_ptr(bs_var, f16_ty, dst);
                                b.store_np(ptr, c_f16_0);
                            });
                        },
                    );
                });
            }
        }

        b.wg_barrier();

        // 3. Register-blocked cooperative matrix multiply-accumulate over BK / tk steps.
        let if_pre = b.cur_label;
        let then_lbl = b.id();
        let merge_lbl = b.id();
        push_inst(&mut b.func_body, op::SELECTION_MERGE, &[merge_lbl, 0]);
        b.branch_cond(active_sg, then_lbl, merge_lbl);
        b.label(then_lbl);
        let mut cur_accs = acc_phis.clone();
        let k_steps = tl.bk / tl.tk;
        for step in 0..k_steps {
            let ks = b.cu32(step * tl.tk);
            let mut a_mats = Vec::with_capacity(tl.reg_m as usize);
            for rm in 0..tl.reg_m {
                let rm_off = b.cu32(rm * tl.tm);
                let a_row_m = b.iadd(sg_m_base, rm_off);
                let a_row_base = b.imul(a_row_m, c_bk);
                let a_off = b.iadd(a_row_base, ks);
                let a_ptr = b.wg_ptr(as_var, f16_ty, a_off);
                let a_mat = b.id();
                push_inst(
                    &mut b.func_body,
                    op::COOP_MATRIX_LOAD_KHR,
                    &[
                        coop_a_ty,
                        a_mat,
                        a_ptr,
                        layout_row,
                        c_bk,
                        spv::MEM_ACCESS_NON_PRIVATE_POINTER,
                    ],
                );
                a_mats.push(a_mat);
            }
            let mut b_mats = Vec::with_capacity(tl.reg_n as usize);
            for rn in 0..tl.reg_n {
                let rn_off = b.cu32(rn * tl.tn);
                let b_col_n = b.iadd(sg_n_base, rn_off);
                let b_row_base = b.imul(b_col_n, c_bk);
                let b_off = b.iadd(b_row_base, ks);
                let b_ptr = b.wg_ptr(bs_var, f16_ty, b_off);
                let b_mat = b.id();
                push_inst(
                    &mut b.func_body,
                    op::COOP_MATRIX_LOAD_KHR,
                    &[
                        coop_b_ty,
                        b_mat,
                        b_ptr,
                        layout_col,
                        c_bk,
                        spv::MEM_ACCESS_NON_PRIVATE_POINTER,
                    ],
                );
                b_mats.push(b_mat);
            }
            for rm in 0..tl.reg_m as usize {
                for rn in 0..tl.reg_n as usize {
                    let idx = rm * (tl.reg_n as usize) + rn;
                    let next_acc = b.id();
                    push_inst(
                        &mut b.func_body,
                        op::COOP_MATRIX_MUL_ADD_KHR,
                        &[coop_c_ty, next_acc, a_mats[rm], b_mats[rn], cur_accs[idx]],
                    );
                    cur_accs[idx] = next_acc;
                }
            }
        }
        let then_exit = b.cur_label;
        b.branch(merge_lbl);
        b.label(merge_lbl);
        let mut acc_nexts = Vec::with_capacity(num_tiles);
        for idx in 0..num_tiles {
            let acc_next = b.id();
            push_inst(
                &mut b.func_body,
                op::PHI,
                &[coop_c_ty, acc_next, cur_accs[idx], then_exit, acc_phis[idx], if_pre],
            );
            acc_nexts.push(acc_next);
        }

        b.wg_barrier();
        b.branch(k_cont);

        b.label(k_cont);
        push_inst(&mut b.func_body, op::IADD, &[b.ty_u32, k_next_id, k0, c_bk]);
        for idx in 0..num_tiles {
            b.func_body[acc_phi_word_pos[idx]] = acc_nexts[idx];
        }
        b.branch(k_header);

        b.label(k_merge);
        // 4. Stage each register-blocked tile through per-subgroup Cs slots and store to C.
        let rem_sg = b.isub(c_num_sg, tile_base);
        let lt_rem = b.ult(num_sg_rt, rem_sg);
        let active_sgs = b.select(b.ty_u32, lt_rem, num_sg_rt, rem_sg);
        let cs_active_elems = b.imul(active_sgs, c_tile_elems);
        for idx in 0..num_tiles {
            let rm = (idx / tl.reg_n as usize) as u32;
            let rn = (idx % tl.reg_n as usize) as u32;
            let c_rm_off = b.cu32(rm * tl.tm);
            let c_rn_off = b.cu32(rn * tl.tn);
            b.if_then(active_sg, |b| {
                let cs_base = b.imul(sg_id, c_tile_elems);
                let cs_tile_ptr = b.wg_ptr(cs_var, b.ty_f32, cs_base);
                push_inst(
                    &mut b.func_body,
                    op::COOP_MATRIX_STORE_KHR,
                    &[
                        cs_tile_ptr,
                        acc_phis[idx],
                        layout_row,
                        c_tn,
                        spv::MEM_ACCESS_NON_PRIVATE_POINTER,
                    ],
                );
            });
            b.wg_barrier();
            b.for_u32(tid, cs_active_elems, c_wg, |b, flat| {
                let t_sg = b.udiv(flat, c_tile_elems);
                let rem = b.umod(flat, c_tile_elems);
                let lr = b.udiv(rem, c_tn);
                let lc = b.umod(rem, c_tn);
                let t_idx = b.iadd(tile_base, t_sg);
                let t_row = b.udiv(t_idx, c_sg_n);
                let t_col = b.umod(t_idx, c_sg_n);
                let t_m0 = b.imul(t_row, c_sg_m_tile);
                let t_n0 = b.imul(t_col, c_sg_n_tile);
                let gm_t = b.iadd(m0, t_m0);
                let gm_r = b.iadd(gm_t, c_rm_off);
                let gm = b.iadd(gm_r, lr);
                let gn_t = b.iadd(n0, t_n0);
                let gn_r = b.iadd(gn_t, c_rn_off);
                let gn = b.iadd(gn_r, lc);
                let in_m = b.ult(gm, m_dim);
                let in_n = b.ult(gn, n_dim);
                let in_b = b.land(in_m, in_n);
                b.if_then(in_b, |b| {
                    let sp = b.wg_ptr(cs_var, b.ty_f32, flat);
                    let val = b.load_np(b.ty_f32, sp);
                    let gm_n = b.imul(gm, n_dim);
                    let c_rel = b.iadd(gm_n, gn);
                    let dst_idx = b.iadd(coff, c_rel);
                    let dp = b.sb_ptr(c_var, b.ty_f32, dst_idx);
                    b.store_np(dp, val);
                });
            });
            if idx + 1 < num_tiles {
                b.wg_barrier();
            }
        }
    });

    // Emit the overflow atomic store at most once per invocation after the K-loop.
    let ov_final = b.load(b.ty_u32, ov_var);
    let has_ov = b.ugt(ov_final, c0);
    b.if_then(has_ov, |b| b.atomic_flag_set(flag_var));

    push_inst(&mut b.func_body, op::RETURN, &[]);
    b.finish(entry_fn, [tl.wg, 1, 1], entry_lbl)
}

/// Emit the pure-Rust SPIR-V 1.6 `k_coop_gemm_f16_f32` kernel:
/// `C[M, N] = X[M, K] (f32) × W[N, K]^T (f16) → C[M, N] (f32)`.
pub fn build_coop_gemm_f16_f32(cfg: CoopMatConfig, subgroup_size: u32) -> Vec<u32> {
    build_coop_kernel(cfg, subgroup_size, WeightFmt::F16)
}

/// Emit the pure-Rust SPIR-V 1.6 `k_coop_qmm_f16_f32` kernel for supported
/// quantized/half formats (`Q4_0`, `Q4K`, `Q5K`, `Q6K`, `Q8_0`, `Q2K`, `Q3K`, `BF16`).
/// Returns `None` for any other `GgmlDType`.
pub fn build_coop_qmm_f16_f32(
    cfg: CoopMatConfig,
    subgroup_size: u32,
    dtype: GgmlDType,
) -> Option<Vec<u32>> {
    let fmt = match dtype {
        GgmlDType::Q4_0 => WeightFmt::Q4_0,
        GgmlDType::Q4K => WeightFmt::Q4K,
        GgmlDType::Q5K => WeightFmt::Q5K,
        GgmlDType::Q6K => WeightFmt::Q6K,
        GgmlDType::Q8_0 => WeightFmt::Q8_0,
        GgmlDType::Q2K => WeightFmt::Q2K,
        GgmlDType::Q3K => WeightFmt::Q3K,
        GgmlDType::BF16 => WeightFmt::BF16,
        _ => return None,
    };
    Some(build_coop_kernel(cfg, subgroup_size, fmt))
}

/// Emit a zero-sync conditional F32 fallback kernel for `F16` / `BF16`
/// cooperative-matrix dispatches when `flag[0] != 0` (FP16 overflow or
/// non-finite input/weight).
///
/// Bindings: `0: X (f32[])`, `1: W (u32[])`, `2: C (f32[])`, `3: flag (u32[])`.
/// Push constants (`u32[9]`): `M, N, K, qt, qk, bsz, xoff, coff, w_byte_off`.
/// Dispatch grid: `[n.div_ceil(16), m.div_ceil(16), 1]`, local size `(16, 16, 1)`.
pub fn build_hgemm_f32_cond(bf16: bool) -> Vec<u32> {
    let mut b = SpirvBuilder::new(false);
    let x_var = b.add_storage_buf(b.ty_f32, 4, 0, true);
    let w_var = b.add_storage_buf(b.ty_u32, 4, 1, true);
    let c_var = b.add_storage_buf(b.ty_f32, 4, 2, false);
    let flag_var = b.add_storage_buf(b.ty_u32, 4, 3, true);
    let pc_var = b.add_push_constants_u32(9);

    let lid_var = b.add_input_builtin(b.ty_vec3_u32, spv::BUILTIN_LOCAL_INVOCATION_ID);
    let wid_var = b.add_input_builtin(b.ty_vec3_u32, spv::BUILTIN_WORKGROUP_ID);

    let entry_fn = b.id();
    let entry_lbl = b.id();
    b.cur_label = entry_lbl;

    let c0 = b.cu32(0);
    let c1 = b.cu32(1);
    let c16 = b.cu32(16);
    let fp = b.sb_ptr(flag_var, b.ty_u32, c0);
    let fv = b.load_np(b.ty_u32, fp);
    let triggered = b.ugt(fv, c0);
    b.if_then(triggered, |b| {
        let m_dim = b.pc_load(pc_var, 0);
        let n_dim = b.pc_load(pc_var, 1);
        let k_dim = b.pc_load(pc_var, 2);
        let xoff = b.pc_load(pc_var, 6);
        let coff = b.pc_load(pc_var, 7);
        let w_byte_off = b.pc_load(pc_var, 8);

        let lid = b.load(b.ty_vec3_u32, lid_var);
        let wid = b.load(b.ty_vec3_u32, wid_var);
        let wid_y = b.extract(b.ty_u32, wid, 1);
        let lid_y = b.extract(b.ty_u32, lid, 1);
        let gm_base = b.imul(wid_y, c16);
        let gm = b.iadd(gm_base, lid_y);
        let wid_x = b.extract(b.ty_u32, wid, 0);
        let lid_x = b.extract(b.ty_u32, lid, 0);
        let gn_base = b.imul(wid_x, c16);
        let gn = b.iadd(gn_base, lid_x);
        let in_m = b.ult(gm, m_dim);
        let in_n = b.ult(gn, n_dim);
        let in_b = b.land(in_m, in_n);
        b.if_then(in_b, |b| {
            let gm_k = b.imul(gm, k_dim);
            let x_row = b.iadd(xoff, gm_k);
            let w_row = b.imul(gn, k_dim);
            let acc_ptr = b.ptr_ty(spv::SC_FUNCTION, b.ty_f32);
            let acc_var = b.id();
            push_inst(&mut b.func_vars, op::VARIABLE, &[acc_ptr, acc_var, spv::SC_FUNCTION]);
            let f0 = b.cf32(0.0);
            b.store(acc_var, f0);
            b.for_u32(c0, k_dim, c1, |b, kk| {
                let x_idx = b.iadd(x_row, kk);
                let xp = b.sb_ptr(x_var, b.ty_f32, x_idx);
                let xv = b.load_np(b.ty_f32, xp);
                let w_idx = b.iadd(w_row, kk);
                let w_off = b.shl(w_idx, c1);
                let addr = b.iadd(w_byte_off, w_off);
                let wv = if bf16 {
                    b.bf16_at(w_var, addr)
                } else {
                    b.f16_at(w_var, addr)
                };
                let cur = b.load(b.ty_f32, acc_var);
                let prod = b.fmul(xv, wv);
                let next = b.fadd(cur, prod);
                b.store(acc_var, next);
            });
            let sum = b.load(b.ty_f32, acc_var);
            let gm_n = b.imul(gm, n_dim);
            let c_rel = b.iadd(gm_n, gn);
            let dst = b.iadd(coff, c_rel);
            let dp = b.sb_ptr(c_var, b.ty_f32, dst);
            b.store_np(dp, sum);
        });
    });

    push_inst(&mut b.func_body, op::RETURN, &[]);
    b.finish(entry_fn, [16, 16, 1], entry_lbl)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atomic_store_scopes(words: &[u32]) -> Vec<u32> {
        let mut consts = HashMap::new();
        let mut scopes = Vec::new();
        let mut cursor = 5;
        while cursor < words.len() {
            let count = (words[cursor] >> 16) as usize;
            let op_code = words[cursor] & 0xffff;
            if op_code == op::CONSTANT && count == 4 {
                consts.insert(words[cursor + 2], words[cursor + 3]);
            } else if op_code == op::ATOMIC_STORE && count == 5 {
                let scope_id = words[cursor + 2];
                if let Some(&val) = consts.get(&scope_id) {
                    scopes.push(val);
                }
            }
            cursor += count.max(1);
        }
        scopes
    }

    #[test]
    fn coop_mat_overflow_atomic_uses_queue_family_scope() {
        let cfg = CoopMatConfig {
            m_tile: 8,
            n_tile: 8,
            k_tile: 8,
        };
        let gemm = build_coop_gemm_f16_f32(cfg, 32);
        let gemm_scopes = atomic_store_scopes(&gemm);
        assert!(
            !gemm_scopes.is_empty(),
            "build_coop_gemm_f16_f32 must emit OpAtomicStore"
        );
        assert!(
            gemm_scopes.iter().all(|&s| s == spv::SCOPE_QUEUE_FAMILY),
            "expected QueueFamily scope ({}), got {gemm_scopes:?}",
            spv::SCOPE_QUEUE_FAMILY
        );

        let qmm = build_coop_qmm_f16_f32(cfg, 32, GgmlDType::Q4K)
            .expect("Q4K cooperative matrix shader must build");
        let qmm_scopes = atomic_store_scopes(&qmm);
        assert!(
            !qmm_scopes.is_empty(),
            "build_coop_qmm_f16_f32 must emit OpAtomicStore"
        );
        assert!(
            qmm_scopes.iter().all(|&s| s == spv::SCOPE_QUEUE_FAMILY),
            "expected QueueFamily scope ({}), got {qmm_scopes:?}",
            spv::SCOPE_QUEUE_FAMILY
        );
    }

    #[test]
    fn tile_layout_targets_64x64x32_within_16kib() {
        let nvidia = tile_layout(CoopMatConfig { m_tile: 16, n_tile: 16, k_tile: 16 }, 32);
        assert_eq!((nvidia.bm, nvidia.bn, nvidia.bk, nvidia.wg), (64, 64, 32, 128));
        assert!((nvidia.bm * nvidia.bk + nvidia.bn * nvidia.bk) * 2
            + (nvidia.sg_m * nvidia.sg_n) * (nvidia.tm * nvidia.tn) * 4 <= MIN_SHARED_BYTES);

        let intel_b50 = tile_layout(CoopMatConfig { m_tile: 8, n_tile: 16, k_tile: 16 }, 32);
        assert_eq!((intel_b50.bm, intel_b50.bn, intel_b50.bk, intel_b50.wg), (64, 64, 32, 128));
        assert!((intel_b50.bm * intel_b50.bk + intel_b50.bn * intel_b50.bk) * 2
            + (intel_b50.sg_m * intel_b50.sg_n) * (intel_b50.tm * intel_b50.tn) * 4 <= MIN_SHARED_BYTES);

        let llvmpipe = tile_layout(CoopMatConfig { m_tile: 8, n_tile: 8, k_tile: 8 }, 8);
        assert_eq!((llvmpipe.bm, llvmpipe.bn, llvmpipe.bk, llvmpipe.wg), (32, 64, 32, 32));
        assert!((llvmpipe.bm * llvmpipe.bk + llvmpipe.bn * llvmpipe.bk) * 2
            + (llvmpipe.sg_m * llvmpipe.sg_n) * (llvmpipe.tm * llvmpipe.tn) * 4 <= MIN_SHARED_BYTES);

        let cfg = CoopMatConfig { m_tile: 16, n_tile: 16, k_tile: 16 };
        for dtype in [GgmlDType::Q4_0, GgmlDType::Q5K, GgmlDType::Q3K] {
            let words = build_coop_qmm_f16_f32(cfg, 32, dtype)
                .expect("new quantized coop_mat shader must build");
            assert_eq!(words[0], SPIRV_MAGIC);
            assert!(words.len() > 20);
        }
    }
}
