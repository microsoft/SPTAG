pub mod distance;
pub mod instruction;
pub mod rabitq_simd;
pub mod simd_utils;

pub use distance::{
    compute_cosine_distance, compute_distance, compute_distance_bytes, compute_l2_distance,
    convert_cosine_similarity_to_distance, convert_distance_back_to_cosine_similarity,
    select_distance_fn, DistanceFn,
};
pub use instruction::{cpu_features, CpuFeatures, InstructionSet, SimdLevel};
pub use rabitq_simd::{
    fht_inplace, fht_kac_rotate, flip_sign, full_est_dist, ip_bin_bin, ip_bin_f32, ip_fx_u1,
    ip_fx_u2, ip_fx_u3, ip_fx_u4, ip_fx_u5, ip_fx_u6, ip_fx_u7, ip_fx_u8, kacs_walk, mask_ip_x0_q,
    new_transpose_bin, new_transpose_bin_512, pack_binary_u64, packing_rabitqplus_code,
    popcount_bin, rabitq_compact_code_bytes, rabitq_padded_dim, rotate_vec, rotate_vec_transpose,
    select_excode_ip_fn, unpack_binary_u64, unpacking_rabitqplus_code, warmup_ip_x0_q_512,
    ExcodeIpFn,
};
pub use simd_utils::{
    batch_normalize, batch_normalize_bytes, compute_mean, compute_mean_typed, compute_sum,
    compute_sum_and_mean, normalize_slice, select_sum_fn, SumFn,
};
