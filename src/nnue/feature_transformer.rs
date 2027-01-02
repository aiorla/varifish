//! The feature transformer: the first layer, whose sums for the active
//! features the accumulators keep up to date, and its conversion of them
//! into the input of the layer stacks.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/nnue_feature_transformer.h`: Stockfish, a UCI chess playing engine
//! derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

#![allow(unused_unsafe)]

#[cfg(use_neon)]
use std::arch::aarch64::*;
#[cfg(use_simd128)]
use std::arch::wasm32::*;
use std::mem::MaybeUninit;

use super::accumulator::{AccumulatorCaches, AccumulatorStack, MoveRecord};
use super::architecture::{L1, PairFeatureSet, PsqFeatureSet, ThreatFeatureSet};
use super::common::{
    Aligned, FT_MAX_VAL, Reader, RowLists, WEIGHT_OFFSET, write_i16s, write_weights,
};
use super::features::{full_threats, pp_3wide};
use super::nnz_helper::NnzInfo;
#[cfg(vector)]
use super::simd::*;
use crate::position::Position;

/// Number of output dimensions for one side
const HALF_DIMENSIONS: usize = L1;

pub const THREAT_INPUT_DIMENSIONS: usize = ThreatFeatureSet::DIMENSIONS as usize;
pub const PAIR_INPUT_DIMENSIONS: usize = PairFeatureSet::DIMENSIONS as usize;
pub const PSQ_DIMENSIONS: usize = PsqFeatureSet::DIMENSIONS;
pub const PSQ_BLOCK_DIMENSIONS: usize = PsqFeatureSet::BLOCK_DIMENSIONS;
pub const THREAT_AND_PP_DIMENSIONS: usize = THREAT_INPUT_DIMENSIONS + PAIR_INPUT_DIMENSIONS;
pub const INPUT_DIMENSIONS: usize = PSQ_DIMENSIONS + THREAT_AND_PP_DIMENSIONS;
pub const OUTPUT_DIMENSIONS: usize = HALF_DIMENSIONS;

/// Features of the file that no position has: those of the threats between
/// two pieces of the same type that another feature stands for, and those of
/// pawns on files that are not adjacent.
const UNUSED_FEATURES: usize = 9_520;

/// Rows of the weights of threats and pawn pairs in memory: those that
/// FullThreats and PP_3Wide number, then the unused features', which only
/// the file needs.
pub const THREAT_AND_PP_ROWS: usize =
    THREAT_INPUT_DIMENSIONS + PairFeatureSet::ROW_COUNT as usize + UNUSED_FEATURES;

/// The order by which the eight 8-value blocks of 64 values are permuted, so
/// that packus on adjacent vectors of 16-bit integers loaded from them gives
/// the values in their order.
pub(super) const PACKUS_EPI16_ORDER: [usize; 8] = if cfg!(use_avx512) {
    // _mm512_packus_epi16 after permutation:
    // |   0   |   2   |   4   |   6   | // Vector 0
    // |   1   |   3   |   5   |   7   | // Vector 1
    // | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | // Packed Result
    [0, 2, 4, 6, 1, 3, 5, 7]
} else if cfg!(use_avx2) {
    // _mm256_packus_epi16 after permutation:
    // |   0   |   2   |  |   4   |   6   | // Vector 0, 2
    // |   1   |   3   |  |   5   |   7   | // Vector 1, 3
    // | 0 | 1 | 2 | 3 |  | 4 | 5 | 6 | 7 | // Packed Result
    [0, 2, 1, 3, 4, 6, 5, 7]
} else {
    [0, 1, 2, 3, 4, 5, 6, 7]
};

/// Returns the inverse of a permutation
const fn invert_permutation<const N: usize>(order: &[usize; N]) -> [usize; N] {
    let mut inverse = [0; N];
    let mut i = 0;
    while i < N {
        inverse[order[i]] = i;
        i += 1;
    }
    inverse
}

pub(super) const INVERSE_PACKUS_EPI16_ORDER: [usize; 8] = invert_permutation(&PACKUS_EPI16_ORDER);

/// Divides `data` into chunks of N blocks of 8 values, and permutes the
/// blocks of each by `order`.
pub(super) fn permute<T: Copy, const N: usize>(data: &mut [T], order: &[usize; N]) {
    const BLOCK_SIZE: usize = 8;
    let (blocks, rest) = data.as_chunks_mut::<BLOCK_SIZE>();
    assert!(rest.is_empty());
    let (chunks, rest) = blocks.as_chunks_mut::<N>();
    assert!(rest.is_empty());

    for chunk in chunks {
        let buffer = *chunk;
        for (block, &o) in chunk.iter_mut().zip(order) {
            *block = buffer[o];
        }
    }
}

// Paired widening unpacks the file's i8 rows into exactly the order
// needed by packus. All other targets have an identity packing order.
// Only i16 biases need reordering when loading or writing a network.

/// Rows of weights in blocks of four, each on a page of its own, for
/// `RowLists::turn`.
#[repr(C, align(4096))]
struct ThreatAndPpWeights([[i8; HALF_DIMENSIONS]; THREAT_AND_PP_ROWS]);

const _: () = assert!(align_of::<ThreatAndPpWeights>() == 4 * RowLists::ROW_SIZE);

/// Input feature converter. The weights are stored with WEIGHT_OFFSET.
pub struct FeatureTransformer {
    pub biases: Aligned<[i16; HALF_DIMENSIONS]>,
    weights: Aligned<[i8; HALF_DIMENSIONS * PSQ_DIMENSIONS]>,

    /// Threats and pawn-pair features are concatenated into one array to
    /// allow for a single number to address the row of either.
    threat_and_pp_weights: ThreatAndPpWeights,
}

const _: () = assert!(PairFeatureSet::INDEX_BASE == ThreatFeatureSet::DIMENSIONS);

/// Where the rows of the file's threats and pawn pairs lie in memory. Some
/// lie there twice.
struct FeatureRows {
    /// The feature of each row
    features: Vec<u16>,
    /// The first row of each feature
    rows: Vec<usize>,
}

impl FeatureRows {
    fn new() -> FeatureRows {
        let mut features = full_threats::features_of_rows();
        features.extend(pp_3wide::features_of_rows());

        let mut used = vec![false; THREAT_AND_PP_DIMENSIONS];
        for &feature in &features {
            used[usize::from(feature)] = true;
        }
        let unused = (0..THREAT_AND_PP_DIMENSIONS).filter(|&feature| !used[feature]);
        features.extend(unused.map(|feature| feature as u16));
        assert_eq!(features.len(), THREAT_AND_PP_ROWS);

        let mut rows = vec![0; THREAT_AND_PP_DIMENSIONS];
        for (row, &feature) in features.iter().enumerate().rev() {
            rows[usize::from(feature)] = row;
        }
        FeatureRows { features, rows }
    }
}

pub(super) const fn combine_hash(hashes: &[u32]) -> u32 {
    let mut hash = 0u32;
    let mut i = 0;
    while i < hashes.len() {
        hash = hash.rotate_left(1);
        hash ^= hashes[i];
        i += 1;
    }
    hash
}

impl FeatureTransformer {
    /// Hash value embedded in the evaluation file
    pub const fn get_hash_value() -> u32 {
        combine_hash(&[
            ThreatFeatureSet::HASH_VALUE,
            PairFeatureSet::HASH_VALUE,
            PsqFeatureSet::HASH_VALUE,
        ]) ^ (OUTPUT_DIMENSIONS * 2) as u32
    }

    /// The rows of weights of the piece-square features of a block
    #[inline(always)]
    pub fn psq_weights(&self, block: usize) -> &[i8] {
        &self.weights.0[PsqFeatureSet::block_offset(block) * HALF_DIMENSIONS..]
            [..PSQ_BLOCK_DIMENSIONS * HALF_DIMENSIONS]
    }

    /// The rows of weights of the threats and pawn pairs
    #[inline(always)]
    pub fn threat_and_pp_weights(&self) -> &[i8] {
        self.threat_and_pp_weights.0.as_flattened()
    }

    /// Makes all weights zero, which zeroed memory does not on every target.
    pub fn clear_weights(&mut self) {
        self.weights.0.fill(WEIGHT_OFFSET);
        let rows = self.threat_and_pp_weights.0.as_flattened_mut();
        rows.fill(WEIGHT_OFFSET);
    }

    /// Read network parameters
    pub fn read_parameters(&mut self, reader: &mut Reader) -> bool {
        reader.read_i16s(&mut self.biases.0);
        permute(&mut self.biases.0, &PACKUS_EPI16_ORDER);

        let FeatureRows { features, rows } = FeatureRows::new();
        let weights = &mut self.threat_and_pp_weights.0;
        for &row in &rows {
            reader.read_weights(&mut weights[row]);
        }
        for (row, &feature) in features.iter().enumerate() {
            let first = rows[usize::from(feature)];
            if row != first {
                weights[row] = weights[first];
            }
        }

        reader.read_weights(&mut self.weights.0);

        reader.good()
    }

    /// Write network parameters
    pub fn write_parameters(&self, out: &mut Vec<u8>) {
        let mut biases = self.biases.0;
        permute(&mut biases, &INVERSE_PACKUS_EPI16_ORDER);
        write_i16s(out, &biases);

        for row in FeatureRows::new().rows {
            write_weights(out, &self.threat_and_pp_weights.0[row]);
        }
        write_weights(out, &self.weights.0);
    }

    /// Convert input features: writes `output` and returns it.
    #[inline(always)]
    pub fn transform<'a, V: crate::variant::Variant, R: MoveRecord>(
        &self,
        pos: &Position<V>,
        accumulator_stack: &mut AccumulatorStack<R>,
        cache: &mut AccumulatorCaches,
        output: &'a mut MaybeUninit<Aligned<[u8; OUTPUT_DIMENSIONS]>>,
        nnz_info: &mut NnzInfo,
    ) -> &'a [u8; OUTPUT_DIMENSIONS] {
        accumulator_stack.evaluate(pos, self, cache);
        let accumulator_state = accumulator_stack.latest();

        let perspectives = [pos.side_to_move(), !pos.side_to_move()];
        let accumulation = &accumulator_state.accumulation;

        for (p, perspective) in perspectives.into_iter().enumerate() {
            Self::transform_perspective_impl::<false>(
                &accumulation[perspective.idx()],
                None,
                output,
                p,
                nnz_info,
            );
        }

        // SAFETY: each perspective wrote its half.
        unsafe { &output.assume_init_ref().0 }
    }

    /// Convert input features with a per-perspective additive bias (for
    /// variants whose state adds a bias to the feature transformer's output,
    /// such as Three-check's remaining checks): writes `output` and returns it.
    #[inline(always)]
    pub fn transform_with_bias<'a, V: crate::variant::Variant>(
        &self,
        pos: &Position<V>,
        accumulator_stack: &mut AccumulatorStack,
        cache: &mut AccumulatorCaches,
        biases: [&[i16; HALF_DIMENSIONS]; 2],
        output: &'a mut MaybeUninit<Aligned<[u8; OUTPUT_DIMENSIONS]>>,
        nnz_info: &mut NnzInfo,
    ) -> &'a [u8; OUTPUT_DIMENSIONS] {
        accumulator_stack.evaluate(pos, self, cache);
        let accumulator_state = accumulator_stack.latest();

        let perspectives = [pos.side_to_move(), !pos.side_to_move()];
        let accumulation = &accumulator_state.accumulation;

        for (p, perspective) in perspectives.into_iter().enumerate() {
            Self::transform_perspective_impl::<true>(
                &accumulation[perspective.idx()],
                Some(biases[p]),
                output,
                p,
                nnz_info,
            );
        }

        // SAFETY: each perspective wrote its half.
        unsafe { &output.assume_init_ref().0 }
    }

    /// Writes the half of `output` for perspective `p`: the products of the
    /// clipped pairs of the perspective's accumulation, divided by 512.
    #[inline(always)]
    pub(super) fn transform_perspective(
        accumulation: &[i16; HALF_DIMENSIONS],
        output: &mut MaybeUninit<Aligned<[u8; OUTPUT_DIMENSIONS]>>,
        perspective: usize,
        nnz_info: &mut NnzInfo,
    ) {
        Self::transform_perspective_impl::<false>(
            accumulation,
            None,
            output,
            perspective,
            nnz_info,
        );
    }

    /// Implementation of `transform_perspective`, with an optional additive
    /// bias controlled at compile time by `ADD_BIAS` so Chess incurs zero cost.
    #[inline(always)]
    fn transform_perspective_impl<const ADD_BIAS: bool>(
        accumulation: &[i16; HALF_DIMENSIONS],
        bias: Option<&[i16; HALF_DIMENSIONS]>,
        output: &mut MaybeUninit<Aligned<[u8; OUTPUT_DIMENSIONS]>>,
        perspective: usize,
        nnz_info: &mut NnzInfo,
    ) {
        let offset = (HALF_DIMENSIONS / 2) * perspective;

        #[cfg(vector)]
        // SAFETY: the loads read vectors of the accumulation (and bias when
        // ADD_BIAS is true), the stores write vectors of the perspective's
        // half of the output.
        unsafe {
            let mut cursor = nnz_info.make_cursor(perspective);

            const OUTPUT_CHUNK_SIZE: usize = MAX_CHUNK_SIZE;
            const { assert!((HALF_DIMENSIONS / 2).is_multiple_of(OUTPUT_CHUNK_SIZE)) };
            const NUM_OUTPUT_CHUNKS: usize = HALF_DIMENSIONS / 2 / OUTPUT_CHUNK_SIZE;
            // The chunks go in pairs.
            const { assert!(NUM_OUTPUT_CHUNKS.is_multiple_of(2)) };

            #[cfg(use_simd128)]
            let (zero, ft_max) = (vec_set_16(0), vec_set_16(FT_MAX_VAL));
            #[cfg(not(any(use_neon, use_simd128)))]
            let (zero, ft_max) = (vec_zero(), vec_set_16(FT_MAX_VAL));
            const { assert!(FT_MAX_VAL == 255) };

            let bias_ptr = if ADD_BIAS {
                bias.expect("bias provided when ADD_BIAS is true").as_ptr()
            } else {
                std::ptr::null()
            };
            let in0 = |i: usize| {
                let v = vec_load(accumulation.as_ptr().add(i * LANES));
                if ADD_BIAS {
                    vec_add_16(v, vec_load(bias_ptr.add(i * LANES)))
                } else {
                    v
                }
            };
            let in1 = |i: usize| {
                let v = vec_load(accumulation.as_ptr().add(HALF_DIMENSIONS / 2 + i * LANES));
                if ADD_BIAS {
                    vec_add_16(v, vec_load(bias_ptr.add(HALF_DIMENSIONS / 2 + i * LANES)))
                } else {
                    v
                }
            };
            let out = output.as_mut_ptr().cast::<u8>().add(offset);

            // Per the NNUE architecture, here we want to multiply pairs of
            // clipped elements and divide the product by 512. To do this, we
            // can naively perform min/max operation to clip each of the four
            // int16 vectors, mullo pairs together, then pack them into one
            // int8 vector. However, there exists a faster way.
            //
            // The idea here is to use the implicit clipping from packus to
            // save us two vec_max_16 instructions. This clipping works due
            // to the fact that any int16 integer below zero will be zeroed
            // on packus.
            //
            // Consider the case where the second element is negative. If we
            // do standard clipping, that element will be zero, which means
            // our pairwise product is zero. If we perform packus and remove
            // the lower-side clip for the second element, then our product
            // before packus will be negative, and is zeroed on pack. The two
            // operations produce equivalent results, but the second one
            // (using packus) saves one max operation per pair.
            //
            // But here we run into a problem: mullo does not preserve the
            // sign of the multiplication. We can get around this by doing
            // mulhi, which keeps the sign. But that requires an additional
            // tweak.
            //
            // mulhi cuts off the last 16 bits of the resulting product,
            // which is the same as performing a rightward shift of 16 bits.
            // We can use this to our advantage. Recall that we want to
            // divide the final product by 512, which is equivalent to a
            // 9-bit right shift. Intuitively, if we shift the clipped value
            // left by 7, and perform mulhi, which shifts the product right
            // by 16 bits, then we will net a right shift of 9 bits.
            let mut j = 0;
            while j < NUM_OUTPUT_CHUNKS {
                let mut packed = [in0(0); 2];
                for (k, packed) in packed.iter_mut().enumerate() {
                    let i = (j + k) * 2;

                    let acc0a = in0(i);
                    let acc0b = in0(i + 1);
                    let acc1a = in1(i);
                    let acc1b = in1(i + 1);

                    #[cfg(use_neon)]
                    let result = {
                        let mul0 = vmull_u8(vqmovun_s16(acc0a), vqmovun_s16(acc1a));
                        let mul1 = vmull_u8(vqmovun_s16(acc0b), vqmovun_s16(acc1b));

                        let uzp = vuzpq_u8(vreinterpretq_u8_u16(mul0), vreinterpretq_u8_u16(mul1));
                        let pab = vshrq_n_u8::<1>(uzp.1);
                        vreinterpretq_s16_u8(pab)
                    };

                    // Clamp to 0..=255 and multiply in 16 bits, shifting right
                    // by 9 before narrowing to bytes.
                    #[cfg(use_simd128)]
                    let result = {
                        let clamp = |v| vec_min_16(i16x8_max(v, zero), ft_max);
                        let low = u16x8_shr(i16x8_mul(clamp(acc0a), clamp(acc1a)), 9);
                        let high = u16x8_shr(i16x8_mul(clamp(acc0b), clamp(acc1b)), 9);
                        vec_packus_16(low, high)
                    };

                    #[cfg(not(any(use_neon, use_simd128)))]
                    let result = {
                        let sum0a = vec_slli_16::<7>(vec_max_16(vec_min_16(acc0a, ft_max), zero));
                        let sum0b = vec_slli_16::<7>(vec_max_16(vec_min_16(acc0b, ft_max), zero));
                        let sum1a = vec_min_16(acc1a, ft_max);
                        let sum1b = vec_min_16(acc1b, ft_max);

                        let pa = vec_mulhi_16(sum0a, sum1a);
                        let pb = vec_mulhi_16(sum0b, sum1b);

                        vec_packus_16(pa, pb)
                    };

                    *packed = result;
                    vec_store(out.add((j + k) * OUTPUT_CHUNK_SIZE).cast(), result);
                }

                cursor.record2(packed[0], packed[1]);
                j += 2;
            }
        }

        #[cfg(not(vector))]
        {
            let _ = nnz_info;
            let output = output.as_mut_ptr().cast::<u8>();
            for j in 0..HALF_DIMENSIONS / 2 {
                let mut v0 = accumulation[j];
                let mut v1 = accumulation[j + HALF_DIMENSIONS / 2];
                if ADD_BIAS {
                    let b = bias.expect("bias provided when ADD_BIAS is true");
                    v0 = v0.wrapping_add(b[j]);
                    v1 = v1.wrapping_add(b[j + HALF_DIMENSIONS / 2]);
                }
                let sum0 = v0.clamp(0, FT_MAX_VAL);
                let sum1 = v1.clamp(0, FT_MAX_VAL);

                // SAFETY: the perspective's half of the output.
                unsafe {
                    output
                        .add(offset + j)
                        .write(((sum0 as u32 * sum1 as u32) / 512) as u8);
                }
            }
        }
    }
}

/// The parameters of a feature transformer as they lie in a file, for tests
/// to sum up accumulations from.
#[cfg(test)]
pub(super) struct FileParameters(Vec<u8>);

#[cfg(test)]
impl FileParameters {
    /// Random ones over their whole range, so that a feature missed or
    /// counted twice shows in the accumulations.
    pub fn random(rng: &mut crate::misc::Prng) -> FileParameters {
        const SIZE: usize = (2 + INPUT_DIMENSIONS) * HALF_DIMENSIONS;
        let words = std::iter::repeat_with(|| rng.rand64().to_le_bytes());
        FileParameters(words.take(SIZE / 8).flatten().collect())
    }

    /// Random ones as small as those of real networks, which get varied
    /// values out of the layers.
    pub fn small(rng: &mut crate::misc::Prng) -> FileParameters {
        let mut parameters = FileParameters::random(rng);
        let (biases, weights) = parameters.0.split_at_mut(2 * HALF_DIMENSIONS);
        for bias in biases.as_chunks_mut::<2>().0 {
            *bias = (i16::from_le_bytes(*bias) % 128 + 64).to_le_bytes();
        }
        for weight in weights {
            *weight = (*weight as i8 % 13) as u8;
        }
        parameters
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn load(&self, feature_transformer: &mut FeatureTransformer) {
        let mut reader = Reader::new(&self.0);
        assert!(feature_transformer.read_parameters(&mut reader) && reader.at_end());
    }

    /// The accumulation of the piece-square features `psq` and the threats
    /// and pawn pairs `threat_and_pp`, by their indices in the file
    pub fn sum(&self, psq: &[usize], threat_and_pp: &[u16]) -> [i16; HALF_DIMENSIONS] {
        let (biases, weights) = self.0.split_at(2 * HALF_DIMENSIONS);
        let biases = biases.as_chunks::<2>().0;
        let mut sum = std::array::from_fn(|i| i16::from_le_bytes(biases[i]));
        let features = threat_and_pp
            .iter()
            .map(|&index| usize::from(index))
            .chain(psq.iter().map(|index| THREAT_AND_PP_DIMENSIONS + index));
        for feature in features {
            let row = &weights[feature * HALF_DIMENSIONS..][..HALF_DIMENSIONS];
            for (value, &weight) in sum.iter_mut().zip(row) {
                *value = value.wrapping_add(i16::from(weight as i8));
            }
        }
        permute(&mut sum, &PACKUS_EPI16_ORDER);
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permuting_and_its_inverse_restore_the_order() {
        let original: Vec<i16> = (0..256).collect();
        let mut values = original.clone();
        permute(&mut values, &PACKUS_EPI16_ORDER);
        permute(&mut values, &INVERSE_PACKUS_EPI16_ORDER);
        assert_eq!(values, original);
    }

    #[cfg(use_paired_widening_add)]
    #[test]
    fn paired_widening_matches_the_bias_order() {
        // Unpacking a vector's bytes works within 128-bit lanes: the low
        // halves of the lanes, then the high halves.
        let unpacked = |chunk: &[i8]| -> Vec<i8> {
            let lanes = chunk.chunks(16);
            let lo = lanes.clone().flat_map(|lane| &lane[..8]);
            let hi = lanes.flat_map(|lane| &lane[8..]);
            lo.chain(hi).copied().collect()
        };
        let mut row: Vec<i8> = (0..=127).collect();
        let widened: Vec<i8> = row.chunks(size_of::<VecT>()).flat_map(unpacked).collect();
        permute(&mut row, &PACKUS_EPI16_ORDER);
        assert_eq!(widened, row);
    }

    /// Every feature of the file has a row in memory, those of a block of
    /// four on one page, and only the unused ones behind the numbered rows.
    #[test]
    fn features_have_their_rows() {
        let FeatureRows { features, rows } = FeatureRows::new();
        for (feature, &row) in rows.iter().enumerate() {
            assert_eq!(usize::from(features[row]), feature);
        }
        let numbered = THREAT_AND_PP_ROWS - UNUSED_FEATURES;
        assert!(numbered.is_multiple_of(4));
        assert_eq!(
            rows.iter().filter(|&&row| row >= numbered).count(),
            UNUSED_FEATURES
        );
    }

    /// Reading and writing undo each other, for the weights of every row
    /// and for a network of zeros.
    #[test]
    fn parameters_are_written_back_as_read() {
        use crate::memory::LargePageBox;

        // SAFETY: the parameters are integers.
        let mut ft = unsafe { LargePageBox::<FeatureTransformer>::zeroed() };
        ft.clear_weights();
        let mut written = Vec::new();
        ft.write_parameters(&mut written);
        assert!(written.iter().all(|&byte| byte == 0));

        let file = FileParameters::random(&mut crate::misc::Prng::new(20261229));
        file.load(&mut ft);
        let mut written = Vec::new();
        ft.write_parameters(&mut written);
        assert!(written == file.0);
    }

    #[test]
    fn the_hash_matches_the_default_network() {
        assert_eq!(FeatureTransformer::get_hash_value(), 0xa306_0b95);
    }
}
