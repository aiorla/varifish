//! The network: its feature transformer and layer stacks, read from and
//! written to its file, and its evaluation of positions. Atomic's networks
//! are chess's, under Atomic's rules, which a hash of their own sets apart:
//! `Network<ATOMIC_HASH>`.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/network.h` and `.cpp` and of the network's parts of `engine.cpp`:
//! Stockfish, a UCI chess playing engine derived from Glaurung 2.1,
//! Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS), under the
//! GNU General Public License, version 3 or later.

use std::mem::MaybeUninit;

use super::accumulator::{AccumulatorCaches, AccumulatorStack, MoveRecord};
use super::architecture::{L1, L2, L3, LAYER_STACKS, NetworkArchitecture, RAW_LAYER_STACKS};
use super::common::{Aligned, OUTPUT_SCALE, Reader, VERSION, write_u16, write_u32};
use super::eval_file::NetworkFile;
use super::feature_transformer::{FeatureTransformer, INPUT_DIMENSIONS};
use super::nnz_helper::NnzInfo;
use crate::bitboard::*;
use crate::evaluate::EVAL_FILE_DEFAULT_NAME;
use crate::memory::LargePageBox;
use crate::position::Position;
use crate::types::*;

/// A network whose feature transformer's hash is chess's xored with
/// `VARIANT_HASH`: 0 for chess's networks.
pub struct Network<const VARIANT_HASH: u32 = 0> {
    // Input feature converter
    pub(super) feature_transformer: FeatureTransformer,

    // Evaluation function
    network: [NetworkArchitecture; LAYER_STACKS],
    // The stored stack that each raw stack falls back to, and where in the
    // stored stacks each raw stack's is
    layer_stack_fallback: [u16; RAW_LAYER_STACKS],
    layer_stack_index: [u16; RAW_LAYER_STACKS],
    stored_layer_stacks: usize,
}

/// The evaluation of each stored layer stack, and the stack a position uses.
pub struct NnueEvalTrace<const N: usize = LAYER_STACKS> {
    pub positional: [Value; N],
    pub correct_bucket: usize,
    pub layer_stacks: usize,
}

/// What a file's table of layer stacks starts with, also in its network's
/// hash
pub(super) const LAYER_STACK_TABLE_HASH: u32 = 0x5A7A_B1E5;

/// Reads a table of layer stacks: how many are stored, and the stored stack
/// each raw one falls back to, which must fall back to itself, into
/// `fallback`, and into `index` where in the stored stacks each raw stack's
/// is. Returns how many are stored, at most `max_stored`.
pub(super) fn read_layer_stack_table_n<const RAW: usize>(
    reader: &mut Reader,
    fallback: &mut [u16; RAW],
    index: &mut [u16; RAW],
    max_stored: usize,
) -> Option<usize> {
    if reader.read_u32() != LAYER_STACK_TABLE_HASH || reader.read_u32() != RAW as u32 {
        return None;
    }
    let stored = reader.read_u32() as usize;
    if stored == 0 || stored > max_stored {
        return None;
    }
    for f in fallback.iter_mut() {
        *f = reader.read_u16();
        if usize::from(*f) >= RAW {
            return None;
        }
    }
    let mut count = 0;
    for s in 0..RAW {
        if usize::from(fallback[s]) == s {
            index[s] = count;
            count += 1;
        }
    }
    if usize::from(count) != stored {
        return None;
    }
    for s in 0..RAW {
        let f = usize::from(fallback[s]);
        if usize::from(fallback[f]) != f {
            return None;
        }
        index[s] = index[f];
    }
    reader.good().then_some(stored)
}

/// Writes a table of layer stacks, of `stored` stacks and each raw one's
/// `fallback`.
pub(super) fn write_layer_stack_table_n<const RAW: usize>(
    out: &mut Vec<u8>,
    stored: usize,
    fallback: &[u16; RAW],
) {
    write_u32(out, LAYER_STACK_TABLE_HASH);
    write_u32(out, RAW as u32);
    write_u32(out, stored as u32);
    for &f in fallback {
        write_u16(out, f);
    }
}

/// Reads an SFNNv20 network body that carries an extra per-perspective L1 bias
/// table between the shared `FeatureTransformer` and the layer stacks (used by
/// Three-check and Crazyhouse).
#[allow(clippy::too_many_arguments)]
pub(super) fn read_extra_bias_body<const RAW: usize, const EXTRA: usize>(
    bytes: &[u8],
    expected_hash: u32,
    extra_hash: u32,
    fallback: &mut [u16; RAW],
    index: &mut [u16; RAW],
    stored_out: &mut usize,
    feature_transformer: &mut FeatureTransformer,
    extra_biases: &mut [Aligned<[i16; L1]>; EXTRA],
    stacks: &mut [NetworkArchitecture; RAW],
) -> Option<Vec<u8>> {
    use super::common::Reader;
    use super::feature_transformer::{PACKUS_EPI16_ORDER, permute};

    let mut reader = Reader::new(bytes);
    let (hash_value, description) = read_header(&mut reader)?;
    if hash_value != expected_hash {
        return None;
    }

    let stored = read_layer_stack_table_n(&mut reader, fallback, index, RAW)?;
    *stored_out = stored;

    if !read_hash(&mut reader, FeatureTransformer::get_hash_value())
        || !feature_transformer.read_parameters(&mut reader)
    {
        return None;
    }
    if !read_hash(&mut reader, extra_hash) {
        return None;
    }
    for row in extra_biases {
        reader.read_i16s(&mut row.0);
        permute(&mut row.0, &PACKUS_EPI16_ORDER);
    }
    if !reader.good() {
        return None;
    }

    for stack in &mut stacks[..stored] {
        if !read_hash(&mut reader, NetworkArchitecture::get_hash_value())
            || !stack.read_parameters(&mut reader)
        {
            return None;
        }
    }

    (reader.good() && reader.at_end()).then_some(description)
}

/// Writes an SFNNv20 network that carries an extra per-perspective L1 bias
/// table between the shared `FeatureTransformer` and the layer stacks.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_extra_bias_body<const RAW: usize, const EXTRA: usize>(
    description: &[u8],
    hash: u32,
    extra_hash: u32,
    stored: usize,
    fallback: &[u16; RAW],
    feature_transformer: &FeatureTransformer,
    extra_biases: &[Aligned<[i16; L1]>; EXTRA],
    stacks: &[NetworkArchitecture; RAW],
) -> Vec<u8> {
    use super::common::write_i16s;
    use super::feature_transformer::{INVERSE_PACKUS_EPI16_ORDER, permute};

    let mut out = Vec::new();
    write_u32(&mut out, VERSION);
    write_u32(&mut out, hash);
    write_u32(&mut out, description.len() as u32);
    out.extend_from_slice(description);

    write_layer_stack_table_n(&mut out, stored, fallback);

    write_u32(&mut out, FeatureTransformer::get_hash_value());
    feature_transformer.write_parameters(&mut out);

    write_u32(&mut out, extra_hash);
    for row in extra_biases {
        let mut unpermuted = row.0;
        permute(&mut unpermuted, &INVERSE_PACKUS_EPI16_ORDER);
        write_i16s(&mut out, &unpermuted);
    }

    for stack in &stacks[..stored] {
        write_u32(&mut out, NetworkArchitecture::get_hash_value());
        stack.write_parameters(&mut out);
    }
    out
}

/// Formats `size_and_dimensions` for an SFNNv20 network carrying `EXTRA`
/// additional `[i16; L1]` rows and `stored` layer stacks.
pub(super) fn size_and_dimensions_with_extra<const EXTRA: usize>(stored: usize) -> String {
    let size = (size_of::<FeatureTransformer>()
        + size_of::<[Aligned<[i16; L1]>; EXTRA]>()
        + stored * size_of::<NetworkArchitecture>())
        / (1024 * 1024);
    format!("({size}MiB, ({INPUT_DIMENSIONS}, {L1}, {L2}, {L3}, 1) x {stored})")
}

impl<const VARIANT_HASH: u32> Network<VARIANT_HASH> {
    /// Hash value of the feature transformer: chess's feature sets', with
    /// the variant's
    pub const FT_HASH: u32 = FeatureTransformer::get_hash_value() ^ VARIANT_HASH;

    /// Hash value of evaluation function structure
    pub const HASH: u32 =
        Self::FT_HASH ^ NetworkArchitecture::get_hash_value() ^ LAYER_STACK_TABLE_HASH;

    /// A network whose parameters are all zero.
    pub fn zeroed() -> LargePageBox<Self> {
        // SAFETY: the network's parameters are integers.
        unsafe { LargePageBox::zeroed() }
    }

    /// A network whose parameters are all zero, which stores `stored` of
    /// the layer stacks, the others falling back to the first: a file that
    /// reads back.
    pub fn zeroed_with_stacks(stored: usize) -> LargePageBox<Self> {
        assert!((1..=RAW_LAYER_STACKS).contains(&stored));
        let mut network = Self::zeroed();
        for s in 0..RAW_LAYER_STACKS {
            let f = if s < stored { s } else { 0 };
            network.layer_stack_fallback[s] = f as u16;
            network.layer_stack_index[s] = f as u16;
        }
        network.stored_layer_stacks = stored;
        network
    }

    /// The network in the bytes of a network file, and the file's
    /// description, or None if the bytes are not a network of this
    /// architecture.
    pub fn read(bytes: &[u8]) -> Option<(LargePageBox<Self>, Vec<u8>)> {
        let mut reader = Reader::new(bytes);
        let (hash_value, description) = read_header(&mut reader)?;
        if hash_value != Self::HASH {
            return None;
        }

        let mut network = Self::zeroed();
        if !network.read_layer_stack_table(&mut reader) {
            return None;
        }
        if !read_hash(&mut reader, Self::FT_HASH)
            || !network.feature_transformer.read_parameters(&mut reader)
        {
            return None;
        }
        let stored = network.stored_layer_stacks;
        for stack in &mut network.network[..stored] {
            if !read_hash(&mut reader, NetworkArchitecture::get_hash_value())
                || !stack.read_parameters(&mut reader)
            {
                return None;
            }
        }

        (reader.good() && reader.at_end()).then_some((network, description))
    }

    /// Reads the table of layer stacks: how many are stored, and the stored
    /// stack each raw one falls back to, which must fall back to itself.
    fn read_layer_stack_table(&mut self, reader: &mut Reader) -> bool {
        match read_layer_stack_table_n(
            reader,
            &mut self.layer_stack_fallback,
            &mut self.layer_stack_index,
            LAYER_STACKS,
        ) {
            Some(stored) => {
                self.stored_layer_stacks = stored;
                true
            }
            None => false,
        }
    }

    /// The network's file, with the description given.
    pub fn write(&self, description: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        write_u32(&mut out, VERSION);
        write_u32(&mut out, Self::HASH);
        write_u32(&mut out, description.len() as u32);
        out.extend_from_slice(description);

        write_layer_stack_table_n(
            &mut out,
            self.stored_layer_stacks,
            &self.layer_stack_fallback,
        );

        write_u32(&mut out, Self::FT_HASH);
        self.feature_transformer.write_parameters(&mut out);
        for stack in &self.network[..self.stored_layer_stacks] {
            write_u32(&mut out, NetworkArchitecture::get_hash_value());
            stack.write_parameters(&mut out);
        }
        out
    }

    /// The evaluation of the position, from the side to move's point of
    /// view, whose state the stack's latest state holds.
    pub fn evaluate<V: crate::variant::Variant, R: MoveRecord>(
        &self,
        pos: &Position<V>,
        accumulator_stack: &mut AccumulatorStack<R>,
        cache: &mut AccumulatorCaches,
    ) -> Value {
        let mut transformed_features = MaybeUninit::<Aligned<[u8; L1]>>::uninit();
        let mut nnz_info = NnzInfo::new();

        let bucket = self.layer_stack(pos);
        let transformed_features = self.feature_transformer.transform(
            pos,
            accumulator_stack,
            cache,
            &mut transformed_features,
            &mut nnz_info,
        );
        debug_assert!(bucket < self.network.len());
        // SAFETY: `layer_stack_index` entries are validated below
        // `stored_layer_stacks <= self.network.len()` on load.
        let positional = unsafe { self.network.get_unchecked(bucket) }
            .propagate(transformed_features, &nnz_info);
        positional / OUTPUT_SCALE
    }

    /// The evaluation by each layer stack.
    pub fn trace_evaluate<V: crate::variant::Variant, R: MoveRecord>(
        &self,
        pos: &Position<V>,
        accumulator_stack: &mut AccumulatorStack<R>,
        cache: &mut AccumulatorCaches,
    ) -> NnueEvalTrace {
        let mut transformed_features = MaybeUninit::<Aligned<[u8; L1]>>::uninit();
        let mut nnz_info = NnzInfo::new();

        let correct_bucket = self.layer_stack(pos);
        let transformed_features = self.feature_transformer.transform(
            pos,
            accumulator_stack,
            cache,
            &mut transformed_features,
            &mut nnz_info,
        );

        let layer_stacks = self.stored_layer_stacks;
        NnueEvalTrace {
            positional: std::array::from_fn(|bucket| {
                if bucket < layer_stacks {
                    self.network[bucket].propagate(transformed_features, &nnz_info) / OUTPUT_SCALE
                } else {
                    VALUE_ZERO
                }
            }),
            correct_bucket,
            layer_stacks,
        }
    }

    /// The size in MiB and the dimensions, as verify reports them: of the
    /// stored layer stacks.
    pub fn size_and_dimensions(&self) -> String {
        let size = size_of::<FeatureTransformer>()
            + size_of::<NetworkArchitecture>() * self.stored_layer_stacks;
        format!(
            "({}MiB, ({INPUT_DIMENSIONS}, {L1}, {L2}, {L3}, 1))",
            size / (1024 * 1024)
        )
    }

    /// The stored layer stack of a position: by its number of pieces, by
    /// which sides have a queen, by whether its pawns stand on both halves
    /// of the board, one or none, and by whether a side has two officers,
    /// pieces other than pawns and kings.
    #[inline(always)]
    fn layer_stack<V: crate::variant::Variant>(&self, pos: &Position<V>) -> usize {
        let stm = pos.side_to_move();
        let band = ((pos.count_both(ALL_PIECES).clamp(1, 32) - 1) >> 2) as usize;
        let queens = 2 * usize::from(pos.pieces_cpt(stm, QUEEN).any())
            + usize::from(pos.pieces_cpt(!stm, QUEEN).any());

        // Pawn layout: 0 if pawns stand on both board halves, 1 if on one
        // half only, 2 if there are no pawns
        const QUEEN_SIDE: Bitboard =
            Bitboard(FILE_A_BB.0 | FILE_B_BB.0 | FILE_C_BB.0 | FILE_D_BB.0);
        let pawns = pos.pieces_pt(PAWN);
        let layout = if !pawns.any() {
            2
        } else if (pawns & QUEEN_SIDE).any() && (pawns & !QUEEN_SIDE).any() {
            0
        } else {
            1
        };

        // Officers are the pieces other than pawns and kings
        let officers = |c: Color| (pos.pieces_c(c) & !pos.pieces_pt2(PAWN, KING)).popcount();
        let many = usize::from(officers(WHITE).max(officers(BLACK)) >= 2);

        let raw = ((band * 4 + queens) * 3 + layout) * 2 + many;
        debug_assert!(raw < self.layer_stack_index.len());
        // SAFETY: `band < 8`, `queens < 4`, `layout < 3`, `many < 2`, so `raw < 192 == RAW_LAYER_STACKS`.
        usize::from(unsafe { *self.layer_stack_index.get_unchecked(raw) })
    }
}

/// Reads the version, the hash value and the description.
pub(super) fn read_header(reader: &mut Reader) -> Option<(u32, Vec<u8>)> {
    let version = reader.read_u32();
    let hash_value = reader.read_u32();
    let size = reader.read_u32();
    if !reader.good() || version != VERSION {
        return None;
    }
    let description = reader.take(size as usize)?;
    Some((hash_value, description.to_vec()))
}

/// Reads the hash value that precedes a part's parameters.
pub(super) fn read_hash(reader: &mut Reader, hash_value: u32) -> bool {
    reader.read_u32() == hash_value && reader.good()
}

impl NetworkFile for Network {
    const DEFAULT_NAME: &'static str = EVAL_FILE_DEFAULT_NAME;

    fn read(bytes: &[u8]) -> Option<(LargePageBox<Network>, Vec<u8>)> {
        Network::read(bytes)
    }

    fn write(&self, description: &[u8]) -> Vec<u8> {
        Network::write(self, description)
    }

    fn kind(&self) -> &'static str {
        ""
    }

    fn size_and_dimensions(&self) -> String {
        Network::size_and_dimensions(self)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::*;

    #[test]
    fn files_are_read_whole_or_refused() {
        let file = <Network>::zeroed_with_stacks(RAW_LAYER_STACKS).write(b"a description");
        let (network, description) = <Network>::read(&file).expect("a network");
        assert_eq!(description, b"a description");
        assert!(network.write(&description) == file);

        assert!(<Network>::read(&file[..file.len() - 1]).is_none());
        assert!(<Network>::read(&[&file[..], &[0]].concat()).is_none());
        let mut other_hash = file.clone();
        other_hash[4] ^= 1;
        assert!(<Network>::read(&other_hash).is_none());
    }

    #[test]
    fn layer_stacks_fall_back_to_stored_ones() {
        let file = <Network>::zeroed_with_stacks(5).write(b"");
        let (network, _) = <Network>::read(&file).expect("a network");
        assert!(network.write(b"") == file);
        assert_eq!(network.stored_layer_stacks, 5);
        assert_eq!(network.layer_stack_index[3], 3);
        assert_eq!(network.layer_stack_index[100], 0);

        // The table follows the header: its hash, the raw stacks, the
        // stored ones, then a fallback per raw stack.
        let table = 12;
        let fallback = |s: usize| table + 12 + 2 * s;
        let mut none_stored = file.clone();
        none_stored[table + 8..table + 12].copy_from_slice(&0u32.to_le_bytes());
        assert!(<Network>::read(&none_stored).is_none());
        // A raw stack falling back to one that falls back elsewhere
        let mut chained = file.clone();
        chained[fallback(4)..fallback(4) + 2].copy_from_slice(&7u16.to_le_bytes());
        assert!(<Network>::read(&chained).is_none());
        // A raw stack beyond the table
        let mut beyond = file.clone();
        beyond[fallback(9)..fallback(9) + 2].copy_from_slice(&192u16.to_le_bytes());
        assert!(<Network>::read(&beyond).is_none());
    }

    /// An Atomic network written reads back whole, with the stacks its
    /// table says, and no other format reads it.
    #[test]
    fn atomic_files_are_read_whole_or_refused() {
        use crate::nnue::atomic::{ATOMIC_HASH, AtomicNetwork};
        use crate::nnue::common::Reader;
        use crate::nnue::feature_transformer::{PSQ_DIMENSIONS, THREAT_AND_PP_DIMENSIONS};

        let mut network = AtomicNetwork::zeroed_with_stacks(40);
        // Values in every permuted block of the biases and of both kinds of
        // weights, to see that writing undoes the permutations, in the last
        // threat rows, the pawn pairs', and in each stored stack.
        let ft = &mut network.feature_transformer;
        for (i, value) in ft.biases.0.iter_mut().enumerate() {
            *value = i as i16;
        }
        let threat_weights = &mut ft.threat_and_pp_weights.0;
        for (i, value) in threat_weights[..8192].iter_mut().enumerate() {
            *value = i as i8;
        }
        let last = threat_weights.len() - 8192;
        for (i, value) in threat_weights[last..].iter_mut().enumerate() {
            *value = ((i % 255) as u8 + 1) as i8;
        }
        for (i, value) in ft.weights.0[..8192].iter_mut().enumerate() {
            *value = (i as i8).wrapping_neg();
        }
        for (s, stack) in network.network[..40].iter_mut().enumerate() {
            let mut bytes = Vec::new();
            stack.write_parameters(&mut bytes);
            bytes[4 * L2] = s as u8;
            assert!(stack.read_parameters(&mut Reader::new(&bytes)));
        }

        let file = network.write(b"a description");
        let (read, description) = AtomicNetwork::read(&file).expect("a network");
        assert_eq!(description, b"a description");
        assert_eq!(read.stored_layer_stacks, 40);
        assert!(read.write(&description) == file);

        // Stockfish's version; the hash of chess's feature sets, combined as
        // chess's are, with "Atom", of chess's layer stacks and of the
        // table; then the table: its hash, the raw stacks, the stored ones.
        let ft_hash = ((0x2c41_eaea_u32.rotate_left(1) ^ 0x5c80_fa69).rotate_left(1) ^ 0xAB00_5CEF)
            ^ 0x4174_6F6D
            ^ 2048;
        assert_eq!(AtomicNetwork::FT_HASH, ft_hash);
        assert_eq!(FeatureTransformer::get_hash_value() ^ ATOMIC_HASH, ft_hash);
        let word = |i: usize| u32::from_le_bytes(file[i..i + 4].try_into().unwrap());
        assert_eq!(word(0), VERSION);
        assert_eq!(
            word(4),
            ft_hash ^ NetworkArchitecture::get_hash_value() ^ LAYER_STACK_TABLE_HASH
        );
        let table = 12 + 13;
        assert_eq!(word(table), LAYER_STACK_TABLE_HASH);
        assert_eq!(word(table + 4), RAW_LAYER_STACKS as u32);
        assert_eq!(word(table + 8), 40);
        // The biases come first after the table and the transformer's hash,
        // in their order, then the threat weights, by feature, the pairs'
        // last, then the piece-square weights, then the 40 stacks.
        let biases = table + 12 + 2 * RAW_LAYER_STACKS + 4;
        assert_eq!(&file[biases..][..6], &[0, 0, 1, 0, 2, 0]);
        let threats = biases + 2 * L1;
        assert_eq!(&file[threats..][..3], &[0, 1, 2]);
        let psq = threats + THREAT_AND_PP_DIMENSIONS * L1;
        assert!(file[psq - 8192..psq].iter().all(|&b| b != 0));
        assert_eq!(&file[psq..][..3], &[0, 255, 254]);
        let mut stack = Vec::new();
        read.network[0].write_parameters(&mut stack);
        assert_eq!(
            file.len(),
            psq + PSQ_DIMENSIONS * L1 + 40 * (4 + stack.len())
        );

        assert!(AtomicNetwork::read(&file[..file.len() - 1]).is_none());
        assert!(AtomicNetwork::read(&[&file[..], &[0]].concat()).is_none());
        let mut other_hash = file.clone();
        other_hash[4] ^= 1;
        assert!(AtomicNetwork::read(&other_hash).is_none());
        // A raw stack falling back to one that is not stored
        let mut bad = file.clone();
        bad[table + 12 + 2 * 50] = 45;
        assert!(AtomicNetwork::read(&bad).is_none());
        // Stored stacks other than the table's
        let mut bad = file.clone();
        bad[table + 8] = 41;
        assert!(AtomicNetwork::read(&bad).is_none());
        // The hash of the networks before SFNNv20, without the table's
        let mut bad = file.clone();
        bad[4..8].copy_from_slice(&(AtomicNetwork::HASH ^ LAYER_STACK_TABLE_HASH).to_le_bytes());
        assert!(AtomicNetwork::read(&bad).is_none());

        // It is not chess's, nor chess's Atomic's.
        assert!(<Network>::read(&file).is_none());
        let chess = <Network>::zeroed_with_stacks(1).write(b"");
        assert!(AtomicNetwork::read(&chess).is_none());
    }

    #[test]
    #[ignore = "needs the default network, which `make chess-net` downloads into nets/"]
    fn the_default_network_is_written_back_as_read() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("nets")
            .join(EVAL_FILE_DEFAULT_NAME);
        let file = fs::read(&path).expect("the default network, which `make chess-net` downloads");
        let (network, description) = <Network>::read(&file).expect("a network");
        assert!(network.write(&description) == file);
    }
}
