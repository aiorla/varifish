//! The endgame tables of varibases, for Atomic and Antichess. A `wdl` table
//! tells who wins by the 50-move rule, and a `dtw` table in how many moves a
//! side wins without it. What those of the other kinds are for tells `by_rule`.
//!
//! A file holds one ending, such as `KRPvK.atomic.wdl.vbt`. Its reader is
//! varibases' own, unchanged. A table doesn't tell what some moves settle, so
//! a probe looks up where these lead: captures, and in Atomic promotions to a
//! queen.
//!
//! A distance of up to 100 plies also tells who wins by the rule. For a longer one
//! only a `wdl` table does, as a capture or pawn move on the way may save the win
//! from the rule.
//!
//! A table made for another version of varifish may have a format that this one
//! can't read. It counts as missing, and the engine says so.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use crate::bitboard::{RANK_2_BB, RANK_7_BB};
use crate::movegen::{ALL, MoveList};
use crate::position::{Position, material_key_of};
use crate::search::UpdateInfoString;
use crate::syzygy::{Mapping, WDL_CURSED_WIN, WDL_LOSS, WDL_WIN, WdlScore, fail};
use crate::types::*;
use crate::variant::Variant;

use reader::{Counts, Dtw, Kind, Known, Side, Steps, Table, Wdl};

mod by_rule;
pub mod reader;

// The kinds of tables
const WDL: usize = 0;
const DTW: usize = 1;
const DTZ: usize = 2;
const DTW50: usize = 3;
const KINDS: [Kind; 4] = [Kind::Wdl, Kind::Dtw, Kind::Dtz, Kind::Dtw50];

/// Within a probe, twice a WdlScore stands for an outcome. This is between a
/// cursed win and a win: which one, a distance doesn't tell. A loss is the same
/// with a minus.
const LONG_WIN: i32 = WDL_CURSED_WIN + WDL_WIN;

/// The tables of one variant found in SyzygyPath's directories
#[derive(Default)]
pub struct Varibases {
    endings: Vec<Ending>,
    /// By material key, the ending with these pieces and whether its first
    /// side is Black. The search for a key ends at the first empty slot.
    slots: Vec<Option<(Key, u32, bool)>>,
    /// The number of tables of each kind
    found: [usize; 4],
    max_cardinality: i32,
    /// Who hears of the first table met that has another version of the format
    tell: Option<UpdateInfoString>,
    told: OnceLock<()>,
}

/// The table of each kind for an ending, None if missing
type Ending = [Option<TableFile>; 4];

/// A table's file, mapped at first access
struct TableFile {
    path: PathBuf,
    mapped: OnceLock<Option<(Table, Mapping)>>,
}

impl TableFile {
    /// None if the file cannot be read, or if its format has another version,
    /// which goes to `tell`. A corrupt one stops the engine.
    fn mapped(&self, tell: impl Fn(&str)) -> Option<&(Table, Mapping)> {
        let map = || {
            let mapping = Mapping::open(&self.path)?;
            let table = Table::open(mapping.bytes()).and_then(|table| {
                let name = reader::file_name(&table.game, &table.counts, table.kind);
                if self.path.ends_with(&name) {
                    Ok(table)
                } else {
                    Err(format!("this is the table {name}"))
                }
            });
            match table {
                Ok(table) => Some((table, mapping)),
                Err(error) => {
                    let error = format!("{}: {error}", self.path.display());
                    if !has_another_version(mapping.bytes()) {
                        fail(&error);
                    }
                    tell(&error);
                    None
                }
            }
        };
        self.mapped.get_or_init(map).as_ref()
    }
}

/// Whether a file is a table in another version of the format
fn has_another_version(bytes: &[u8]) -> bool {
    let own = format!("varibases {} ", reader::VERSION);
    bytes.starts_with(b"varibases ") && !bytes.starts_with(own.as_bytes())
}

/// The score of a table's distance, as a mate from the position itself. The
/// loser makes a game's last move in Antichess, and the winner in Atomic.
fn score_of<V: Variant>(distance: Dtw) -> Value {
    let last = i32::from(V::ANTICHESS);
    match distance {
        Dtw::Win(moves) => mate_in(2 * moves as i32 - 1 + last),
        Dtw::Draw => VALUE_DRAW,
        Dtw::Loss(moves) => mated_in(2 * moves as i32 + last),
    }
}

/// What an outcome (`WDL`) or a score (`DTW`) is to the side that moves there.
fn before<const T: usize>(value: i32) -> i32 {
    if T == WDL { -value } else { before_mate(value) }
}

fn before_mate(score: Value) -> Value {
    score.signum() - score
}

/// A position in its table of a kind
struct Found<'a> {
    table: &'a Table,
    mapping: &'a Mapping,
    /// Which of the table's sides is to move, and whether its first is Black
    to_move: usize,
    swapped: bool,
}

impl Found<'_> {
    /// The squares of the pieces of a kind that one of the table's sides has
    fn set<V: Variant>(&self, pos: &Position<V>, side: usize, kind: usize) -> u64 {
        let color = if (side == 1) == self.swapped {
            WHITE
        } else {
            BLACK
        };
        pos.pieces_cpt(color, PieceType(kind as u8 + 1)).0
    }

    fn value<V: Variant>(&self, pos: &Position<V>, side: &Side) -> u16 {
        let set = |side, kind| self.set(pos, side, kind);
        let ahead = |range| self.mapping.read_ahead(range);
        side.get(self.mapping.bytes(), self.swapped, set, ahead)
    }

    /// How many moves more a win takes with so many plies to spare
    fn later<V: Variant>(&self, pos: &Position<V>, steps: &Steps, known: Known, spare: u32) -> u32 {
        let set = |side, kind| self.set(pos, side, kind);
        let ahead = |range| self.mapping.read_ahead(range);
        steps.get(self.mapping.bytes(), self.swapped, set, known, spare, ahead)
    }
}

impl Varibases {
    /// Finds the tables of `V` in these directories, the first of which has
    /// precedence.
    pub fn new<V: Variant>(paths: &[PathBuf]) -> Varibases {
        let mut found = Varibases::default();
        if !V::ATOMIC && !V::ANTICHESS {
            return found;
        }

        let mut all: BTreeMap<Counts, [Option<PathBuf>; 4]> = BTreeMap::new();
        let entries = paths.iter().filter_map(|dir| std::fs::read_dir(dir).ok());
        for path in entries.flatten().flatten().map(|entry| entry.path()) {
            let name = path.file_name().and_then(|name| name.to_str());
            let ending = name.and_then(|name| name.split('.').next());
            let counts = ending.and_then(reader::counts);
            let Some(counts) = counts.filter(|counts| reader::compare(counts).is_ge()) else {
                continue;
            };
            for (kind, own) in KINDS.into_iter().enumerate() {
                if path.ends_with(reader::file_name(V::NAME, &counts, own)) {
                    let files = all.entry(counts).or_default();
                    files[kind].get_or_insert_with(|| path.clone());
                }
            }
        }

        found.slots = vec![None; (8 * all.len()).next_power_of_two()];
        for (counts, files) in all {
            // The other kinds are of no use alone.
            if files[WDL].is_some() || files[DTW].is_some() {
                let pieces = counts.as_flattened().iter().map(|&count| i32::from(count));
                found.max_cardinality = found.max_cardinality.max(pieces.sum());
            }
            for (count, file) in found.found.iter_mut().zip(&files) {
                *count += usize::from(file.is_some());
            }
            for first in [WHITE, BLACK] {
                found.insert(&counts, first);
            }
            found.endings.push(files.map(|path| {
                path.map(|path| TableFile {
                    path,
                    mapped: OnceLock::new(),
                })
            }));
        }
        found
    }

    /// Enters the ending to be added next, with this color for its first side.
    fn insert(&mut self, counts: &Counts, first: Color) {
        let mut piece_count = [0; PIECE_NB];
        for (side, kinds) in counts.iter().enumerate() {
            let color = if side == 0 { first } else { !first };
            for (kind, &count) in kinds.iter().enumerate() {
                piece_count[make_piece(color, PieceType(kind as u8 + 1)).idx()] = count.into();
            }
        }
        let key = material_key_of(&piece_count);
        let mut slot = self.home(key);
        while self.slots[slot].is_some() {
            slot = (slot + 1) & (self.slots.len() - 1);
        }
        self.slots[slot] = Some((key, self.endings.len() as u32, first == BLACK));
    }

    /// The slot where the search for a key begins. Material keys leave their
    /// first bit to the side to move.
    fn home(&self, key: Key) -> usize {
        (key >> 1) as usize & (self.slots.len() - 1)
    }

    fn ending(&self, key: Key) -> Option<(&Ending, bool)> {
        let mut slot = self.home(key);
        loop {
            let (own, ending, first_is_black) = self.slots[slot]?;
            if own == key {
                return Some((&self.endings[ending as usize], first_is_black));
            }
            slot = (slot + 1) & (self.slots.len() - 1);
        }
    }

    /// From now on `tell` hears of the first table met that has another version of
    /// the format. To find out at once about a folder of such tables, this opens
    /// one of each kind.
    pub fn tell_of_other_versions(&mut self, tell: UpdateInfoString) {
        self.tell = Some(tell);
        for kind in 0..KINDS.len() {
            let mut files = self
                .endings
                .iter()
                .filter_map(|ending| ending[kind].as_ref());
            if let Some(file) = files.next() {
                self.mapped(file);
            }
        }
    }

    fn mapped<'a>(&self, file: &'a TableFile) -> Option<&'a (Table, Mapping)> {
        file.mapped(|error| {
            if self.told.set(()).is_ok()
                && let Some(tell) = &self.tell
            {
                tell(&format!("{error}. Such tables count as missing."));
            }
        })
    }

    /// The most pieces of the tables found
    pub fn max_cardinality(&self) -> i32 {
        self.max_cardinality
    }

    /// What tables were found, if any
    pub fn info(&self) -> Option<String> {
        (!self.endings.is_empty()).then(|| {
            let [wdl, dtw, dtz, dtw50] = self.found;
            let most = self.max_cardinality;
            format!(
                "Found {wdl} WDL, {dtw} DTW, {dtz} DTZ and {dtw50} DTW50 varibases files \
                 (up to {most}-man)."
            )
        })
    }

    /// Who wins, for the side to move, with the 50-move rule or without. Where a
    /// `wdl` table is missing, a `dtw` one tells it as well, but with the rule not
    /// for a win of more than 100 plies. None if no table tells it.
    pub fn probe_wdl<V: Variant>(&self, pos: &mut Position<V>, rule50: bool) -> Option<WdlScore> {
        let twice = self.probe::<V, WDL>(pos)?;
        if !rule50 {
            return Some(twice.signum() * WDL_WIN);
        }
        (twice.abs() != LONG_WIN).then_some(twice / 2)
    }

    /// The score of the quickest win or the slowest loss for the side to move,
    /// as a mate from the position itself. It may be too far off to be a mate
    /// score in a search. None if no table has the position.
    pub fn probe_dtw<V: Variant>(&self, pos: &mut Position<V>) -> Option<Value> {
        self.probe::<V, DTW>(pos)
    }

    fn probe<V: Variant, const T: usize>(&self, pos: &mut Position<V>) -> Option<i32> {
        if (!V::ATOMIC && !V::ANTICHESS) || self.endings.is_empty() {
            return None;
        }
        // No table has a game that a capture has ended, or the bare kings.
        let loss = if T == WDL { 2 * WDL_LOSS } else { mated_in(0) };
        let us = pos.side_to_move();
        if V::ANTICHESS && pos.is_antichess_win() {
            return Some(-loss);
        }
        if V::ATOMIC && !pos.has_king(us) {
            return Some(loss);
        }
        if V::ATOMIC && pos.count_both(ALL_PIECES) == 2 {
            return Some(VALUE_DRAW);
        }

        let last_rank = if us == WHITE { RANK_7_BB } else { RANK_2_BB };
        let promotes = V::ATOMIC && (pos.pieces_cpt(us, PAWN) & last_rank).any();
        if pos.ep_square() == Square::NONE && !promotes && !pos.has_pseudo_capture() {
            return self.own::<V, T>(pos);
        }

        let mut scratch = V::Dirties::default();
        let moves = MoveList::new::<ALL>(pos);
        // The table tells what the other moves lead to, and without any move how
        // the game has ended.
        let mut in_table = moves.is_empty();
        let mut best = loss;
        for &m in &moves {
            let to_queen = m.type_of() == PROMOTION && m.promotion_type() == QUEEN;
            if !pos.capture(m) && !(V::ATOMIC && to_queen) {
                in_table = true;
                continue;
            }
            pos.make_move(m, &mut scratch);
            let value = self.probe::<V, T>(pos);
            pos.undo_move(m);

            best = best.max(before::<T>(value?));
            if best == before::<T>(loss) {
                return Some(best);
            }
        }
        if in_table {
            best = best.max(self.own::<V, T>(pos)?);
        }
        Some(best)
    }

    /// What the best move is worth, but for those looked up, or less if one of these
    /// is as good.
    ///
    /// Where a `wdl` table is missing, the position's distance has to tell. That of
    /// its own table alone may hide a move that is only as quick as one looked up,
    /// though the rule saves its win and not the other's.
    fn own<V: Variant, const T: usize>(&self, pos: &mut Position<V>) -> Option<i32> {
        let value = self.read::<V, T>(pos);
        if T == DTW || value.is_some() {
            return value;
        }
        let score = self.probe::<V, DTW>(pos)?;
        let sure = plies_to_mate(score) <= 100;
        Some(score.signum() * if sure { 2 * WDL_WIN } else { LONG_WIN })
    }

    /// What the table of a position says by itself.
    fn read<V: Variant, const T: usize>(&self, pos: &Position<V>) -> Option<i32> {
        let found = self.find(pos, T)?;
        let value = found.value(pos, &found.table.sides[found.to_move]);
        Some(match T {
            WDL => 2 * (Wdl::of(value) as WdlScore + WDL_LOSS),
            _ => score_of::<V>(Dtw::of(value)),
        })
    }

    #[inline]
    fn find<V: Variant>(&self, pos: &Position<V>, kind: usize) -> Option<Found<'_>> {
        let (ending, first_is_black) = self.ending(pos.material_key())?;
        let (table, mapping) = self.mapped(ending[kind].as_ref()?)?;
        let black_to_move = pos.side_to_move() == BLACK;
        // Where both sides have the same pieces, the one to move is the first.
        let alike = table.counts[0] == table.counts[1];
        let swapped = if alike { black_to_move } else { first_is_black };
        Some(Found {
            table,
            mapping,
            to_move: usize::from(black_to_move != swapped),
            swapped,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::Path;
    use std::sync::{Arc, LazyLock, Mutex};

    use super::*;
    use crate::misc::test_directory;
    use crate::movegen::{ALL, MoveList};
    use crate::search::RootMove;
    use crate::syzygy::{ProbeState, SyzygyOptions, Tables, WDL_BLESSED_LOSS, WDL_DRAW};
    use crate::uci::move_to_uci;
    use crate::variant::{Antichess, Atomic};
    use reader::{
        ALIGNED, CHECKSUM, CODE, FIRST_BITS, Group, LATER_BITS, LEAST, LONGEST, NODE_BITS, Order,
        ROW, SECOND_BITS, TURNS, UNIT, VERSION, counts, file_name, row_key, spread,
    };

    /// The order of an ending's positions in the tables written here
    fn order(counts: &Counts) -> Order {
        let mut groups = Group::all(counts);
        groups.sort_by_key(|group| !group.is_pawns());
        Order::new(&groups, true).unwrap()
    }

    /// Writes a table of these values, by the side to move and the number of a position
    fn write(
        dir: &Path,
        game: &str,
        ending: &str,
        kind: Kind,
        value: impl Fn(usize, usize) -> u16,
    ) {
        let counts = counts(ending).unwrap();
        let sides = if counts[0] == counts[1] { 1 } else { 2 };
        write_places(dir, game, ending, kind, &[0, 1][..sides], value);
    }

    /// The same for a `dtz` table too, by the places that it has: twice the side to move,
    /// and one more where that one loses
    fn write_places(
        dir: &Path,
        game: &str,
        ending: &str,
        kind: Kind,
        places: &[usize],
        value: impl Fn(usize, usize) -> u16,
    ) {
        let counts = counts(ending).unwrap();
        let order = order(&counts);
        let line = format!("varibases {VERSION} {game} {ending} {}\n", kind.word());
        let mut bytes = line.into_bytes();
        if matches!(kind, Kind::Dtz | Kind::Dtw50) {
            bytes.push(places.iter().map(|place| 1 << place).sum());
        }
        let about = order.groups().len() + 20 + 2 * LONGEST as usize;
        let mut begin = bytes.len() + places.len() * about;
        let mut all = Vec::new();
        for &place in places {
            begin = begin.next_multiple_of(ALIGNED);
            bytes.extend(order.groups().iter().map(|placed| placed.group.letter()));
            let values: Vec<_> = (0..order.positions()).map(|at| value(place, at)).collect();
            let (own, packed) = pack(&values, begin);
            bytes.extend(own);
            begin += packed.len();
            all.push(packed);
        }
        for own in all {
            bytes.resize(bytes.len().next_multiple_of(ALIGNED), 0);
            bytes.extend(own);
        }
        // A checksum follows, which only varibases reads.
        bytes.resize(bytes.len().next_multiple_of(ALIGNED) + CHECKSUM, 0);
        std::fs::write(dir.join(file_name(game, &counts, kind)), bytes).unwrap();
    }

    /// Writes a `dtw50` table with the losses of the second side. In all of them a win
    /// takes 3 moves more, with 4 plies to spare 1 more, and with 10 no more.
    fn write_steps(dir: &Path, game: &str, ending: &str) {
        // The first node goes on to one of the next four, by how many moves more it takes
        // so far. Their codes have just one symbol each, which takes no bits.
        const BY_LATER: u32 = 1;
        let node = |to: u32, by: u32| to << NODE_BITS | by;
        let nodes = [
            node(1, BY_LATER),
            node(0, 0),
            node(4, 0),
            node(0, 0),
            node(2, 0),
        ];
        let step = |later: u16, fewer: u16| fewer << LATER_BITS | later;
        let codes = [[0, 3], [0, step(4, 2)], [0, step(6, 1)]].concat();
        // The index has one word, for all positions, and there are no bits.
        let (words, shift) = ([0u64], u64::BITS as u8 - 1);

        let (counts, kind) = (counts(ending).unwrap(), Kind::Dtw50);
        let line = format!("varibases {VERSION} {game} {ending} {}\n", kind.word());
        let mut bytes = line.into_bytes();
        bytes.push(1 << 3);
        let order = order(&counts);
        bytes.extend(order.groups().iter().map(|placed| placed.group.letter()));
        let begin = (bytes.len() + 27).next_multiple_of(ALIGNED);
        bytes.extend(
            [begin, words.len()]
                .map(|number| (number as u64).to_le_bytes())
                .concat(),
        );
        bytes.extend(
            [nodes.len(), codes.len()]
                .map(|number| (number as u32).to_le_bytes())
                .concat(),
        );
        bytes.extend([shift, 0, 0]);
        bytes.resize(begin, 0);
        bytes.extend(nodes.iter().flat_map(|node| node.to_le_bytes()));
        bytes.extend(codes.iter().flat_map(|pair| pair.to_le_bytes()));
        bytes.extend(words.iter().flat_map(|word| word.to_le_bytes()));
        bytes.resize(bytes.len().next_multiple_of(ALIGNED) + CHECKSUM, 0);
        std::fs::write(dir.join(file_name(game, &counts, kind)), bytes).unwrap();
    }

    /// What the beginning of a file says of values, and the bytes that tell them from `begin`
    /// on. Each row that there is has a pattern here, and each value a code. So a position
    /// has no bits, and a row only a string.
    fn pack(values: &[u16], begin: usize) -> (Vec<u8>, Vec<u8>) {
        // A block has so many positions, in a logarithm.
        const BLOCK: u32 = 11;
        let (rows, _) = values.as_chunks::<ROW>();
        let (mut codes, mut patterns) = (values.to_vec(), rows.to_vec());
        codes.sort_unstable();
        codes.dedup();
        patterns.sort_unstable();
        patterns.dedup();
        let number = |row| patterns.binary_search(row).unwrap();
        let numbers: Vec<_> = rows.iter().map(number).collect();
        // All strings are as long. What is left over of them is the last pattern too.
        let count = patterns.len().next_power_of_two().max(2);
        let length = count.ilog2();
        patterns.resize(count, patterns[patterns.len() - 1]);

        let mut bytes = Vec::new();
        for value in &codes {
            // The only value of a code, without a string and without hints
            bytes.extend([i16::MAX.to_le_bytes(); 32].as_flattened());
            bytes.extend(value.to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(CODE), 0);
        }
        let cell = codes.len().next_power_of_two().ilog2() as usize;
        let mut cells = vec![0; count * ROW / 8 * cell];
        for (i, value) in patterns.as_flattened().iter().enumerate() {
            let code = codes.binary_search(value).unwrap();
            for bit in (0..cell).filter(|bit| code >> bit & 1 > 0) {
                let at = i * cell + bit;
                cells[at / 8] |= 1 << (at % 8);
            }
        }
        bytes.extend(cells);

        let mut blocks = Vec::new();
        for (i, rows) in numbers.chunks((1 << BLOCK) / ROW).enumerate() {
            // Without bits each row has the first pattern.
            let (turn, own) = match rows.iter().all(|&number| number == 0) {
                true => (0, Vec::new()),
                false => strings(i * (1 << BLOCK) / ROW, rows, length),
            };
            let entry = turn | ((own.len() / UNIT) as u64) << TURNS;
            let at = (blocks.len() / UNIT) as u64;
            bytes.extend((entry | at << (TURNS + FIRST_BITS + SECOND_BITS)).to_le_bytes());
            blocks.extend(own);
        }

        let mut about = (begin as u64).to_le_bytes().to_vec();
        about.extend(((blocks.len() / UNIT) as u64).to_le_bytes());
        about.extend((codes.len() as u16).to_le_bytes());
        about.extend([BLOCK as u8, 0]);
        let of = |bits| if bits == length { count as u16 } else { 0 };
        about.extend((1..=LONGEST).flat_map(|bits| of(bits).to_le_bytes()));
        bytes.extend(blocks);
        (about, bytes)
    }

    /// The bytes in which rows from the number `first` on find their patterns' numbers by a
    /// hash, as strings of so many bits, and which hash that is
    fn strings(first: usize, patterns: &[usize], length: u32) -> (u64, Vec<u8>) {
        let least = (patterns.len() * length as usize / 8)
            .max(LEAST)
            .div_ceil(UNIT);
        let mut ways = (least..).flat_map(|units| (0..1 << TURNS).map(move |turn| (turn, units)));
        let found = ways.find_map(|(turn, units)| {
            let rows = (first..).zip(patterns);
            let wanted = rows.flat_map(|(row, pattern)| {
                let key = row_key(row, 16 * turn);
                let (from, runs, [one, two]) = spread(key, UNIT * units);
                // A string's first bit is the last of `LONGEST`.
                (0..length).map(move |i| {
                    let bit = LONGEST - length + i;
                    let runs = runs.iter().enumerate().map(|(run, byte)| {
                        let within = if run < 4 { one } else { two } + bit;
                        8 * (from + byte) + within as usize
                    });
                    let own = key >> 32 >> bit & 1;
                    (runs.collect(), (pattern >> i & 1) as u64 != own)
                })
            });
            let bits = solved(8 * UNIT * units, wanted)?;
            let byte = |bits: &[bool]| (0..8).fold(0, |all, i| all | u8::from(bits[i]) << i);
            Some((turn.into(), bits.chunks(8).map(byte).collect()))
        });
        found.unwrap()
    }

    /// So many bits of which those named add up to what is wanted, without a carry, if there
    /// are any
    fn solved(count: usize, wanted: impl Iterator<Item = (Vec<usize>, bool)>) -> Option<Vec<bool>> {
        // By its first bit, what has to add up to what
        let mut all: Vec<Option<(Vec<u64>, bool)>> = vec![None; count];
        for (bits, mut sum) in wanted {
            let mut own = vec![0u64; count.div_ceil(64)];
            bits.iter().for_each(|bit| own[bit / 64] ^= 1 << (bit % 64));
            loop {
                let Some(word) = own.iter().position(|&word| word > 0) else {
                    if sum {
                        return None;
                    }
                    break;
                };
                match &mut all[64 * word + own[word].trailing_zeros() as usize] {
                    Some((other, its)) => {
                        let both = own.iter_mut().zip(other);
                        both.for_each(|(own, other)| *own ^= *other);
                        sum ^= *its;
                    }
                    open => {
                        *open = Some((own, sum));
                        break;
                    }
                }
            }
        }
        // From the last one on, where those after the first bit are settled
        let mut found = vec![false; count];
        for (at, own) in all.iter().enumerate().rev() {
            if let Some((own, sum)) = own {
                let later = (at + 1..count).filter(|bit| own[bit / 64] >> (bit % 64) & 1 > 0);
                found[at] = later.fold(*sum, |sum, bit| sum ^ found[bit]);
            }
        }
        Some(found)
    }

    /// Writes KPvK for Atomic, where White wins in so many moves more, if at all, by
    /// the squares of its king and its pawn. The left side has to be as the right.
    pub(crate) fn write_pawn(dir: &Path, moves: impl Fn(usize, usize) -> Option<u16>) {
        let order = order(&counts("KPvK").unwrap());
        let mut wins = vec![None; order.positions()];
        for (king, pawn) in (0..64 * 64).map(|both| (both / 64, both % 64)) {
            if king == pawn || !(8..56).contains(&pawn) {
                continue;
            }
            for other in (0..64).filter(|&other| other != king && other != pawn) {
                let square = |side, kind| {
                    1 << match (side, kind) {
                        (0, 0) => pawn,
                        (0, _) => king,
                        _ => other,
                    }
                };
                wins[order.number(false, square)] = moves(king, pawn);
            }
        }
        write(dir, "atomic", "KPvK", Kind::Dtw, |to_move, at| {
            wins[at].map_or(0, |moves| first_wins(moves)(to_move, at))
        });
    }

    /// Antichess with one piece a side, worked out by the engine's own rules.
    pub(crate) struct Solved {
        /// By `Solved::at`, the score of a position as `probe_dtw` gives it. None
        /// where a pawn cannot stand, or both pieces on one square.
        scores: Vec<Option<Value>>,
        /// Within how many plies its winner can force a capture, a pawn move or the
        /// game's end, and win from there.
        zeroing: Vec<u16>,
        /// Whether the side to move takes there.
        takes: Vec<bool>,
    }

    /// White's piece and its square, Black's, and the side to move.
    type Placement = ([usize; 2], [usize; 2], usize);

    impl Solved {
        fn at(([white, on], [black, at], to_move): Placement) -> usize {
            (((white * 6 + black) * 64 + on) * 64 + at) * 2 + to_move
        }

        fn all() -> impl Iterator<Item = Placement> {
            (0..2 * 6 * 6 * 64 * 64).map(|at| {
                let kinds = at / (2 * 64 * 64);
                let (on, to) = (at / 128 % 64, at / 2 % 64);
                ([kinds / 6, on], [kinds % 6, to], at % 2)
            })
        }

        fn fen(([white, on], [black, at], to_move): Placement) -> String {
            let mut board = [b'1'; 64];
            board[on] = b"PNBRQK"[white];
            board[at] = b"pnbrqk"[black];
            let ranks: Vec<_> = board.chunks(8).rev().map(String::from_utf8_lossy).collect();
            format!("{} {} - - 0 1", ranks.join("/"), ["w", "b"][to_move])
        }

        fn placement(pos: &Position<Antichess>) -> Placement {
            let [white, black] = [WHITE, BLACK].map(|color| {
                let square = pos.pieces_c(color).into_iter().next().unwrap();
                [pos.piece_on(square).type_of().0 as usize - 1, square.idx()]
            });
            (white, black, pos.side_to_move().idx())
        }

        /// Each position takes its score from those a move later, until none
        /// changes. At first all are draws. Then the same for the plies.
        fn new() -> Solved {
            let size = 2 * 6 * 6 * 64 * 64;
            let (mut scores, mut takes) = (vec![None; size], vec![false; size]);
            let mut zeroing = vec![0; size];
            let (mut open, mut next) = (Vec::new(), Vec::new());
            let mut scratch = Default::default();
            for placement in Solved::all() {
                let ([white, on], [black, at], _) = placement;
                let pawn_fits = |kind, square: usize| kind > 0 || (8..56).contains(&square);
                if on == at || !pawn_fits(white, on) || !pawn_fits(black, at) {
                    continue;
                }
                let fen = Solved::fen(placement);
                let mut pos = Position::<Antichess>::from_fen(&fen, false).unwrap();
                let own = Solved::at(placement);
                let moves = MoveList::new::<ALL>(&pos);
                scores[own] = Some(if moves.is_empty() {
                    mate_in(0)
                } else {
                    VALUE_DRAW
                });
                let first = next.len();
                for &m in &moves {
                    let pawn = pos.moved_piece(m).type_of() == PAWN;
                    pos.make_move(m, &mut scratch);
                    if pos.count_both(ALL_PIECES) == 2 {
                        next.push((Solved::at(Solved::placement(&pos)), pawn));
                    } else {
                        // It took the last piece, which wins for the other side.
                        takes[own] = true;
                        scores[own] = Some(mated_in(1));
                        zeroing[own] = 1;
                    }
                    pos.undo_move(m);
                }
                if next.len() > first {
                    open.push((own, first..next.len()));
                }
            }
            let mut changed = true;
            while std::mem::take(&mut changed) {
                for (own, moves) in &open {
                    let after = next[moves.clone()].iter();
                    let best = after.map(|&(at, _)| before::<DTW>(scores[at].unwrap()));
                    let best = best.max();
                    changed |= scores[*own] != best;
                    scores[*own] = best;
                }
            }
            changed = true;
            while std::mem::take(&mut changed) {
                for (own, moves) in &open {
                    let wins = match scores[*own].unwrap() {
                        VALUE_DRAW => continue,
                        score => score > VALUE_DRAW,
                    };
                    let after = next[moves.clone()].iter();
                    let after = after.filter(|(at, _)| !wins || scores[*at] < Some(VALUE_DRAW));
                    let after = after.map(|&(at, pawn)| if pawn { 1 } else { 1 + zeroing[at] });
                    let plies = if wins { after.min() } else { after.max() };
                    changed |= zeroing[*own] != plies.unwrap();
                    zeroing[*own] = plies.unwrap();
                }
            }
            Solved {
                scores,
                zeroing,
                takes,
            }
        }

        /// Writes the tables of all these endings. What a probe has to look up
        /// for itself is wrong there.
        pub(crate) fn write(&self, dir: &Path, kinds: &[Kind]) {
            const WRONG: u16 = 121;
            for white in 0..6 {
                for black in 0..=white {
                    let mut counts = [[0; 6]; 2];
                    (counts[0][white], counts[1][black]) = (1, 1);
                    let order = order(&counts);
                    let mut values = [WRONG; 2].map(|wrong| vec![wrong; order.positions()]);
                    let mut plies = vec![WRONG; order.positions()];
                    for (on, at) in (0..64 * 64).map(|both| (both / 64, both % 64)) {
                        for (to_move, values) in values.iter_mut().enumerate() {
                            let own = Solved::at(([white, on], [black, at], to_move));
                            let Some(score) = self.scores[own].filter(|_| !self.takes[own]) else {
                                continue;
                            };
                            let square = |side, _| 1 << if side == 0 { on } else { at };
                            let number = order.number(false, square);
                            let moves = plies_to_mate(score) as u16 / 2;
                            values[number] = match score.signum() {
                                0 => 0,
                                1 => 2 * moves + 1,
                                _ => 2 * moves + 2,
                            };
                            let own = self.zeroing[own];
                            if to_move == 0 && own > 2 + u16::from(score < VALUE_DRAW) {
                                plies[number] = own;
                            }
                        }
                    }
                    let (ending, alike) = (reader::name(&counts), white == black);
                    for &kind in kinds {
                        let value = |place: usize, at: usize| match (kind, values[place][at]) {
                            (Kind::Dtw, value) => value,
                            // None of these takes more than 50 moves.
                            (Kind::Wdl, 0) => 0,
                            (Kind::Wdl, value) => 2 - value % 2,
                            // Those of either side at the first one's turns
                            _ if values[0][at] % 2 == 1 - place as u16 => plies[at],
                            _ => WRONG,
                        };
                        // Each win takes as long by the 50-move rule, if it stands.
                        let places: &[usize] = match kind {
                            Kind::Dtw50 => &[],
                            _ if alike => &[0],
                            _ => &[0, 1],
                        };
                        write_places(dir, "antichess", &ending, kind, places, value);
                    }
                }
            }
        }
    }

    pub(crate) static SOLVED: LazyLock<Solved> = LazyLock::new(Solved::new);

    fn atomic(fen: &str) -> Position<Atomic> {
        Position::from_fen(fen, false).unwrap()
    }

    #[test]
    fn probes_tell_every_antichess_position_of_two_pieces() {
        let dir = test_directory("varibases-two");
        SOLVED.write(&dir, &KINDS);
        let tables = Varibases::new::<Antichess>(std::slice::from_ref(&dir));
        let info = "Found 21 WDL, 21 DTW, 21 DTZ and 21 DTW50 varibases files (up to 2-man).";
        assert_eq!(tables.info().as_deref(), Some(info));

        let (mut longest, mut in_time) = (0, 0);
        for placement in Solved::all() {
            let own = Solved::at(placement);
            let Some(score) = SOLVED.scores[own] else {
                continue;
            };
            let fen = Solved::fen(placement);
            let mut pos = Position::from_fen(&fen, false).unwrap();
            assert_eq!(
                tables.probe_dtw::<Antichess>(&mut pos),
                Some(score),
                "{fen}"
            );
            let wdl = Some(2 * score.signum());
            assert_eq!(tables.probe_wdl::<Antichess>(&mut pos, true), wdl, "{fen}");
            if score != VALUE_DRAW {
                longest = longest.max(plies_to_mate(score));
            }
            // For the other probes, which take longer, a part of them will do.
            if !own.is_multiple_of(7) {
                continue;
            }
            let zeroing = i32::from(SOLVED.zeroing[own]);
            let dtz = Some(score.signum() * zeroing.max(1));
            assert_eq!(tables.probe_dtz::<Antichess>(&mut pos), dtz, "{fen}");
            if score == VALUE_DRAW || zeroing == 0 {
                continue;
            }
            // The 50-move rule either leaves such a win as it is or draws.
            for (left, by_rule) in [(zeroing, score), (zeroing - 1, VALUE_DRAW)] {
                let fen = fen.replace(" 0 1", &format!(" {} 1", 100 - left));
                let mut pos = Position::from_fen(&fen, false).unwrap();
                let told = tables.probe_by_rule::<Antichess>(&mut pos);
                assert_eq!(told, Some(by_rule), "{fen}");
            }
            in_time += u32::from(plies_to_mate(score) > zeroing);
        }
        assert!((20..100).contains(&longest), "{longest}");
        assert!(in_time > 1000, "{in_time}");
        drop(tables);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A win in `moves` for the first side, whoever moves.
    fn first_wins(moves: u16) -> impl Fn(usize, usize) -> u16 {
        move |to_move, _| {
            if to_move == 0 {
                2 * moves + 1
            } else {
                2 * moves + 2
            }
        }
    }

    #[test]
    fn atomic_probes_look_up_captures_and_queens() {
        let dir = test_directory("varibases-atomic");
        write(&dir, "atomic", "KPvK", Kind::Dtw, first_wins(9));
        write(&dir, "atomic", "KQvK", Kind::Dtw, first_wins(4));
        write(&dir, "atomic", "KRvKP", Kind::Dtw, first_wins(12));
        let tables = Varibases::new::<Atomic>(std::slice::from_ref(&dir));
        assert_eq!(tables.max_cardinality(), 4);
        let dtw = |fen: &str| tables.probe_dtw::<Atomic>(&mut atomic(fen));

        // The table alone tells these, whichever side is White.
        assert_eq!(dtw("7k/8/8/8/8/8/P7/K7 w - - 0 1"), Some(mate_in(17)));
        assert_eq!(dtw("7k/8/8/8/8/8/P7/K7 b - - 0 1"), Some(mated_in(18)));
        assert_eq!(dtw("k7/p7/8/8/8/8/8/7K b - - 0 1"), Some(mate_in(17)));
        assert_eq!(dtw("k7/p7/8/8/8/8/8/7K w - - 0 1"), Some(mated_in(18)));
        // A new queen wins sooner than the table has it.
        assert_eq!(dtw("7k/P7/8/8/8/8/8/K7 w - - 0 1"), Some(mate_in(9)));
        assert_eq!(dtw("k7/8/8/8/8/8/p7/7K b - - 0 1"), Some(mate_in(9)));
        // The rook blows up the pawn, and with it the king or only itself.
        assert_eq!(dtw("7k/7p/8/8/8/8/8/K6R w - - 0 1"), Some(mate_in(1)));
        assert_eq!(dtw("7k/8/8/8/7p/8/8/K6R w - - 0 1"), Some(mate_in(23)));
        // Neither the bare kings nor a king that is gone need a table.
        assert_eq!(dtw("7k/8/8/8/8/8/8/K7 w - - 0 1"), Some(VALUE_DRAW));
        let mut pos = atomic("7k/7p/8/8/8/8/8/K6R w - - 0 1");
        let moves = MoveList::new::<ALL>(&pos);
        let takes = moves.iter().find(|&&m| pos.capture(m)).unwrap();
        pos.make_move(*takes, &mut Default::default());
        assert_eq!(tables.probe_dtw::<Atomic>(&mut pos), Some(mated_in(0)));
        assert_eq!(tables.probe_wdl::<Atomic>(&mut pos, true), Some(WDL_LOSS));
        // There is no table for a rook, which the pawn can become, or a knight.
        assert_eq!(dtw("7k/8/8/8/8/8/R7/K7 w - - 0 1"), None);
        assert_eq!(dtw("7k/8/8/8/8/8/NN6/K7 w - - 0 1"), None);

        drop(tables);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_first_directory_and_only_the_games_own_files_count() {
        let (one, two) = (test_directory("varibases-1"), test_directory("varibases-2"));
        write(&two, "atomic", "KQvK", Kind::Dtw, first_wins(5));
        write(&two, "atomic", "KRvK", Kind::Dtw, first_wins(6));
        write(&one, "atomic", "KQvK", Kind::Dtw, first_wins(4));
        write(&one, "antichess", "KRvK", Kind::Wdl, |_, _| 0);
        for other in [
            "KvKR.atomic.dtw.vbt",
            "KBvK.atomic.dtw.vbt.part",
            "KNvK.atomic.vbt",
        ] {
            std::fs::write(one.join(other), "").unwrap();
        }
        let paths = [one, two];
        let tables = Varibases::new::<Atomic>(&paths);
        let info = "Found 0 WDL, 2 DTW, 0 DTZ and 0 DTW50 varibases files (up to 3-man).";
        assert_eq!(tables.info().as_deref(), Some(info));
        let dtw = |fen: &str| tables.probe_dtw::<Atomic>(&mut atomic(fen));
        assert_eq!(dtw("7k/8/8/8/8/8/Q7/K7 w - - 0 1"), Some(mate_in(7)));
        assert_eq!(dtw("7k/8/8/8/8/8/R7/K7 w - - 0 1"), Some(mate_in(11)));
        assert_eq!(dtw("7k/8/8/8/8/8/B7/K7 w - - 0 1"), None);
        assert!(
            Varibases::new::<crate::variant::Chess>(&paths)
                .info()
                .is_none()
        );

        drop(tables);
        let _ = paths.map(std::fs::remove_dir_all);
    }

    /// Makes tables of version 1 of the format from the files of these names.
    pub(crate) fn make_old(dir: &Path, is_old: impl Fn(&str) -> bool) {
        for file in std::fs::read_dir(dir).unwrap().map(Result::unwrap) {
            if is_old(file.file_name().to_str().unwrap()) {
                let mut bytes = std::fs::read(file.path()).unwrap();
                bytes["varibases ".len()] = b'1';
                std::fs::write(file.path(), bytes).unwrap();
            }
        }
    }

    /// All tables of another version count as missing, and the first one met is told of.
    #[test]
    fn tables_of_another_version_count_as_missing() {
        let dir = test_directory("varibases-old");
        for (ending, moves) in [("KQvK", 2), ("KRvK", 3), ("KBvK", 4), ("KNvK", 5)] {
            write(&dir, "atomic", ending, Kind::Dtw, first_wins(moves));
        }
        make_old(&dir, |name| !name.contains(['Q', 'R']));
        let mut tables = Varibases::new::<Atomic>(std::slice::from_ref(&dir));
        let heard = Arc::new(Mutex::new(Vec::new()));
        let hear = heard.clone();
        tables.tell_of_other_versions(Arc::new(move |line| {
            hear.lock().unwrap().push(line.to_string());
        }));
        let dtw = |piece: &str| {
            let fen = format!("7k/8/8/8/8/8/{piece}7/K7 w - - 0 1");
            tables.probe_dtw::<Atomic>(&mut atomic(&fen))
        };
        assert_eq!([dtw("Q"), dtw("R")], [Some(mate_in(3)), Some(mate_in(5))]);
        assert!(heard.lock().unwrap().is_empty());
        assert_eq!([dtw("B"), dtw("N"), dtw("B")], [None; 3]);
        let told = format!(
            "{}: its format is version 1, and this program reads version {VERSION}. \
             Such tables count as missing.",
            dir.join("KBvK.atomic.dtw.vbt").display()
        );
        assert_eq!(*heard.lock().unwrap(), [told]);

        drop(tables);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// An outcome tells what the 50-move rule leaves. A distance of more than 100
    /// plies doesn't, and only counts where the rule is off or another move is as
    /// good.
    #[test]
    fn only_outcomes_tell_what_the_50_move_rule_leaves() {
        let dir = test_directory("varibases-long");
        // The first side's win is cursed, and the second side wins in 51 moves.
        let cursed = |to_move: usize, _| 3 + to_move as u16;
        let second_wins = |to_move: usize, _| 104 - to_move as u16;
        write(&dir, "atomic", "KQvK", Kind::Dtw, first_wins(50));
        write(&dir, "atomic", "KRvK", Kind::Dtw, first_wins(51));
        write(&dir, "atomic", "KBvK", Kind::Wdl, cursed);
        write(&dir, "atomic", "KQvKB", Kind::Dtw, first_wins(60));
        write(&dir, "atomic", "KQvKB", Kind::Wdl, cursed);
        write(&dir, "atomic", "KQvKR", Kind::Dtw, first_wins(51));
        write(&dir, "atomic", "KBvKP", Kind::Dtw, second_wins);
        write(&dir, "atomic", "KRvKP", Kind::Wdl, |_, _| 0);
        // Tables that say less than is true, as the new queen's win or loss is as long
        write(&dir, "atomic", "KNvKP", Kind::Dtw, |_, _| 0);
        write(&dir, "atomic", "KQvKN", Kind::Dtw, first_wins(60));
        write(&dir, "atomic", "KQvKN", Kind::Wdl, cursed);
        write(&dir, "atomic", "KQvKP", Kind::Dtw, first_wins(9));
        write(&dir, "atomic", "KQvKQ", Kind::Dtw, |_, _| 2 * 60 + 1);
        write(&dir, "atomic", "KQvKQ", Kind::Wdl, |_, _| 1);
        let tables = Tables::<Atomic>::new(dir.to_str().unwrap());
        for (fen, sign, by_rule) in [
            ("7k/8/8/8/8/8/Q7/K7 w - - 0 1", 1, Some(WDL_WIN)),
            ("7k/8/8/8/8/8/Q7/K7 b - - 0 1", -1, Some(WDL_LOSS)),
            ("7k/8/8/8/8/8/R7/K7 w - - 0 1", 1, None),
            ("7k/8/8/8/8/8/R7/K7 b - - 0 1", -1, None),
            ("7k/8/8/8/8/8/B7/K7 w - - 0 1", 1, Some(WDL_CURSED_WIN)),
            ("7k/8/8/8/8/8/B7/K7 b - - 0 1", -1, Some(WDL_BLESSED_LOSS)),
            ("7k/8/8/8/8/8/8/K7 b - - 0 1", 0, Some(WDL_DRAW)),
            // The new queen's win is cursed, and what else there is may be better.
            ("6bk/P7/8/8/8/8/8/K7 w - - 0 1", 1, None),
            // The new queen's win may stand, and all else draws.
            ("7k/P5r1/8/8/8/8/8/K7 w - - 0 1", 1, None),
            // The new queen's win is cursed, and another may stand that is no quicker.
            ("6nk/P7/8/8/8/8/8/K7 w - - 0 1", 1, None),
            // With a new queen it is lost, and another move may last until the draw.
            ("6qk/P7/8/8/8/8/8/K7 w - - 0 1", -1, None),
        ] {
            let told = [false, true].map(|rule50| {
                let mut state = ProbeState::Ok;
                let wdl = tables.probe_wdl(&mut atomic(fen), rule50, &mut state);
                (state != ProbeState::Fail).then_some(wdl)
            });
            assert_eq!(told, [Some(2 * sign), by_rule], "{fen}");
        }
        // The count so far shortens what the rule leaves.
        let stands = |fen: &str, rule50| tables.probe_dtw(&mut atomic(fen), 0, rule50).unwrap();
        assert_eq!(
            stands("7k/8/8/8/8/8/Q7/K7 w - - 1 1", true),
            (mate_in(99), true)
        );
        assert_eq!(
            stands("7k/8/8/8/8/8/Q7/K7 w - - 2 1", true),
            (mate_in(99), false)
        );
        assert_eq!(
            stands("7k/8/8/8/8/8/Q7/K7 w - - 2 1", false),
            (mate_in(99), true)
        );

        drop(tables);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Without DTZ tables, a win on the board that is too long for the 50-move rule
    /// counts if an outcome says that it stands. What begins the rule's count anew
    /// comes first, even if it takes longer, then what may stand and what is cursed.
    #[test]
    fn a_long_win_on_the_board_goes_by_its_outcome() {
        let dir = test_directory("varibases-board");
        for (ending, moves) in [("KPvK", 59), ("KQvK", 60), ("KBvK", 61), ("KRvK", 70)] {
            write(&dir, "atomic", ending, Kind::Dtw, first_wins(moves));
        }
        write(&dir, "atomic", "KNvK", Kind::Dtw, |_, _| 0);
        let outcome = |ending, cursed| {
            let value = |to_move: usize, _| 1 + 2 * u16::from(cursed) + to_move as u16;
            write(&dir, "atomic", ending, Kind::Wdl, value);
        };
        outcome("KQvK", true);
        outcome("KRvK", false);
        let perhaps = VALUE_DRAW + 2;
        for king in [perhaps, VALUE_TB] {
            if king == VALUE_TB {
                outcome("KPvK", false);
            }
            let tables = Tables::<Atomic>::new(dir.to_str().unwrap());
            let mut pos = atomic("7k/P7/8/8/8/8/8/K7 w - - 0 1");
            let moves = MoveList::new::<ALL>(&pos);
            let mut moves: Vec<_> = moves.iter().copied().map(RootMove::new).collect();
            let options = SyzygyOptions::default();
            let config = tables.rank_root_moves(&options, &mut pos, &mut moves, true, &|| false);
            assert!(config.root_in_tb && !config.dtz_ranked);
            let ranked = moves
                .iter()
                .map(|m| (move_to_uci(m.pv[0], false), m.tb_score));
            let mut ranked: Vec<_> = ranked.collect();
            ranked[1..4].sort();
            let expected = [
                ("a7a8r", VALUE_TB),
                ("a1a2", king),
                ("a1b1", king),
                ("a1b2", king),
                ("a7a8b", perhaps),
                ("a7a8q", perhaps),
                ("a7a8n", VALUE_DRAW),
            ];
            assert_eq!(ranked, expected.map(|(m, score)| (m.to_owned(), score)));
            // Only the king's moves are as good as each other.
            let mut ranks: Vec<_> = moves.iter().map(|m| m.tb_rank).collect();
            ranks.dedup();
            assert_eq!(ranks.len(), 5, "{ranks:?}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// With every kind of table a win on the board that comes late for the 50-move
    /// rule counts as it stands: longer than without it, or as a draw. DTZ tables
    /// without the lengths tell no more than who wins.
    #[test]
    fn a_late_win_on_the_board_goes_by_every_kind_of_table() {
        let dir = test_directory("varibases-late");
        for (ending, moves) in [("KPvK", 20), ("KQvK", 45)] {
            write(&dir, "atomic", ending, Kind::Dtw, first_wins(moves));
            write(&dir, "atomic", ending, Kind::Wdl, |to_move, _| {
                1 + to_move as u16
            });
        }
        write(&dir, "atomic", "KNvK", Kind::Dtw, |_, _| 0);
        write(&dir, "atomic", "KNvK", Kind::Wdl, |_, _| 0);
        // The pawn's side wins at its own turns, or by the losses at the other's.
        write_places(&dir, "atomic", "KPvK", Kind::Dtz, &[0], |_, _| 22);
        write_steps(&dir, "atomic", "KPvK");

        // The king may step before the pawn, and then the table tells the plies.
        let board = |count| atomic(&format!("8/Pk6/8/8/8/8/8/K7 w - - {count} 100"));
        let ranked = |count| {
            let tables = Tables::<Atomic>::new(dir.to_str().unwrap());
            let mut pos = board(count);
            let moves = MoveList::new::<ALL>(&pos);
            let moves = moves.iter().copied().map(RootMove::new);
            let mut moves: Vec<_> = moves
                .filter(|m| ["a1b1", "a7a8n", "a7a8q"].contains(&&*move_to_uci(m.pv[0], false)))
                .collect();
            let options = SyzygyOptions::default();
            let config = tables.rank_root_moves(&options, &mut pos, &mut moves, true, &|| false);
            assert!(config.root_in_tb && config.dtz_ranked);
            let ranked = moves.iter();
            let ranked = ranked.map(|m| (move_to_uci(m.pv[0], false), m.tb_score));
            ranked.collect::<Vec<_>>()
        };
        let expected = |all: [(&str, Value); 3]| all.map(|(m, score)| (m.to_owned(), score));
        let (queen, knight) = (("a7a8q", mate_in(91)), ("a7a8n", VALUE_DRAW));
        for (count, plies) in [(59, 41), (66, 41), (67, 43), (72, 43), (73, 47), (76, 47)] {
            let king = ("a1b1", mate_in(plies));
            assert_eq!(ranked(count), expected([king, queen, knight]), "{count}");
        }
        let king = ("a1b1", VALUE_DRAW + 2);
        assert_eq!(ranked(77), expected([queen, king, knight]));

        std::fs::remove_file(dir.join("KPvK.atomic.dtw50.vbt")).unwrap();
        let (queen, king) = (("a7a8q", VALUE_TB), ("a1b1", VALUE_TB));
        assert_eq!(ranked(67), expected([queen, king, knight]));

        // Of a win that the rule draws the tables tell no plies.
        write(&dir, "atomic", "KPvK", Kind::Wdl, |to_move, _| {
            3 + to_move as u16
        });
        let tables = Tables::<Atomic>::new(dir.to_str().unwrap());
        for (side, dtz) in [("w", 101), ("b", -101)] {
            let mut pos = atomic(&format!("8/1k6/8/8/8/8/P7/K7 {side} - - 0 1"));
            let mut state = ProbeState::Fail;
            assert_eq!(tables.probe_dtz(&mut pos, &mut state), dtz);
            assert_eq!(state, ProbeState::Ok);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
