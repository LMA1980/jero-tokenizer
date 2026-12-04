//! Full `HuggingFace` `tokenizer.json` parser, normalizer/pre-tokenizer/post-processor pipeline,
//! `WordPiece` / BPE / Unigram encoders, pair encoding (`token_type_ids`), and decoder.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use jero_core::K3Error;
use regex::Regex;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::gpt2_bpe::{bpe_merge_priority, gpt2_bytes_to_unicode, gpt2_piece_to_raw_bytes};
use crate::pretokenizer::{PreTokenizerKind, split_pretokens};
use crate::unigram::{UnigramVocab, encode_unigram_viterbi};
use crate::{
    ChatTemplate, SpecialTokens, TokenType, Tokenizer, deduplicate_leading_bos,
    is_functional_action_token, parse_hex_byte_token,
};

/// Unicode General Category `Mn` (`Nonspacing_Mark`) inclusive codepoint ranges.
const MN_RANGES: &[(u32, u32)] = &[
    (0x0300, 0x036F),
    (0x0483, 0x0487),
    (0x0591, 0x05BD),
    (0x05BF, 0x05BF),
    (0x05C1, 0x05C2),
    (0x05C4, 0x05C5),
    (0x05C7, 0x05C7),
    (0x0610, 0x061A),
    (0x064B, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06DC),
    (0x06DF, 0x06E4),
    (0x06E7, 0x06E8),
    (0x06EA, 0x06ED),
    (0x0711, 0x0711),
    (0x0730, 0x074A),
    (0x07A6, 0x07B0),
    (0x07EB, 0x07F3),
    (0x07FD, 0x07FD),
    (0x0816, 0x0819),
    (0x081B, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082D),
    (0x0859, 0x085B),
    (0x0897, 0x089F),
    (0x08CA, 0x08E1),
    (0x08E3, 0x0902),
    (0x093A, 0x093A),
    (0x093C, 0x093C),
    (0x0941, 0x0948),
    (0x094D, 0x094D),
    (0x0951, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0981),
    (0x09BC, 0x09BC),
    (0x09C1, 0x09C4),
    (0x09CD, 0x09CD),
    (0x09E2, 0x09E3),
    (0x09FE, 0x09FE),
    (0x0A01, 0x0A02),
    (0x0A3C, 0x0A3C),
    (0x0A41, 0x0A42),
    (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51),
    (0x0A70, 0x0A71),
    (0x0A75, 0x0A75),
    (0x0A81, 0x0A82),
    (0x0ABC, 0x0ABC),
    (0x0AC1, 0x0AC5),
    (0x0AC7, 0x0AC8),
    (0x0ACD, 0x0ACD),
    (0x0AE2, 0x0AE3),
    (0x0AFA, 0x0AFF),
    (0x0B01, 0x0B01),
    (0x0B3C, 0x0B3C),
    (0x0B3F, 0x0B3F),
    (0x0B41, 0x0B44),
    (0x0B4D, 0x0B4D),
    (0x0B55, 0x0B56),
    (0x0B62, 0x0B63),
    (0x0B82, 0x0B82),
    (0x0BC0, 0x0BC0),
    (0x0BCD, 0x0BCD),
    (0x0C00, 0x0C00),
    (0x0C04, 0x0C04),
    (0x0C3C, 0x0C3C),
    (0x0C3E, 0x0C40),
    (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D),
    (0x0C55, 0x0C56),
    (0x0C62, 0x0C63),
    (0x0C81, 0x0C81),
    (0x0CBC, 0x0CBC),
    (0x0CBF, 0x0CBF),
    (0x0CC6, 0x0CC6),
    (0x0CCC, 0x0CCD),
    (0x0CE2, 0x0CE3),
    (0x0D00, 0x0D01),
    (0x0D3B, 0x0D3C),
    (0x0D41, 0x0D44),
    (0x0D4D, 0x0D4D),
    (0x0D62, 0x0D63),
    (0x0D81, 0x0D81),
    (0x0DCA, 0x0DCA),
    (0x0DD2, 0x0DD4),
    (0x0DD6, 0x0DD6),
    (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E),
    (0x0EB1, 0x0EB1),
    (0x0EB4, 0x0EBC),
    (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19),
    (0x0F35, 0x0F35),
    (0x0F37, 0x0F37),
    (0x0F39, 0x0F39),
    (0x0F71, 0x0F7E),
    (0x0F80, 0x0F84),
    (0x0F86, 0x0F87),
    (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC),
    (0x0FC6, 0x0FC6),
    (0x102D, 0x1030),
    (0x1032, 0x1037),
    (0x1039, 0x103A),
    (0x103D, 0x103E),
    (0x1058, 0x1059),
    (0x105E, 0x1060),
    (0x1071, 0x1074),
    (0x1082, 0x1082),
    (0x1085, 0x1086),
    (0x108D, 0x108D),
    (0x109D, 0x109D),
    (0x135D, 0x135F),
    (0x1712, 0x1714),
    (0x1732, 0x1733),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17B4, 0x17B5),
    (0x17B7, 0x17BD),
    (0x17C6, 0x17C6),
    (0x17C9, 0x17D3),
    (0x17DD, 0x17DD),
    (0x180B, 0x180D),
    (0x180F, 0x180F),
    (0x1885, 0x1886),
    (0x18A9, 0x18A9),
    (0x1920, 0x1922),
    (0x1927, 0x1928),
    (0x1932, 0x1932),
    (0x1939, 0x193B),
    (0x1A17, 0x1A18),
    (0x1A1B, 0x1A1B),
    (0x1A56, 0x1A56),
    (0x1A58, 0x1A5E),
    (0x1A60, 0x1A60),
    (0x1A62, 0x1A62),
    (0x1A65, 0x1A6C),
    (0x1A73, 0x1A7C),
    (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ABD),
    (0x1ABF, 0x1ADD),
    (0x1AE0, 0x1AEB),
    (0x1B00, 0x1B03),
    (0x1B34, 0x1B34),
    (0x1B36, 0x1B3A),
    (0x1B3C, 0x1B3C),
    (0x1B42, 0x1B42),
    (0x1B6B, 0x1B73),
    (0x1B80, 0x1B81),
    (0x1BA2, 0x1BA5),
    (0x1BA8, 0x1BA9),
    (0x1BAB, 0x1BAD),
    (0x1BE6, 0x1BE6),
    (0x1BE8, 0x1BE9),
    (0x1BED, 0x1BED),
    (0x1BEF, 0x1BF1),
    (0x1C2C, 0x1C33),
    (0x1C36, 0x1C37),
    (0x1CD0, 0x1CD2),
    (0x1CD4, 0x1CE0),
    (0x1CE2, 0x1CE8),
    (0x1CED, 0x1CED),
    (0x1CF4, 0x1CF4),
    (0x1CF8, 0x1CF9),
    (0x1DC0, 0x1DFF),
    (0x20D0, 0x20DC),
    (0x20E1, 0x20E1),
    (0x20E5, 0x20F0),
    (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F),
    (0x2DE0, 0x2DFF),
    (0x302A, 0x302D),
    (0x3099, 0x309A),
    (0xA66F, 0xA66F),
    (0xA674, 0xA67D),
    (0xA69E, 0xA69F),
    (0xA6F0, 0xA6F1),
    (0xA802, 0xA802),
    (0xA806, 0xA806),
    (0xA80B, 0xA80B),
    (0xA825, 0xA826),
    (0xA82C, 0xA82C),
    (0xA8C4, 0xA8C5),
    (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF),
    (0xA926, 0xA92D),
    (0xA947, 0xA951),
    (0xA980, 0xA982),
    (0xA9B3, 0xA9B3),
    (0xA9B6, 0xA9B9),
    (0xA9BC, 0xA9BD),
    (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA2E),
    (0xAA31, 0xAA32),
    (0xAA35, 0xAA36),
    (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4C),
    (0xAA7C, 0xAA7C),
    (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABF),
    (0xAAC1, 0xAAC1),
    (0xAAEC, 0xAAED),
    (0xAAF6, 0xAAF6),
    (0xABE5, 0xABE5),
    (0xABE8, 0xABE8),
    (0xABED, 0xABED),
    (0xFB1E, 0xFB1E),
    (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F),
    (0x101FD, 0x101FD),
    (0x102E0, 0x102E0),
    (0x10376, 0x1037A),
    (0x10A01, 0x10A03),
    (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F),
    (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F),
    (0x10AE5, 0x10AE6),
    (0x10D24, 0x10D27),
    (0x10D69, 0x10D6D),
    (0x10EAB, 0x10EAC),
    (0x10EFA, 0x10EFF),
    (0x10F46, 0x10F50),
    (0x10F82, 0x10F85),
    (0x11001, 0x11001),
    (0x11038, 0x11046),
    (0x11070, 0x11070),
    (0x11073, 0x11074),
    (0x1107F, 0x11081),
    (0x110B3, 0x110B6),
    (0x110B9, 0x110BA),
    (0x110C2, 0x110C2),
    (0x11100, 0x11102),
    (0x11127, 0x1112B),
    (0x1112D, 0x11134),
    (0x11173, 0x11173),
    (0x11180, 0x11181),
    (0x111B6, 0x111BE),
    (0x111C9, 0x111CC),
    (0x111CF, 0x111CF),
    (0x1122F, 0x11231),
    (0x11234, 0x11234),
    (0x11236, 0x11237),
    (0x1123E, 0x1123E),
    (0x11241, 0x11241),
    (0x112DF, 0x112DF),
    (0x112E3, 0x112EA),
    (0x11300, 0x11301),
    (0x1133B, 0x1133C),
    (0x11340, 0x11340),
    (0x11366, 0x1136C),
    (0x11370, 0x11374),
    (0x113BB, 0x113C0),
    (0x113CE, 0x113CE),
    (0x113D0, 0x113D0),
    (0x113D2, 0x113D2),
    (0x113E1, 0x113E2),
    (0x11438, 0x1143F),
    (0x11442, 0x11444),
    (0x11446, 0x11446),
    (0x1145E, 0x1145E),
    (0x114B3, 0x114B8),
    (0x114BA, 0x114BA),
    (0x114BF, 0x114C0),
    (0x114C2, 0x114C3),
    (0x115B2, 0x115B5),
    (0x115BC, 0x115BD),
    (0x115BF, 0x115C0),
    (0x115DC, 0x115DD),
    (0x11633, 0x1163A),
    (0x1163D, 0x1163D),
    (0x1163F, 0x11640),
    (0x116AB, 0x116AB),
    (0x116AD, 0x116AD),
    (0x116B0, 0x116B5),
    (0x116B7, 0x116B7),
    (0x1171D, 0x1171D),
    (0x1171F, 0x1171F),
    (0x11722, 0x11725),
    (0x11727, 0x1172B),
    (0x1182F, 0x11837),
    (0x11839, 0x1183A),
    (0x1193B, 0x1193C),
    (0x1193E, 0x1193E),
    (0x11943, 0x11943),
    (0x119D4, 0x119D7),
    (0x119DA, 0x119DB),
    (0x119E0, 0x119E0),
    (0x11A01, 0x11A0A),
    (0x11A33, 0x11A38),
    (0x11A3B, 0x11A3E),
    (0x11A47, 0x11A47),
    (0x11A51, 0x11A56),
    (0x11A59, 0x11A5B),
    (0x11A8A, 0x11A96),
    (0x11A98, 0x11A99),
    (0x11B60, 0x11B60),
    (0x11B62, 0x11B64),
    (0x11B66, 0x11B66),
    (0x11C30, 0x11C36),
    (0x11C38, 0x11C3D),
    (0x11C3F, 0x11C3F),
    (0x11C92, 0x11CA7),
    (0x11CAA, 0x11CB0),
    (0x11CB2, 0x11CB3),
    (0x11CB5, 0x11CB6),
    (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A),
    (0x11D3C, 0x11D3D),
    (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47),
    (0x11D90, 0x11D91),
    (0x11D95, 0x11D95),
    (0x11D97, 0x11D97),
    (0x11EF3, 0x11EF4),
    (0x11F00, 0x11F01),
    (0x11F36, 0x11F3A),
    (0x11F40, 0x11F40),
    (0x11F42, 0x11F42),
    (0x11F5A, 0x11F5A),
    (0x13440, 0x13440),
    (0x13447, 0x13455),
    (0x1611E, 0x16129),
    (0x1612D, 0x1612F),
    (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36),
    (0x16F4F, 0x16F4F),
    (0x16F8F, 0x16F92),
    (0x16FE4, 0x16FE4),
    (0x1BC9D, 0x1BC9E),
    (0x1CF00, 0x1CF2D),
    (0x1CF30, 0x1CF46),
    (0x1D167, 0x1D169),
    (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B),
    (0x1D1AA, 0x1D1AD),
    (0x1D242, 0x1D244),
    (0x1DA00, 0x1DA36),
    (0x1DA3B, 0x1DA6C),
    (0x1DA75, 0x1DA75),
    (0x1DA84, 0x1DA84),
    (0x1DA9B, 0x1DA9F),
    (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006),
    (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A),
    (0x1E08F, 0x1E08F),
    (0x1E130, 0x1E136),
    (0x1E2AE, 0x1E2AE),
    (0x1E2EC, 0x1E2EF),
    (0x1E4EC, 0x1E4EF),
    (0x1E5EE, 0x1E5EF),
    (0x1E6E3, 0x1E6E3),
    (0x1E6E6, 0x1E6E6),
    (0x1E6EE, 0x1E6EF),
    (0x1E6F5, 0x1E6F5),
    (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A),
    (0xE0100, 0xE01EF),
];

/// Unicode General Category `P` (Punctuation) inclusive codepoint ranges.
const PUNCT_RANGES: &[(u32, u32)] = &[
    (0x0021, 0x0023),
    (0x0025, 0x002A),
    (0x002C, 0x002F),
    (0x003A, 0x003B),
    (0x003F, 0x0040),
    (0x005B, 0x005D),
    (0x005F, 0x005F),
    (0x007B, 0x007B),
    (0x007D, 0x007D),
    (0x00A1, 0x00A1),
    (0x00A7, 0x00A7),
    (0x00AB, 0x00AB),
    (0x00B6, 0x00B7),
    (0x00BB, 0x00BB),
    (0x00BF, 0x00BF),
    (0x037E, 0x037E),
    (0x0387, 0x0387),
    (0x055A, 0x055F),
    (0x0589, 0x058A),
    (0x05BE, 0x05BE),
    (0x05C0, 0x05C0),
    (0x05C3, 0x05C3),
    (0x05C6, 0x05C6),
    (0x05F3, 0x05F4),
    (0x0609, 0x060A),
    (0x060C, 0x060D),
    (0x061B, 0x061B),
    (0x061D, 0x061F),
    (0x066A, 0x066D),
    (0x06D4, 0x06D4),
    (0x0700, 0x070D),
    (0x07F7, 0x07F9),
    (0x0830, 0x083E),
    (0x085E, 0x085E),
    (0x0964, 0x0965),
    (0x0970, 0x0970),
    (0x09FD, 0x09FD),
    (0x0A76, 0x0A76),
    (0x0AF0, 0x0AF0),
    (0x0C77, 0x0C77),
    (0x0C84, 0x0C84),
    (0x0DF4, 0x0DF4),
    (0x0E4F, 0x0E4F),
    (0x0E5A, 0x0E5B),
    (0x0F04, 0x0F12),
    (0x0F14, 0x0F14),
    (0x0F3A, 0x0F3D),
    (0x0F85, 0x0F85),
    (0x0FD0, 0x0FD4),
    (0x0FD9, 0x0FDA),
    (0x104A, 0x104F),
    (0x10FB, 0x10FB),
    (0x1360, 0x1368),
    (0x1400, 0x1400),
    (0x166E, 0x166E),
    (0x169B, 0x169C),
    (0x16EB, 0x16ED),
    (0x1735, 0x1736),
    (0x17D4, 0x17D6),
    (0x17D8, 0x17DA),
    (0x1800, 0x180A),
    (0x1944, 0x1945),
    (0x1A1E, 0x1A1F),
    (0x1AA0, 0x1AA6),
    (0x1AA8, 0x1AAD),
    (0x1B4E, 0x1B4F),
    (0x1B5A, 0x1B60),
    (0x1B7D, 0x1B7F),
    (0x1BFC, 0x1BFF),
    (0x1C3B, 0x1C3F),
    (0x1C7E, 0x1C7F),
    (0x1CC0, 0x1CC7),
    (0x1CD3, 0x1CD3),
    (0x2010, 0x2027),
    (0x2030, 0x2043),
    (0x2045, 0x2051),
    (0x2053, 0x205E),
    (0x207D, 0x207E),
    (0x208D, 0x208E),
    (0x2308, 0x230B),
    (0x2329, 0x232A),
    (0x2768, 0x2775),
    (0x27C5, 0x27C6),
    (0x27E6, 0x27EF),
    (0x2983, 0x2998),
    (0x29D8, 0x29DB),
    (0x29FC, 0x29FD),
    (0x2CF9, 0x2CFC),
    (0x2CFE, 0x2CFF),
    (0x2D70, 0x2D70),
    (0x2E00, 0x2E2E),
    (0x2E30, 0x2E4F),
    (0x2E52, 0x2E5D),
    (0x3001, 0x3003),
    (0x3008, 0x3011),
    (0x3014, 0x301F),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x30A0, 0x30A0),
    (0x30FB, 0x30FB),
    (0xA4FE, 0xA4FF),
    (0xA60D, 0xA60F),
    (0xA673, 0xA673),
    (0xA67E, 0xA67E),
    (0xA6F2, 0xA6F7),
    (0xA874, 0xA877),
    (0xA8CE, 0xA8CF),
    (0xA8F8, 0xA8FA),
    (0xA8FC, 0xA8FC),
    (0xA92E, 0xA92F),
    (0xA95F, 0xA95F),
    (0xA9C1, 0xA9CD),
    (0xA9DE, 0xA9DF),
    (0xAA5C, 0xAA5F),
    (0xAADE, 0xAADF),
    (0xAAF0, 0xAAF1),
    (0xABEB, 0xABEB),
    (0xFD3E, 0xFD3F),
    (0xFE10, 0xFE19),
    (0xFE30, 0xFE52),
    (0xFE54, 0xFE61),
    (0xFE63, 0xFE63),
    (0xFE68, 0xFE68),
    (0xFE6A, 0xFE6B),
    (0xFF01, 0xFF03),
    (0xFF05, 0xFF0A),
    (0xFF0C, 0xFF0F),
    (0xFF1A, 0xFF1B),
    (0xFF1F, 0xFF20),
    (0xFF3B, 0xFF3D),
    (0xFF3F, 0xFF3F),
    (0xFF5B, 0xFF5B),
    (0xFF5D, 0xFF5D),
    (0xFF5F, 0xFF65),
    (0x10100, 0x10102),
    (0x1039F, 0x1039F),
    (0x103D0, 0x103D0),
    (0x1056F, 0x1056F),
    (0x10857, 0x10857),
    (0x1091F, 0x1091F),
    (0x1093F, 0x1093F),
    (0x10A50, 0x10A58),
    (0x10A7F, 0x10A7F),
    (0x10AF0, 0x10AF6),
    (0x10B39, 0x10B3F),
    (0x10B99, 0x10B9C),
    (0x10D6E, 0x10D6E),
    (0x10EAD, 0x10EAD),
    (0x10ED0, 0x10ED0),
    (0x10F55, 0x10F59),
    (0x10F86, 0x10F89),
    (0x11047, 0x1104D),
    (0x110BB, 0x110BC),
    (0x110BE, 0x110C1),
    (0x11140, 0x11143),
    (0x11174, 0x11175),
    (0x111C5, 0x111C8),
    (0x111CD, 0x111CD),
    (0x111DB, 0x111DB),
    (0x111DD, 0x111DF),
    (0x11238, 0x1123D),
    (0x112A9, 0x112A9),
    (0x113D4, 0x113D5),
    (0x113D7, 0x113D8),
    (0x1144B, 0x1144F),
    (0x1145A, 0x1145B),
    (0x1145D, 0x1145D),
    (0x114C6, 0x114C6),
    (0x115C1, 0x115D7),
    (0x11641, 0x11643),
    (0x11660, 0x1166C),
    (0x116B9, 0x116B9),
    (0x1173C, 0x1173E),
    (0x1183B, 0x1183B),
    (0x11944, 0x11946),
    (0x119E2, 0x119E2),
    (0x11A3F, 0x11A46),
    (0x11A9A, 0x11A9C),
    (0x11A9E, 0x11AA2),
    (0x11B00, 0x11B09),
    (0x11BE1, 0x11BE1),
    (0x11C41, 0x11C45),
    (0x11C70, 0x11C71),
    (0x11EF7, 0x11EF8),
    (0x11F43, 0x11F4F),
    (0x11FFF, 0x11FFF),
    (0x12470, 0x12474),
    (0x12FF1, 0x12FF2),
    (0x16A6E, 0x16A6F),
    (0x16AF5, 0x16AF5),
    (0x16B37, 0x16B3B),
    (0x16B44, 0x16B44),
    (0x16D6D, 0x16D6F),
    (0x16E97, 0x16E9A),
    (0x16FE2, 0x16FE2),
    (0x1BC9F, 0x1BC9F),
    (0x1DA87, 0x1DA8B),
    (0x1E5FF, 0x1E5FF),
    (0x1E95E, 0x1E95F),
];

fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_nonspacing_mark(ch: char) -> bool {
    in_ranges(u32::from(ch), MN_RANGES)
}

fn is_bert_punctuation(ch: char) -> bool {
    let cp = u32::from(ch);
    matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126) || in_ranges(cp, PUNCT_RANGES)
}

fn is_chinese_char(ch: char) -> bool {
    matches!(
        u32::from(ch),
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn is_bert_control(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    ch == '\0' || ch == '\u{FFFD}' || ch.is_control()
}

fn is_bert_whitespace(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r') || ch.is_whitespace()
}

fn cap_err(reason: impl Into<String>) -> K3Error {
    K3Error::CapabilityMismatch {
        architecture: "tokenizer".to_owned(),
        reason: reason.into(),
    }
}

/// Tokenized encoding output including token IDs, segment (`token_type_ids`), attention mask,
/// and special-tokens mask for single sequences and query-document pairs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HfEncoding {
    /// Vocabulary token IDs.
    pub ids: Vec<u32>,
    /// Segment IDs (`0` for sequence A / single input, `1` for sequence B in pair inputs).
    pub type_ids: Vec<u32>,
    /// Attention mask (`1` for every real token).
    pub attention_mask: Vec<u32>,
    /// Mask with `1` for added/special template tokens and `0` for content tokens.
    pub special_tokens_mask: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MatchBoundary {
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AddedToken {
    id: u32,
    content: String,
    boundary: MatchBoundary,
    normalized: bool,
    special: bool,
}

#[derive(Debug, Clone)]
enum Pattern {
    Literal(String),
    Regex(Regex),
}

impl Pattern {
    fn from_json(val: &Value) -> Result<Self, K3Error> {
        if let Some(s) = val.get("String").and_then(Value::as_str) {
            return Ok(Self::Literal(s.to_owned()));
        }
        if let Some(r) = val.get("Regex").and_then(Value::as_str) {
            let compiled = Regex::new(r)
                .map_err(|e| cap_err(format!("invalid HuggingFace regex '{r}': {e}")))?;
            return Ok(Self::Regex(compiled));
        }
        Err(cap_err("pattern must contain 'String' or 'Regex'"))
    }
}

#[derive(Debug, Clone)]
enum HfNormalizer {
    Lowercase,
    Nfc,
    Nfkc,
    Nfd,
    Nfkd,
    StripAccents,
    Bert {
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: Option<bool>,
        lowercase: bool,
    },
    Prepend(String),
    Replace {
        pattern: Pattern,
        content: String,
    },
    Strip {
        strip_left: bool,
        strip_right: bool,
    },
    PrecompiledFallback,
    Sequence(Vec<HfNormalizer>),
}

impl HfNormalizer {
    fn from_json(val: &Value) -> Result<Option<Self>, K3Error> {
        if val.is_null() {
            return Ok(None);
        }
        let ty = val
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| cap_err("normalizer entry missing 'type'"))?;

        let parsed = match ty {
            "Lowercase" => Self::Lowercase,
            "NFC" => Self::Nfc,
            "NFKC" => Self::Nfkc,
            "NFD" => Self::Nfd,
            "NFKD" => Self::Nfkd,
            "StripAccents" => Self::StripAccents,
            "BertNormalizer" => Self::Bert {
                clean_text: val
                    .get("clean_text")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                handle_chinese_chars: val
                    .get("handle_chinese_chars")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                strip_accents: val.get("strip_accents").and_then(Value::as_bool),
                lowercase: val
                    .get("lowercase")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            },
            "Prepend" => Self::Prepend(
                val.get("prepend")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            ),
            "Replace" => Self::Replace {
                pattern: Pattern::from_json(
                    val.get("pattern")
                        .ok_or_else(|| cap_err("Replace normalizer missing 'pattern'"))?,
                )?,
                content: val
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "Strip" => Self::Strip {
                strip_left: val
                    .get("strip_left")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                strip_right: val
                    .get("strip_right")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            },
            "Precompiled" => Self::PrecompiledFallback,
            "Sequence" => {
                let items = val
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| cap_err("Sequence normalizer missing 'normalizers' array"))?;
                let mut children = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(child) = Self::from_json(item)? {
                        children.push(child);
                    }
                }
                Self::Sequence(children)
            }
            other => {
                return Err(cap_err(format!("unsupported normalizer type '{other}'")));
            }
        };
        Ok(Some(parsed))
    }

    fn normalize(&self, input: &str) -> String {
        match self {
            Self::Lowercase => input.to_lowercase(),
            Self::Nfc => input.nfc().collect(),
            Self::Nfkc | Self::PrecompiledFallback => input.nfkc().collect(),
            Self::Nfd => input.nfd().collect(),
            Self::Nfkd => input.nfkd().collect(),
            Self::StripAccents => input.nfd().filter(|&c| !is_nonspacing_mark(c)).collect(),
            Self::Bert {
                clean_text,
                handle_chinese_chars,
                strip_accents,
                lowercase,
            } => {
                let mut buf = String::with_capacity(input.len());
                if *clean_text {
                    for ch in input.chars() {
                        if is_bert_control(ch) {
                            continue;
                        }
                        if is_bert_whitespace(ch) {
                            buf.push(' ');
                        } else {
                            buf.push(ch);
                        }
                    }
                } else {
                    buf.push_str(input);
                }
                if *handle_chinese_chars {
                    let mut spaced = String::with_capacity(buf.len());
                    for ch in buf.chars() {
                        if is_chinese_char(ch) {
                            spaced.push(' ');
                            spaced.push(ch);
                            spaced.push(' ');
                        } else {
                            spaced.push(ch);
                        }
                    }
                    buf = spaced;
                }
                if *lowercase {
                    buf = buf.to_lowercase();
                }
                if strip_accents.unwrap_or(*lowercase) {
                    buf = buf.nfd().filter(|&c| !is_nonspacing_mark(c)).collect();
                }
                buf
            }
            Self::Prepend(prefix) => {
                if input.is_empty() {
                    String::new()
                } else {
                    let mut out = String::with_capacity(prefix.len() + input.len());
                    out.push_str(prefix);
                    out.push_str(input);
                    out
                }
            }
            Self::Replace { pattern, content } => match pattern {
                Pattern::Literal(pat) => input.replace(pat, content),
                Pattern::Regex(re) => re.replace_all(input, content.as_str()).into_owned(),
            },
            Self::Strip {
                strip_left,
                strip_right,
            } => match (*strip_left, *strip_right) {
                (true, true) => input.trim().to_owned(),
                (true, false) => input.trim_start().to_owned(),
                (false, true) => input.trim_end().to_owned(),
                (false, false) => input.to_owned(),
            },
            Self::Sequence(steps) => {
                let mut cur = input.to_owned();
                for step in steps {
                    cur = step.normalize(&cur);
                }
                cur
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitBehavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

impl SplitBehavior {
    fn parse(raw: Option<&str>) -> Result<Self, K3Error> {
        match raw.unwrap_or("Isolated") {
            "Removed" => Ok(Self::Removed),
            "Isolated" => Ok(Self::Isolated),
            "MergedWithPrevious" => Ok(Self::MergedWithPrevious),
            "MergedWithNext" => Ok(Self::MergedWithNext),
            "Contiguous" => Ok(Self::Contiguous),
            other => Err(cap_err(format!("unsupported Split behavior '{other}'"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrependScheme {
    Always,
    First,
    Never,
}

impl PrependScheme {
    fn from_json(val: &Value) -> Self {
        if let Some(scheme) = val.get("prepend_scheme").and_then(Value::as_str) {
            return match scheme {
                "first" | "First" => Self::First,
                "never" | "Never" => Self::Never,
                _ => Self::Always,
            };
        }
        if let Some(add_prefix) = val.get("add_prefix_space").and_then(Value::as_bool) {
            return if add_prefix {
                Self::Always
            } else {
                Self::Never
            };
        }
        Self::Always
    }
}

#[derive(Debug, Clone)]
enum SplitPattern {
    Known(PreTokenizerKind),
    Generic(Pattern),
}

impl SplitPattern {
    fn from_json(val: &Value) -> Result<Self, K3Error> {
        if let Some(regex_str) = val.get("Regex").and_then(Value::as_str) {
            if let Some(known) = classify_lookahead_bpe_regex(regex_str) {
                return Ok(Self::Known(known));
            }
        }
        Pattern::from_json(val).map(Self::Generic)
    }
}

fn classify_lookahead_bpe_regex(regex_str: &str) -> Option<PreTokenizerKind> {
    if regex_str.contains("\\p{N}{1,3}")
        && (regex_str.contains("(?i:'s|") || regex_str.contains("'s|'t|"))
    {
        return Some(PreTokenizerKind::Llama3);
    }
    if regex_str.contains("|\\p{N}|")
        && (regex_str.contains("(?i:'s|") || regex_str.contains("'s|'t|"))
    {
        return Some(PreTokenizerKind::Qwen2);
    }
    if regex_str.contains("\\s+(?!\\S)") && regex_str.contains("\\p{L}+") {
        return Some(PreTokenizerKind::DefaultGpt2);
    }
    None
}

#[derive(Debug, Clone)]
enum HfPreTokenizer {
    Bert,
    Whitespace,
    WhitespaceSplit,
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
    Metaspace {
        replacement: char,
        prepend_scheme: PrependScheme,
        split: bool,
    },
    Digits {
        individual_digits: bool,
    },
    Punctuation {
        behavior: SplitBehavior,
    },
    Split {
        pattern: SplitPattern,
        behavior: SplitBehavior,
        invert: bool,
    },
    Sequence(Vec<HfPreTokenizer>),
}

impl HfPreTokenizer {
    fn from_json(val: &Value) -> Result<Option<Self>, K3Error> {
        if val.is_null() {
            return Ok(None);
        }
        let ty = val
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| cap_err("pre_tokenizer entry missing 'type'"))?;

        let parsed = match ty {
            "BertPreTokenizer" => Self::Bert,
            "Whitespace" => Self::Whitespace,
            "WhitespaceSplit" => Self::WhitespaceSplit,
            "ByteLevel" => Self::ByteLevel {
                add_prefix_space: val
                    .get("add_prefix_space")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                use_regex: val
                    .get("use_regex")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            },
            "Metaspace" => {
                let replacement = val
                    .get("replacement")
                    .and_then(Value::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or('\u{2581}');
                Self::Metaspace {
                    replacement,
                    prepend_scheme: PrependScheme::from_json(val),
                    split: val.get("split").and_then(Value::as_bool).unwrap_or(true),
                }
            }
            "Digits" => Self::Digits {
                individual_digits: val
                    .get("individual_digits")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            },
            "Punctuation" => Self::Punctuation {
                behavior: SplitBehavior::parse(val.get("behavior").and_then(Value::as_str))?,
            },
            "Split" => Self::Split {
                pattern: SplitPattern::from_json(
                    val.get("pattern")
                        .ok_or_else(|| cap_err("Split pre_tokenizer missing 'pattern'"))?,
                )?,
                behavior: SplitBehavior::parse(val.get("behavior").and_then(Value::as_str))?,
                invert: val.get("invert").and_then(Value::as_bool).unwrap_or(false),
            },
            "Sequence" => {
                let items = val
                    .get("pretokenizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| cap_err("Sequence pre_tokenizer missing 'pretokenizers'"))?;
                let mut children = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(child) = Self::from_json(item)? {
                        children.push(child);
                    }
                }
                Self::Sequence(children)
            }
            other => {
                return Err(cap_err(format!("unsupported pre_tokenizer type '{other}'")));
            }
        };
        Ok(Some(parsed))
    }

    fn pre_tokenize(&self, input: &str, is_first_segment: bool) -> Vec<String> {
        if input.is_empty() {
            return Vec::new();
        }
        match self {
            Self::Bert => bert_pretokenize(input),
            Self::Whitespace => whitespace_pretokenize(input),
            Self::WhitespaceSplit => input.split_whitespace().map(str::to_owned).collect(),
            Self::ByteLevel {
                add_prefix_space,
                use_regex,
            } => {
                let mut prepared = if *add_prefix_space && !input.starts_with(' ') {
                    format!(" {input}")
                } else {
                    input.to_owned()
                };
                if prepared.is_empty() {
                    return Vec::new();
                }
                let chunks: Vec<&str> = if *use_regex {
                    split_pretokens(PreTokenizerKind::DefaultGpt2, &prepared)
                } else {
                    vec![prepared.as_str()]
                };
                let out = chunks
                    .into_iter()
                    .map(|c| gpt2_bytes_to_unicode(c.as_bytes()))
                    .collect();
                prepared.clear();
                out
            }
            Self::Metaspace {
                replacement,
                prepend_scheme,
                split,
            } => metaspace_pretokenize(
                input,
                *replacement,
                *prepend_scheme,
                *split,
                is_first_segment,
            ),
            Self::Digits { individual_digits } => digits_pretokenize(input, *individual_digits),
            Self::Punctuation { behavior } => split_by_predicate(
                input,
                |ch| {
                    let mut start = None;
                    let mut end = 0;
                    for (idx, c) in ch.char_indices() {
                        if is_bert_punctuation(c) {
                            if start.is_none() {
                                start = Some(idx);
                            }
                            end = idx + c.len_utf8();
                        } else if let Some(s) = start {
                            return Some((s, end));
                        }
                    }
                    start.map(|s| (s, end))
                },
                *behavior,
                false,
            ),
            Self::Split {
                pattern,
                behavior,
                invert,
            } => match pattern {
                SplitPattern::Known(kind) => split_pretokens(*kind, input)
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                SplitPattern::Generic(pat) => apply_split_pattern(input, pat, *behavior, *invert),
            },
            Self::Sequence(steps) => {
                let mut pieces = vec![input.to_owned()];
                for step in steps {
                    let mut next_pieces = Vec::new();
                    for (piece_idx, piece) in pieces.iter().enumerate() {
                        let first = is_first_segment && piece_idx == 0;
                        next_pieces.extend(step.pre_tokenize(piece, first));
                    }
                    pieces = next_pieces;
                }
                pieces
            }
        }
    }
}

fn bert_pretokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if is_bert_whitespace(ch) {
            if let Some(start) = word_start.take() {
                out.push(text[start..idx].to_owned());
            }
        } else if is_bert_punctuation(ch) {
            if let Some(start) = word_start.take() {
                out.push(text[start..idx].to_owned());
            }
            let end = idx + ch.len_utf8();
            out.push(text[idx..end].to_owned());
        } else if word_start.is_none() {
            word_start = Some(idx);
        }
    }
    if let Some(start) = word_start {
        out.push(text[start..].to_owned());
    }
    out
}

fn whitespace_pretokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let Some(first) = rest.chars().next() else {
            break;
        };
        if first.is_whitespace() {
            cursor += first.len_utf8();
            continue;
        }
        let is_word = first.is_alphanumeric() || first == '_';
        let mut end = 0usize;
        for (idx, ch) in rest.char_indices() {
            let ch_word = ch.is_alphanumeric() || ch == '_';
            if ch.is_whitespace() || ch_word != is_word {
                break;
            }
            end = idx + ch.len_utf8();
        }
        out.push(rest[..end].to_owned());
        cursor += end.max(1);
    }
    out
}

fn metaspace_pretokenize(
    input: &str,
    replacement: char,
    prepend_scheme: PrependScheme,
    split: bool,
    is_first_segment: bool,
) -> Vec<String> {
    let rep_str = replacement.to_string();
    let replaced = input.replace(' ', &rep_str);
    let should_prepend = match prepend_scheme {
        PrependScheme::Always => true,
        PrependScheme::First => is_first_segment,
        PrependScheme::Never => false,
    };
    let prepared = if should_prepend && !replaced.is_empty() && !replaced.starts_with(replacement) {
        format!("{replacement}{replaced}")
    } else {
        replaced
    };
    if !split {
        return if prepared.is_empty() {
            Vec::new()
        } else {
            vec![prepared]
        };
    }

    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in prepared.char_indices() {
        if ch == replacement && idx > start {
            out.push(prepared[start..idx].to_owned());
            start = idx;
        }
    }
    if start < prepared.len() {
        out.push(prepared[start..].to_owned());
    }
    out
}

fn digits_pretokenize(input: &str, individual_digits: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < input.len() {
        let rest = &input[cursor..];
        let Some(first) = rest.chars().next() else {
            break;
        };
        if first.is_numeric() {
            if individual_digits {
                let len = first.len_utf8();
                out.push(rest[..len].to_owned());
                cursor += len;
            } else {
                let mut end = 0usize;
                for (idx, ch) in rest.char_indices() {
                    if !ch.is_numeric() {
                        break;
                    }
                    end = idx + ch.len_utf8();
                }
                out.push(rest[..end].to_owned());
                cursor += end.max(1);
            }
        } else {
            let mut end = 0usize;
            for (idx, ch) in rest.char_indices() {
                if ch.is_numeric() {
                    break;
                }
                end = idx + ch.len_utf8();
            }
            out.push(rest[..end].to_owned());
            cursor += end.max(1);
        }
    }
    out
}

fn apply_split_pattern(
    input: &str,
    pattern: &Pattern,
    behavior: SplitBehavior,
    invert: bool,
) -> Vec<String> {
    let mut matches = Vec::new();
    match pattern {
        Pattern::Literal(lit) => {
            if lit.is_empty() {
                return vec![input.to_owned()];
            }
            let mut pos = 0usize;
            while let Some(rel) = input[pos..].find(lit.as_str()) {
                let start = pos + rel;
                let end = start + lit.len();
                matches.push((start, end));
                pos = end;
            }
        }
        Pattern::Regex(re) => {
            for m in re.find_iter(input) {
                if m.start() < m.end() {
                    matches.push((m.start(), m.end()));
                }
            }
        }
    }
    assemble_split_spans(input, &matches, behavior, invert)
}

fn split_by_predicate(
    input: &str,
    mut next_match: impl FnMut(&str) -> Option<(usize, usize)>,
    behavior: SplitBehavior,
    invert: bool,
) -> Vec<String> {
    let mut matches = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let Some((rel_start, rel_end)) = next_match(&input[pos..]) else {
            break;
        };
        matches.push((pos + rel_start, pos + rel_end));
        pos += rel_end.max(rel_start + 1);
    }
    assemble_split_spans(input, &matches, behavior, invert)
}

fn assemble_split_spans(
    input: &str,
    matches: &[(usize, usize)],
    behavior: SplitBehavior,
    invert: bool,
) -> Vec<String> {
    let mut raw_spans: Vec<(&str, bool)> = Vec::new();
    let mut cursor = 0usize;
    for &(start, end) in matches {
        if start > cursor {
            raw_spans.push((&input[cursor..start], invert));
        }
        if end > start {
            raw_spans.push((&input[start..end], !invert));
        }
        cursor = end;
    }
    if cursor < input.len() {
        raw_spans.push((&input[cursor..], invert));
    }

    let mut out: Vec<String> = Vec::new();
    let mut pending_prefix = String::new();
    let mut pending_contig = String::new();

    for (slice, is_delim) in raw_spans {
        if slice.is_empty() {
            continue;
        }
        if !is_delim {
            if !pending_contig.is_empty() {
                out.push(std::mem::take(&mut pending_contig));
            }
            if pending_prefix.is_empty() {
                out.push(slice.to_owned());
            } else {
                let mut combined = std::mem::take(&mut pending_prefix);
                combined.push_str(slice);
                out.push(combined);
            }
            continue;
        }
        match behavior {
            SplitBehavior::Removed => {}
            SplitBehavior::Isolated => {
                if !pending_prefix.is_empty() {
                    out.push(std::mem::take(&mut pending_prefix));
                }
                out.push(slice.to_owned());
            }
            SplitBehavior::MergedWithPrevious => {
                if let Some(last) = out.last_mut() {
                    last.push_str(slice);
                } else {
                    out.push(slice.to_owned());
                }
            }
            SplitBehavior::MergedWithNext => {
                pending_prefix.push_str(slice);
            }
            SplitBehavior::Contiguous => {
                pending_contig.push_str(slice);
            }
        }
    }
    if !pending_prefix.is_empty() {
        out.push(pending_prefix);
    }
    if !pending_contig.is_empty() {
        out.push(pending_contig);
    }
    out
}

#[derive(Debug, Clone)]
enum HfModel {
    WordPiece {
        vocab: HashMap<String, u32>,
        unk_id: u32,
        continuing_subword_prefix: String,
        max_input_chars_per_word: usize,
    },
    Bpe {
        vocab: HashMap<String, u32>,
        merge_ranks: HashMap<(String, String), usize>,
        unk_id: Option<u32>,
        byte_tokens: [Option<u32>; 256],
        byte_fallback: bool,
        continuing_subword_prefix: Option<String>,
        end_of_word_suffix: Option<String>,
        fuse_unk: bool,
    },
    Unigram {
        token_to_id: HashMap<String, u32>,
        scores: Vec<f32>,
        token_types: Vec<TokenType>,
        byte_tokens: [Option<u32>; 256],
        max_token_byte_len: usize,
        min_vocab_score: f64,
        unk_id: Option<u32>,
        byte_fallback: bool,
    },
}

#[derive(Debug, Clone)]
enum TemplateItem {
    Sequence { id: String, type_id: u32 },
    SpecialToken { id: String, type_id: u32 },
}

#[derive(Debug, Clone)]
enum HfPostProcessor {
    Bert {
        cls_id: u32,
        sep_id: u32,
    },
    Roberta {
        cls_id: u32,
        sep_id: u32,
    },
    Template {
        single: Vec<TemplateItem>,
        pair: Vec<TemplateItem>,
        special_tokens: HashMap<String, Vec<u32>>,
    },
    ByteLevel,
    Sequence(Vec<HfPostProcessor>),
}

impl HfPostProcessor {
    fn from_json(
        val: &Value,
        vocab_lookup: &HashMap<String, u32>,
    ) -> Result<Option<Self>, K3Error> {
        if val.is_null() {
            return Ok(None);
        }
        let ty = val
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| cap_err("post_processor entry missing 'type'"))?;

        let parsed = match ty {
            "BertProcessing" => Self::Bert {
                cls_id: parse_tuple_token_id(val.get("cls"), vocab_lookup)?,
                sep_id: parse_tuple_token_id(val.get("sep"), vocab_lookup)?,
            },
            "RobertaProcessing" => Self::Roberta {
                cls_id: parse_tuple_token_id(val.get("cls"), vocab_lookup)?,
                sep_id: parse_tuple_token_id(val.get("sep"), vocab_lookup)?,
            },
            "TemplateProcessing" => {
                let single = parse_template_items(val.get("single"))?;
                let pair = parse_template_items(val.get("pair"))?;
                let mut special_tokens = HashMap::new();
                if let Some(map) = val.get("special_tokens").and_then(Value::as_object) {
                    for (name, entry) in map {
                        let ids: Vec<u32> = entry
                            .get("ids")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_u64().and_then(|u| u32::try_from(u).ok()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        if !ids.is_empty() {
                            special_tokens.insert(name.clone(), ids);
                        }
                    }
                }
                Self::Template {
                    single,
                    pair,
                    special_tokens,
                }
            }
            "ByteLevel" => Self::ByteLevel,
            "Sequence" => {
                let items = val
                    .get("processors")
                    .and_then(Value::as_array)
                    .ok_or_else(|| cap_err("Sequence post_processor missing 'processors'"))?;
                let mut children = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(child) = Self::from_json(item, vocab_lookup)? {
                        children.push(child);
                    }
                }
                Self::Sequence(children)
            }
            other => {
                return Err(cap_err(format!(
                    "unsupported post_processor type '{other}'"
                )));
            }
        };
        Ok(Some(parsed))
    }

    fn leading_single_special_id(&self, vocab_lookup: &HashMap<String, u32>) -> Option<u32> {
        match self {
            Self::Bert { cls_id, .. } | Self::Roberta { cls_id, .. } => Some(*cls_id),
            Self::Template {
                single,
                special_tokens,
                ..
            } => match single.first() {
                Some(TemplateItem::SpecialToken { id, .. }) => special_tokens
                    .get(id)
                    .and_then(|ids| ids.first().copied())
                    .or_else(|| vocab_lookup.get(id).copied()),
                _ => None,
            },
            Self::ByteLevel => None,
            Self::Sequence(steps) => steps
                .iter()
                .find_map(|step| step.leading_single_special_id(vocab_lookup)),
        }
    }

    fn process(
        &self,
        seq_a: &[u32],
        seq_b: Option<&[u32]>,
        add_special_tokens: bool,
        vocab_lookup: &HashMap<String, u32>,
        bos_token_id: Option<u32>,
    ) -> Result<HfEncoding, K3Error> {
        match self {
            Self::ByteLevel => Ok(plain_encoding(seq_a, seq_b)),
            Self::Bert { cls_id, sep_id } => Ok(process_bert_post(
                seq_a,
                seq_b,
                add_special_tokens,
                *cls_id,
                *sep_id,
            )),
            Self::Roberta { cls_id, sep_id } => Ok(process_roberta_post(
                seq_a,
                seq_b,
                add_special_tokens,
                *cls_id,
                *sep_id,
                bos_token_id,
            )),
            Self::Template {
                single,
                pair,
                special_tokens,
            } => process_template_post(
                if seq_b.is_some() { pair } else { single },
                seq_a,
                seq_b,
                add_special_tokens,
                special_tokens,
                vocab_lookup,
                bos_token_id,
            ),
            Self::Sequence(steps) => {
                let mut current: Option<HfEncoding> = None;
                for step in steps {
                    if matches!(step, Self::ByteLevel) {
                        continue;
                    }
                    let next = if let Some(prev) = current.take()
                        && seq_b.is_none()
                    {
                        step.process(
                            &prev.ids,
                            None,
                            add_special_tokens,
                            vocab_lookup,
                            bos_token_id,
                        )?
                    } else {
                        step.process(seq_a, seq_b, add_special_tokens, vocab_lookup, bos_token_id)?
                    };
                    current = Some(next);
                }
                Ok(current.unwrap_or_else(|| plain_encoding(seq_a, seq_b)))
            }
        }
    }
}

fn process_bert_post(
    seq_a: &[u32],
    seq_b: Option<&[u32]>,
    add_special_tokens: bool,
    cls_id: u32,
    sep_id: u32,
) -> HfEncoding {
    if !add_special_tokens {
        return plain_encoding(seq_a, seq_b);
    }
    let mut enc = HfEncoding::default();
    push_special(&mut enc, cls_id, 0);
    push_sequence(&mut enc, seq_a, 0);
    push_special(&mut enc, sep_id, 0);
    if let Some(b) = seq_b {
        push_sequence(&mut enc, b, 1);
        push_special(&mut enc, sep_id, 1);
    }
    enc
}

fn process_roberta_post(
    seq_a: &[u32],
    seq_b: Option<&[u32]>,
    add_special_tokens: bool,
    cls_id: u32,
    sep_id: u32,
    bos_token_id: Option<u32>,
) -> HfEncoding {
    if !add_special_tokens {
        return plain_encoding(seq_a, seq_b);
    }
    let mut enc = HfEncoding::default();
    let skip_leading_bos = bos_token_id == Some(cls_id) && seq_a.first().copied() == Some(cls_id);
    if !skip_leading_bos {
        push_special(&mut enc, cls_id, 0);
    }
    push_sequence(&mut enc, seq_a, 0);
    push_special(&mut enc, sep_id, 0);
    if let Some(b) = seq_b {
        push_special(&mut enc, sep_id, 0);
        push_sequence(&mut enc, b, 0);
        push_special(&mut enc, sep_id, 0);
    }
    enc
}

fn process_template_post(
    items: &[TemplateItem],
    seq_a: &[u32],
    seq_b: Option<&[u32]>,
    add_special_tokens: bool,
    special_tokens: &HashMap<String, Vec<u32>>,
    vocab_lookup: &HashMap<String, u32>,
    bos_token_id: Option<u32>,
) -> Result<HfEncoding, K3Error> {
    let mut enc = HfEncoding::default();
    let mut emitted_any = false;
    let mut skip_seq_a_bos = false;
    for item in items {
        match item {
            TemplateItem::Sequence { id, type_id } => {
                let tokens = match id.as_str() {
                    "A" => {
                        if skip_seq_a_bos && !seq_a.is_empty() {
                            skip_seq_a_bos = false;
                            &seq_a[1..]
                        } else {
                            seq_a
                        }
                    }
                    "B" => seq_b.unwrap_or(&[]),
                    other => {
                        return Err(cap_err(format!(
                            "unknown TemplateProcessing sequence id '{other}'"
                        )));
                    }
                };
                push_sequence(&mut enc, tokens, *type_id);
                emitted_any = true;
            }
            TemplateItem::SpecialToken { id, type_id } => {
                if !add_special_tokens {
                    continue;
                }
                let tok_ids = special_tokens
                    .get(id)
                    .map(Vec::as_slice)
                    .or_else(|| vocab_lookup.get(id).map(std::slice::from_ref))
                    .ok_or_else(|| {
                        cap_err(format!(
                            "TemplateProcessing references missing special token '{id}'"
                        ))
                    })?;
                if !emitted_any
                    && tok_ids.len() == 1
                    && bos_token_id == Some(tok_ids[0])
                    && seq_a.first().copied() == Some(tok_ids[0])
                {
                    skip_seq_a_bos = true;
                }
                for &tid in tok_ids {
                    push_special(&mut enc, tid, *type_id);
                }
                emitted_any = true;
            }
        }
    }
    Ok(enc)
}

fn plain_encoding(seq_a: &[u32], seq_b: Option<&[u32]>) -> HfEncoding {
    let mut enc = HfEncoding::default();
    push_sequence(&mut enc, seq_a, 0);
    if let Some(b) = seq_b {
        push_sequence(&mut enc, b, 0);
    }
    enc
}

fn push_sequence(enc: &mut HfEncoding, tokens: &[u32], type_id: u32) {
    enc.ids.extend_from_slice(tokens);
    enc.type_ids
        .extend(std::iter::repeat_n(type_id, tokens.len()));
    enc.attention_mask
        .extend(std::iter::repeat_n(1_u32, tokens.len()));
    enc.special_tokens_mask
        .extend(std::iter::repeat_n(0_u32, tokens.len()));
}

fn push_special(enc: &mut HfEncoding, token_id: u32, type_id: u32) {
    enc.ids.push(token_id);
    enc.type_ids.push(type_id);
    enc.attention_mask.push(1);
    enc.special_tokens_mask.push(1);
}

fn parse_tuple_token_id(
    val: Option<&Value>,
    vocab_lookup: &HashMap<String, u32>,
) -> Result<u32, K3Error> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| cap_err("Bert/Roberta post_processor missing [token, id] tuple"))?;
    if arr.len() >= 2 {
        if let Some(id_u64) = arr[1].as_u64() {
            return u32::try_from(id_u64)
                .map_err(|_| cap_err("post_processor token id overflows u32"));
        }
    }
    if let Some(tok) = arr.first().and_then(Value::as_str) {
        if let Some(&id) = vocab_lookup.get(tok) {
            return Ok(id);
        }
    }
    Err(cap_err("invalid [token, id] tuple in post_processor"))
}

fn parse_template_items(val: Option<&Value>) -> Result<Vec<TemplateItem>, K3Error> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| cap_err("TemplateProcessing missing template array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        if let Some(seq) = entry.get("Sequence") {
            let id = seq
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| cap_err("TemplateProcessing Sequence missing 'id'"))?
                .to_owned();
            let type_id = seq
                .get("type_id")
                .and_then(Value::as_u64)
                .and_then(|u| u32::try_from(u).ok())
                .unwrap_or(0);
            out.push(TemplateItem::Sequence { id, type_id });
        } else if let Some(sp) = entry.get("SpecialToken") {
            let id = sp
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| cap_err("TemplateProcessing SpecialToken missing 'id'"))?
                .to_owned();
            let type_id = sp
                .get("type_id")
                .and_then(Value::as_u64)
                .and_then(|u| u32::try_from(u).ok())
                .unwrap_or(0);
            out.push(TemplateItem::SpecialToken { id, type_id });
        } else {
            return Err(cap_err(
                "TemplateProcessing item must be 'Sequence' or 'SpecialToken'",
            ));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum HfDecoder {
    ByteLevel,
    WordPiece {
        prefix: String,
        cleanup: bool,
    },
    Metaspace {
        replacement: char,
        prepend_scheme: PrependScheme,
    },
    ByteFallback,
    Fuse,
    Replace {
        pattern: Pattern,
        content: String,
    },
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
    Sequence(Vec<HfDecoder>),
}

impl HfDecoder {
    fn from_json(val: &Value) -> Result<Option<Self>, K3Error> {
        if val.is_null() {
            return Ok(None);
        }
        let ty = val
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| cap_err("decoder entry missing 'type'"))?;
        let parsed = match ty {
            "ByteLevel" => Self::ByteLevel,
            "WordPiece" => Self::WordPiece {
                prefix: val
                    .get("prefix")
                    .and_then(Value::as_str)
                    .unwrap_or("##")
                    .to_owned(),
                cleanup: val.get("cleanup").and_then(Value::as_bool).unwrap_or(true),
            },
            "Metaspace" => Self::Metaspace {
                replacement: val
                    .get("replacement")
                    .and_then(Value::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or('\u{2581}'),
                prepend_scheme: PrependScheme::from_json(val),
            },
            "ByteFallback" => Self::ByteFallback,
            "Fuse" | "BPEDecoder" | "CTC" => Self::Fuse,
            "Replace" => Self::Replace {
                pattern: Pattern::from_json(
                    val.get("pattern")
                        .ok_or_else(|| cap_err("Replace decoder missing 'pattern'"))?,
                )?,
                content: val
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "Strip" => Self::Strip {
                content: val
                    .get("content")
                    .and_then(Value::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or(' '),
                start: usize::try_from(val.get("start").and_then(Value::as_u64).unwrap_or(0))
                    .unwrap_or(0),
                stop: usize::try_from(val.get("stop").and_then(Value::as_u64).unwrap_or(0))
                    .unwrap_or(0),
            },
            "Sequence" => {
                let items = val
                    .get("decoders")
                    .and_then(Value::as_array)
                    .ok_or_else(|| cap_err("Sequence decoder missing 'decoders'"))?;
                let mut children = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(child) = Self::from_json(item)? {
                        children.push(child);
                    }
                }
                Self::Sequence(children)
            }
            other => {
                return Err(cap_err(format!("unsupported decoder type '{other}'")));
            }
        };
        Ok(Some(parsed))
    }

    fn decode_tokens(&self, pieces: &[&str]) -> String {
        let owned: Vec<String> = pieces.iter().map(|s| (*s).to_owned()).collect();
        self.decode_chain(owned).join("")
    }

    fn decode_chain(&self, tokens: Vec<String>) -> Vec<String> {
        match self {
            Self::ByteLevel => {
                let mut raw_bytes = Vec::new();
                for piece in tokens {
                    raw_bytes.extend_from_slice(&gpt2_piece_to_raw_bytes(&piece));
                }
                vec![String::from_utf8_lossy(&raw_bytes).into_owned()]
            }
            Self::WordPiece { prefix, cleanup } => {
                let mut out = String::new();
                for (idx, piece) in tokens.iter().enumerate() {
                    if idx == 0 {
                        if let Some(stripped) = piece.strip_prefix(prefix.as_str()) {
                            out.push_str(stripped);
                        } else {
                            out.push_str(piece);
                        }
                    } else if let Some(stripped) = piece.strip_prefix(prefix.as_str()) {
                        out.push_str(stripped);
                    } else {
                        out.push(' ');
                        out.push_str(piece);
                    }
                }
                if *cleanup {
                    out = cleanup_wordpiece_text(&out);
                }
                vec![out]
            }
            Self::Metaspace {
                replacement,
                prepend_scheme,
            } => {
                let rep_str = replacement.to_string();
                let mut out = Vec::with_capacity(tokens.len());
                for (idx, piece) in tokens.into_iter().enumerate() {
                    let mut replaced = piece.replace(&rep_str, " ");
                    if idx == 0
                        && *prepend_scheme != PrependScheme::Never
                        && replaced.starts_with(' ')
                    {
                        replaced.remove(0);
                    }
                    out.push(replaced);
                }
                out
            }
            Self::ByteFallback => decode_byte_fallback_tokens(tokens),
            Self::Fuse => vec![tokens.concat()],
            Self::Replace { pattern, content } => tokens
                .into_iter()
                .map(|t| match pattern {
                    Pattern::Literal(lit) => t.replace(lit, content),
                    Pattern::Regex(re) => re.replace_all(&t, content.as_str()).into_owned(),
                })
                .collect(),
            Self::Strip {
                content,
                start,
                stop,
            } => tokens
                .into_iter()
                .map(|mut t| {
                    for _ in 0..*start {
                        if t.starts_with(*content) {
                            t.remove(0);
                        } else {
                            break;
                        }
                    }
                    for _ in 0..*stop {
                        if t.ends_with(*content) {
                            t.pop();
                        } else {
                            break;
                        }
                    }
                    t
                })
                .collect(),
            Self::Sequence(steps) => {
                let mut cur = tokens;
                for step in steps {
                    cur = step.decode_chain(cur);
                }
                cur
            }
        }
    }
}

fn decode_byte_fallback_tokens(tokens: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut byte_buf: Vec<u8> = Vec::new();
    let flush_bytes = |buf: &mut Vec<u8>, dst: &mut Vec<String>| {
        if !buf.is_empty() {
            dst.push(String::from_utf8_lossy(buf).into_owned());
            buf.clear();
        }
    };
    for tok in tokens {
        if let Some(byte) = parse_hex_byte_token(&tok) {
            byte_buf.push(byte);
        } else {
            flush_bytes(&mut byte_buf, &mut out);
            out.push(tok);
        }
    }
    flush_bytes(&mut byte_buf, &mut out);
    out
}

fn cleanup_wordpiece_text(text: &str) -> String {
    text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}

/// Full `HuggingFace` `tokenizer.json` tokenizer supporting `WordPiece`, `BPE`, and `Unigram` models,
/// normalizers, pre-tokenizers, added tokens, single/pair post-processors (`token_type_ids`), and decoders.
#[derive(Debug, Clone)]
pub struct HfTokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    model: HfModel,
    normalizer: Option<HfNormalizer>,
    pre_tokenizer: Option<HfPreTokenizer>,
    post_processor: Option<HfPostProcessor>,
    decoder: Option<HfDecoder>,
    non_normalized_added: Vec<AddedToken>,
    normalized_added: Vec<AddedToken>,
    special_ids: Vec<u32>,
    special_tokens: SpecialTokens,
    chat_template: ChatTemplate,
}

impl HfTokenizer {
    /// Parses a `HuggingFace` `tokenizer.json` payload.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if JSON syntax, model configuration, or pipeline
    /// components are malformed or unsupported.
    pub fn from_json_str(tokenizer_json: &str) -> Result<Self, K3Error> {
        Self::from_json_with_config(tokenizer_json, None)
    }

    /// Parses a `HuggingFace` `tokenizer.json` payload alongside an optional `tokenizer_config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if JSON syntax or model components are malformed.
    #[allow(clippy::too_many_lines)]
    pub fn from_json_with_config(
        tokenizer_json: &str,
        tokenizer_config_json: Option<&str>,
    ) -> Result<Self, K3Error> {
        let root: Value = serde_json::from_str(tokenizer_json)
            .map_err(|e| cap_err(format!("malformed tokenizer.json: {e}")))?;

        let mut id_map: BTreeMap<u32, String> = BTreeMap::new();
        let mut non_normalized_added = Vec::new();
        let mut normalized_added = Vec::new();
        let mut special_ids = Vec::new();

        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for entry in added {
                let Some(id_u64) = entry.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let Ok(id) = u32::try_from(id_u64) else {
                    continue;
                };
                let Some(content) = entry.get("content").and_then(Value::as_str) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                let special = entry
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let normalized = entry
                    .get("normalized")
                    .and_then(Value::as_bool)
                    .unwrap_or(!special);
                let added_tok = AddedToken {
                    id,
                    content: content.to_owned(),
                    boundary: MatchBoundary {
                        single_word: entry
                            .get("single_word")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                        lstrip: entry
                            .get("lstrip")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                        rstrip: entry
                            .get("rstrip")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    },
                    normalized,
                    special,
                };
                if special {
                    special_ids.push(id);
                }
                id_map.insert(id, content.to_owned());
                if special || !normalized {
                    non_normalized_added.push(added_tok);
                } else {
                    normalized_added.push(added_tok);
                }
            }
        }

        let model_val = root
            .get("model")
            .ok_or_else(|| cap_err("tokenizer.json missing 'model' object"))?;
        let model = parse_hf_model(model_val, &mut id_map, &special_ids)?;

        if id_map.is_empty() {
            return Err(cap_err("tokenizer.json vocabulary cannot be empty"));
        }

        let max_id = usize::try_from(*id_map.keys().max().unwrap_or(&0))
            .map_err(|_| cap_err("vocabulary ID overflows usize"))?;
        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(id_map.len());
        for (id, tok) in id_map {
            if let Ok(idx) = usize::try_from(id)
                && let Some(slot) = id_to_token.get_mut(idx)
            {
                slot.clone_from(&tok);
            }
            token_to_id.insert(tok, id);
        }

        // Longest-first within equal start offsets, deterministic ID tiebreak.
        non_normalized_added
            .sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
        normalized_added
            .sort_by(|a, b| b.content.len().cmp(&a.content.len()).then(a.id.cmp(&b.id)));
        special_ids.sort_unstable();
        special_ids.dedup();

        let normalizer = root
            .get("normalizer")
            .map(HfNormalizer::from_json)
            .transpose()?
            .flatten();
        let pre_tokenizer = root
            .get("pre_tokenizer")
            .map(HfPreTokenizer::from_json)
            .transpose()?
            .flatten();
        let post_processor = root
            .get("post_processor")
            .map(|v| HfPostProcessor::from_json(v, &token_to_id))
            .transpose()?
            .flatten();
        let decoder = root
            .get("decoder")
            .map(HfDecoder::from_json)
            .transpose()?
            .flatten();

        let (special_tokens, chat_template) = extract_hf_special_tokens_and_template(
            &token_to_id,
            post_processor.as_ref(),
            tokenizer_config_json,
        )?;

        Ok(Self {
            id_to_token,
            token_to_id,
            model,
            normalizer,
            pre_tokenizer,
            post_processor,
            decoder,
            non_normalized_added,
            normalized_added,
            special_ids,
            special_tokens,
            chat_template,
        })
    }

    /// Loads [`HfTokenizer`] from `tokenizer.json` and an optional `tokenizer_config.json` path.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if files cannot be read or parsed.
    pub fn from_files(
        tokenizer_json_path: &Path,
        tokenizer_config_path: Option<&Path>,
    ) -> Result<Self, K3Error> {
        let raw_tok = std::fs::read_to_string(tokenizer_json_path).map_err(|e| {
            cap_err(format!(
                "failed to read '{}': {e}",
                tokenizer_json_path.display()
            ))
        })?;
        let raw_cfg = tokenizer_config_path
            .filter(|p| p.is_file())
            .map(std::fs::read_to_string)
            .transpose()
            .map_err(|e| cap_err(format!("failed to read tokenizer_config.json: {e}")))?;
        Self::from_json_with_config(&raw_tok, raw_cfg.as_deref())
    }

    /// Returns total vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Looks up a token ID by exact vocabulary string.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Looks up a token string by vocabulary ID.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        usize::try_from(id)
            .ok()
            .and_then(|idx| self.id_to_token.get(idx))
            .filter(|s| !s.is_empty())
            .map(String::as_str)
    }

    /// Returns `true` when `token_id` was marked `"special": true` in `added_tokens`.
    #[must_use]
    pub fn is_special_token(&self, token_id: u32) -> bool {
        self.special_ids.binary_search(&token_id).is_ok()
    }

    /// Returns the extracted [`ChatTemplate`] (from `tokenizer_config.json` when present).
    #[must_use]
    pub const fn chat_template(&self) -> &ChatTemplate {
        &self.chat_template
    }

    /// Encodes a single input sequence, optionally applying the configured `post_processor`
    /// (`[CLS] $A [SEP]`, `<s> $A </s>`, etc.) and enforcing single-BOS deduplication.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if text contains unencodable units without UNK/byte fallback.
    pub fn encode_single(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<HfEncoding, K3Error> {
        let seq_a = self.encode_raw_sequence(text)?;
        let mut enc = if let Some(pp) = self.post_processor.as_ref() {
            pp.process(
                &seq_a,
                None,
                add_special_tokens,
                &self.token_to_id,
                self.special_tokens.bos_token_id,
            )?
        } else if add_special_tokens
            && self.special_tokens.add_bos_token
            && let Some(bos) = self.special_tokens.bos_token_id
            && seq_a.first().copied() != Some(bos)
        {
            let mut enc = HfEncoding::default();
            push_special(&mut enc, bos, 0);
            push_sequence(&mut enc, &seq_a, 0);
            enc
        } else {
            plain_encoding(&seq_a, None)
        };

        if add_special_tokens {
            deduplicate_leading_bos_encoding(&mut enc, self.special_tokens.bos_token_id);
        }
        Ok(enc)
    }

    /// Encodes a `(text_a, text_b)` pair (such as query + document for cross-encoder rerankers),
    /// applying the configured `post_processor` (`[CLS] A [SEP] B [SEP]`, `<s> A </s></s> B </s>`, etc.)
    /// and emitting matching `ids` and `token_type_ids`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if either input contains unencodable tokens.
    pub fn encode_pair(
        &self,
        text_a: &str,
        text_b: &str,
        add_special_tokens: bool,
    ) -> Result<HfEncoding, K3Error> {
        let seq_a = self.encode_raw_sequence(text_a)?;
        let seq_b = self.encode_raw_sequence(text_b)?;
        if let Some(pp) = self.post_processor.as_ref() {
            pp.process(
                &seq_a,
                Some(&seq_b),
                add_special_tokens,
                &self.token_to_id,
                self.special_tokens.bos_token_id,
            )
        } else {
            Ok(plain_encoding(&seq_a, Some(&seq_b)))
        }
    }

    /// Convenience wrapper around [`Self::encode_pair`] returning `(ids, token_type_ids)` with
    /// special tokens enabled.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::encode_pair`].
    pub fn encode_pair_ids(
        &self,
        text_a: &str,
        text_b: &str,
    ) -> Result<(Vec<u32>, Vec<u32>), K3Error> {
        let enc = self.encode_pair(text_a, text_b, true)?;
        Ok((enc.ids, enc.type_ids))
    }

    /// Encodes an already chat-templated prompt while guaranteeing at most one leading BOS token.
    ///
    /// # Errors
    ///
    /// Propagates encoding errors from [`Self::encode_single`].
    pub fn encode_formatted(&self, formatted_prompt: &str) -> Result<Vec<u32>, K3Error> {
        let mut ids = self.encode_single(formatted_prompt, true)?.ids;
        deduplicate_leading_bos(&mut ids, self.special_tokens.bos_token_id);
        Ok(ids)
    }

    /// Decodes `tokens` through the configured `decoder`, optionally skipping special tokens.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if any token ID is unknown.
    pub fn decode_with_special_tokens(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, K3Error> {
        let mut pieces: Vec<&str> = Vec::with_capacity(tokens.len());
        for &tok_id in tokens {
            let tok_str = self
                .id_to_token(tok_id)
                .ok_or_else(|| cap_err(format!("unknown token ID {tok_id} in vocabulary")))?;
            if skip_special_tokens
                && (self.special_tokens.is_stop(tok_id) || self.is_special_token(tok_id))
            {
                continue;
            }
            pieces.push(tok_str);
        }
        if pieces.is_empty() {
            return Ok(String::new());
        }
        if let Some(dec) = self.decoder.as_ref() {
            return Ok(dec.decode_tokens(&pieces));
        }
        if matches!(self.model, HfModel::Bpe { .. })
            && self
                .id_to_token
                .iter()
                .any(|t| t.chars().any(crate::gpt2_bpe::is_gpt2_shifted_char))
        {
            return Ok(HfDecoder::ByteLevel.decode_tokens(&pieces));
        }
        if matches!(self.model, HfModel::WordPiece { .. }) {
            let prefix = match &self.model {
                HfModel::WordPiece {
                    continuing_subword_prefix,
                    ..
                } => continuing_subword_prefix.clone(),
                _ => "##".to_owned(),
            };
            return Ok(HfDecoder::WordPiece {
                prefix,
                cleanup: true,
            }
            .decode_tokens(&pieces));
        }
        if matches!(self.model, HfModel::Unigram { .. }) {
            return Ok(HfDecoder::Sequence(vec![
                HfDecoder::ByteFallback,
                HfDecoder::Metaspace {
                    replacement: '\u{2581}',
                    prepend_scheme: PrependScheme::Always,
                },
                HfDecoder::Fuse,
            ])
            .decode_tokens(&pieces));
        }
        Ok(pieces.concat())
    }

    fn encode_raw_sequence(&self, text: &str) -> Result<Vec<u32>, K3Error> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        let initial_splits = split_added_tokens(text, &self.non_normalized_added);
        let mut first_norm_segment = true;

        for seg in initial_splits {
            match seg {
                AddedSegment::Token(id) => {
                    out.push(id);
                }
                AddedSegment::Text(raw_slice) => {
                    let normalized = match self.normalizer.as_ref() {
                        Some(norm) => norm.normalize(raw_slice),
                        None => raw_slice.to_owned(),
                    };
                    if normalized.is_empty() {
                        continue;
                    }
                    let post_norm_splits = split_added_tokens(&normalized, &self.normalized_added);
                    for sub in post_norm_splits {
                        match sub {
                            AddedSegment::Token(id) => {
                                out.push(id);
                            }
                            AddedSegment::Text(norm_slice) => {
                                if norm_slice.is_empty() {
                                    continue;
                                }
                                let pretokens = match self.pre_tokenizer.as_ref() {
                                    Some(pt) => pt.pre_tokenize(norm_slice, first_norm_segment),
                                    None => vec![norm_slice.to_owned()],
                                };
                                first_norm_segment = false;
                                for pre_tok in pretokens {
                                    self.encode_pretoken(&pre_tok, norm_slice, &mut out)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn encode_pretoken(
        &self,
        pre_tok: &str,
        raw_segment: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), K3Error> {
        if pre_tok.is_empty() {
            return Ok(());
        }
        match &self.model {
            HfModel::WordPiece {
                vocab,
                unk_id,
                continuing_subword_prefix,
                max_input_chars_per_word,
            } => {
                encode_wordpiece_pretoken(
                    pre_tok,
                    vocab,
                    *unk_id,
                    continuing_subword_prefix,
                    *max_input_chars_per_word,
                    out,
                );
                Ok(())
            }
            HfModel::Bpe {
                vocab,
                merge_ranks,
                unk_id,
                byte_tokens,
                byte_fallback,
                continuing_subword_prefix,
                end_of_word_suffix,
                fuse_unk,
            } => encode_bpe_pretoken(
                pre_tok,
                raw_segment,
                vocab,
                merge_ranks,
                *unk_id,
                byte_tokens,
                *byte_fallback,
                continuing_subword_prefix.as_deref(),
                end_of_word_suffix.as_deref(),
                *fuse_unk,
                out,
            ),
            HfModel::Unigram {
                token_to_id,
                scores,
                token_types,
                byte_tokens,
                max_token_byte_len,
                min_vocab_score,
                unk_id,
                byte_fallback,
            } => {
                let unigram_vocab = UnigramVocab {
                    token_to_id,
                    scores,
                    token_types,
                    byte_tokens,
                    max_token_byte_len: *max_token_byte_len,
                    min_vocab_score: *min_vocab_score,
                };
                let ids = if *byte_fallback {
                    encode_unigram_viterbi(pre_tok, raw_segment, unigram_vocab)?
                } else {
                    encode_unigram_viterbi_with_unk(pre_tok, raw_segment, unigram_vocab, *unk_id)?
                };
                out.extend(ids);
                Ok(())
            }
        }
    }
}

fn encode_wordpiece_pretoken(
    pre_tok: &str,
    vocab: &HashMap<String, u32>,
    unk_id: u32,
    continuing_subword_prefix: &str,
    max_input_chars_per_word: usize,
    out: &mut Vec<u32>,
) {
    if pre_tok.chars().count() > max_input_chars_per_word {
        out.push(unk_id);
        return;
    }
    let mut start = 0usize;
    let mut sub_ids = Vec::new();
    while start < pre_tok.len() {
        let rem = &pre_tok[start..];
        let mut matched: Option<(usize, u32)> = None;
        for (rel_idx, ch) in rem.char_indices() {
            let end_rel = rel_idx + ch.len_utf8();
            let slice = &rem[..end_rel];
            let found_id = if start == 0 {
                vocab.get(slice).copied()
            } else {
                let candidate = format!("{continuing_subword_prefix}{slice}");
                vocab.get(&candidate).copied()
            };
            if let Some(id) = found_id {
                matched = Some((end_rel, id));
            }
        }
        if let Some((len, id)) = matched {
            sub_ids.push(id);
            start += len;
        } else {
            out.push(unk_id);
            return;
        }
    }
    out.extend(sub_ids);
}

#[allow(clippy::too_many_arguments)]
fn encode_bpe_pretoken(
    pre_tok: &str,
    raw_segment: &str,
    vocab: &HashMap<String, u32>,
    merge_ranks: &HashMap<(String, String), usize>,
    unk_id: Option<u32>,
    byte_tokens: &[Option<u32>; 256],
    byte_fallback: bool,
    continuing_subword_prefix: Option<&str>,
    end_of_word_suffix: Option<&str>,
    fuse_unk: bool,
    out: &mut Vec<u32>,
) -> Result<(), K3Error> {
    if let Some(&id) = vocab.get(pre_tok) {
        out.push(id);
        return Ok(());
    }
    let symbols = if merge_ranks.is_empty() {
        pre_tok.chars().map(|c| c.to_string()).collect()
    } else if continuing_subword_prefix.is_some() || end_of_word_suffix.is_some() {
        let mut chars: Vec<String> = pre_tok.chars().map(|c| c.to_string()).collect();
        if let Some(prefix) = continuing_subword_prefix {
            for sym in chars.iter_mut().skip(1) {
                *sym = format!("{prefix}{sym}");
            }
        }
        if let Some(suffix) = end_of_word_suffix
            && let Some(last) = chars.last_mut()
        {
            last.push_str(suffix);
        }
        bpe_merge_symbols(chars, merge_ranks)
    } else {
        bpe_merge_priority(pre_tok, merge_ranks)
    };

    let mut prev_was_unk = false;
    for sym in symbols {
        if let Some(&id) = vocab.get(&sym) {
            out.push(id);
            prev_was_unk = unk_id == Some(id);
        } else if byte_fallback {
            for &b in sym.as_bytes() {
                if let Some(bid) = byte_tokens[usize::from(b)] {
                    out.push(bid);
                    prev_was_unk = false;
                } else if let Some(uid) = unk_id {
                    if !(fuse_unk && prev_was_unk) {
                        out.push(uid);
                    }
                    prev_was_unk = true;
                } else {
                    return Err(cap_err(format!(
                        "BPE symbol '{sym}' (byte 0x{b:02X}) unencodable in '{raw_segment}'"
                    )));
                }
            }
        } else if let Some(uid) = unk_id {
            if !(fuse_unk && prev_was_unk) {
                out.push(uid);
            }
            prev_was_unk = true;
        } else {
            return Err(cap_err(format!(
                "BPE symbol '{sym}' missing from vocabulary in '{raw_segment}'"
            )));
        }
    }
    Ok(())
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, K3Error> {
        self.encode_single(text, true).map(|enc| enc.ids)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, K3Error> {
        self.decode_with_special_tokens(tokens, true)
    }

    fn decode_piece(&self, token_id: u32) -> Result<Option<String>, K3Error> {
        if self.special_tokens.is_stop(token_id) || self.is_special_token(token_id) {
            return Ok(None);
        }
        let raw = self
            .id_to_token(token_id)
            .ok_or_else(|| cap_err(format!("unknown token ID {token_id} in vocabulary")))?;
        if let Some(b) = parse_hex_byte_token(raw) {
            return Ok(Some(String::from_utf8_lossy(&[b]).into_owned()));
        }
        let decoded = if let Some(dec) = self.decoder.as_ref() {
            dec.decode_tokens(&[raw])
        } else if matches!(self.model, HfModel::Bpe { .. }) {
            String::from_utf8_lossy(&gpt2_piece_to_raw_bytes(raw)).into_owned()
        } else {
            raw.replace('\u{2581}', " ")
        };
        Ok(Some(decoded))
    }

    fn special_tokens(&self) -> &SpecialTokens {
        &self.special_tokens
    }
}

enum AddedSegment<'a> {
    Text(&'a str),
    Token(u32),
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn split_added_tokens<'a>(text: &'a str, added: &[AddedToken]) -> Vec<AddedSegment<'a>> {
    if text.is_empty() || added.is_empty() {
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![AddedSegment::Text(text)]
        };
    }

    let mut by_first_byte: [Vec<&AddedToken>; 256] = std::array::from_fn(|_| Vec::new());
    for tok in added {
        if let Some(&first_b) = tok.content.as_bytes().first() {
            by_first_byte[usize::from(first_b)].push(tok);
        }
    }

    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut emitted_until = 0usize;
    let mut cursor = 0usize;

    while cursor < text.len() {
        if !text.is_char_boundary(cursor) {
            cursor += 1;
            continue;
        }
        let bucket = &by_first_byte[usize::from(bytes[cursor])];
        let mut matched: Option<(usize, usize, u32)> = None;

        for &tok in bucket {
            let end = cursor + tok.content.len();
            if end > text.len() || !text[cursor..].starts_with(tok.content.as_str()) {
                continue;
            }
            if tok.boundary.single_word {
                let left_ok = cursor == 0
                    || text[..cursor]
                        .chars()
                        .next_back()
                        .is_none_or(|c| !is_word_char(c));
                let right_ok = end == text.len()
                    || text[end..].chars().next().is_none_or(|c| !is_word_char(c));
                if !left_ok || !right_ok {
                    continue;
                }
            }

            let mut eff_start = cursor;
            if tok.boundary.lstrip {
                while eff_start > emitted_until {
                    let Some(prev_ch) = text[emitted_until..eff_start].chars().next_back() else {
                        break;
                    };
                    if prev_ch.is_whitespace() {
                        eff_start -= prev_ch.len_utf8();
                    } else {
                        break;
                    }
                }
            }
            let mut eff_end = end;
            if tok.boundary.rstrip {
                while eff_end < text.len() {
                    let Some(next_ch) = text[eff_end..].chars().next() else {
                        break;
                    };
                    if next_ch.is_whitespace() {
                        eff_end += next_ch.len_utf8();
                    } else {
                        break;
                    }
                }
            }
            matched = Some((eff_start, eff_end, tok.id));
            break;
        }

        if let Some((eff_start, eff_end, tok_id)) = matched {
            if eff_start > emitted_until {
                out.push(AddedSegment::Text(&text[emitted_until..eff_start]));
            }
            out.push(AddedSegment::Token(tok_id));
            emitted_until = eff_end;
            cursor = eff_end;
        } else {
            let step = text[cursor..].chars().next().map_or(1, char::len_utf8);
            cursor += step;
        }
    }

    if emitted_until < text.len() {
        out.push(AddedSegment::Text(&text[emitted_until..]));
    }
    out
}

fn bpe_merge_symbols(
    mut parts: Vec<String>,
    merge_ranks: &HashMap<(String, String), usize>,
) -> Vec<String> {
    while parts.len() >= 2 {
        let mut best: Option<(usize, usize)> = None;
        for idx in 0..(parts.len() - 1) {
            let key = (parts[idx].clone(), parts[idx + 1].clone());
            if let Some(&rank) = merge_ranks.get(&key)
                && best.is_none_or(|(br, bi)| (rank, idx) < (br, bi))
            {
                best = Some((rank, idx));
            }
        }
        let Some((_, idx)) = best else {
            break;
        };
        let right = parts.remove(idx + 1);
        parts[idx].push_str(&right);
    }
    parts
}

#[derive(Clone, Copy)]
struct UnigramNode {
    score: f64,
    count: usize,
    prev_pos: usize,
    token_id: u32,
    is_unk: bool,
}

fn relax_unigram_node(slot: &mut Option<UnigramNode>, cand: UnigramNode) {
    let replace = match *slot {
        None => true,
        Some(cur) => {
            if (cand.score - cur.score).abs() > 1.0e-12 {
                cand.score > cur.score
            } else {
                cand.count < cur.count
            }
        }
    };
    if replace {
        *slot = Some(cand);
    }
}

fn encode_unigram_viterbi_with_unk(
    text: &str,
    raw_segment: &str,
    vocab: UnigramVocab<'_>,
    unk_id: Option<u32>,
) -> Result<Vec<u32>, K3Error> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let len = text.len();
    let unk_penalty = (vocab.min_vocab_score - 100.0).min(-100.0);

    let mut dp: Vec<Option<UnigramNode>> = vec![None; len + 1];
    dp[0] = Some(UnigramNode {
        score: 0.0,
        count: 0,
        prev_pos: 0,
        token_id: 0,
        is_unk: false,
    });

    for (start, ch) in text.char_indices() {
        let Some(curr) = dp[start] else {
            continue;
        };
        let remaining = &text[start..];
        let limit = remaining.len().min(vocab.max_token_byte_len.max(1));
        for (rel_idx, sub_ch) in remaining.char_indices() {
            let end_rel = rel_idx + sub_ch.len_utf8();
            if end_rel > limit {
                break;
            }
            let piece = &remaining[..end_rel];
            let Some(&tok_id) = vocab.token_to_id.get(piece) else {
                continue;
            };
            let Ok(tok_idx) = usize::try_from(tok_id) else {
                continue;
            };
            if vocab
                .token_types
                .get(tok_idx)
                .copied()
                .unwrap_or(TokenType::Normal)
                != TokenType::Normal
            {
                continue;
            }
            let raw_score = vocab.scores.get(tok_idx).copied().unwrap_or(0.0);
            let piece_score = if raw_score.is_finite() {
                f64::from(raw_score)
            } else {
                -1.0e6
            };
            relax_unigram_node(
                &mut dp[start + end_rel],
                UnigramNode {
                    score: curr.score + piece_score,
                    count: curr.count + 1,
                    prev_pos: start,
                    token_id: tok_id,
                    is_unk: false,
                },
            );
        }
        if let Some(uid) = unk_id {
            let next_pos = start + ch.len_utf8();
            relax_unigram_node(
                &mut dp[next_pos],
                UnigramNode {
                    score: curr.score + unk_penalty,
                    count: curr.count + 1,
                    prev_pos: start,
                    token_id: uid,
                    is_unk: true,
                },
            );
        }
    }

    if dp[len].is_none() {
        return Err(cap_err(format!(
            "unigram encoder failed without unk_id in segment '{raw_segment}'"
        )));
    }

    let mut rev = Vec::new();
    let mut cursor = len;
    while cursor > 0 {
        let node = dp[cursor].ok_or_else(|| cap_err("unigram backtrace stalled"))?;
        rev.push((node.token_id, node.is_unk));
        cursor = node.prev_pos;
    }

    let mut out = Vec::with_capacity(rev.len());
    let mut prev_unk = false;
    for &(id, is_unk) in rev.iter().rev() {
        if is_unk && prev_unk {
            continue;
        }
        out.push(id);
        prev_unk = is_unk;
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn parse_hf_model(
    model_val: &Value,
    id_map: &mut BTreeMap<u32, String>,
    special_ids: &[u32],
) -> Result<HfModel, K3Error> {
    let explicit_type = model_val.get("type").and_then(Value::as_str);
    let model_type = match explicit_type {
        Some(t) => t,
        None => {
            if model_val.get("merges").is_some() {
                "BPE"
            } else if model_val.get("vocab").is_some_and(Value::is_array) {
                "Unigram"
            } else if model_val.get("continuing_subword_prefix").is_some() {
                "WordPiece"
            } else {
                "BPE"
            }
        }
    };

    match model_type {
        "WordPiece" => {
            let vocab_obj = model_val
                .get("vocab")
                .and_then(Value::as_object)
                .ok_or_else(|| cap_err("WordPiece model missing 'vocab' object"))?;
            let mut vocab = HashMap::with_capacity(vocab_obj.len());
            for (tok, id_val) in vocab_obj {
                let id_u64 = id_val
                    .as_u64()
                    .ok_or_else(|| cap_err(format!("invalid vocab ID for '{tok}'")))?;
                let id = u32::try_from(id_u64)
                    .map_err(|_| cap_err(format!("vocab ID for '{tok}' overflows u32")))?;
                id_map.entry(id).or_insert_with(|| tok.clone());
                vocab.insert(tok.clone(), id);
            }
            for (&id, tok) in id_map.iter() {
                vocab.entry(tok.clone()).or_insert(id);
            }
            let unk_token = model_val
                .get("unk_token")
                .and_then(Value::as_str)
                .unwrap_or("[UNK]")
                .to_owned();
            let unk_id = vocab.get(&unk_token).copied().ok_or_else(|| {
                cap_err(format!(
                    "WordPiece unk_token '{unk_token}' missing in vocab"
                ))
            })?;
            let continuing_subword_prefix = model_val
                .get("continuing_subword_prefix")
                .and_then(Value::as_str)
                .unwrap_or("##")
                .to_owned();
            let max_input_chars_per_word = usize::try_from(
                model_val
                    .get("max_input_chars_per_word")
                    .and_then(Value::as_u64)
                    .unwrap_or(100),
            )
            .unwrap_or(100);
            Ok(HfModel::WordPiece {
                vocab,
                unk_id,
                continuing_subword_prefix,
                max_input_chars_per_word,
            })
        }
        "BPE" => {
            let vocab_obj = model_val
                .get("vocab")
                .and_then(Value::as_object)
                .ok_or_else(|| cap_err("BPE model missing 'vocab' object"))?;
            let mut vocab = HashMap::with_capacity(vocab_obj.len());
            let mut byte_tokens = [None; 256];
            for (tok, id_val) in vocab_obj {
                let id_u64 = id_val
                    .as_u64()
                    .ok_or_else(|| cap_err(format!("invalid vocab ID for '{tok}'")))?;
                let id = u32::try_from(id_u64)
                    .map_err(|_| cap_err(format!("vocab ID for '{tok}' overflows u32")))?;
                id_map.entry(id).or_insert_with(|| tok.clone());
                vocab.insert(tok.clone(), id);
                if let Some(b) = parse_hex_byte_token(tok) {
                    byte_tokens[usize::from(b)] = Some(id);
                }
            }
            for (&id, tok) in id_map.iter() {
                vocab.entry(tok.clone()).or_insert(id);
                if let Some(b) = parse_hex_byte_token(tok) {
                    byte_tokens[usize::from(b)] = Some(id);
                }
            }

            let mut merge_ranks = HashMap::new();
            if let Some(merges_arr) = model_val.get("merges").and_then(Value::as_array) {
                for (rank, entry) in merges_arr.iter().enumerate() {
                    if let Some(pair_str) = entry.as_str() {
                        if let Some((left, right)) = pair_str.split_once(' ') {
                            merge_ranks
                                .entry((left.to_owned(), right.to_owned()))
                                .or_insert(rank);
                        }
                    } else if let Some(pair_arr) = entry.as_array()
                        && pair_arr.len() == 2
                        && let (Some(left), Some(right)) =
                            (pair_arr[0].as_str(), pair_arr[1].as_str())
                    {
                        merge_ranks
                            .entry((left.to_owned(), right.to_owned()))
                            .or_insert(rank);
                    }
                }
            }

            let unk_id = model_val
                .get("unk_token")
                .and_then(Value::as_str)
                .and_then(|u| vocab.get(u).copied());
            let byte_fallback = model_val
                .get("byte_fallback")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let continuing_subword_prefix = model_val
                .get("continuing_subword_prefix")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let end_of_word_suffix = model_val
                .get("end_of_word_suffix")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let fuse_unk = model_val
                .get("fuse_unk")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            Ok(HfModel::Bpe {
                vocab,
                merge_ranks,
                unk_id,
                byte_tokens,
                byte_fallback,
                continuing_subword_prefix,
                end_of_word_suffix,
                fuse_unk,
            })
        }
        "Unigram" => {
            let vocab_arr = model_val
                .get("vocab")
                .and_then(Value::as_array)
                .ok_or_else(|| cap_err("Unigram model missing 'vocab' array"))?;
            let unk_idx = model_val
                .get("unk_id")
                .and_then(Value::as_u64)
                .and_then(|u| usize::try_from(u).ok());
            let unk_id = unk_idx.and_then(|u| u32::try_from(u).ok());
            let byte_fallback = model_val
                .get("byte_fallback")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let mut token_to_id = HashMap::with_capacity(vocab_arr.len());
            let mut scores = Vec::with_capacity(vocab_arr.len());
            let mut token_types = Vec::with_capacity(vocab_arr.len());
            let mut byte_tokens = [None; 256];
            let mut max_token_byte_len = 0usize;
            let mut min_vocab_score = 0.0_f64;

            for (idx, item) in vocab_arr.iter().enumerate() {
                let pair = item
                    .as_array()
                    .filter(|a| a.len() >= 2)
                    .ok_or_else(|| cap_err("Unigram vocab entry must be [token, score]"))?;
                let tok = pair[0]
                    .as_str()
                    .ok_or_else(|| cap_err("Unigram vocab token must be a string"))?;
                let score = pair[1].as_f64().unwrap_or(0.0);
                let id =
                    u32::try_from(idx).map_err(|_| cap_err("Unigram vocab size overflows u32"))?;

                id_map.entry(id).or_insert_with(|| tok.to_owned());
                token_to_id.insert(tok.to_owned(), id);

                #[expect(clippy::cast_possible_truncation)]
                scores.push(score as f32);

                let is_special = special_ids.contains(&id) || unk_idx == Some(idx);
                let is_byte = parse_hex_byte_token(tok)
                    .inspect(|&b| {
                        byte_tokens[usize::from(b)] = Some(id);
                    })
                    .is_some();

                let ttype = if unk_idx == Some(idx) {
                    TokenType::Unknown
                } else if is_special {
                    TokenType::Control
                } else if is_byte {
                    TokenType::Byte
                } else {
                    TokenType::Normal
                };
                token_types.push(ttype);

                if ttype == TokenType::Normal {
                    max_token_byte_len = max_token_byte_len.max(tok.len());
                    if score.is_finite() {
                        min_vocab_score = min_vocab_score.min(score);
                    }
                }
            }
            for (&id, tok) in id_map.iter() {
                token_to_id.entry(tok.clone()).or_insert(id);
                if let Some(b) = parse_hex_byte_token(tok) {
                    byte_tokens[usize::from(b)] = Some(id);
                }
            }

            Ok(HfModel::Unigram {
                token_to_id,
                scores,
                token_types,
                byte_tokens,
                max_token_byte_len,
                min_vocab_score,
                unk_id,
                byte_fallback,
            })
        }
        other => Err(cap_err(format!("unsupported model.type '{other}'"))),
    }
}

fn apply_tokenizer_config(
    token_to_id: &HashMap<String, u32>,
    cfg_str: &str,
    special: &mut SpecialTokens,
) -> Result<Option<String>, K3Error> {
    let cfg: Value = serde_json::from_str(cfg_str)
        .map_err(|e| cap_err(format!("malformed tokenizer_config.json: {e}")))?;

    let resolve_tok = |key: &str| -> Option<u32> {
        let tok_str = match cfg.get(key) {
            Some(Value::String(s)) => Some(s.as_str()),
            Some(Value::Object(obj)) => obj.get("content").and_then(Value::as_str),
            _ => None,
        }?;
        token_to_id.get(tok_str).copied()
    };

    special.bos_token_id = resolve_tok("bos_token");
    special.eos_token_id = resolve_tok("eos_token");
    special.padding_token_id = resolve_tok("pad_token");
    if let Some(add_bos) = cfg.get("add_bos_token").and_then(Value::as_bool) {
        special.add_bos_token = add_bos;
    }
    let chat_template_raw = cfg.get("chat_template").and_then(|tmpl| match tmpl {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) => arr
            .iter()
            .find(|item| item.get("name").and_then(Value::as_str) == Some("default"))
            .or_else(|| arr.first())
            .and_then(|item| item.get("template").and_then(Value::as_str))
            .map(str::to_owned),
        _ => None,
    });
    Ok(chat_template_raw)
}

fn first_matching_token_id(token_to_id: &HashMap<String, u32>, candidates: &[&str]) -> Option<u32> {
    candidates
        .iter()
        .find_map(|&cand| token_to_id.get(cand).copied())
}

fn extract_hf_special_tokens_and_template(
    token_to_id: &HashMap<String, u32>,
    post_processor: Option<&HfPostProcessor>,
    tokenizer_config_json: Option<&str>,
) -> Result<(SpecialTokens, ChatTemplate), K3Error> {
    let mut special = SpecialTokens::default();
    let chat_template_raw = tokenizer_config_json
        .map(|cfg_str| apply_tokenizer_config(token_to_id, cfg_str, &mut special))
        .transpose()?
        .flatten();

    if special.bos_token_id.is_none() {
        special.bos_token_id = first_matching_token_id(
            token_to_id,
            &[
                "<s>",
                "<bos>",
                "<|begin_of_text|>",
                "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>",
            ],
        );
    }
    if special.eos_token_id.is_none() {
        special.eos_token_id = first_matching_token_id(
            token_to_id,
            &[
                "</s>",
                "<eos>",
                "<|endoftext|>",
                "<|end_of_text|>",
                "<|eot_id|>",
                "<|im_end|>",
                "<|end|>",
                "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
            ],
        );
    }
    if special.padding_token_id.is_none() {
        special.padding_token_id =
            first_matching_token_id(token_to_id, &["<pad>", "[PAD]", "<|padding|>", "<|pad|>"]);
    }
    special.eot_token_id = first_matching_token_id(
        token_to_id,
        &[
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<turn|>",
            "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
        ],
    );

    if !special.add_bos_token
        && let Some(bos_id) = special.bos_token_id
        && let Some(pp) = post_processor
        && pp.leading_single_special_id(token_to_id) == Some(bos_id)
    {
        special.add_bos_token = true;
    }

    for opt in [special.eos_token_id, special.eot_token_id] {
        if let Some(id) = opt
            && !special.stop_tokens.contains(&id)
        {
            special.stop_tokens.push(id);
        }
    }
    for marker in [
        "<|im_end|>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|end|>",
        "<end_of_turn>",
        "<turn|>",
        "</s>",
        "<eos>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
        "<nexa_end>",
        "<end_function_call>",
    ] {
        if let Some(&id) = token_to_id.get(marker)
            && !special.stop_tokens.contains(&id)
        {
            special.stop_tokens.push(id);
        }
        if !special.stop_sequences.iter().any(|s| s == marker) {
            special.stop_sequences.push(marker.to_owned());
        }
    }
    special.stop_tokens.sort_unstable();
    special.stop_tokens.dedup();

    for (tok, &id) in token_to_id {
        if is_functional_action_token(tok) {
            special.functional_tokens.push((tok.clone(), id));
        }
    }
    special.functional_tokens.sort_by_key(|(_, id)| *id);

    Ok((special, ChatTemplate::new(chat_template_raw)))
}

fn deduplicate_leading_bos_encoding(enc: &mut HfEncoding, bos_token_id: Option<u32>) {
    let Some(bos_id) = bos_token_id else {
        return;
    };
    while enc.ids.len() >= 2 && enc.ids[0] == bos_id && enc.ids[1] == bos_id {
        enc.ids.remove(0);
        if !enc.type_ids.is_empty() {
            enc.type_ids.remove(0);
        }
        if !enc.attention_mask.is_empty() {
            enc.attention_mask.remove(0);
        }
        if !enc.special_tokens_mask.is_empty() {
            enc.special_tokens_mask.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn miri_hf_wordpiece_bpe_unigram_smoke() {
        // WordPiece pair encoding
        let wp = json!({
            "added_tokens": [
                { "id": 0, "content": "[UNK]", "special": true },
                { "id": 1, "content": "[CLS]", "special": true },
                { "id": 2, "content": "[SEP]", "special": true }
            ],
            "normalizer": { "type": "BertNormalizer" },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "post_processor": { "type": "BertProcessing", "cls": ["[CLS]", 1], "sep": ["[SEP]", 2] },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "vocab": { "[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "world": 4, "##s": 5 }
            }
        });
        let wp_tok = HfTokenizer::from_json_str(&wp.to_string()).expect("wp");
        let (ids, tids) = wp_tok.encode_pair_ids("Hello", "worlds").expect("pair");
        assert_eq!(ids, vec![1, 3, 2, 4, 5, 2]);
        assert_eq!(tids, vec![0, 0, 0, 1, 1, 1]);

        // BPE tuple merge + ByteLevel
        let bpe = json!({
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": true },
            "decoder": { "type": "ByteLevel" },
            "model": {
                "type": "BPE",
                "vocab": { "h": 0, "i": 1, "hi": 2 },
                "merges": [["h", "i"]]
            }
        });
        let bpe_tok = HfTokenizer::from_json_str(&bpe.to_string()).expect("bpe");
        assert_eq!(bpe_tok.encode("hi").expect("bpe enc"), vec![2]);
        assert_eq!(bpe_tok.decode(&[2]).expect("bpe dec"), "hi");

        // Unigram + Metaspace + TemplateProcessing BOS dedup
        let uni = json!({
            "added_tokens": [{ "id": 0, "content": "<unk>", "special": true }, { "id": 1, "content": "<s>", "special": true }],
            "pre_tokenizer": { "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always" },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{ "SpecialToken": { "id": "<s>", "type_id": 0 } }, { "Sequence": { "id": "A", "type_id": 0 } }],
                "pair": [{ "SpecialToken": { "id": "<s>", "type_id": 0 } }, { "Sequence": { "id": "A", "type_id": 0 } }, { "Sequence": { "id": "B", "type_id": 1 } }],
                "special_tokens": { "<s>": { "id": "<s>", "ids": [1], "tokens": ["<s>"] } }
            },
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["\u{2581}hi", -1.0]]
            }
        });
        let uni_tok = HfTokenizer::from_json_str(&uni.to_string()).expect("uni");
        assert_eq!(
            uni_tok.encode_formatted("<s>hi").expect("dedup"),
            vec![1, 2]
        );
    }
}
