//! Comprehensive parity tests for `HuggingFace` `tokenizer.json` (`WordPiece`, `ByteLevel` BPE,
//! `Unigram`), pair `token_type_ids`, expanded `ChatTemplate` variants (`Granite`, `BitNet`,
//! `Phi4`, `Qwen3`, `Gemma` 2/3/4), and single-BOS deduplication.

use jero_core::{GgufArray, GgufFile, GgufValue};
use jero_tokenizer::{
    ChatMessage, ChatTemplate, ChatTemplateKind, ChatTemplateOptions, GgufTokenizer, HfTokenizer,
    Tokenizer, deduplicate_leading_bos, format_qwen3_messages, gpt2_byte_to_char,
};
use serde_json::json;

fn build_gguf_v3(kvs: &[(&str, GgufValue<'_>)]) -> Vec<u8> {
    fn write_str(buf: &mut Vec<u8>, s: &str) {
        let len = u64::try_from(s.len()).expect("string len fits u64");
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3_u32.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());
    let kv_len = u64::try_from(kvs.len()).expect("kv count fits u64");
    buf.extend_from_slice(&kv_len.to_le_bytes());

    for (key, val) in kvs {
        write_str(&mut buf, key);
        match val {
            GgufValue::Uint32(v) => {
                buf.extend_from_slice(&4_u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufValue::Bool(v) => {
                buf.extend_from_slice(&7_u32.to_le_bytes());
                buf.push(u8::from(*v));
            }
            GgufValue::String(s) => {
                buf.extend_from_slice(&8_u32.to_le_bytes());
                write_str(&mut buf, s);
            }
            GgufValue::Array(GgufArray::String(items)) => {
                buf.extend_from_slice(&9_u32.to_le_bytes());
                buf.extend_from_slice(&8_u32.to_le_bytes());
                let count = u64::try_from(items.len()).expect("array len fits u64");
                buf.extend_from_slice(&count.to_le_bytes());
                for item in items {
                    write_str(&mut buf, item);
                }
            }
            GgufValue::Array(GgufArray::Int32(items)) => {
                buf.extend_from_slice(&9_u32.to_le_bytes());
                buf.extend_from_slice(&5_u32.to_le_bytes());
                let count = u64::try_from(items.len()).expect("array len fits u64");
                buf.extend_from_slice(&count.to_le_bytes());
                for item in items {
                    buf.extend_from_slice(&item.to_le_bytes());
                }
            }
            other => panic!("unsupported GgufValue in test builder: {other:?}"),
        }
    }
    let rem = buf.len() % 32;
    if rem != 0 {
        buf.resize(buf.len() + (32 - rem), 0);
    }
    buf
}

fn build_ms_marco_minilm_json() -> serde_json::Value {
    json!({
        "version": "1.0",
        "added_tokens": [
            { "id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 100, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 101, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 102, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": null,
            "lowercase": true
        },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "[SEP]", "type_id": 0 } }
            ],
            "pair": [
                { "SpecialToken": { "id": "[CLS]", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "[SEP]", "type_id": 0 } },
                { "Sequence": { "id": "B", "type_id": 1 } },
                { "SpecialToken": { "id": "[SEP]", "type_id": 1 } }
            ],
            "special_tokens": {
                "[CLS]": { "id": "[CLS]", "ids": [101], "tokens": ["[CLS]"] },
                "[SEP]": { "id": "[SEP]", "ids": [102], "tokens": ["[SEP]"] }
            }
        },
        "decoder": {
            "type": "WordPiece",
            "prefix": "##",
            "cleanup": true
        },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 100,
                "[CLS]": 101,
                "[SEP]": 102,
                "what": 2054,
                "is": 2003,
                "rust": 18399,
                "cafe": 7668,
                "token": 19204,
                "##ize": 4697,
                "##d": 2094,
                "a": 1037,
                "lang": 11374,
                "##uage": 19412,
                "?": 1029,
                ".": 1012,
                "中": 704
            }
        }
    })
}

#[test]
fn hf_wordpiece_ms_marco_minilm_pair_and_type_ids() {
    let tok_json = build_ms_marco_minilm_json();
    let tok = HfTokenizer::from_json_str(&tok_json.to_string()).expect("parse WordPiece");

    // 1. Single sequence: [CLS] what is café? [SEP] (accents stripped + lowercase + punct split)
    let single = tok
        .encode_single("What is Café?", true)
        .expect("single encode");
    assert_eq!(single.ids, vec![101, 2054, 2003, 7668, 1029, 102]);
    assert_eq!(single.type_ids, vec![0, 0, 0, 0, 0, 0]);
    assert_eq!(single.special_tokens_mask, vec![1, 0, 0, 0, 0, 1]);
    assert_eq!(tok.decode(&single.ids).expect("decode"), "what is cafe?");

    // 2. Pair sequence (cross-encoder ms-marco-MiniLM): [CLS] query [SEP] doc [SEP]
    let (pair_ids, pair_types) = tok
        .encode_pair_ids("What is Rust?", "Rust is a tokenized language.")
        .expect("pair encode");
    assert_eq!(
        pair_ids,
        vec![
            101,   // [CLS]
            2054,  // what
            2003,  // is
            18399, // rust
            1029,  // ?
            102,   // [SEP]
            18399, // rust
            2003,  // is
            1037,  // a
            19204, // token
            4697,  // ##ize
            2094,  // ##d
            11374, // lang
            19412, // ##uage
            1012,  // .
            102,   // [SEP]
        ]
    );
    assert_eq!(
        pair_types,
        vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    );

    // 3. Unknown subword inside a word collapses whole word to [UNK] (100), and CJK is padded.
    let cjk_unk = tok.encode("中xyz").expect("cjk + unk");
    assert_eq!(cjk_unk, vec![101, 704, 100, 102]);
}

#[test]
fn hf_byte_level_bpe_tuple_and_string_merges_added_tokens_and_bert_proc() {
    let mut vocab = serde_json::Map::new();
    let special_list = [
        ("<|endoftext|>", 0_u32),
        ("<|im_start|>", 1),
        ("<|im_end|>", 2),
        ("<s>", 3),
        ("</s>", 4),
    ];
    for (s, id) in special_list {
        vocab.insert(s.to_owned(), json!(id));
    }
    let mut next_id = 5_u32;
    for byte in 0_u8..=u8::MAX {
        vocab.insert(gpt2_byte_to_char(byte).to_string(), json!(next_id));
        next_id += 1;
    }
    for extra in ["\u{0120}he", "\u{0120}hello", "202", "us", "user"] {
        vocab.insert(extra.to_owned(), json!(next_id));
        next_id += 1;
    }

    // Mix of tuple merges `["a", "b"]` and string merges `"a b"` + Llama3 Split + ByteLevel.
    let tok_json = json!({
        "added_tokens": [
            { "id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 3, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 4, "content": "</s>", "single_word": true, "lstrip": true, "rstrip": true, "normalized": false, "special": true }
        ],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "decoder": { "type": "ByteLevel" },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [
                ["\u{0120}", "h"],
                ["\u{0120}h", "e"],
                "\u{0120}he l",
                "\u{0120}hel l",
                ["\u{0120}hell", "o"],
                "2 0",
                ["20", "2"],
                "u s",
                ["us", "e"],
                ["use", "r"]
            ]
        }
    });

    let tok = HfTokenizer::from_json_str(&tok_json.to_string()).expect("parse ByteLevel BPE");
    let text = "<|im_start|>user\n hello 2026 🚀<|im_end|>";
    let ids = tok.encode(text).expect("encode byte-level bpe");

    assert_eq!(ids[0], 1, "<|im_start|> matched before pretokenizer");
    assert_eq!(ids[1], tok.token_to_id("user").unwrap());
    assert_eq!(ids[3], tok.token_to_id("\u{0120}hello").unwrap());
    assert_eq!(ids[4], tok.token_to_id("\u{0120}").unwrap());
    assert_eq!(ids[5], tok.token_to_id("202").unwrap());
    assert_eq!(ids[6], tok.token_to_id("6").unwrap());
    assert_eq!(*ids.last().unwrap(), 2, "<|im_end|> matched atomically");

    // `decode` skips special tokens (<|im_start|>, <|im_end|>) while roundtripping text & emoji.
    assert_eq!(tok.decode(&ids).expect("decode"), "user\n hello 2026 🚀");
    assert_eq!(
        tok.decode_with_special_tokens(&ids, false)
            .expect("raw decode"),
        text
    );

    // `lstrip` + `rstrip` + `single_word` on `</s>`
    let stripped = tok.encode("user   </s>   hello").expect("lstrip/rstrip");
    assert_eq!(
        stripped,
        vec![
            tok.token_to_id("user").unwrap(),
            4,
            tok.token_to_id("h").unwrap(),
            tok.token_to_id("e").unwrap(),
            tok.token_to_id("l").unwrap(),
            tok.token_to_id("l").unwrap(),
            tok.token_to_id("o").unwrap(),
        ]
    );
}

#[test]
fn hf_unigram_xlmr_roberta_pair_and_gemma_prepend_byte_fallback() {
    // 1. XLM-R / bge-reranker style Unigram + Metaspace + RobertaProcessing
    let xlmr_json = json!({
        "added_tokens": [
            { "id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 1, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 3, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
        ],
        "normalizer": { "type": "NFKC" },
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": "always",
            "split": true
        },
        "post_processor": {
            "type": "RobertaProcessing",
            "sep": ["</s>", 2],
            "cls": ["<s>", 0],
            "trim_offsets": true,
            "add_prefix_space": true
        },
        "decoder": {
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": "always"
        },
        "model": {
            "type": "Unigram",
            "unk_id": 3,
            "byte_fallback": false,
            "vocab": [
                ["<s>", 0.0],
                ["<pad>", 0.0],
                ["</s>", 0.0],
                ["<unk>", 0.0],
                ["\u{2581}hello", -1.2],
                ["\u{2581}world", -1.3],
                ["\u{2581}helloworld", -15.0],
                ["\u{2581}", -4.0]
            ]
        }
    });

    let xlmr = HfTokenizer::from_json_str(&xlmr_json.to_string()).expect("parse XLM-R Unigram");
    let pair = xlmr.encode_pair("hello", "world", true).expect("xlmr pair");
    // RobertaProcessing emits <s> A </s> </s> B </s> with all type_ids = 0
    assert_eq!(pair.ids, vec![0, 4, 2, 2, 5, 2]);
    assert_eq!(pair.type_ids, vec![0, 0, 0, 0, 0, 0]);
    assert_eq!(xlmr.decode(&pair.ids).expect("decode xlmr"), "hello world");
}

#[test]
fn hf_unigram_gemma_prepend_byte_fallback_and_single_bos() {
    let mut gemma_vocab: Vec<serde_json::Value> = vec![
        json!(["<pad>", 0.0]),
        json!(["<eos>", 0.0]),
        json!(["<bos>", 0.0]),
        json!(["<unk>", 0.0]),
        json!(["\u{2581}hi", -1.0]),
        json!(["\u{2581}", -2.0]),
    ];
    for b in 0_u8..=u8::MAX {
        gemma_vocab.push(json!([format!("<0x{b:02X}>"), -10.0]));
    }
    let gemma_json = json!({
        "added_tokens": [
            { "id": 0, "content": "<pad>", "special": true },
            { "id": 1, "content": "<eos>", "special": true },
            { "id": 2, "content": "<bos>", "special": true },
            { "id": 3, "content": "<unk>", "special": true }
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                { "type": "Prepend", "prepend": "\u{2581}" },
                { "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" }
            ]
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } }
            ],
            "pair": [
                { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "Sequence": { "id": "B", "type_id": 1 } }
            ],
            "special_tokens": {
                "<bos>": { "id": "<bos>", "ids": [2], "tokens": ["<bos>"] }
            }
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                { "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " },
                { "type": "ByteFallback" },
                { "type": "Fuse" },
                { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
            ]
        },
        "model": {
            "type": "Unigram",
            "unk_id": 3,
            "byte_fallback": true,
            "vocab": gemma_vocab
        }
    });

    let gemma = HfTokenizer::from_json_str(&gemma_json.to_string()).expect("parse Gemma Unigram");
    let hi_ids = gemma.encode("hi 🚀").expect("encode gemma byte fallback");
    assert_eq!(hi_ids[0], 2);
    assert_eq!(hi_ids[1], 4);
    assert_eq!(gemma.decode(&hi_ids).expect("decode gemma"), "hi 🚀");

    // Single-BOS deduplication when formatted text already begins with `<bos>`
    let dedup_ids = gemma
        .encode_formatted("<bos>hi")
        .expect("single BOS dedup on HfTokenizer");
    assert_eq!(dedup_ids, vec![2, 4]);
}

#[test]
fn chat_template_granite_bitnet_qwen3_gemma4_and_phi4_parity() {
    // 1. Granite
    let granite = ChatTemplate::new(Some(
        "{% for m in messages %}<|start_of_role|>{{ m['role'] }}<|end_of_role|>{{ m['content'] }}<|end_of_text|>\n{% endfor %}<|start_of_role|>assistant<|end_of_role|>\n".to_owned(),
    ));
    assert_eq!(granite.kind(), ChatTemplateKind::Granite);
    assert_eq!(
        granite.format_messages(&[ChatMessage::system("Be helpful."), ChatMessage::user("Hi")]),
        "<|start_of_role|>system<|end_of_role|>Be helpful.<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Hi<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>\n"
    );

    // 2. BitNet (microsoft/bitnet-b1.58-2B-4T)
    let bitnet = ChatTemplate::new(Some(
        "<|begin_of_text|>{% for message in messages %}{% if message['role'] == 'system' %}System: {{ message['content'] | trim }}<|eot_id|>{% elif message['role'] == 'user' %}User: {{ message['content'] | trim }}<|eot_id|>{% elif message['role'] == 'assistant' %}Assistant: {{ message['content'] | trim }}<|eot_id|>{% endif %}{% endfor %}Assistant:".to_owned(),
    ));
    assert_eq!(bitnet.kind(), ChatTemplateKind::BitNet);
    assert_eq!(
        bitnet.format_messages(&[ChatMessage::system("Sys"), ChatMessage::user("Hi")]),
        "<|begin_of_text|>System: Sys<|eot_id|>User: Hi<|eot_id|>Assistant:"
    );

    // 3. Qwen3 enable_thinking=false vs enable_thinking=true
    let qwen3 = ChatTemplate::new(Some(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{%- if enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}".to_owned(),
    ));
    assert_eq!(qwen3.kind(), ChatTemplateKind::ChatMl);
    let qwen3_no_think = qwen3.format_messages_with_options(
        &[ChatMessage::user("2+2?")],
        ChatTemplateOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
        },
    );
    assert_eq!(
        qwen3_no_think,
        "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(
        format_qwen3_messages(&[ChatMessage::user("2+2?")], false),
        qwen3_no_think
    );
    assert_eq!(
        format_qwen3_messages(&[ChatMessage::user("2+2?")], true),
        "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"
    );

    // 4. Gemma 4 (<|turn>...<turn|>)
    let gemma4 = ChatTemplate::new(Some(
        "{{ bos_token }}{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}<|turn>model\n".to_owned(),
    ));
    assert_eq!(gemma4.kind(), ChatTemplateKind::Gemma);
    assert_eq!(
        gemma4.format_messages(&[
            ChatMessage::system("Sys"),
            ChatMessage::user("Hi"),
            ChatMessage::assistant("Ok"),
            ChatMessage::user("Next"),
        ]),
        "<|turn>system\nSys<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nOk<turn|>\n<|turn>user\nNext<turn|>\n<|turn>model\n"
    );

    // 5. Phi-4
    let phi4 = ChatTemplate::new(Some(
        "{% for m in messages %}<|im_start|>{{ m['role'] }}<|im_sep|>{{ m['content'] }}<|im_end|>{% endfor %}<|im_start|>assistant<|im_sep|>".to_owned(),
    ));
    assert_eq!(phi4.kind(), ChatTemplateKind::Phi4);
    assert_eq!(
        phi4.format_messages(&[ChatMessage::user("Hi")]),
        "<|im_start|>user<|im_sep|>Hi<|im_end|><|im_start|>assistant<|im_sep|>"
    );
}

#[test]
fn single_bos_deduplication_across_gguf_and_helper() {
    let mut vec_tokens = vec![128_000, 128_000, 42, 43];
    deduplicate_leading_bos(&mut vec_tokens, Some(128_000));
    assert_eq!(vec_tokens, vec![128_000, 42, 43]);

    // Even if BOS token is marked Normal (type=1) in GGUF, `encode` / `encode_formatted`
    // must match it atomically and never emit BOS twice.
    let vocab = vec!["<unk>", "<|begin_of_text|>", "<|eot_id|>", "User:", "hi"];
    let types = vec![2, 1, 3, 1, 1];
    let bytes = build_gguf_v3(&[
        ("general.architecture", GgufValue::String("bitnet")),
        ("tokenizer.ggml.model", GgufValue::String("gpt2")),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(GgufArray::String(vocab)),
        ),
        (
            "tokenizer.ggml.token_type",
            GgufValue::Array(GgufArray::Int32(types)),
        ),
        ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1)),
        ("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2)),
        ("tokenizer.ggml.add_bos_token", GgufValue::Bool(true)),
    ]);
    let gguf = GgufFile::parse(&bytes).expect("parse gguf");
    let tok = GgufTokenizer::from_gguf(&gguf).expect("load gguf");

    let formatted = "<|begin_of_text|>User:hi<|eot_id|>";
    let ids = tok.encode_formatted(formatted).expect("encode_formatted");
    assert_eq!(ids, vec![1, 3, 4, 2]);
    assert_eq!(ids.iter().filter(|&&id| id == 1).count(), 1);
}
