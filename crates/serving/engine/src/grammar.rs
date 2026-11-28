// SPDX-License-Identifier: Apache-2.0
//! Grammar-guided constrained decoding.
//!
//! Wraps `llguidance` to compile JSON schemas, regex patterns, or Lark/EBNF
//! grammars into token masks for constrained decoding. Each request with a
//! `GuidedGrammar` gets its own `GrammarGuide` that tracks parser state and
//! provides the set of allowed tokens at each step.

use std::fmt::Write;
use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use scratchy_core_common::sampling::{GuidedGrammar, ThinkFirst};
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

use crate::grammar_vocab::{GrammarToken, GrammarTokens};

// Re-export for consumers (the GPU workers).
pub use llguidance::ParserFactory as LlgParserFactory;

/// A compiled grammar guide that tracks parser state for constrained decoding.
///
/// Created once per request (when `guided_grammar` is set), then queried
/// and advanced at each decode step.
///
/// Matches Python's `GuidanceGrammar` in `backend_guidance.py`:
/// - `terminated` is set when EOS is consumed while the matcher is stopped.
/// - Until terminated, `allowed_tokens()` returns EOS-only when stopped
///   (via `compute_mask_or_eos`), allowing the model to naturally sample EOS.
/// - After terminated, `allowed_tokens()` returns `None` (no mask needed).
pub struct GrammarGuide {
    matcher: Matcher,
    /// Set to `true` once EOS has been consumed while the matcher is stopped.
    /// Mirrors Python's `GuidanceGrammar.terminated`.
    terminated: bool,
    /// Where the reply is before its grammar applies ([`ThinkFirst`]): `None` once the grammar
    /// does, or from the start.
    think: Option<ThinkFirst>,
}

/// A generic JSON schema that matches any valid JSON object.
const JSON_OBJECT_SCHEMA: &str = r#"{"type": "object"}"#;

// ---------------------------------------------------------------------------
// Structural tag → Lark grammar conversion
// ---------------------------------------------------------------------------

/// A single structural tag definition.
///
/// Mirrors Python's `llguidance.StructTag`.
#[derive(Debug, Clone)]
struct StructTag {
    trigger: String,
    begin: String,
    grammar: serde_json::Value,
    end: String,
}

/// JSON-escape a string for use as a Lark terminal literal (double-quoted).
fn json_escape(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{}\"", s))
}

/// Convert a structural tag spec (JSON string) into a Lark grammar string.
///
/// This is a faithful port of Python's `llguidance.StructTag.to_grammar()`.
/// The spec comes from the API's `response_format` field after JSON serialization
/// of either `LegacyStructuralTagResponseFormat` or `NewStructuralTagResponseFormat`.
///
/// The returned string is either:
/// - A Lark grammar string (when no side grammars are needed)
/// - A JSON `{"grammars": [...]}` string (when tags use Lark sub-grammars)
pub fn structural_tag_to_grammar(spec_json: &str) -> Result<String, String> {
    let spec: serde_json::Value =
        serde_json::from_str(spec_json).map_err(|e| format!("invalid structural_tag JSON: {e}"))?;

    // Parse into StructTag list. Support both legacy (structures+triggers) and new (format) shapes.
    let tags = parse_struct_tags(&spec)?;
    if tags.is_empty() {
        return Err("structural_tag must contain at least one tag".into());
    }

    // Validate: begin must start with trigger
    for tag in &tags {
        if !tag.begin.starts_with(&tag.trigger) {
            return Err(format!(
                "structural tag begin {:?} must start with trigger {:?}",
                tag.begin, tag.trigger
            ));
        }
    }

    // Build the Lark grammar — matching Python's StructTag.to_grammar() exactly.
    let text_regex = r"(.|\n)*";
    let assume_special = true;

    let tag_options: Vec<String> = (0..tags.len()).map(|i| format!("tag_{i}")).collect();
    let tag_options_str = tag_options.join(" | ");

    let mut lark = String::new();
    writeln!(lark, "%llguidance {{}}").unwrap();
    writeln!(lark, "start: ({tag_options_str})* tag_end").unwrap();
    writeln!(lark, "tag_end: TAG_TEXT").unwrap();
    writeln!(lark, "TAG_TEXT: /{text_regex}/").unwrap();

    let mut side_grammars: Vec<serde_json::Value> = Vec::new();

    for (idx, tag) in tags.iter().enumerate() {
        lark.push('\n');
        let tag_rule = format!("tag_{idx}");

        // Determine grammar directive
        let grammar_str = match &tag.grammar {
            serde_json::Value::String(s) => s.clone(),
            other => serde_json::to_string(other)
                .map_err(|e| format!("failed to serialize grammar: {e}"))?,
        };

        let grm = if grammar_str.trim_start().starts_with('{') {
            // JSON schema
            format!("%json {grammar_str}")
        } else {
            // Lark sub-grammar — needs side grammar
            let gname = format!("{tag_rule}_grm");
            side_grammars.push(serde_json::json!({
                "name": gname,
                "lark_grammar": grammar_str
            }));
            format!("@{gname}")
        };

        let beg = &tag.begin[tag.trigger.len()..];
        let beg_escaped = if beg.is_empty() {
            String::new()
        } else {
            json_escape(beg)
        };
        let end_escaped = if tag.end.is_empty() {
            String::new()
        } else {
            json_escape(&tag.end)
        };

        let body = format!("{beg_escaped} {grm} {end_escaped}")
            .trim()
            .to_string();

        if assume_special && tag.trigger.starts_with('<') && tag.trigger.ends_with('>') {
            // Special token trigger — use directly
            writeln!(lark, "{tag_rule}: TAG_TEXT {} {body}", tag.trigger).unwrap();
        } else {
            // Text trigger — use lazy lexeme
            let trig_escaped = json_escape(&tag.trigger);
            writeln!(lark, "{tag_rule}_trig[lazy]: TAG_TEXT {trig_escaped}").unwrap();
            writeln!(lark, "{tag_rule}: {tag_rule}_trig {body}").unwrap();
        }
    }

    let lark = lark.trim_start().to_string();

    if side_grammars.is_empty() {
        Ok(lark)
    } else {
        // Wrap in JSON grammars array with the main grammar first
        side_grammars.insert(
            0,
            serde_json::json!({
                "name": "struct_tag",
                "lark_grammar": lark
            }),
        );
        serde_json::to_string(&serde_json::json!({ "grammars": side_grammars }))
            .map_err(|e| format!("failed to serialize grammars: {e}"))
    }
}

/// Parse the structural tag spec into a list of `StructTag`s.
fn parse_struct_tags(spec: &serde_json::Value) -> Result<Vec<StructTag>, String> {
    // Legacy format: { type: "structural_tag", structures: [...], triggers: [...] }
    if let Some(structures) = spec.get("structures") {
        let structures = structures
            .as_array()
            .ok_or("structural_tag 'structures' must be an array")?;

        let triggers: Vec<String> = spec
            .get("triggers")
            .and_then(|t| t.as_array())
            .ok_or("structural_tag 'triggers' must be an array")?
            .iter()
            .map(|v| {
                v.as_str()
                    .ok_or("trigger must be a string".to_string())
                    .map(|s| s.to_string())
            })
            .collect::<Result<_, _>>()?;

        let mut tags = Vec::new();
        for s in structures {
            let begin = s
                .get("begin")
                .and_then(|v| v.as_str())
                .ok_or("structure 'begin' must be a string")?;
            let end = s
                .get("end")
                .and_then(|v| v.as_str())
                .ok_or("structure 'end' must be a string")?;
            // Accept both "schema" and "structural_tag_schema" keys
            let grammar = s
                .get("schema")
                .or_else(|| s.get("structural_tag_schema"))
                .cloned()
                .unwrap_or(serde_json::Value::Null);

            let trigger = triggers
                .iter()
                .find(|t| begin.starts_with(t.as_str()))
                .ok_or_else(|| {
                    format!(
                        "no trigger found for begin {:?} in triggers {:?}",
                        begin, triggers
                    )
                })?;
            tags.push(StructTag {
                trigger: trigger.clone(),
                begin: begin.to_string(),
                grammar,
                end: end.to_string(),
            });
        }
        return Ok(tags);
    }

    // New format: { type: "structural_tag", format: { ... } }
    if let Some(format_val) = spec.get("format") {
        // The format field can itself contain structures+triggers
        return parse_struct_tags(format_val);
    }

    Err("structural_tag spec must contain 'structures' or 'format'".into())
}

impl GrammarGuide {
    /// Build a grammar guide from a structural tag spec (JSON string).
    ///
    /// Converts the spec to a Lark grammar via `structural_tag_to_grammar()`
    /// then compiles it.
    pub fn from_structural_tag(spec: &str, factory: &Arc<ParserFactory>) -> Result<Self, String> {
        let lark = structural_tag_to_grammar(spec)?;
        // If the result is JSON (grammars array), use from_lark_or_grammar_list
        if lark.trim_start().starts_with('{') {
            let tlg =
                TopLevelGrammar::from_lark_or_grammar_list(&lark).map_err(|e| e.to_string())?;
            let parser = factory.create_parser(tlg).map_err(|e| e.to_string())?;
            Ok(Self {
                matcher: Matcher::new(Ok(parser)),
                terminated: false,
                think: None,
            })
        } else {
            Self::from_ebnf(&lark, factory)
        }
    }

    /// Build a grammar guide from a JSON schema.
    pub fn from_json_schema(
        schema: &serde_json::Value,
        factory: &Arc<ParserFactory>,
    ) -> Result<Self, String> {
        let grammar = TopLevelGrammar::from_json_schema(schema.clone());
        let parser = factory.create_parser(grammar).map_err(|e| e.to_string())?;
        Ok(Self {
            matcher: Matcher::new(Ok(parser)),
            terminated: false,
            think: None,
        })
    }

    /// Build a grammar guide from an arbitrary regex pattern.
    pub fn from_regex(pattern: &str, factory: &Arc<ParserFactory>) -> Result<Self, String> {
        let grammar = TopLevelGrammar::from_regex(pattern);
        let parser = factory.create_parser(grammar).map_err(|e| e.to_string())?;
        Ok(Self {
            matcher: Matcher::new(Ok(parser)),
            terminated: false,
            think: None,
        })
    }

    /// Build a grammar guide for generic JSON object output.
    pub fn from_json_object(factory: &Arc<ParserFactory>) -> Result<Self, String> {
        let schema: serde_json::Value =
            serde_json::from_str(JSON_OBJECT_SCHEMA).map_err(|e| e.to_string())?;
        Self::from_json_schema(&schema, factory)
    }

    /// Build a grammar guide from a Lark/EBNF grammar string.
    pub fn from_ebnf(grammar: &str, factory: &Arc<ParserFactory>) -> Result<Self, String> {
        let tlg = TopLevelGrammar::from_lark(grammar.to_string());
        let parser = factory.create_parser(tlg).map_err(|e| e.to_string())?;
        Ok(Self {
            matcher: Matcher::new(Ok(parser)),
            terminated: false,
            think: None,
        })
    }

    /// A request's grammar, as both workers build it: `grammar`, applied once a reasoning model
    /// has thought, where `think_first` says it would (`SamplingParams::think_first`).
    pub fn for_request(
        grammar: &GuidedGrammar,
        think_first: Option<ThinkFirst>,
        factory: &Arc<ParserFactory>,
    ) -> Result<Self, String> {
        let mut guide = Self::from_guided_grammar(grammar, factory)?;
        guide.think = think_first;
        Ok(guide)
    }

    /// Create a `GrammarGuide` from a `GuidedGrammar` specification.
    pub fn from_guided_grammar(
        grammar: &GuidedGrammar,
        factory: &Arc<ParserFactory>,
    ) -> Result<Self, String> {
        match grammar {
            GuidedGrammar::Json => Self::from_json_object(factory),
            GuidedGrammar::JsonSchema { schema } => Self::from_json_schema(schema, factory),
            GuidedGrammar::Regex { pattern } => Self::from_regex(pattern, factory),
            GuidedGrammar::Ebnf { grammar } => Self::from_ebnf(grammar, factory),
            GuidedGrammar::StructuralTag { spec } => Self::from_structural_tag(spec, factory),
        }
    }

    /// Get the set of token IDs allowed at the current state.
    ///
    /// Returns `None` only when terminated (EOS already consumed after grammar
    /// stopped). When the grammar is stopped but not yet terminated, returns
    /// EOS-only mask so the model naturally samples EOS.
    ///
    /// Matches Python's `_fill_bitmasks` + `fill_next_token_bitmask` flow:
    /// `compute_mask_or_eos()` returns EOS-only when stopped, normal mask otherwise.
    ///
    /// While a reasoning model thinks, `None`: no mask until its thinking closes. At a reply's
    /// first token, when it may open thinking, the grammar's tokens and the one that opens it.
    pub fn allowed_tokens(&mut self) -> Option<Vec<TokenId>> {
        if self.terminated {
            return None;
        }
        let open = match self.think {
            Some(ThinkFirst::Thinking { .. }) => return None,
            Some(ThinkFirst::MayOpen(tokens)) => Some(tokens.open),
            None => None,
        };
        match self.matcher.compute_mask_or_eos() {
            Ok(mask) => {
                let mut tokens = Vec::new();
                mask.iter_set_entries(|idx| tokens.push(idx as TokenId));
                tokens.extend(open.filter(|open| !tokens.contains(open)));
                Some(tokens)
            }
            Err(_) => None,
        }
    }

    /// Advance the parser to the next state given a sampled token.
    ///
    /// Mirrors Python's `GuidanceGrammar.accept_tokens()`:
    /// - If the matcher is already stopped, marks as terminated and returns
    ///   early (the EOS token was the signal to stop).
    /// - Otherwise, consumes the token normally.
    ///
    /// Returns `true` if the transition was valid, `false` on error.
    ///
    /// While a reasoning model thinks, its tokens aren't the grammar's: the one that closes its
    /// thinking starts the grammar from the next token. At a reply's first token, the one that
    /// opens thinking starts it; any other is the grammar's first.
    pub fn advance(&mut self, token_id: TokenId) -> bool {
        self.step(token_id).is_some()
    }

    /// The tokens each row of a verify of `drafts` may take: row `j`'s after `drafts[..j]`, through
    /// the row of the first draft the grammar refuses — its acceptance stops there, so no row past
    /// it is kept. `None` where no mask applies. Splash's constraint masks, which a constrained
    /// cycle's verify rows read, one a row (~/git/splash runtime/model/Runtime.cpp:1032-1051,
    /// 2935-2941). The guide is left as it was.
    pub fn verify_masks(&mut self, drafts: &[TokenId]) -> Vec<Option<Vec<TokenId>>> {
        let (think, terminated) = (self.think, self.terminated);
        let mut consumed = 0;
        let mut masks = vec![self.allowed_tokens()];
        for &draft in drafts {
            let refused =
                (masks.last().and_then(Option::as_ref)).is_some_and(|a| !a.contains(&draft));
            match refused {
                true => break,
                false => match self.step(draft) {
                    Some(n) => consumed += n,
                    None => break,
                },
            }
            masks.push(self.allowed_tokens());
        }
        // Every token `step` consumed it consumed validly, so the matcher holds them to give back.
        let _ = self.matcher.rollback(consumed);
        (self.think, self.terminated) = (think, terminated);
        masks
    }

    /// [`Self::advance`]: the tokens its matcher consumed (0 or 1), `None` on an invalid one.
    fn step(&mut self, token_id: TokenId) -> Option<usize> {
        match self.think {
            Some(ThinkFirst::Thinking { close }) => {
                if token_id == close {
                    self.think = None;
                }
                return Some(0);
            }
            Some(ThinkFirst::MayOpen(tokens)) if token_id == tokens.open => {
                self.think = Some(ThinkFirst::Thinking {
                    close: tokens.close,
                });
                return Some(0);
            }
            Some(ThinkFirst::MayOpen(_)) => self.think = None,
            None => {}
        }
        if self.matcher.is_stopped() {
            // Grammar already stopped — this token is EOS (or garbage after
            // stopped). Mark terminated so `allowed_tokens()` returns None.
            self.terminated = true;
            return Some(0);
        }
        self.matcher.consume_token(token_id).ok().map(|()| 1)
    }

    /// Check if the parser is in a finished/stopped state.
    pub fn is_finished(&self) -> bool {
        self.matcher.is_stopped()
    }

    /// Check if the grammar has been terminated (EOS consumed after stop).
    ///
    /// Mirrors Python's `GuidanceGrammar.is_terminated()`.
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }
}

/// Mask logits so that only `allowed` token IDs survive.
///
/// Sets all logits for tokens NOT in `allowed` to `-inf`.
/// This is applied early in the sampling pipeline (before penalties/temperature)
/// so that hard grammar constraints are not softened by later steps.
pub fn apply_grammar_mask(logits: &mut [f32], allowed: &[TokenId]) {
    // Mark allowed positions, then sweep all logits.
    let mut mask = vec![false; logits.len()];
    for &tid in allowed {
        let idx = tid as usize;
        if idx < mask.len() {
            mask[idx] = true;
        }
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if !mask[i] {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Whether a grammar names added token `name` rather than matching it as text: the tokenizer marks
/// it special, or it is named `<…>` (toktrie's reading of a tokenizer).
fn names_added(name: &str, special: bool) -> bool {
    special || (name.starts_with('<') && name.ends_with('>'))
}

/// The trie over `tokens`, its end of sequence `eos` when given. A token is its bytes; one a
/// grammar names ([`names_added`]) is its name behind toktrie's marker, so a grammar can name it
/// and never matches it as text. The end of sequence, end of turn, unknown and padding tokens are
/// the named ones toktrie recognizes by name.
fn token_trie(tokens: &dyn GrammarTokens, eos: Option<TokenId>) -> TokTrie {
    let vocab_size = tokens.vocab_size();
    let mut info = TokRxInfo::new(vocab_size, 0);
    let mut words: Vec<Vec<u8>> = Vec::with_capacity(vocab_size as usize);
    let mut absent = 0usize;
    for id in 0..vocab_size {
        words.push(match tokens.token(id) {
            GrammarToken::Text(bytes) => bytes.to_vec(),
            GrammarToken::Added {
                name,
                special,
                text,
            } => match names_added(&name, special) {
                false => text.to_vec(),
                true => {
                    match &*name {
                        "</s>"
                        | "<|endoftext|>"
                        | "<|end_of_text|>"
                        | "<｜end▁of▁sentence｜>"
                        | "<eos>" => info.tok_eos = id,
                        "<|end|>" | "<|eot_id|>" | "<|im_end|>" => info.tok_end_of_turn = Some(id),
                        "<unk>" | "<|unk|>" => info.tok_unk = Some(id),
                        "<pad>" | "<|pad|>" => info.tok_pad = Some(id),
                        _ => {}
                    }
                    let mut marked = Vec::with_capacity(1 + name.len());
                    marked.push(TokTrie::SPECIAL_TOKEN_MARKER);
                    marked.extend_from_slice(name.as_bytes());
                    marked
                }
            },
            GrammarToken::Absent => {
                absent += 1;
                Vec::new()
            }
        });
    }
    if absent > 0 {
        tracing::warn!("guided-decoding: {absent} ids of the tokenizer's vocab name no token");
    }
    if let Some(eos) = eos {
        info.tok_eos = eos;
    }
    TokTrie::from(&info, &words)
}

/// `tokens` as toktrie reads a tokenizer: its trie, and the tokenizer itself for the text the
/// trie's greedy split cannot take.
struct VocabEnv {
    tokens: Arc<dyn GrammarTokens>,
    trie: TokTrie,
}

impl TokenizerEnv for VocabEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie
            .tokenize_with_greedy_fallback(s, |s| self.tokens.encode(s))
    }

    fn tokenize_bytes_special(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(s, |s| {
            self.trie
                .tokenize_with_special(s, |s| self.tokens.encode(s))
        })
    }
}

/// Build the `ParserFactory` over the serving tokenizer's `tokens`, its grammars ending on
/// `stop_token_ids`: the tokens the engine stops a request on (`EngineCoreConfig::eos_token_ids`).
///
/// ⛔ A FINISHED GRAMMAR ALLOWS ONLY ITS END OF SEQUENCE, SO THAT MUST BE WHAT STOPS THE REQUEST.
/// toktrie reads its own from the tokenizer, by name (`<|endoftext|>`, `</s>`, …), and on an
/// instruct model that is often not the token that ends a turn. SmolLM2 and Qwen end one on
/// `<|im_end|>`, and Llama 3 Instruct on `<|eot_id|>`. With toktrie's own, a constrained reply's
/// model emits it, unstopped, until `max_tokens`. So every stop token in the tokenizer's vocab is
/// the end of sequence here. A stop token past the vocab is left out with a warning, and with none
/// left, toktrie's own is the end, with a warning that names it.
///
/// Workers call this once, on their first grammar request, and keep the result: the
/// `ParserFactory` is expensive to create (builds sliced bias computer) but is reused across all
/// requests.
pub fn build_parser_factory(
    tokens: Arc<dyn GrammarTokens>,
    stop_token_ids: &[u32],
) -> Result<Arc<ParserFactory>, String> {
    let vocab_size = tokens.vocab_size();
    let (stops, past): (Vec<u32>, Vec<u32>) =
        (stop_token_ids.iter()).partition(|&&id| id < vocab_size);
    if !past.is_empty() {
        tracing::warn!(
            "guided-decoding: stop tokens {past:?} are past the tokenizer's vocab of {vocab_size}, \
             so no grammar ends on them"
        );
    }
    let trie = token_trie(&*tokens, stops.first().copied());
    if stops.is_empty() {
        tracing::warn!(
            "guided-decoding: no stop token in the tokenizer's vocab (of {stop_token_ids:?}), so \
             a finished grammar allows only the tokenizer's own end of sequence, {}, which may \
             not stop the request",
            trie.info().tok_eos
        );
    }
    let trie = match stops.len() > 1 {
        true => trie.with_eos_tokens(&stops),
        false => trie,
    };
    let tok_env: TokEnv = Arc::new(VocabEnv { tokens, trie });
    let mut factory = ParserFactory::new_simple(&tok_env).map_err(|e| e.to_string())?;
    factory.set_stderr_log_level(0);
    Ok(Arc::new(factory))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_factory() -> Arc<ParserFactory> {
        make_test_factory_ending_on(&[])
    }

    /// The test vocabulary's characters, one token each, ids `1..=30` in this order.
    const CHARS: &[u8] = b"{}\":, 0123abnultrefs[].-456789";
    /// Its added tokens, every one special.
    const ADDED: [(u32, &str); 5] = [
        (0, "<unk>"),
        (31, "</s>"),
        (32, "<|im_end|>"),
        (33, "<think>"),
        (34, "</think>"),
    ];

    /// A tokenizer of one token per character of [`CHARS`], with the specials [`ADDED`]: it
    /// encodes text a character at a time, any other character as `<unk>` (0).
    struct TestVocab;

    impl GrammarTokens for TestVocab {
        fn vocab_size(&self) -> u32 {
            35
        }

        fn token(&self, id: u32) -> GrammarToken<'_> {
            match ADDED.iter().find(|&&(added, _)| added == id) {
                Some(&(_, name)) => GrammarToken::Added {
                    name: name.into(),
                    special: true,
                    text: name.as_bytes(),
                },
                None => match CHARS.get((id as usize).wrapping_sub(1)..id as usize) {
                    Some(text) => GrammarToken::Text(text),
                    None => GrammarToken::Absent,
                },
            }
        }

        fn encode(&self, text: &str) -> Vec<u32> {
            (text.bytes())
                .map(|b| {
                    CHARS
                        .iter()
                        .position(|&c| c == b)
                        .map_or(0, |i| i as u32 + 1)
                })
                .collect()
        }
    }

    /// The test vocabulary's factory, its grammars ending on `stop_token_ids`. Its own end of
    /// sequence, by toktrie's reading of its names, is `</s>` (31); `<|im_end|>` (32) is the end
    /// of a turn, as an instruct model's chat template ends one.
    fn make_test_factory_ending_on(stop_token_ids: &[u32]) -> Arc<ParserFactory> {
        build_parser_factory(Arc::new(TestVocab), stop_token_ids).unwrap()
    }

    /// A verify's rows take the allow-sets along its drafts: row `j`'s after the first `j`, through
    /// the first draft the grammar refuses, and the guide is where it was after.
    #[test]
    fn verify_masks_follow_the_drafts_and_leave_the_guide() {
        let factory = make_test_factory();
        let mut guide = GrammarGuide::from_regex("ab[0-9]", &factory).unwrap();
        let start = guide.allowed_tokens();
        assert_eq!(start.as_deref(), Some(&[11][..]), "only `a` starts it");

        // `a`, `b`, `1`: each row the next character's set, then the end.
        let masks = guide.verify_masks(&[11, 12, 8]);
        assert_eq!(masks.len(), 4);
        assert_eq!(masks[0].as_deref(), Some(&[11][..]));
        assert_eq!(masks[1].as_deref(), Some(&[12][..]));
        let digits = masks[2].clone().unwrap();
        assert!(
            [7, 8, 9, 10, 25].iter().all(|d| digits.contains(d)),
            "{digits:?}"
        );
        assert!(!digits.contains(&11), "no `a` after `ab`");
        assert!(
            masks[3].as_ref().is_some_and(|m| !m.contains(&7)),
            "nothing past one digit"
        );
        assert_eq!(guide.allowed_tokens(), start, "the guide is where it was");

        // `a`, `a`: the second is refused, so no row past it gets a mask.
        let masks = guide.verify_masks(&[11, 11, 12]);
        assert_eq!(masks.len(), 2);
        assert_eq!(masks[1].as_deref(), Some(&[12][..]));
        assert_eq!(guide.allowed_tokens(), start);

        // Committing the tokens walks it as the masks said.
        assert!(guide.advance(11) && guide.advance(12));
        assert_eq!(guide.allowed_tokens(), Some(digits));
    }

    #[test]
    fn test_grammar_mask_basic() {
        let mut logits = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let allowed = vec![1u32, 3];
        apply_grammar_mask(&mut logits, &allowed);

        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], 2.0);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(logits[3], 4.0);
        assert_eq!(logits[4], f32::NEG_INFINITY);
    }

    #[test]
    fn test_grammar_mask_empty_allowed() {
        let mut logits = vec![1.0f32, 2.0, 3.0];
        let allowed: Vec<u32> = vec![];
        apply_grammar_mask(&mut logits, &allowed);

        assert!(logits.iter().all(|&l| l == f32::NEG_INFINITY));
    }

    #[test]
    fn test_grammar_mask_all_allowed() {
        let mut logits = vec![1.0f32, 2.0, 3.0];
        let allowed = vec![0u32, 1, 2];
        apply_grammar_mask(&mut logits, &allowed);

        assert_eq!(logits, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_build_parser_factory() {
        let factory = make_test_factory();
        // Factory should be usable for creating parsers.
        let grammar = TopLevelGrammar::from_regex("[0-9]+");
        assert!(factory.create_parser(grammar).is_ok());
    }

    #[test]
    fn test_from_regex_digit_pattern() {
        let factory = make_test_factory();
        let mut guide = GrammarGuide::from_regex("[0-9]+", &factory).unwrap();
        let allowed = guide.allowed_tokens();
        assert!(allowed.is_some());
        assert!(!allowed.unwrap().is_empty());
    }

    #[test]
    fn test_from_guided_grammar_regex_variant() {
        let factory = make_test_factory();
        let grammar = GuidedGrammar::Regex {
            pattern: "[0-9]+".to_string(),
        };
        let mut guide = GrammarGuide::from_guided_grammar(&grammar, &factory).unwrap();
        let allowed = guide.allowed_tokens();
        assert!(allowed.is_some());
        assert!(!allowed.unwrap().is_empty());
    }

    #[test]
    fn test_advance_and_finish() {
        let factory = make_test_factory();
        // Use a simple regex: exactly one digit.
        let mut guide = GrammarGuide::from_regex("[0-9]", &factory).unwrap();

        // At initial state, we should have allowed tokens.
        let allowed = guide.allowed_tokens().unwrap();
        assert!(!allowed.is_empty());

        // Advance with "1" (token_id=8 in our vocab).
        assert!(guide.advance(8));

        // After one digit, the guide should be finished (regex fully matched).
        // The matcher is stopped, but NOT terminated — allowed_tokens should
        // return EOS-only mask (matching Python's compute_mask_or_eos behavior).
        assert!(guide.is_finished());
        assert!(!guide.is_terminated());
        let eos_allowed = guide.allowed_tokens();
        assert!(
            eos_allowed.is_some(),
            "stopped but not terminated should return EOS-only mask"
        );
        let eos_tokens = eos_allowed.unwrap();
        assert!(
            !eos_tokens.is_empty(),
            "EOS-only mask should contain at least one token"
        );

        // Advance with EOS — now terminated.
        let eos_token = eos_tokens[0];
        assert!(guide.advance(eos_token));
        assert!(guide.is_terminated());
        assert!(
            guide.allowed_tokens().is_none(),
            "terminated grammar should return None"
        );
    }

    /// ⭐ A finished grammar allows the tokens the engine stops a request on, so the request stops
    /// there. The tokenizer's own end of sequence (`</s>`, 31) is not one of them on an instruct
    /// model whose turns end on `<|im_end|>` (32, as SmolLM2's and Qwen's do): allowing it alone,
    /// the model emits it until `max_tokens`. Every stop token is allowed, and each ends the
    /// grammar. With none given, the tokenizer's own is the end, as before.
    #[test]
    fn a_finished_grammar_allows_the_tokens_that_stop_the_request() {
        let finished = |stop_token_ids: &[u32]| {
            let factory = make_test_factory_ending_on(stop_token_ids);
            let mut guide = GrammarGuide::from_regex("[0-9]", &factory).unwrap();
            assert!(guide.advance(8), "1");
            assert!(guide.is_finished());
            guide
        };
        let mut allowed = finished(&[32]).allowed_tokens().unwrap();
        allowed.sort();
        assert_eq!(allowed, [32], "<|im_end|>, the turn's end");

        let mut allowed = finished(&[31, 32]).allowed_tokens().unwrap();
        allowed.sort();
        assert_eq!(allowed, [31, 32], "every stop token");
        for stop in [31, 32] {
            let mut guide = finished(&[31, 32]);
            assert!(guide.advance(stop));
            assert!(guide.is_terminated(), "{stop} ends it");
        }

        assert_eq!(finished(&[]).allowed_tokens().unwrap(), [31], "</s>");
    }

    /// ⭐ A reasoning model thinks before its grammar applies (#793). Left thinking by its prompt,
    /// it is unmasked until `</think>`, and the grammar applies from the next token. Where it may
    /// open thinking, its first token may be `<think>` or the grammar's; `<think>` holds the
    /// grammar until `</think>`, a grammar token starts it. Without a gate, the grammar applies from
    /// the first token, as before.
    #[test]
    fn a_reasoning_model_thinks_before_its_grammar_applies() {
        use scratchy_core_common::sampling::ThinkTokens;
        let factory = make_test_factory_ending_on(&[32]);
        let tokens = ThinkTokens {
            open: 33,
            close: 34,
        };
        let digit = GuidedGrammar::Regex {
            pattern: "[0-9]".to_string(),
        };
        let (a, one) = (11, 8);
        let allowed = |guide: &mut GrammarGuide| {
            guide.allowed_tokens().map(|mut ids| {
                ids.sort();
                ids
            })
        };
        // The grammar's own tokens, ungated, and with others besides.
        let grammar = allowed(&mut GrammarGuide::for_request(&digit, None, &factory).unwrap());
        let grammar = grammar.expect("a mask");
        assert!(!grammar.contains(&33) && grammar.contains(&one));
        let digits_and = |extra: &[u32]| {
            let mut ids = grammar.clone();
            ids.extend(extra);
            ids.sort();
            ids
        };

        // Left thinking by the prompt.
        let thinking = Some(ThinkFirst::Thinking { close: 34 });
        let mut guide = GrammarGuide::for_request(&digit, thinking, &factory).unwrap();
        for token in [a, one, a] {
            assert_eq!(allowed(&mut guide), None, "thinking: unmasked");
            assert!(guide.advance(token));
        }
        assert!(guide.advance(34), "</think>");
        assert_eq!(
            allowed(&mut guide),
            Some(digits_and(&[])),
            "then the grammar"
        );
        assert!(guide.advance(one));
        assert!(guide.is_finished());

        // May open thinking with its first token.
        let may_open = Some(ThinkFirst::MayOpen(tokens));
        let mut guide = GrammarGuide::for_request(&digit, may_open, &factory).unwrap();
        assert_eq!(
            allowed(&mut guide),
            Some(digits_and(&[33])),
            "the grammar's, or <think>"
        );
        assert!(guide.advance(33));
        assert_eq!(allowed(&mut guide), None, "thinking");
        assert!(guide.advance(a) && guide.advance(34));
        assert_eq!(
            allowed(&mut guide),
            Some(digits_and(&[])),
            "<think> no longer"
        );
        assert!(guide.advance(one));
        assert!(guide.is_finished());

        // Or answer at once: the first token is the grammar's.
        let mut guide = GrammarGuide::for_request(&digit, may_open, &factory).unwrap();
        assert!(guide.advance(one));
        assert!(guide.is_finished());

        // No gate: the grammar from the first token.
        let mut guide = GrammarGuide::for_request(&digit, None, &factory).unwrap();
        assert_eq!(allowed(&mut guide), Some(digits_and(&[])));
    }

    #[test]
    fn test_from_ebnf_grammar() {
        let factory = make_test_factory();
        // Simple Lark grammar for digits.
        let grammar = r#"start: /[0-9]+/"#;
        let mut guide = GrammarGuide::from_ebnf(grammar, &factory).unwrap();
        let allowed = guide.allowed_tokens();
        assert!(allowed.is_some());
        assert!(!allowed.unwrap().is_empty());
    }

    #[test]
    fn test_from_guided_grammar_ebnf_variant() {
        let factory = make_test_factory();
        let grammar = GuidedGrammar::Ebnf {
            grammar: r#"start: /[0-9]+/"#.to_string(),
        };
        let mut guide = GrammarGuide::from_guided_grammar(&grammar, &factory).unwrap();
        let allowed = guide.allowed_tokens();
        assert!(allowed.is_some());
        assert!(!allowed.unwrap().is_empty());
    }

    // ---------------------------------------------------------------
    // structural_tag_to_grammar tests
    // ---------------------------------------------------------------

    #[test]
    fn test_structural_tag_special_token_trigger() {
        // Special token trigger (starts and ends with <>) — should use direct token reference.
        // This matches Python's StructTag.to_grammar() with assume_special=True.
        let spec = serde_json::json!({
            "structures": [{
                "begin": "<function=get_weather>",
                "schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                "end": "</function>"
            }],
            "triggers": ["<function"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();

        // With a special token trigger, it should use the trigger directly (not lazy)
        // Python produces: tag_0: TAG_TEXT <function "=get_weather>" %json {...} "</function>"
        assert!(
            result.contains("%llguidance {}"),
            "missing llguidance header: {result}"
        );
        assert!(
            result.contains("start: (tag_0)* tag_end"),
            "missing start rule: {result}"
        );
        assert!(
            result.contains("tag_end: TAG_TEXT"),
            "missing tag_end: {result}"
        );
        assert!(
            result.contains(r"TAG_TEXT: /(.|\n)*/"),
            "missing TAG_TEXT regex: {result}"
        );
        // The trigger <function doesn't end with >, so it should use lazy lexeme
        assert!(
            result.contains("tag_0_trig[lazy]"),
            "missing lazy lexeme: {result}"
        );
        assert!(result.contains("%json"), "missing json directive: {result}");
        assert!(
            result.contains("\"</function>\""),
            "missing end tag: {result}"
        );
    }

    #[test]
    fn test_structural_tag_special_token_trigger_angle_brackets() {
        // Trigger that both starts AND ends with <> — true special token
        let spec = serde_json::json!({
            "structures": [{
                "begin": "<|python_tag|>{\"name\":\"foo\",\"parameters\":",
                "schema": {"type": "object"},
                "end": "}"
            }],
            "triggers": ["<|python_tag|>"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();

        // <|python_tag|> starts with < and ends with > — assume_special applies
        assert!(result.contains("tag_0: TAG_TEXT <|python_tag|>"));
        // Should NOT have lazy lexeme for this trigger
        assert!(!result.contains("tag_0_trig[lazy]"));
    }

    #[test]
    fn test_structural_tag_text_trigger_uses_lazy_lexeme() {
        // Text trigger (not special token) — should use lazy lexeme.
        let spec = serde_json::json!({
            "structures": [{
                "begin": "TOOL_CALL: get_weather(",
                "schema": {"type": "object"},
                "end": ")"
            }],
            "triggers": ["TOOL_CALL:"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();

        // Text trigger — should use lazy lexeme
        assert!(result.contains("tag_0_trig[lazy]: TAG_TEXT \"TOOL_CALL:\""));
        assert!(result.contains("tag_0: tag_0_trig"));
    }

    #[test]
    fn test_structural_tag_multiple_tags() {
        // Multiple structural tags with different triggers
        let spec = serde_json::json!({
            "structures": [
                {
                    "begin": "<function=get_weather>",
                    "schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                    "end": "</function>"
                },
                {
                    "begin": "<function=search>",
                    "schema": {"type": "object", "properties": {"query": {"type": "string"}}},
                    "end": "</function>"
                }
            ],
            "triggers": ["<function"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();

        assert!(result.contains("start: (tag_0 | tag_1)* tag_end"));
        assert!(result.contains("tag_0"));
        assert!(result.contains("tag_1"));
    }

    #[test]
    fn test_structural_tag_empty_end() {
        // Empty end string — should not produce empty quotes
        let spec = serde_json::json!({
            "structures": [{
                "begin": "<|tool|>",
                "schema": {"type": "object"},
                "end": ""
            }],
            "triggers": ["<|tool|>"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();
        assert!(result.contains("%json"));
        // Should not have trailing empty string literal
        assert!(!result.contains("\"\""));
    }

    #[test]
    fn test_structural_tag_new_format() {
        // New format: { type: "structural_tag", format: { structures: [...], triggers: [...] } }
        let spec = serde_json::json!({
            "type": "structural_tag",
            "format": {
                "structures": [{
                    "begin": "<fn=test>",
                    "schema": {"type": "object"},
                    "end": "</fn>"
                }],
                "triggers": ["<fn"]
            }
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();
        assert!(result.contains("tag_0"));
        assert!(result.contains("%json"));
    }

    #[test]
    fn test_structural_tag_error_empty_tags() {
        let spec = serde_json::json!({
            "structures": [],
            "triggers": ["<fn"]
        });
        let result = structural_tag_to_grammar(&spec.to_string());
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("at least one tag"));
    }

    #[test]
    fn test_structural_tag_error_no_matching_trigger() {
        let spec = serde_json::json!({
            "structures": [{
                "begin": "<function=test>",
                "schema": {"type": "object"},
                "end": "</function>"
            }],
            "triggers": ["<tool"]
        });
        let result = structural_tag_to_grammar(&spec.to_string());
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("no trigger found"));
    }

    #[test]
    fn test_structural_tag_error_begin_not_starting_with_trigger() {
        let spec = serde_json::json!({
            "structures": [{
                "begin": "wrong_prefix",
                "schema": {"type": "object"},
                "end": ""
            }],
            "triggers": ["<tool"]
        });
        let result = structural_tag_to_grammar(&spec.to_string());
        assert!(result.is_err());
    }

    #[test]
    fn test_structural_tag_error_invalid_json() {
        let result = structural_tag_to_grammar("not valid json");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("invalid structural_tag JSON"));
    }

    #[test]
    fn test_structural_tag_error_missing_structures_and_format() {
        let spec = serde_json::json!({"type": "structural_tag"});
        let result = structural_tag_to_grammar(&spec.to_string());
        assert!(result.is_err());
    }

    #[test]
    fn test_structural_tag_json_escaping() {
        // Verify that begin/end strings with special chars are properly escaped
        let spec = serde_json::json!({
            "structures": [{
                "begin": "<fn=\"test\">",
                "schema": {"type": "object"},
                "end": "</fn>"
            }],
            "triggers": ["<fn"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();
        // The begin suffix should be properly JSON-escaped
        assert!(result.contains("=\\\"test\\\">")); // escaped quotes
    }

    #[test]
    fn test_structural_tag_lark_sub_grammar_produces_grammars_json() {
        // When grammar is a Lark grammar (not JSON), should produce grammars JSON array
        let spec = serde_json::json!({
            "structures": [{
                "begin": "<fn=calc>",
                "schema": "start: /[0-9]+/",
                "end": "</fn>"
            }],
            "triggers": ["<fn"]
        });
        let result = structural_tag_to_grammar(&spec.to_string()).unwrap();

        // Should be JSON with grammars array
        let parsed: serde_json::Value = serde_json::from_str(&result).unwrap();
        let grammars = parsed["grammars"].as_array().unwrap();
        assert_eq!(grammars.len(), 2); // main + side grammar
        assert_eq!(grammars[0]["name"], "struct_tag");
        assert_eq!(grammars[1]["name"], "tag_0_grm");
        assert!(
            grammars[1]["lark_grammar"]
                .as_str()
                .unwrap()
                .contains("[0-9]+")
        );
    }

    #[test]
    fn test_from_structural_tag_creates_grammar_guide() {
        // Test that from_structural_tag produces a working GrammarGuide
        let factory = make_test_factory();
        let spec = serde_json::json!({
            "structures": [{
                "begin": "CALL:",
                "schema": {"type": "object"},
                "end": ";END"
            }],
            "triggers": ["CALL:"]
        });
        let result = GrammarGuide::from_structural_tag(&spec.to_string(), &factory);
        assert!(
            result.is_ok(),
            "from_structural_tag failed: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_from_guided_grammar_structural_tag_variant() {
        // Test via the GuidedGrammar dispatch
        let factory = make_test_factory();
        let spec = serde_json::json!({
            "structures": [{
                "begin": "FN:",
                "schema": {"type": "object"},
                "end": ";END"
            }],
            "triggers": ["FN:"]
        });
        let grammar = GuidedGrammar::StructuralTag {
            spec: spec.to_string(),
        };
        let result = GrammarGuide::from_guided_grammar(&grammar, &factory);
        assert!(
            result.is_ok(),
            "from_guided_grammar(StructuralTag) failed: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_structural_tag_serde_roundtrip() {
        // Verify GuidedGrammar::StructuralTag serializes/deserializes correctly
        let grammar = GuidedGrammar::StructuralTag {
            spec: r#"{"structures":[]}"#.to_string(),
        };
        let json = serde_json::to_string(&grammar).unwrap();
        let parsed: GuidedGrammar = serde_json::from_str(&json).unwrap();
        match parsed {
            GuidedGrammar::StructuralTag { spec } => {
                assert_eq!(spec, r#"{"structures":[]}"#);
            }
            other => panic!("expected StructuralTag, got {other:?}"),
        }
    }
}
