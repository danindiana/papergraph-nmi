//! Corpus markdown cleaning, section-aware passage chunking, multi-word discipline
//! jargon stripping, and domain-independent NMI mechanism card construction.
//!
//! Direct Rust migration of `scripts/pgis_nmi/nmi_indexer.py` preprocessing pipeline.

use std::collections::HashSet;

/// Multi-word & single-word scientific discipline vocabulary stripped prior to NMI encoding
/// (synchronized with `_DOMAIN_STRIP_RE` in `scripts/pgis_nmi/nmi_indexer.py`).
const DOMAIN_PHRASES: [&str; 46] = [
    "natural language processing",
    "evolutionary game theory",
    "cognitive neuroscience",
    "reinforcement learning",
    "statistical physics",
    "energy-based models",
    "energy based models",
    "information theory",
    "materials science",
    "signal processing",
    "quantum mechanics",
    "electromagnetism",
    "telecommunications",
    "machine learning",
    "computer vision",
    "neural networks",
    "decision theory",
    "fluid mechanics",
    "thermodynamics",
    "bioinformatics",
    "control theory",
    "neural network",
    "deep learning",
    "neuroscience",
    "epidemiology",
    "econometrics",
    "astrophysics",
    "aerodynamics",
    "game theory",
    "geophysics",
    "psychology",
    "biomedical",
    "biological",
    "chemistry",
    "astronomy",
    "sociology",
    "economics",
    "financial",
    "clinical",
    "chemical",
    "genomics",
    "medicine",
    "robotics",
    "biology",
    "ecology",
    "finance",
];

const BOILERPLATE_PREFIXES: [&str; 6] = [
    "okay",
    "here is",
    "sure",
    "below is",
    "this document",
    "the provided text",
];

/// Strip surface scientific discipline phrases (case-insensitive, word-boundary safe)
/// and collapse whitespace. Matches `_strip_domain_jargon()` in `nmi_indexer.py`.
pub fn strip_domain_jargon_full(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let bytes = text.as_bytes();
    let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
    let mut keep = vec![true; bytes.len()];

    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    for phrase in DOMAIN_PHRASES {
        let pat = phrase.as_bytes();
        let plen = pat.len();
        if plen > lower.len() {
            continue;
        }
        let mut i = 0usize;
        while i + plen <= lower.len() {
            if &lower[i..i + plen] == pat {
                let left_ok = i == 0 || !is_word(lower[i - 1]);
                let right_ok = (i + plen == lower.len()) || !is_word(lower[i + plen]);
                if left_ok && right_ok {
                    for slot in keep.iter_mut().skip(i).take(plen) {
                        *slot = false;
                    }
                    i += plen;
                    continue;
                }
            }
            i += 1;
        }
    }

    // Also strip standalone "nlp" word boundary
    let nlp = b"nlp";
    if lower.len() >= 3 {
        for i in 0..=lower.len() - 3 {
            if &lower[i..i + 3] == nlp
                && (i == 0 || !is_word(lower[i - 1]))
                && (i + 3 == lower.len() || !is_word(lower[i + 3]))
            {
                keep[i] = false;
                keep[i + 1] = false;
                keep[i + 2] = false;
            }
        }
    }

    // Reconstruct string safely on UTF-8 char boundaries and collapse whitespace
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for (idx, ch) in text.char_indices() {
        let kept = keep.get(idx).copied().unwrap_or(true);
        if !kept || ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Remove leading `# Summary` / LLM conversational preambles, collapse whitespace,
/// and truncate cleanly on a UTF-8 character boundary (`max_chars`).
pub fn clean_md_snippet(text: &str, max_chars: usize) -> String {
    if text.is_empty() || max_chars == 0 {
        return String::new();
    }
    let normalized = text.replace("\r\n", "\n");
    let mut s = normalized.trim();

    // Strip leading "# Summary\n..."
    if let Some(rest) = s.strip_prefix('#') {
        let rest_trim = rest.trim_start();
        if rest_trim.len() >= 7 && rest_trim[..7].eq_ignore_ascii_case("summary") {
            let after_word = &rest_trim[7..];
            if let Some(nl) = after_word.find('\n') {
                if after_word[..nl].trim().is_empty() {
                    s = after_word[nl + 1..].trim_start();
                }
            }
        }
    }

    // Strip LLM boilerplate first sentence/line
    let lower_head: String = s.chars().take(32).collect::<String>().to_ascii_lowercase();
    if BOILERPLATE_PREFIXES
        .iter()
        .any(|p| lower_head.starts_with(p))
    {
        if let Some(pos) = s.find(['.', '\n']) {
            s = s[pos + 1..].trim_start();
        }
    }

    // Collapse whitespace & cap at max_chars (char-safe, never splits UTF-8!)
    let mut out = String::with_capacity(max_chars.min(s.len()));
    let mut chars_written = 0usize;
    let mut prev_space = true;
    for ch in s.chars() {
        if chars_written >= max_chars {
            break;
        }
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                chars_written += 1;
                prev_space = true;
            }
        } else {
            out.push(ch);
            chars_written += 1;
            prev_space = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Split a paper's summary & symbolic markdown into section-labeled chunks (`<= max_chunks`).
/// Mirrors `_chunk_paper_sections()` in `scripts/pgis_nmi/nmi_indexer.py`.
pub fn chunk_paper_sections(
    summary_md: &str,
    symbolic_md: &str,
    max_chunks: usize,
) -> Vec<(String, String)> {
    if max_chunks == 0 {
        return Vec::new();
    }
    let mut chunks: Vec<(String, String)> = Vec::with_capacity(max_chunks);
    if !summary_md.is_empty() {
        let norm = summary_md.replace("\r\n", "\n");
        let mut sections: Vec<String> = Vec::new();
        let mut current = String::new();
        for line in norm.lines() {
            let is_h23 = line.starts_with("## ") || line.starts_with("### ");
            if is_h23 && !current.trim().is_empty() {
                sections.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(line);
        }
        if !current.trim().is_empty() {
            sections.push(current);
        }

        let summary_cap = max_chunks.saturating_sub(1).max(1);
        for (idx, part) in sections.into_iter().enumerate() {
            let p = part.trim();
            if p.chars().count() < 80 {
                continue;
            }
            let (first, rest) = match p.split_once('\n') {
                Some((f, r)) => (f, r),
                None => (p, p),
            };
            let sec: String = first
                .trim_start_matches('#')
                .trim()
                .chars()
                .take(80)
                .collect();
            let body = clean_md_snippet(rest, 520);
            if body.chars().count() >= 60 {
                let label = if sec.is_empty() {
                    format!("section_{idx}")
                } else {
                    sec
                };
                chunks.push((label, body));
            }
            if chunks.len() >= summary_cap {
                break;
            }
        }
    }

    if !symbolic_md.is_empty()
        && symbolic_md.chars().count() >= 80
        && chunks.len() < max_chunks
    {
        let body = clean_md_snippet(symbolic_md, 520);
        if body.chars().count() >= 60 {
            chunks.push(("symbolic_formalism".to_string(), body));
        }
    }
    chunks.truncate(max_chunks);
    chunks
}

#[derive(Debug, Clone, Default)]
pub struct MechanismCardInput<'a> {
    pub name: &'a str,
    pub description: &'a str,
    pub equations: &'a [&'a str],
    pub invariants: &'a [&'a str],
    pub computational_ops: &'a [&'a str],
    pub input_types: &'a [&'a str],
    pub output_types: &'a [&'a str],
    pub assumptions: &'a [&'a str],
}

/// Construct a boilerplate-free domain-independent transformation card for NMI encoding.
pub fn build_domain_stripped_mechanism_card(m: &MechanismCardInput<'_>) -> String {
    let name = strip_domain_jargon_full(m.name);
    let desc_full = strip_domain_jargon_full(m.description);
    let desc: String = desc_full.chars().take(300).collect();

    let join_cap = |items: &[&str], cap: usize| -> String {
        items
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .take(cap)
            .collect::<Vec<_>>()
            .join("; ")
    };

    let parts = [
        name,
        desc,
        join_cap(m.equations, 3),
        join_cap(m.invariants, 5),
        join_cap(m.computational_ops, 5),
        join_cap(m.input_types, 4),
        join_cap(m.output_types, 4),
        join_cap(m.assumptions, 2),
    ];

    parts
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join(" ; ")
}

/// Compute incremental delta sets `(to_add, to_remove)` between corpus paper IDs and indexed IDs.
pub fn compute_incremental_delta<'a>(
    corpus_ids: &[&'a str],
    indexed_ids: &[&'a str],
) -> (Vec<&'a str>, Vec<&'a str>) {
    let idx_set: HashSet<&str> = indexed_ids.iter().copied().collect();
    let corp_set: HashSet<&str> = corpus_ids.iter().copied().collect();
    let mut to_add: Vec<&'a str> = corpus_ids
        .iter()
        .copied()
        .filter(|id| !idx_set.contains(id))
        .collect();
    let mut to_remove: Vec<&'a str> = indexed_ids
        .iter()
        .copied()
        .filter(|id| !corp_set.contains(id))
        .collect();
    to_add.sort_unstable();
    to_add.dedup();
    to_remove.sort_unstable();
    to_remove.dedup();
    (to_add, to_remove)
}
