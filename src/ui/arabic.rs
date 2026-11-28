//! Minimal Arabic shaper for egui.
//!
//! egui 0.31 rasterizes one character at a time and has no HarfBuzz/bidi
//! stage, so raw Arabic is drawn as isolated, left-to-right glyphs. The
//! bundled Noto Naskh font *does* contain all Arabic presentation forms, so we
//! map each letter to its contextual form and reverse pure Arabic runs into
//! visual order before handing the string to egui.
//!
//! Scope: UI phrases made of Arabic letters, spaces and punctuation. Mixed
//! Arabic/Latin paragraphs are intentionally not reordered because egui has no
//! bidi algorithm; keep those in separate labels.

#[derive(Clone, Copy)]
struct Forms {
    iso: char,
    fin: Option<char>,
    init: Option<char>,
    med: Option<char>,
}

const fn f(iso: char, fin: char, init: char, med: char) -> Forms {
    Forms {
        iso,
        fin: Some(fin),
        init: Some(init),
        med: Some(med),
    }
}

const fn right(iso: char, fin: char) -> Forms {
    Forms {
        iso,
        fin: Some(fin),
        init: None,
        med: None,
    }
}

const fn isolated(iso: char) -> Forms {
    Forms {
        iso,
        fin: None,
        init: None,
        med: None,
    }
}

const FORMS: &[(char, Forms)] = &[
    ('\u{0621}', isolated('\u{FE80}')),          // hamza
    ('\u{0622}', right('\u{FE81}', '\u{FE82}')), // alef madda
    ('\u{0623}', right('\u{FE83}', '\u{FE84}')), // alef hamza above
    ('\u{0624}', right('\u{FE85}', '\u{FE86}')), // waw hamza
    ('\u{0625}', right('\u{FE87}', '\u{FE88}')), // alef hamza below
    (
        '\u{0626}',
        f('\u{FE89}', '\u{FE8A}', '\u{FE8B}', '\u{FE8C}'),
    ), // yeh hamza
    ('\u{0627}', right('\u{FE8D}', '\u{FE8E}')), // alef
    (
        '\u{0628}',
        f('\u{FE8F}', '\u{FE90}', '\u{FE91}', '\u{FE92}'),
    ), // beh
    ('\u{0629}', right('\u{FE93}', '\u{FE94}')), // teh marbuta
    (
        '\u{062A}',
        f('\u{FE95}', '\u{FE96}', '\u{FE97}', '\u{FE98}'),
    ), // teh
    (
        '\u{062B}',
        f('\u{FE99}', '\u{FE9A}', '\u{FE9B}', '\u{FE9C}'),
    ), // theh
    (
        '\u{062C}',
        f('\u{FE9D}', '\u{FE9E}', '\u{FE9F}', '\u{FEA0}'),
    ), // jeem
    (
        '\u{062D}',
        f('\u{FEA1}', '\u{FEA2}', '\u{FEA3}', '\u{FEA4}'),
    ), // hah
    (
        '\u{062E}',
        f('\u{FEA5}', '\u{FEA6}', '\u{FEA7}', '\u{FEA8}'),
    ), // khah
    ('\u{062F}', right('\u{FEA9}', '\u{FEAA}')), // dal
    ('\u{0630}', right('\u{FEAB}', '\u{FEAC}')), // thal
    ('\u{0631}', right('\u{FEAD}', '\u{FEAE}')), // reh
    ('\u{0632}', right('\u{FEAF}', '\u{FEB0}')), // zain
    (
        '\u{0633}',
        f('\u{FEB1}', '\u{FEB2}', '\u{FEB3}', '\u{FEB4}'),
    ), // seen
    (
        '\u{0634}',
        f('\u{FEB5}', '\u{FEB6}', '\u{FEB7}', '\u{FEB8}'),
    ), // sheen
    (
        '\u{0635}',
        f('\u{FEB9}', '\u{FEBA}', '\u{FEBB}', '\u{FEBC}'),
    ), // sad
    (
        '\u{0636}',
        f('\u{FEBD}', '\u{FEBE}', '\u{FEBF}', '\u{FEC0}'),
    ), // dad
    (
        '\u{0637}',
        f('\u{FEC1}', '\u{FEC2}', '\u{FEC3}', '\u{FEC4}'),
    ), // tah
    (
        '\u{0638}',
        f('\u{FEC5}', '\u{FEC6}', '\u{FEC7}', '\u{FEC8}'),
    ), // zah
    (
        '\u{0639}',
        f('\u{FEC9}', '\u{FECA}', '\u{FECB}', '\u{FECC}'),
    ), // ain
    (
        '\u{063A}',
        f('\u{FECD}', '\u{FECE}', '\u{FECF}', '\u{FED0}'),
    ), // ghain
    (
        '\u{0641}',
        f('\u{FED1}', '\u{FED2}', '\u{FED3}', '\u{FED4}'),
    ), // feh
    (
        '\u{0642}',
        f('\u{FED5}', '\u{FED6}', '\u{FED7}', '\u{FED8}'),
    ), // qaf
    (
        '\u{0643}',
        f('\u{FED9}', '\u{FEDA}', '\u{FEDB}', '\u{FEDC}'),
    ), // kaf
    (
        '\u{0644}',
        f('\u{FEDD}', '\u{FEDE}', '\u{FEDF}', '\u{FEE0}'),
    ), // lam
    (
        '\u{0645}',
        f('\u{FEE1}', '\u{FEE2}', '\u{FEE3}', '\u{FEE4}'),
    ), // meem
    (
        '\u{0646}',
        f('\u{FEE5}', '\u{FEE6}', '\u{FEE7}', '\u{FEE8}'),
    ), // noon
    (
        '\u{0647}',
        f('\u{FEE9}', '\u{FEEA}', '\u{FEEB}', '\u{FEEC}'),
    ), // heh
    ('\u{0648}', right('\u{FEED}', '\u{FEEE}')), // waw
    ('\u{0649}', right('\u{FEEF}', '\u{FEF0}')), // alef maksura
    (
        '\u{064A}',
        f('\u{FEF1}', '\u{FEF2}', '\u{FEF3}', '\u{FEF4}'),
    ), // yeh
    ('\u{0671}', right('\u{FB50}', '\u{FB51}')), // alef wasla
    (
        '\u{067E}',
        f('\u{FB56}', '\u{FB57}', '\u{FB58}', '\u{FB59}'),
    ), // peh
    (
        '\u{0686}',
        f('\u{FB7A}', '\u{FB7B}', '\u{FB7C}', '\u{FB7D}'),
    ), // tcheh
    ('\u{0698}', right('\u{FB8A}', '\u{FB8B}')), // jeh
    (
        '\u{06A4}',
        f('\u{FB6A}', '\u{FB6B}', '\u{FB6C}', '\u{FB6D}'),
    ), // veh
    (
        '\u{06A9}',
        f('\u{FB8E}', '\u{FB8F}', '\u{FB90}', '\u{FB91}'),
    ), // keheh
    (
        '\u{06AF}',
        f('\u{FB92}', '\u{FB93}', '\u{FB94}', '\u{FB95}'),
    ), // gaf
    (
        '\u{06C1}',
        f('\u{FBA6}', '\u{FBA7}', '\u{FBA8}', '\u{FBA9}'),
    ), // heh goal
    (
        '\u{06CC}',
        f('\u{FBFC}', '\u{FBFD}', '\u{FBFE}', '\u{FBFF}'),
    ), // farsi yeh
    ('\u{06D2}', right('\u{FBAE}', '\u{FBAF}')), // yeh barree
];

fn forms(ch: char) -> Option<Forms> {
    FORMS
        .iter()
        .find_map(|(c, forms)| (*c == ch).then_some(*forms))
}

fn is_transparent(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x08D3..=0x08FF
    )
}

fn joins_backward(ch: char) -> bool {
    forms(ch).is_some_and(|f| f.fin.is_some())
}

fn joins_forward(ch: char) -> bool {
    forms(ch).is_some_and(|f| f.init.is_some())
}

fn previous_letter(chars: &[char], index: usize) -> Option<char> {
    chars[..index]
        .iter()
        .rev()
        .copied()
        .find(|c| !is_transparent(*c))
}

fn next_letter(chars: &[char], index: usize) -> Option<char> {
    chars[index + 1..]
        .iter()
        .copied()
        .find(|c| !is_transparent(*c))
}

fn lam_alef_ligature(ch: char) -> Option<(char, char)> {
    match ch {
        '\u{0622}' => Some(('\u{FEF5}', '\u{FEF6}')), // lam + alef madda
        '\u{0623}' => Some(('\u{FEF7}', '\u{FEF8}')), // lam + alef hamza above
        '\u{0625}' => Some(('\u{FEF9}', '\u{FEFA}')), // lam + alef hamza below
        '\u{0627}' => Some(('\u{FEFB}', '\u{FEFC}')), // lam + alef
        _ => None,
    }
}

fn mirrored(ch: char) -> char {
    match ch {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '\u{00AB}' => '\u{00BB}',
        '\u{00BB}' => '\u{00AB}',
        _ => ch,
    }
}

/// Convert a logical-order Arabic phrase into shaped, visual-order text that
/// egui can draw correctly with the bundled Naskh font.
pub fn shape_arabic(input: &str) -> String {
    // Pure Latin / symbolic labels must never be reordered. This also makes
    // the function safe to apply defensively to user-facing text.
    if !input
        .chars()
        .any(|c| forms(c).is_some() || is_transparent(c))
    {
        return input.to_string();
    }

    let chars: Vec<char> = input.chars().collect();
    let mut logical_out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        if is_transparent(ch) {
            // Marks would need per-glyph attachment positioning; UI labels do
            // not use tashkeel, so drop them rather than draw them detached.
            i += 1;
            continue;
        }

        if ch == '\u{0644}' {
            // Lam followed by an alef variant becomes a mandatory ligature.
            if let Some(next) = next_letter(&chars, i) {
                if let Some((iso, fin)) = lam_alef_ligature(next) {
                    let prev_joins = previous_letter(&chars, i).is_some_and(joins_forward);
                    logical_out.push(if prev_joins { fin } else { iso });
                    i += 1;
                    while i < chars.len() && is_transparent(chars[i]) {
                        i += 1;
                    }
                    i += 1; // consume the alef
                    continue;
                }
            }
        }

        if let Some(f) = forms(ch) {
            let prev_joins =
                previous_letter(&chars, i).is_some_and(joins_forward) && f.fin.is_some();
            let next_joins = f.init.is_some() && next_letter(&chars, i).is_some_and(joins_backward);

            let shaped = match (prev_joins, next_joins) {
                (true, true) => f.med.unwrap_or(f.iso),
                (true, false) => f.fin.unwrap_or(f.iso),
                (false, true) => f.init.unwrap_or(f.iso),
                (false, false) => f.iso,
            };
            logical_out.push(shaped);
        } else {
            logical_out.push(ch);
        }
        i += 1;
    }

    logical_out.into_iter().rev().map(mirrored).collect()
}

/// Convenience wrapper for card labels and stat chips.
pub fn ar(text: &str) -> String {
    shape_arabic(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_and_reverses_a_simple_word() {
        let out = shape_arabic("سلام");
        assert!(
            out.contains('\u{FEFC}'),
            "expected lam-alef ligature: {out:?}"
        );
        assert_eq!(out.chars().count(), 3, "lam-alef is one glyph: {out:?}");
    }

    #[test]
    fn contextual_forms_are_selected() {
        let out = shape_arabic("بيت");
        // beh initial, yeh medial, teh final; reversed into visual order.
        assert_eq!(
            out.chars().collect::<Vec<_>>(),
            vec!['\u{FE96}', '\u{FEF4}', '\u{FE91}']
        );
    }

    #[test]
    fn arabic_letters_never_survive_as_raw_codepoints() {
        let input = "عالم حي من العقول المتصلة";
        let out = shape_arabic(input);
        assert!(!out.chars().any(|c| ('\u{0620}'..='\u{06FF}').contains(&c)));
        assert!(out.chars().any(|c| ('\u{FE70}'..='\u{FEFF}').contains(&c)));
    }

    #[test]
    fn latin_and_punctuation_are_left_alone() {
        assert_eq!(shape_arabic("GENESIS 2D"), "GENESIS 2D");
        assert_eq!(shape_arabic("(a)"), "(a)");
    }
}
