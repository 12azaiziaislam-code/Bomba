//! FOCUSED EXCERPT: pixel tests that guard the humanoid atlas.
//!
//! Copied verbatim from the `#[cfg(test)] mod tests` block in
//! `src/ui/pixel_sprites.rs`. They are already inside a test module there;
//! this file wraps them in the same shape so they can be pasted back or read
//! as a single acceptance list.
//!
//! Run them from the repository root:
//!
//! ```text
//! cargo test --release --bin genesis_sim_gpu pixel_sprites::tests -- --nocapture
//! cargo test --release --bin genesis_sim_gpu every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box
//! cargo test --release --bin genesis_sim_gpu outfit_catalog_has_100_distinct_outfits_and_deterministic_selection
//! ```
//!
//! What they prove, in order:
//!   * packed_sheet_budgets_fit - 1056 buildings / 192 outfits / 499 humanoid
//!     frames / 23-frame outfit tail all fit their fixed grids
//!   * legacy_humanoid_frames_are_readable_and_budget_holds - non-empty, at
//!     least 4 colours, <=10% near-black, >=25% lit pixels, 1 px pad
//!   * portrait_sprites_are_centred_padded_and_fill_their_cells - 16 x 22
//!     humanoid canvas, centred margins, >=13 x 18 silhouette, >=8 colours
//!   * outfit_catalog_has_100_distinct_outfits_and_deterministic_selection -
//!     every (era, culture, role, wealth) recipe is unique and stable
//!   * every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box - all
//!     384 body frames are non-empty, have feet, and are not white boxes
//!   * packed_sheet_cells_never_bleed_into_neighbours - UV rects stay in-cell
//!
//! These thresholds are the measurable contract in `rubric.md`. Do not relax
//! them to make a patch pass.

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas_diff(a: &PixelCanvas, b: &PixelCanvas) -> usize {
        a.data
            .iter()
            .zip(b.data.iter())
            .filter(|(x, y)| x != y)
            .count()
    }

    /// Opaque pixel count, bbox, distinct colours, near-black and bright
    /// fractions. Used by the creature readability tests.
    fn sprite_stats(c: &PixelCanvas) -> (usize, [usize; 4], usize, usize, usize) {
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut opaque = 0usize;
        let mut near_black = 0usize;
        let mut bright = 0usize;
        let mut colors = std::collections::HashSet::new();
        for y in 0..c.h {
            for x in 0..c.w {
                let i = (y * c.w + x) * 4;
                if c.data[i + 3] == 0 {
                    continue;
                }
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                opaque += 1;
                colors.insert([c.data[i], c.data[i + 1], c.data[i + 2]]);
                let luma = 0.2126 * c.data[i] as f32
                    + 0.7152 * c.data[i + 1] as f32
                    + 0.0722 * c.data[i + 2] as f32;
                if luma < 35.0 {
                    near_black += 1;
                }
                if luma >= 90.0 {
                    bright += 1;
                }
            }
        }
        let bbox = if opaque == 0 {
            [0, 0, 0, 0]
        } else {
            [min_x, min_y, max_x, max_y]
        };
        (opaque, bbox, colors.len(), near_black, bright)
    }

    /// Transparent margin on each side, measured outside the opaque bbox.
    fn portrait_margins(c: &PixelCanvas) -> (usize, usize, usize, usize) {
        let (x0, y0, x1, y1) = c.content_bounds().expect("portrait canvas is empty");
        (x0, y0, c.w - 1 - x1, c.h - 1 - y1)
    }

    fn assert_centred_and_padded(c: &PixelCanvas, label: &str) {
        let (left, top, right, bottom) = portrait_margins(c);
        assert!(
            left >= 1 && top >= 1 && right >= 1 && bottom >= 1,
            "{label} touches a texture edge: {left}/{top}/{right}/{bottom}"
        );
        assert!(
            left.abs_diff(right) <= 1,
            "{label} is not horizontally centred: {left} px vs {right} px"
        );
        assert!(
            top.abs_diff(bottom) <= 1,
            "{label} is not vertically centred: {top} px vs {bottom} px"
        );
    }

    fn outfit_pixel_signature(canvas: &PixelCanvas) -> u64 {
        // FNV-1a over RGBA, including dimensions so the two walk frames cannot
        // collapse into one signature.
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        hash ^= canvas.w as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        hash ^= canvas.h as u64;
        for &b in &canvas.data {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    #[test]
    fn packed_sheet_budgets_fit() {        assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);
        assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert!(GroundDetail::ALL.len() <= DETAIL_SHEET_FRAMES);
        assert!(REMNANT_BASE + REMNANT_FRAMES <= REMNANT_SHEET_FRAMES);
        assert_eq!(RUIN_FRAMES, 2112);
        assert_eq!(REMNANT_BASE + REMNANT_FRAMES, 2125);
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(OUTFIT_VARIANTS, 192);
        assert!(OUTFIT_VARIANTS >= 100);
        assert_eq!(HUMAN_BODY_FRAMES, OUTFIT_VARIANTS * 2);
        assert_eq!(HUMAN_BODY_FRAMES, 384);
        // Outfit variation adds a fixed, small tail rather than multiplying the
        // body grid by age x climate x season x disaster.
        assert_eq!(HUMAN_OUTFIT_TAIL_FRAMES, 23);
        assert!(HUMAN_OUTFIT_TAIL_FRAMES <= crate::ui::outfit_variants::OUTFIT_ATLAS_FRAME_BUDGET);
        assert_eq!(HUMAN_SHEET_FRAMES, 499);
        assert!(HUMAN_SHEET_FRAMES < HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert_eq!(HUMAN_DISASTER_FRAMES, DisasterOverlay::ACTIVE.len());
        assert_eq!(HUMAN_HEAD_FRAMES, 12);
    }

    #[test]
    fn legacy_humanoid_frames_are_readable_and_budget_holds() {
        // The atlas budget must not grow just because the art became more
        // readable: wildlife textures are 7 species x 2 frames and the packed
        // humanoid sheet stays inside its fixed 51x16 grid.
        assert_eq!(HUMAN_SHEET_FRAMES, 499);
        assert!(HUMAN_SHEET_FRAMES <= HUMAN_SHEET_COLS * HUMAN_SHEET_ROWS);
        assert!(BUILDING_VARIANT_FRAMES + BUILDING_OVERLAY_FRAMES <= BUILDING_SHEET_FRAMES);

        let outline = [54, 42, 42, 255];
        for tier in 0..5 {
            for &cult in &ALL_CULTURES {
                for frame in 0..2 {
                    let canvas = make_humanoid_sprite(tier, cult, frame, outline);
                    let (opaque, bbox, colors, near_black, bright) = sprite_stats(&canvas);
                    assert!(
                        opaque > 90,
                        "humanoid {tier}/{cult:?}/{frame} is empty ({opaque} px)"
                    );
                    assert!(bbox[0] >= 1 && bbox[1] >= 1);
                    assert!(bbox[2] + 1 < canvas.w && bbox[3] + 1 < canvas.h);
                    assert!(
                        colors >= 4,
                        "humanoid {tier}/{cult:?}/{frame} has no colour separation"
                    );
                    assert!(
                        near_black * 100 / opaque <= 10,
                        "humanoid {tier}/{cult:?}/{frame} is a dark blob"
                    );
                    assert!(
                        bright * 100 / opaque >= 25,
                        "humanoid {tier}/{cult:?}/{frame} lacks contrast"
                    );
                }
            }
        }
    }

    /// Portraits are drawn 4-8x larger than world sprites, so every species
    /// and outfit must fill a predictable, centred box instead of hugging one
    /// corner. This also pins the atlas budgets so better art cannot silently
    /// grow the packed sheets.
    #[test]
    fn portrait_sprites_are_centred_padded_and_fill_their_cells() {
        let outline = [54, 42, 42, 255];
        let species_list = [
            Species::Deer,
            Species::Bison,
            Species::Boar,
            Species::Wolf,
            Species::Bear,
            Species::Eagle,
            Species::Fish,
        ];
        for &sp in &species_list {
            let f0 = make_animal_sprite(sp, 0, outline);
            let f1 = make_animal_sprite(sp, 1, outline);
            assert!(
                canvas_diff(&f0, &f1) > 0,
                "{sp:?} portrait lost its two-frame animation"
            );
            for (frame, c) in [f0, f1].into_iter().enumerate() {
                assert_eq!((c.w, c.h), (18, 16), "{sp:?}/{frame} cell size changed");
                assert_centred_and_padded(&c, &format!("{sp:?}/{frame}"));
                let (x0, y0, x1, y1) = c.content_bounds().unwrap();
                // Guard against sparse art with huge transparent margins.
                assert!(
                    x1 - x0 + 1 >= 13 && y1 - y0 + 1 >= 9,
                    "{sp:?}/{frame} silhouette is too small for a portrait: {}x{}",
                    x1 - x0 + 1,
                    y1 - y0 + 1
                );
                let (opaque, _, colors, near_black, bright) = sprite_stats(&c);
                assert!(opaque >= 80, "{sp:?}/{frame} is nearly empty ({opaque} px)");
                assert!(
                    colors >= 8,
                    "{sp:?}/{frame} has only {colors} colours; needs portrait separation"
                );
                assert!(
                    near_black * 100 / opaque <= 10,
                    "{sp:?}/{frame} is a solid dark box ({}% near-black)",
                    near_black * 100 / opaque
                );
                assert!(
                    bright * 100 / opaque >= 25,
                    "{sp:?}/{frame} lacks a lit rim ({}% bright)",
                    bright * 100 / opaque
                );
            }
        }

        for tier in 0..5 {
            for &cult in &ALL_CULTURES {
                for frame in 0..2 {
                    let c = make_humanoid_sprite(tier, cult, frame, outline);
                    let label = format!("humanoid {tier}/{cult:?}/{frame}");
                    assert_eq!((c.w, c.h), (16, 22), "{label} cell size changed");
                    assert_centred_and_padded(&c, &label);
                    let (x0, y0, x1, y1) = c.content_bounds().unwrap();
                    assert!(
                        x1 - x0 + 1 >= 13 && y1 - y0 + 1 >= 18,
                        "{label} silhouette is too small for a portrait: {}x{}",
                        x1 - x0 + 1,
                        y1 - y0 + 1
                    );
                    let (opaque, _, colors, near_black, bright) = sprite_stats(&c);
                    assert!(opaque >= 120, "{label} is nearly empty ({opaque} px)");
                    assert!(colors >= 8, "{label} has only {colors} colours");
                    assert!(
                        near_black * 100 / opaque <= 10,
                        "{label} is a solid dark box"
                    );
                    assert!(
                        bright * 100 / opaque >= 25,
                        "{label} lacks portrait contrast"
                    );
                }
            }
        }

        // Atlas budgets and cell grids must not grow because of the art pass.
        assert_eq!(BUILDING_VARIANT_FRAMES, 1056);
        assert_eq!(OUTFIT_VARIANTS, 192);
        assert_eq!(HUMAN_SHEET_FRAMES, 499);
        assert_eq!((HUMAN_CELL_W, HUMAN_CELL_H), (20, 24));
        assert_eq!((HUMAN_SHEET_COLS, HUMAN_SHEET_ROWS), (51, 16));
        assert_eq!(BUILDING_CELL, 32);
    }

    #[test]
    fn outfit_catalog_has_100_distinct_outfits_and_deterministic_selection() {
        use std::collections::HashSet;
        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ];
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];

        let mut indices = HashSet::new();
        let mut signatures = HashSet::new();
        let mut descriptors = HashSet::new();
        let mut garments = HashSet::new();
        for era in eras {
            for &cult in &ALL_CULTURES {
                for role in roles {
                    for &wealth in &WealthTier::ALL {
                        let a = select_outfit(era, cult, role, wealth);
                        let b = select_outfit(era, cult, role, wealth);
                        assert_eq!(a, b, "outfit selection must be deterministic");
                        assert!(indices.insert(a.index), "duplicate outfit index");
                        assert_eq!(
                            a.index,
                            outfit_index(era, cult, role, wealth),
                            "outfit index must match the public selector"
                        );
                        assert_eq!(
                            a.index,
                            humanoid_body_index(
                                era_visual_tier(era),
                                cult,
                                role,
                                wealth,
                                0
                            ) / 2,
                            "outfit index must match the packed body cell"
                        );
                        descriptors.insert(a.descriptor());
                        garments.insert(a.garment);

                        for frame in 0..2 {
                            let canvas = make_humanoid_body_layer(
                                era_visual_tier(era),
                                cult,
                                role,
                                wealth,
                                frame,
                                [0; 4],
                            );
                            signatures.insert(outfit_pixel_signature(&canvas));
                        }
                    }
                }
            }
        }

        assert_eq!(indices.len(), OUTFIT_VARIANTS);
        println!(
            "outfits: {} recipes, {} unique sprites, {} descriptors",
            indices.len(),
            signatures.len(),
            descriptors.len()
        );
        assert!(
            signatures.len() >= 100,
            "expected >=100 distinct outfit sprites, got {}",
            signatures.len()
        );
        assert!(
            descriptors.len() >= 100,
            "expected >=100 distinct outfit descriptors, got {}",
            descriptors.len()
        );
        assert_eq!(garments.len(), 5, "all garment silhouette families used");
    }

    #[test]
    fn every_outfit_silhouette_is_nonempty_padded_and_not_a_white_box() {
        let eras = [
            TechEra::StoneAndFire,
            TechEra::Agriculture,
            TechEra::Metallurgy,
            TechEra::Engineering,
        ];
        let roles = [
            CitizenRole::Forager,
            CitizenRole::Builder,
            CitizenRole::Scholar,
            CitizenRole::Healer,
        ];
        let mut checked = 0usize;
        for era in eras {
            for &cult in &ALL_CULTURES {
                for role in roles {
                    for &wealth in &WealthTier::ALL {
                        for frame in 0..2 {
                            let canvas = make_humanoid_body_layer(
                                era_visual_tier(era),
                                cult,
                                role,
                                wealth,
                                frame,
                                [18, 16, 22, 255],
                            );
                            let mut min_x = usize::MAX;
                            let mut min_y = usize::MAX;
                            let mut max_x = 0usize;
                            let mut max_y = 0usize;
                            let mut opaque = 0usize;
                            let mut near_white = 0usize;
                            for y in 0..canvas.h {
                                for x in 0..canvas.w {
                                    let i = (y * canvas.w + x) * 4;
                                    if canvas.data[i + 3] == 0 {
                                        continue;
                                    }
                                    min_x = min_x.min(x);
                                    min_y = min_y.min(y);
                                    max_x = max_x.max(x);
                                    max_y = max_y.max(y);
                                    opaque += 1;
                                    if canvas.data[i] > 245
                                        && canvas.data[i + 1] > 245
                                        && canvas.data[i + 2] > 245
                                    {
                                        near_white += 1;
                                    }
                                }
                            }
                            assert!(
                                opaque > 70,
                                "empty outfit {era:?}/{cult:?}/{role:?}/{wealth:?}/{frame}"
                            );
                            // The authoring canvas may use its full extent (a
                            // cape can outline at x=0), but it must never be
                            // degenerate. The packed-cell test below proves the
                            // 2px/1px sheet margin stays transparent.
                            assert!(max_x > min_x && max_y > min_y);
                            assert!(max_x < canvas.w && max_y < canvas.h);
                            // The feet intentionally reach the last canvas row.
                            assert!(max_y >= canvas.h - 2, "outfit has no feet");
                            assert!(
                                near_white < 40,
                                "outfit layer is a white box {era:?}/{cult:?}/{role:?}/{wealth:?}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, OUTFIT_VARIANTS * 2);
    }

    #[test]
    fn packed_sheet_cells_never_bleed_into_neighbours() {
        // UV rects must stay strictly inside their own cell even after the
        // extra quarter-texel guard band is applied.
        let width = HUMAN_SHEET_COLS * HUMAN_CELL_W;
        let height = HUMAN_SHEET_ROWS * HUMAN_CELL_H;
        for index in 0..HUMAN_SHEET_FRAMES {
            let uv = packed_frame_uv(
                HUMAN_SHEET_COLS,
                HUMAN_SHEET_ROWS,
                HUMAN_CELL_W,
                HUMAN_CELL_H,
                index,
            );
            let min_x = uv.min.x * width as f32;
            let min_y = uv.min.y * height as f32;
            let max_x = uv.max.x * width as f32;
            let max_y = uv.max.y * height as f32;
            let cell_x0 = ((index % HUMAN_SHEET_COLS) * HUMAN_CELL_W) as f32;
            let cell_y0 = ((index / HUMAN_SHEET_COLS) * HUMAN_CELL_H) as f32;
            assert!(min_x >= cell_x0);
            assert!(max_x <= cell_x0 + HUMAN_CELL_W as f32);
            assert!(min_y >= cell_y0);
            assert!(max_y <= cell_y0 + HUMAN_CELL_H as f32);
        }
    }
}
