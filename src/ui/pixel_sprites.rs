use crate::sim::civilization::{BuildingKind, CultureStyle, TechEra};
use crate::sim::fauna::Species;
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};

/// Helper raw RGBA pixel canvas for authoring crisp outlined pixel-art sprites.
pub struct PixelCanvas {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl PixelCanvas {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0; w * h * 4],
        }
    }

    #[inline]
    pub fn set(&mut self, x: i32, y: i32, c: [u8; 4]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = ((y as usize) * self.w + (x as usize)) * 4;
            self.data[i] = c[0];
            self.data[i + 1] = c[1];
            self.data[i + 2] = c[2];
            self.data[i + 3] = c[3];
        }
    }

    pub fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, c: [u8; 4]) {
        for py in y..(y + rh) {
            for px in x..(x + rw) {
                self.set(px, py, c);
            }
        }
    }

    pub fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 4]) {
        let r2 = r * r;
        for py in (cy - r)..=(cy + r) {
            for px in (cx - r)..=(cx + r) {
                if (px - cx) * (px - cx) + (py - cy) * (py - cy) <= r2 {
                    self.set(px, py, c);
                }
            }
        }
    }

    /// Adds crisp 1-pixel dark outline around opaque pixels — signature of clean pixel art!
    pub fn apply_outline(&mut self, outline_col: [u8; 4]) {
        let orig = self.data.clone();
        let uw = self.w;
        let w = uw as i32;
        let h = self.h as i32;
        let alpha_at = |x: i32, y: i32| -> u8 {
            if x >= 0 && y >= 0 && x < w && y < h {
                orig[((y as usize) * uw + (x as usize)) * 4 + 3]
            } else {
                0
            }
        };
        for y in 0..h {
            for x in 0..w {
                if alpha_at(x, y) == 0 {
                    let has_neighbor = alpha_at(x - 1, y) > 0
                        || alpha_at(x + 1, y) > 0
                        || alpha_at(x, y - 1) > 0
                        || alpha_at(x, y + 1) > 0;
                    if has_neighbor {
                        self.set(x, y, outline_col);
                    }
                }
            }
        }
    }

    pub fn to_texture(&self, ctx: &egui::Context, name: &str) -> TextureHandle {
        let img = ColorImage::from_rgba_unmultiplied([self.w, self.h], &self.data);
        ctx.load_texture(name, img, TextureOptions::NEAREST)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactionEmote {
    None,
    Alert,     // ! Predator or Disaster spotted
    Discovery, // 💡 Invented or learned new tech!
    Love,      // ♥ Partner / Home birth
    Build,     // ⚒ Constructing / Crafting
    Sick,      // 🤒 Infected
    Harvest,   // 🌾 Gathering / Farming
    Trade,     // 💰 Barter / Trade Deal
    Study,     // 📖 Studying at Academy
}

pub struct SpriteAtlas {
    // Wildlife 2-frame sprites [species_idx][frame]
    pub wildlife: Vec<[TextureHandle; 2]>,
    // Humanoid base sprites [era_tier 0..5][culture 0..4][frame 0..2]
    pub humanoids: Vec<Vec<[TextureHandle; 2]>>,
    // Buildings [building_kind 0..11][culture 0..4]
    pub buildings: Vec<Vec<TextureHandle>>,
    // Trees [0=oak, 1=pine, 2=palm]
    pub trees: [TextureHandle; 3],
    // Emotes [0=!, 1=idea, 2=love, 3=build, 4=sick, 5=harvest, 6=trade, 7=study]
    pub emotes: [TextureHandle; 8],
    // Trade Caravan Wagon [frame 0..2]
    pub caravan: [TextureHandle; 2],
    // Rockets [0=earth_rocket, 1=space_ship]
    pub rockets: [TextureHandle; 2],
    // Planet pixel-art sprites [body_idx 0..8]
    pub planets: Vec<TextureHandle>,
    pub mars_terra_overlay: TextureHandle,
}

impl SpriteAtlas {
    pub fn build(ctx: &egui::Context) -> Self {
        let outline = [18, 16, 22, 255];

        // 1. Wildlife 16x16 sprites (2 animation frames each)
        let species_list = [
            Species::Deer,
            Species::Bison,
            Species::Boar,
            Species::Wolf,
            Species::Bear,
            Species::Eagle,
            Species::Fish,
        ];
        let mut wildlife = Vec::with_capacity(species_list.len());
        for (si, &sp) in species_list.iter().enumerate() {
            let f0 = make_animal_sprite(sp, 0, outline).to_texture(ctx, &format!("w_{}_0", si));
            let f1 = make_animal_sprite(sp, 1, outline).to_texture(ctx, &format!("w_{}_1", si));
            wildlife.push([f0, f1]);
        }

        // 2. Humanoid 16x22 sprites across 5 visual outfit tiers x 4 cultures x 2 walk frames
        let cultures = [
            CultureStyle::Timberland,
            CultureStyle::Sunstone,
            CultureStyle::Verdant,
            CultureStyle::Highland,
        ];
        let mut humanoids = Vec::with_capacity(5);
        for tier in 0..5 {
            let mut cult_vec = Vec::with_capacity(4);
            for (ci, &cult) in cultures.iter().enumerate() {
                let h0 = make_humanoid_sprite(tier, cult, 0, outline)
                    .to_texture(ctx, &format!("hum_{}_{}_0", tier, ci));
                let h1 = make_humanoid_sprite(tier, cult, 1, outline)
                    .to_texture(ctx, &format!("hum_{}_{}_1", tier, ci));
                cult_vec.push([h0, h1]);
            }
            humanoids.push(cult_vec);
        }

        // 3. Buildings 24x24 / 32x32 pixel-art sprites across 10 kinds x 4 cultures
        let b_kinds = [
            BuildingKind::Hearth,
            BuildingKind::Hut,
            BuildingKind::House,
            BuildingKind::Estate,
            BuildingKind::FarmPlot,
            BuildingKind::Clinic,
            BuildingKind::Academy,
            BuildingKind::Workshop,
            BuildingKind::Lab,
            BuildingKind::Launchpad,
            BuildingKind::Market,
        ];
        let mut buildings = Vec::with_capacity(b_kinds.len());
        for (bi, &bk) in b_kinds.iter().enumerate() {
            let mut cvec = Vec::with_capacity(4);
            for (ci, &cult) in cultures.iter().enumerate() {
                let tex = make_building_sprite(bk, cult, outline)
                    .to_texture(ctx, &format!("bld_{}_{}", bi, ci));
                cvec.push(tex);
            }
            buildings.push(cvec);
        }

        // 4. Trees (Oak, Pine, Palm) 16x20
        let trees = [
            make_tree_sprite(0, outline).to_texture(ctx, "tree_oak"),
            make_tree_sprite(1, outline).to_texture(ctx, "tree_pine"),
            make_tree_sprite(2, outline).to_texture(ctx, "tree_palm"),
        ];

        // 5. Reaction Emotes 10x10
        let emotes = [
            make_emote_sprite(0).to_texture(ctx, "em_alert"),
            make_emote_sprite(1).to_texture(ctx, "em_idea"),
            make_emote_sprite(2).to_texture(ctx, "em_love"),
            make_emote_sprite(3).to_texture(ctx, "em_build"),
            make_emote_sprite(4).to_texture(ctx, "em_sick"),
            make_emote_sprite(5).to_texture(ctx, "em_harvest"),
            make_emote_sprite(6).to_texture(ctx, "em_trade"),
            make_emote_sprite(7).to_texture(ctx, "em_study"),
        ];

        // 6. Trade Caravan Wagons 20x16
        let caravan = [
            make_caravan_sprite(0, outline).to_texture(ctx, "caravan_0"),
            make_caravan_sprite(1, outline).to_texture(ctx, "caravan_1"),
        ];

        // 7. Rockets 16x24
        let rockets = [
            make_rocket_sprite(true, outline).to_texture(ctx, "rocket_liftoff"),
            make_rocket_sprite(false, outline).to_texture(ctx, "rocket_space"),
        ];

        // 8. Pixel-Art Celestial Bodies (48x48)
        let mut planets = Vec::with_capacity(8);
        for bi in 0..8 {
            planets.push(make_planet_sprite(bi).to_texture(ctx, &format!("planet_px_{}", bi)));
        }
        let mars_terra_overlay = make_mars_terra_sprite().to_texture(ctx, "mars_terra_px");

        Self {
            wildlife,
            humanoids,
            buildings,
            trees,
            emotes,
            caravan,
            rockets,
            planets,
            mars_terra_overlay,
        }
    }

    pub fn wildlife_tex(&self, sp: Species, frame: usize) -> &TextureHandle {
        let idx = match sp {
            Species::Deer => 0,
            Species::Bison => 1,
            Species::Boar => 2,
            Species::Wolf => 3,
            Species::Bear => 4,
            Species::Eagle => 5,
            Species::Fish => 6,
        };
        &self.wildlife[idx][frame % 2]
    }

    pub fn humanoid_tex(&self, era: TechEra, cult: CultureStyle, frame: usize) -> &TextureHandle {
        let tier = match era {
            TechEra::StoneAndFire => 0,
            TechEra::Agriculture | TechEra::Medicine => 1,
            TechEra::Metallurgy | TechEra::WritingAndSchools => 2,
            TechEra::Engineering | TechEra::Computing | TechEra::Aerospace => 3,
        };
        let ci = cult as usize;
        &self.humanoids[tier][ci][frame % 2]
    }

    pub fn astronaut_tex(&self, frame: usize) -> &TextureHandle {
        &self.humanoids[4][3][frame % 2]
    }

    pub fn building_tex(&self, kind: BuildingKind, cult: CultureStyle) -> &TextureHandle {
        let bi = match kind {
            BuildingKind::Hearth => 0,
            BuildingKind::Hut => 1,
            BuildingKind::House => 2,
            BuildingKind::Estate => 3,
            BuildingKind::FarmPlot => 4,
            BuildingKind::Clinic => 5,
            BuildingKind::Academy => 6,
            BuildingKind::Workshop => 7,
            BuildingKind::Lab => 8,
            BuildingKind::Launchpad => 9,
            BuildingKind::Market => 10,
        };
        &self.buildings[bi][cult as usize]
    }

    pub fn emote_tex(&self, em: ReactionEmote) -> Option<&TextureHandle> {
        match em {
            ReactionEmote::None => None,
            ReactionEmote::Alert => Some(&self.emotes[0]),
            ReactionEmote::Discovery => Some(&self.emotes[1]),
            ReactionEmote::Love => Some(&self.emotes[2]),
            ReactionEmote::Build => Some(&self.emotes[3]),
            ReactionEmote::Sick => Some(&self.emotes[4]),
            ReactionEmote::Harvest => Some(&self.emotes[5]),
            ReactionEmote::Trade => Some(&self.emotes[6]),
            ReactionEmote::Study => Some(&self.emotes[7]),
        }
    }
}

fn make_animal_sprite(sp: Species, frame: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(18, 16);
    let step = if frame == 0 { 0 } else { 1 };
    match sp {
        Species::Deer => {
            let fur = [196, 134, 72, 255];
            let belly = [232, 198, 152, 255];
            let antler = [238, 224, 192, 255];
            // Body & spots
            c.fill_rect(4, 7, 8, 4, fur);
            c.fill_rect(5, 9, 6, 2, belly);
            c.set(6, 8, belly);
            c.set(9, 8, belly);
            // Neck & head
            c.fill_rect(10, 4, 2, 4, fur);
            c.fill_rect(11, 3, 4, 3, fur);
            c.set(13, 4, [25, 22, 22, 255]); // Eye
                                             // Antlers
            c.set(11, 2, antler);
            c.set(10, 1, antler);
            c.set(12, 1, antler);
            // Animated legs
            c.fill_rect(5 + step, 11, 1, 3, fur);
            c.fill_rect(10 - step, 11, 1, 3, fur);
            // White tail
            c.set(3, 7, [245, 240, 232, 255]);
        }
        Species::Bison => {
            let dark = [98, 60, 36, 255];
            let mane = [68, 40, 24, 255];
            let horn = [242, 238, 224, 255];
            c.fill_rect(3, 6, 10, 6, dark);
            c.fill_rect(8, 4, 6, 7, mane);
            c.set(12, 6, [25, 20, 20, 255]);
            c.set(13, 3, horn);
            c.set(14, 4, horn);
            c.fill_rect(4 + step, 12, 2, 2, dark);
            c.fill_rect(10 - step, 12, 2, 2, dark);
        }
        Species::Boar => {
            let fur = [128, 78, 62, 255];
            let snout = [214, 142, 130, 255];
            let tusk = [245, 240, 225, 255];
            c.fill_rect(4, 7, 8, 5, fur);
            c.fill_rect(12, 8, 2, 3, snout);
            c.set(13, 10, tusk);
            c.set(11, 8, [22, 18, 18, 255]);
            c.fill_rect(5 + step, 12, 1, 2, fur);
            c.fill_rect(10 - step, 12, 1, 2, fur);
        }
        Species::Wolf => {
            let fur = [156, 164, 178, 255];
            let light = [212, 218, 226, 255];
            c.fill_rect(4, 7, 8, 4, fur);
            c.fill_rect(5, 9, 6, 2, light);
            c.fill_rect(11, 5, 4, 3, fur);
            c.set(11, 4, fur); // Ear
            c.set(13, 5, [245, 210, 75, 255]); // Glowing eye
            c.fill_rect(2, 6 + step, 2, 2, fur); // Tail
            c.fill_rect(5 + step, 11, 1, 3, fur);
            c.fill_rect(10 - step, 11, 1, 3, fur);
        }
        Species::Bear => {
            let fur = [104, 58, 34, 255];
            let snout = [165, 116, 76, 255];
            c.fill_rect(3, 5, 10, 7, fur);
            c.fill_rect(11, 4, 4, 4, fur);
            c.set(11, 3, fur); // Round ear
            c.fill_rect(14, 6, 2, 2, snout);
            c.set(13, 5, [20, 18, 18, 255]);
            c.fill_rect(4 + step, 12, 2, 2, fur);
            c.fill_rect(10 - step, 12, 2, 2, fur);
        }
        Species::Eagle => {
            let wing = [128, 78, 38, 255];
            let dark = [86, 50, 26, 255];
            let tip = [242, 238, 226, 255];
            c.fill_rect(5, 7, 7, 3, wing); // Feathered body
            c.fill_rect(11, 6, 3, 2, tip); // Crisp white eagle head
            c.set(14, 7, [245, 195, 50, 255]); // Golden beak
            c.fill_rect(3, 8, 2, 2, tip); // White tail feathers
            if frame == 0 {
                // Wings swept high
                c.fill_rect(6, 3, 3, 4, wing);
                c.fill_rect(9, 4, 2, 3, dark);
                c.set(6, 2, dark);
            } else {
                // Wings sweeping down
                c.fill_rect(6, 9, 3, 4, wing);
                c.fill_rect(9, 9, 2, 3, dark);
                c.set(6, 13, dark);
            }
        }
        Species::Fish => {
            let body = [78, 198, 232, 255];
            let fin = [150, 235, 248, 255];
            c.fill_rect(5, 6, 7, 4, body);
            c.fill_rect(7, 5, 3, 1, fin);
            c.set(10, 7, [22, 22, 28, 255]);
            c.fill_rect(3, 6 + step, 2, 3, fin);
        }
    }
    c.apply_outline(outline);
    c
}

fn make_humanoid_sprite(
    tier: usize,
    cult: CultureStyle,
    frame: usize,
    outline: [u8; 4],
) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 22);
    // Neutral white-tinted base head/body that works cleanly with tint or direct pixel-art palette!
    let skin = match cult {
        CultureStyle::Sunstone => [186, 128, 86, 255],
        CultureStyle::Highland => [236, 202, 180, 255],
        CultureStyle::Timberland => [222, 178, 144, 255],
        CultureStyle::Verdant => [206, 154, 114, 255],
    };
    let hair = match cult {
        CultureStyle::Sunstone => [36, 26, 22, 255],
        CultureStyle::Highland => [146, 98, 52, 255],
        CultureStyle::Timberland => [78, 48, 30, 255],
        CultureStyle::Verdant => [48, 34, 26, 255],
    };

    let (tunic, trim, hat) = match (tier, cult) {
        (0, _) => ([168, 114, 68, 255], [120, 76, 42, 255], None), // Stone age pelts
        (1, CultureStyle::Sunstone) => (
            [226, 188, 118, 255],
            [198, 110, 52, 255],
            Some([240, 232, 205, 255]),
        ),
        (1, CultureStyle::Timberland) => ([88, 148, 78, 255], [134, 88, 48, 255], None),
        (1, CultureStyle::Highland) => ([116, 132, 148, 255], [178, 152, 112, 255], None),
        (1, CultureStyle::Verdant) => ([92, 174, 108, 255], [225, 192, 85, 255], None),
        (2, CultureStyle::Sunstone) => (
            [206, 86, 62, 255],
            [242, 204, 92, 255],
            Some([216, 186, 112, 255]),
        ),
        (2, _) => (
            [145, 156, 174, 255],
            [96, 128, 198, 255],
            Some([172, 182, 198, 255]),
        ), // Armor / Scholar trim
        (3, CultureStyle::Timberland) => (
            [54, 118, 86, 255],
            [220, 175, 75, 255],
            Some([64, 48, 36, 255]),
        ),
        (3, CultureStyle::Sunstone) => (
            [182, 74, 58, 255],
            [242, 202, 92, 255],
            Some([195, 155, 88, 255]),
        ),
        (3, CultureStyle::Verdant) => (
            [56, 116, 156, 255],
            [112, 228, 175, 255],
            Some([52, 68, 88, 255]),
        ),
        (3, _) => (
            [68, 88, 136, 255],
            [218, 182, 82, 255],
            Some([48, 56, 72, 255]),
        ),
        (_, _) => (
            [234, 240, 248, 255],
            [64, 205, 240, 255],
            Some([235, 242, 250, 255]),
        ), // Offworld Exo-suit!
    };

    let step = if frame == 0 { 0 } else { 1 };
    let pants = if tier == 4 {
        [210, 220, 234, 255]
    } else {
        [62, 54, 50, 255]
    };

    // Legs (animated walk!)
    c.fill_rect(5 + step, 15, 2, 5, pants);
    c.fill_rect(9 - step, 15, 2, 5, pants);

    // Torso / Coat / Armor
    c.fill_rect(4, 9, 8, 6, tunic);
    c.fill_rect(4, 12, 8, 1, trim); // Belt / Sash
    c.fill_rect(7, 9, 2, 4, trim); // Collar / Trim

    // Arms (animated swing)
    c.fill_rect(2, 10 + step, 2, 4, skin);
    c.fill_rect(12, 10 + (1 - step), 2, 4, skin);

    // Head
    c.fill_rect(5, 3, 6, 6, skin);
    c.set(6, 6, [25, 25, 30, 255]); // Left eye
    c.set(9, 6, [25, 25, 30, 255]); // Right eye

    // Hair / Hat / Aerospace Visor
    if tier == 4 {
        // Space Helmet + Cyan Visor
        c.fill_rect(4, 2, 8, 7, [236, 242, 250, 255]);
        c.fill_rect(5, 4, 6, 3, [64, 212, 245, 255]);
        c.set(6, 4, [185, 248, 255, 255]); // Visor shine
    } else if let Some(hcol) = hat {
        c.fill_rect(4, 2, 8, 3, hcol);
        if cult == CultureStyle::Sunstone && tier == 1 {
            c.fill_rect(5, 1, 6, 2, hcol);
        }
    } else {
        c.fill_rect(5, 2, 6, 2, hair);
        c.set(4, 4, hair);
        c.set(11, 4, hair);
    }

    c.apply_outline(outline);
    c
}

fn make_building_sprite(kind: BuildingKind, cult: CultureStyle, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(28, 28);
    let (wall, roof, roof_hi) = match cult {
        CultureStyle::Timberland => ([138, 92, 54, 255], [96, 56, 32, 255], [142, 88, 52, 255]),
        CultureStyle::Sunstone => (
            [226, 202, 152, 255],
            [204, 152, 82, 255],
            [238, 198, 128, 255],
        ),
        CultureStyle::Verdant => (
            [168, 134, 88, 255],
            [164, 146, 66, 255],
            [202, 184, 92, 255],
        ),
        CultureStyle::Highland => (
            [138, 144, 154, 255],
            [76, 88, 108, 255],
            [114, 128, 152, 255],
        ),
    };

    match kind {
        BuildingKind::Hearth => {
            c.fill_circle(14, 16, 7, [76, 68, 60, 255]);
            c.fill_rect(9, 15, 10, 3, [104, 62, 34, 255]);
            c.fill_circle(14, 13, 4, [245, 118, 32, 255]);
            c.fill_circle(14, 12, 2, [255, 224, 92, 255]);
        }
        BuildingKind::Hut => {
            // Cozy round cultural hut with straw/dome roof & wooden door
            c.fill_rect(7, 14, 14, 9, wall);
            for dy in 0..7 {
                let hw = 3 + dy;
                c.fill_rect(14 - hw, 7 + dy, hw * 2, 2, roof);
            }
            c.fill_rect(11, 7, 6, 2, roof_hi);
            c.fill_rect(12, 17, 4, 6, [72, 46, 26, 255]); // Door
        }
        BuildingKind::House => {
            // Detailed 2-story Village House with chimney & glowing windows!
            c.fill_rect(5, 12, 18, 12, wall);
            c.fill_rect(18, 5, 3, 7, [108, 96, 92, 255]); // Stone chimney
            for dy in 0..7 {
                let hw = 4 + dy;
                c.fill_rect(14 - hw, 6 + dy, hw * 2, 2, roof);
            }
            c.fill_rect(6, 11, 16, 2, roof_hi);
            c.fill_rect(12, 18, 4, 6, [78, 48, 28, 255]); // Door
            c.fill_rect(7, 15, 3, 3, [255, 225, 120, 255]); // Lit window
            c.fill_rect(18, 15, 3, 3, [255, 225, 120, 255]); // Lit window
        }
        BuildingKind::Estate => {
            // Large Multi-Wing Manor / Advanced City Residence
            c.fill_rect(3, 10, 22, 14, [186, 194, 206, 255]);
            c.fill_rect(7, 5, 14, 7, roof);
            c.fill_rect(3, 9, 22, 3, roof_hi);
            c.fill_rect(12, 18, 4, 6, [62, 86, 128, 255]);
            for wx in [5, 9, 17, 21] {
                c.fill_rect(wx, 13, 2, 3, [120, 215, 250, 255]);
                c.fill_rect(wx, 18, 2, 3, [255, 228, 135, 255]);
            }
        }
        BuildingKind::FarmPlot => {
            c.fill_rect(3, 5, 22, 18, [102, 74, 42, 255]);
            for row in 0..5 {
                let y = 7 + row * 3;
                c.fill_rect(5, y, 18, 2, [92, 186, 64, 255]);
                for gx in (5..22).step_by(3) {
                    c.set(gx, y, [215, 210, 82, 255]); // Golden wheat tips
                }
            }
        }
        BuildingKind::Clinic => {
            c.fill_rect(5, 9, 18, 15, [238, 242, 248, 255]);
            c.fill_rect(4, 7, 20, 4, [64, 148, 208, 255]);
            // Crisp Red Cross
            c.fill_rect(12, 12, 4, 8, [225, 52, 62, 255]);
            c.fill_rect(10, 14, 8, 4, [225, 52, 62, 255]);
        }
        BuildingKind::Academy => {
            c.fill_rect(4, 11, 20, 13, [218, 206, 182, 255]);
            c.fill_circle(14, 9, 6, [66, 118, 192, 255]);
            c.fill_rect(13, 2, 2, 3, [245, 210, 75, 255]); // Spire
            for px in [6, 10, 17, 21] {
                c.fill_rect(px, 13, 2, 11, [242, 236, 224, 255]); // Pillars
            }
        }
        BuildingKind::Workshop => {
            c.fill_rect(4, 11, 20, 13, [118, 114, 112, 255]);
            c.fill_rect(6, 5, 4, 7, [78, 74, 74, 255]); // Smokestack
            c.fill_rect(4, 9, 20, 3, [164, 88, 52, 255]);
            c.fill_circle(14, 17, 3, [245, 165, 60, 255]); // Forge glow
        }
        BuildingKind::Lab => {
            c.fill_rect(4, 12, 20, 12, [175, 190, 208, 255]);
            c.fill_circle(14, 11, 7, [72, 208, 236, 255]);
            c.fill_circle(12, 9, 2, [195, 248, 255, 255]);
            c.fill_rect(11, 18, 6, 6, [44, 68, 98, 255]);
        }
        BuildingKind::Launchpad => {
            // Heavy Concrete Pad + Steel Gantry + Tall White/Red Rocket!
            c.fill_rect(3, 19, 22, 6, [82, 88, 98, 255]);
            c.fill_rect(5, 6, 3, 14, [156, 164, 178, 255]); // Gantry tower
            c.fill_rect(8, 8, 5, 2, [156, 164, 178, 255]);
            c.fill_rect(13, 5, 4, 14, [238, 244, 250, 255]); // Rocket body
            c.fill_rect(13, 2, 4, 3, [232, 68, 58, 255]); // Nose cone
            c.fill_rect(11, 16, 2, 3, [232, 68, 58, 255]); // Fin L
            c.fill_rect(17, 16, 2, 3, [232, 68, 58, 255]); // Fin R
        }
        BuildingKind::Market => {
            // Colorful Merchant Bazaar Stall with striped awning & crates!
            c.fill_rect(5, 13, 18, 10, wall);
            for stripe in 0..5 {
                let sc = if stripe % 2 == 0 {
                    [225, 78, 65, 255]
                } else {
                    [244, 232, 185, 255]
                };
                c.fill_rect(4 + stripe * 4, 7, 4, 6, sc);
            }
            c.fill_rect(7, 17, 4, 4, [168, 118, 62, 255]); // Crate 1
            c.fill_rect(16, 17, 4, 4, [235, 195, 72, 255]); // Gold/Goods Crate
        }
    }
    add_architecture_details(&mut c, kind, wall, roof);
    c.apply_outline(outline);
    c
}

/// Shared architectural language: foundation, eaves, door casing, window
/// sills, chimney caps, field fences and pad markings. This is the first pass
/// of the architectural art layer; era/wealth/material variants build on it.
fn add_architecture_details(c: &mut PixelCanvas, kind: BuildingKind, wall: [u8; 4], roof: [u8; 4]) {
    let stone = [82, 80, 76, 255];
    let wood = [76, 50, 30, 255];
    let dark_roof = [
        (roof[0] as u16 * 2 / 3) as u8,
        (roof[1] as u16 * 2 / 3) as u8,
        (roof[2] as u16 * 2 / 3) as u8,
        255,
    ];
    let lit = [255, 224, 130, 255];

    if !matches!(
        kind,
        BuildingKind::Hearth | BuildingKind::FarmPlot | BuildingKind::Launchpad
    ) {
        c.fill_rect(3, 25, 22, 2, stone);
        c.fill_rect(4, 11, 20, 1, dark_roof);
    }
    if matches!(
        kind,
        BuildingKind::Hut | BuildingKind::House | BuildingKind::Estate
    ) {
        c.fill_rect(11, 17, 1, 7, wood);
        c.fill_rect(16, 17, 1, 7, wood);
        c.set(15, 20, lit);
    }
    if matches!(
        kind,
        BuildingKind::House
            | BuildingKind::Estate
            | BuildingKind::Clinic
            | BuildingKind::Academy
            | BuildingKind::Lab
    ) {
        for x in [6, 17] {
            c.fill_rect(x, 19, 4, 1, stone);
            c.fill_rect(x, 15, 3, 1, [220, 230, 240, 255]);
        }
    }
    if matches!(kind, BuildingKind::House | BuildingKind::Workshop) {
        c.fill_rect(17, 3, 5, 1, [60, 60, 60, 255]);
    }
    if kind == BuildingKind::FarmPlot {
        for x in (3..24).step_by(5) {
            c.fill_rect(x, 4, 1, 20, [126, 94, 52, 255]);
        }
        c.fill_rect(3, 4, 22, 1, [126, 94, 52, 255]);
    }
    if kind == BuildingKind::Launchpad {
        for x in (4..24).step_by(4) {
            c.fill_rect(x, 21, 2, 2, [240, 190, 60, 255]);
        }
    }
    if kind == BuildingKind::Market {
        c.fill_rect(4, 12, 20, 1, [86, 62, 40, 255]);
    }
    let _ = wall;
}

fn make_tree_sprite(kind: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 20);
    let trunk = [92, 58, 34, 255];
    match kind {
        0 => {
            // Lush Oak
            c.fill_rect(7, 12, 2, 6, trunk);
            c.fill_circle(8, 8, 5, [34, 114, 44, 255]);
            c.fill_circle(6, 7, 3, [76, 162, 68, 255]);
        }
        1 => {
            // Layered Taiga Pine
            c.fill_rect(7, 13, 2, 5, trunk);
            for y in 0..10 {
                let hw = 1 + y / 2;
                c.fill_rect(8 - hw, 4 + y, hw * 2, 1, [26, 84, 54, 255]);
            }
            c.fill_rect(7, 5, 2, 3, [58, 128, 78, 255]);
        }
        _ => {
            // Beach/Savanna Palm
            c.fill_rect(7, 8, 2, 10, [132, 92, 52, 255]);
            c.fill_rect(3, 6, 10, 2, [64, 158, 58, 255]);
            c.fill_rect(5, 4, 6, 2, [96, 192, 76, 255]);
        }
    }
    c.apply_outline(outline);
    c
}

fn make_emote_sprite(kind: usize) -> PixelCanvas {
    let mut c = PixelCanvas::new(10, 10);
    // White speech badge background
    c.fill_rect(1, 1, 8, 7, [248, 248, 248, 245]);
    c.set(4, 8, [248, 248, 248, 245]);
    match kind {
        0 => {
            // Red ! Alert
            c.fill_rect(4, 2, 2, 4, [235, 45, 55, 255]);
            c.fill_rect(4, 7, 2, 1, [235, 45, 55, 255]);
        }
        1 => {
            // Golden Idea Bulb
            c.fill_rect(3, 2, 4, 3, [255, 200, 35, 255]);
            c.fill_rect(4, 5, 2, 2, [160, 160, 175, 255]);
        }
        2 => {
            // Pink Heart
            c.set(3, 3, [245, 65, 130, 255]);
            c.set(6, 3, [245, 65, 130, 255]);
            c.fill_rect(2, 4, 6, 2, [245, 65, 130, 255]);
            c.fill_rect(3, 6, 4, 1, [245, 65, 130, 255]);
        }
        3 => {
            // Hammer
            c.fill_rect(2, 2, 6, 2, [95, 110, 130, 255]);
            c.fill_rect(4, 4, 2, 4, [156, 102, 54, 255]);
        }
        4 => {
            // Sick Biohazard
            c.fill_circle(5, 4, 2, [195, 45, 175, 255]);
        }
        5 => {
            // Harvest leaf
            c.fill_rect(3, 3, 4, 4, [65, 190, 75, 255]);
        }
        6 => {
            // Trade Deal (Golden Coin!)
            c.fill_circle(5, 4, 2, [245, 195, 45, 255]);
            c.set(5, 4, [255, 245, 175, 255]);
        }
        _ => {
            // Study / School (Open Book!)
            c.fill_rect(2, 3, 3, 4, [75, 145, 230, 255]);
            c.fill_rect(5, 3, 3, 4, [105, 175, 245, 255]);
        }
    }
    c.apply_outline([24, 24, 32, 255]);
    c
}

fn make_caravan_sprite(frame: usize, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(20, 16);
    let bob = if frame == 0 { 0 } else { 1 };
    // Cargo wagon bed & striped canvas cover
    c.fill_rect(3, 7 + bob, 11, 4, [146, 94, 52, 255]);
    c.fill_rect(4, 3 + bob, 9, 4, [236, 224, 196, 255]);
    c.fill_rect(7, 3 + bob, 3, 4, [215, 92, 68, 255]);
    // Pack animal / ox pulling ahead
    c.fill_rect(14, 7 + bob, 4, 4, [118, 82, 54, 255]);
    c.set(17, 6 + bob, [235, 230, 215, 255]); // Horn
                                              // Wheels
    c.fill_circle(5, 12, 2, [82, 52, 32, 255]);
    c.fill_circle(11, 12, 2, [82, 52, 32, 255]);
    c.apply_outline(outline);
    c
}

fn make_rocket_sprite(with_flame: bool, outline: [u8; 4]) -> PixelCanvas {
    let mut c = PixelCanvas::new(16, 24);
    c.fill_rect(6, 5, 4, 10, [238, 242, 248, 255]);
    c.fill_rect(6, 2, 4, 3, [232, 65, 58, 255]);
    c.fill_rect(7, 7, 2, 3, [64, 195, 240, 255]); // Cockpit window
    c.fill_rect(4, 12, 2, 3, [232, 65, 58, 255]);
    c.fill_rect(10, 12, 2, 3, [232, 65, 58, 255]);
    if with_flame {
        c.fill_rect(6, 15, 4, 3, [255, 145, 35, 255]);
        c.fill_rect(7, 18, 2, 3, [255, 232, 85, 255]);
    }
    c.apply_outline(outline);
    c
}

fn make_planet_sprite(body_idx: usize) -> PixelCanvas {
    let size = 48_i32;
    let mut c = PixelCanvas::new(size as usize, size as usize);
    let half = size / 2;
    let r = 20_i32;
    for y in 0..size {
        for x in 0..size {
            let dx = x - half;
            let dy = y - half;
            let d2 = dx * dx + dy * dy;
            if d2 > r * r {
                continue;
            }
            // Spherical pixel lighting from top-left
            let light = (0.85 - (dx as f32 * 0.018 + dy as f32 * 0.018)).clamp(0.42, 1.18);
            let n = (((x * 37 + y * 17) ^ (x * y * 7 + body_idx as i32 * 53)) & 15) as f32 / 15.0;
            let base: [u8; 3] = match body_idx {
                0 => {
                    // Sun: swirling solar plasma!
                    if n > 0.72 {
                        [255, 242, 145]
                    } else if n > 0.3 {
                        [255, 195, 55]
                    } else {
                        [248, 138, 32]
                    }
                }
                1 => {
                    // Mercury: cratered grey rock
                    if (dx + 6).pow(2) + (dy - 4).pow(2) < 16 {
                        [118, 112, 108]
                    } else {
                        [164, 156, 148]
                    }
                }
                2 => {
                    // Venus: swirling golden-amber cloud bands
                    let band = (y as f32 * 0.45 + n * 1.4).sin() * 0.5 + 0.5;
                    if band > 0.55 {
                        [238, 204, 134]
                    } else {
                        [204, 158, 86]
                    }
                }
                3 => {
                    // Earth: blue oceans + green/tan continents + white cloud wisps!
                    let cont = ((dx as f32 * 0.22 + dy as f32 * 0.14).sin()
                        + (dy as f32 * 0.28).cos())
                        * 0.5;
                    let cloud = ((x as f32 * 0.32 - y as f32 * 0.2).sin() + n) > 1.32;
                    if dy.abs() > 16 {
                        [236, 244, 250] // Polar ice
                    } else if cloud {
                        [242, 248, 255]
                    } else if cont > 0.12 {
                        if n > 0.7 {
                            [152, 178, 82]
                        } else {
                            [54, 146, 62]
                        }
                    } else {
                        [34, 102, 184]
                    }
                }
                4 => {
                    // Moon: craters & Maria
                    let mare = (dx + 4).pow(2) + (dy + 3).pow(2) < 60;
                    let crater = (dx - 6).pow(2) + (dy - 5).pow(2) < 14;
                    if crater {
                        [126, 128, 134]
                    } else if mare {
                        [154, 158, 166]
                    } else {
                        [204, 208, 216]
                    }
                }
                5 => {
                    // Mars: rusty canyons + polar ice caps + craters
                    if dy.abs() > 16 {
                        [238, 240, 245]
                    } else if (dx - 5).pow(2) + (dy - 4).pow(2) < 18 {
                        [152, 68, 44]
                    } else if n > 0.6 {
                        [216, 108, 66]
                    } else {
                        [188, 82, 48]
                    }
                }
                6 => {
                    // Jupiter: storm bands + Great Red Spot
                    let spot = (dx - 6).pow(2) + (dy - 5).pow(2) < 16;
                    if spot {
                        [214, 92, 64]
                    } else if (y / 3) % 2 == 0 {
                        [224, 192, 152]
                    } else {
                        [184, 132, 94]
                    }
                }
                _ => {
                    // Saturn: golden cream bands
                    if (y / 3) % 2 == 0 {
                        [232, 212, 162]
                    } else {
                        [202, 178, 124]
                    }
                }
            };

            let lit = if body_idx == 0 { 1.0 } else { light };
            c.set(
                x,
                y,
                [
                    (base[0] as f32 * lit).clamp(0.0, 255.0) as u8,
                    (base[1] as f32 * lit).clamp(0.0, 255.0) as u8,
                    (base[2] as f32 * lit).clamp(0.0, 255.0) as u8,
                    255,
                ],
            );
        }
    }
    if body_idx != 0 {
        c.apply_outline([16, 20, 32, 220]);
    }
    c
}

fn make_mars_terra_sprite() -> PixelCanvas {
    let size = 48_i32;
    let mut c = PixelCanvas::new(size as usize, size as usize);
    let half = size / 2;
    let r = 20_i32;
    for y in 0..size {
        for x in 0..size {
            let dx = x - half;
            let dy = y - half;
            if dx * dx + dy * dy <= r * r && dy.abs() <= 16 {
                let ocean = ((dx as f32 * 0.25).sin() + (dy as f32 * 0.25).cos()) < -0.25;
                if ocean {
                    c.set(x, y, [38, 128, 210, 215]);
                } else {
                    c.set(x, y, [62, 168, 72, 195]);
                }
            }
        }
    }
    c
}
