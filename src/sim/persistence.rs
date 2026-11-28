//! Versioned learning checkpoint. It survives rebuilds because it lives next
//! to the executable and only stores learned state, not the static planet.

use crate::sim::beings::BeingsWorld;
use crate::sim::brain::{ConnectionGene, NeuralBrain, NodeGene, NodeKind};
use crate::sim::social::SocialPolicy;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"GENLRN02";
const VERSION: u16 = 2;

pub fn default_path() -> PathBuf {
    // Stable user-data location: survives cargo clean, rebuilds and moving
    // the executable into another target directory.
    if let Some(appdata) = std::env::var_os("APPDATA") {
        return PathBuf::from(appdata)
            .join("Genesis2D")
            .join("learning.bin");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("genesis2d")
            .join("learning.bin");
    }
    PathBuf::from("genesis_learning.bin")
}

struct Rec {
    id: u64,
    age: f32,
    energy: f32,
    discoveries: u16,
    brain: NeuralBrain,
    policy: SocialPolicy,
    words: [u16; crate::sim::social::NUM_TERMS],
    conf: [u8; crate::sim::social::NUM_TERMS],
}

pub fn save(path: &Path, beings: &BeingsWorld) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(beings.len() as u32).to_le_bytes())?;
    for i in 0..beings.len() {
        w.write_all(&beings.ids[i].to_le_bytes())?;
        w.write_all(&beings.age_days[i].to_le_bytes())?;
        w.write_all(&beings.energy[i].to_le_bytes())?;
        w.write_all(&beings.discoveries[i].to_le_bytes())?;
        let b = &beings.brains[i];
        w.write_all(&(b.nodes.len() as u16).to_le_bytes())?;
        for n in &b.nodes {
            w.write_all(&[match n.kind {
                NodeKind::Input => 0,
                NodeKind::Hidden => 1,
                NodeKind::Output => 2,
            }])?;
            w.write_all(&n.layer.to_le_bytes())?;
            w.write_all(&n.bias.to_le_bytes())?;
        }
        w.write_all(&(b.connections.len() as u16).to_le_bytes())?;
        for c in &b.connections {
            w.write_all(&c.from.to_le_bytes())?;
            w.write_all(&c.to.to_le_bytes())?;
            w.write_all(&c.weight.to_le_bytes())?;
            w.write_all(&[if c.enabled { 1 } else { 0 }])?;
        }
        w.write_all(&b.plasticity.to_le_bytes())?;
        w.write_all(&b.trace_decay.to_le_bytes())?;
        let p = &beings.social_policies[i];
        for row in &p.weights {
            for v in row {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.write_all(&p.learning_rate.to_le_bytes())?;
        for word in &beings.social_words[i] {
            w.write_all(&word.to_le_bytes())?;
        }
        w.write_all(&beings.social_conf[i])?;
    }
    w.flush()
}

pub fn load(path: &Path, beings: &mut BeingsWorld) -> std::io::Result<usize> {
    let f = File::open(path)?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "unknown learning checkpoint",
        ));
    }
    let mut version = [0u8; 2];
    r.read_exact(&mut version)?;
    if u16::from_le_bytes(version) != VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "checkpoint version mismatch",
        ));
    }
    let mut count = [0u8; 4];
    r.read_exact(&mut count)?;
    let count = u32::from_le_bytes(count) as usize;
    let mut recs = Vec::with_capacity(count);
    for _ in 0..count {
        recs.push(read_rec(&mut r)?);
    }
    let mut applied = 0;
    for rec in recs {
        if let Some(i) = beings.ids.iter().position(|&id| id == rec.id) {
            beings.age_days[i] = rec.age;
            beings.energy[i] = rec.energy;
            beings.discoveries[i] = rec.discoveries;
            beings.brains[i] = rec.brain;
            beings.social_policies[i] = rec.policy;
            beings.social_words[i] = rec.words;
            beings.social_conf[i] = rec.conf;
            applied += 1;
        }
    }
    Ok(applied)
}

fn read_rec<R: Read>(r: &mut R) -> std::io::Result<Rec> {
    let mut buf8 = [0u8; 8];
    let mut buf4 = [0u8; 4];
    let mut buf2 = [0u8; 2];
    let mut buf1 = [0u8; 1];
    r.read_exact(&mut buf8)?;
    let id = u64::from_le_bytes(buf8);
    r.read_exact(&mut buf4)?;
    let age = f32::from_le_bytes(buf4);
    r.read_exact(&mut buf4)?;
    let energy = f32::from_le_bytes(buf4);
    r.read_exact(&mut buf2)?;
    let discoveries = u16::from_le_bytes(buf2);
    r.read_exact(&mut buf2)?;
    let node_count = u16::from_le_bytes(buf2) as usize;
    let mut nodes = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        r.read_exact(&mut buf1)?;
        let kind = match buf1[0] {
            0 => NodeKind::Input,
            1 => NodeKind::Hidden,
            _ => NodeKind::Output,
        };
        r.read_exact(&mut buf4)?;
        let layer = f32::from_le_bytes(buf4);
        r.read_exact(&mut buf4)?;
        let bias = f32::from_le_bytes(buf4);
        nodes.push(NodeGene { kind, layer, bias });
    }
    r.read_exact(&mut buf2)?;
    let conn_count = u16::from_le_bytes(buf2) as usize;
    let mut connections = Vec::with_capacity(conn_count);
    for _ in 0..conn_count {
        r.read_exact(&mut buf2)?;
        let from = u16::from_le_bytes(buf2);
        r.read_exact(&mut buf2)?;
        let to = u16::from_le_bytes(buf2);
        r.read_exact(&mut buf4)?;
        let weight = f32::from_le_bytes(buf4);
        r.read_exact(&mut buf1)?;
        connections.push(ConnectionGene {
            from,
            to,
            weight,
            enabled: buf1[0] != 0,
        });
    }
    r.read_exact(&mut buf4)?;
    let plasticity = f32::from_le_bytes(buf4);
    r.read_exact(&mut buf4)?;
    let trace_decay = f32::from_le_bytes(buf4);
    let mut rng = StdRng::seed_from_u64(id);
    let mut brain = NeuralBrain::new_minimal(&mut rng);
    brain.nodes = nodes;
    brain.connections = connections;
    brain.plasticity = plasticity;
    brain.trace_decay = trace_decay;
    brain.rebuild_eval_order();

    let mut weights =
        [[0.0f32; crate::sim::social::NUM_ACTS]; crate::sim::social::NUM_POLICY_FEATURES];
    for row in &mut weights {
        for v in row {
            r.read_exact(&mut buf4)?;
            *v = f32::from_le_bytes(buf4);
        }
    }
    r.read_exact(&mut buf4)?;
    let lr = f32::from_le_bytes(buf4);
    let mut words = [0u16; crate::sim::social::NUM_TERMS];
    for word in &mut words {
        r.read_exact(&mut buf2)?;
        *word = u16::from_le_bytes(buf2);
    }
    let mut conf = [0u8; crate::sim::social::NUM_TERMS];
    r.read_exact(&mut conf)?;
    Ok(Rec {
        id,
        age,
        energy,
        discoveries,
        brain,
        policy: SocialPolicy {
            weights,
            learning_rate: lr,
        },
        words,
        conf,
    })
}
