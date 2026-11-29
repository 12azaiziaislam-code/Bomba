//! Versioned learning checkpoint. It survives rebuilds because it lives next
//! to the executable and only stores learned state, not the static planet.

use crate::sim::beings::BeingsWorld;
use crate::sim::brain::{ConnectionGene, NeuralBrain, NodeGene, NodeKind};
use crate::sim::rnn_brain::RnnExport;
use crate::sim::proto_language::{
    ContextVec, LexEntry, ProtoLexicon, SoundSeq, CONTEXT_DIM, MAX_ENTRIES, MAX_SEQ, PHONEMES,
};
use crate::sim::social::SocialPolicy;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"GENLRN02";
/// v3 adds invented proto-language lexicons and the last spoken sound.
/// v2 checkpoints remain readable; their beings start with empty lexicons.
const VERSION: u16 = 4;
const MIN_VERSION: u16 = 2;
/// v4 adds the optional deep recurrent brain state.
const RECURRENT_VERSION: u16 = 4;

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
    proto: ProtoLexicon,
    last_sound: Option<SoundSeq>,
    last_sound_context: Option<ContextVec>,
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
        w.write_all(&[if b.is_recurrent() { 1 } else { 0 }])?;
        if let Some(state) = b.export_recurrent() {
            w.write_all(&(state.genes.len() as u32).to_le_bytes())?;
            for gene in &state.genes {
                w.write_all(&gene.to_le_bytes())?;
            }
            for weight in &state.weights {
                w.write_all(&weight.to_le_bytes())?;
            }
            for neuron in &state.neurons {
                w.write_all(&neuron.to_le_bytes())?;
            }
            w.write_all(&state.plasticity.to_le_bytes())?;
            w.write_all(&state.hidden_decay.to_le_bytes())?;
            w.write_all(&state.trace_decay.to_le_bytes())?;
            w.write_all(&state.lifetime_updates.to_le_bytes())?;
            w.write_all(&state.rng_state.to_le_bytes())?;
        }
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
        write_proto_lexicon(&mut w, &beings.proto_lexicons[i])?;
        write_opt_sound(&mut w, beings.last_sound[i])?;
        write_opt_context(&mut w, beings.last_sound_context[i])?;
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
    let version = u16::from_le_bytes(version);
    if !(MIN_VERSION..=VERSION).contains(&version) {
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
        recs.push(read_rec(&mut r, version)?);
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
            beings.proto_lexicons[i] = rec.proto;
            beings.last_sound[i] = rec.last_sound;
            beings.last_sound_context[i] = rec.last_sound_context;
            applied += 1;
        }
    }
    Ok(applied)
}

fn read_rec<R: Read>(r: &mut R, version: u16) -> std::io::Result<Rec> {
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

    let recurrent = if version >= RECURRENT_VERSION {
        r.read_exact(&mut buf1)?;
        match buf1[0] {
            0 => None,
            1 => {
                r.read_exact(&mut buf4)?;
                let gene_n = u32::from_le_bytes(buf4) as usize;
                if gene_n != crate::sim::rnn_brain::GENOME_LEN {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "recurrent genome size mismatch",
                    ));
                }
                let mut genes = Vec::with_capacity(gene_n);
                for _ in 0..gene_n {
                    r.read_exact(&mut buf4)?;
                    genes.push(u32::from_le_bytes(buf4));
                }
                let mut weights = Vec::with_capacity(crate::sim::rnn_brain::GENOME_LEN);
                for _ in 0..crate::sim::rnn_brain::GENOME_LEN {
                    r.read_exact(&mut buf4)?;
                    weights.push(f32::from_le_bytes(buf4));
                }
                let mut neurons = Vec::with_capacity(crate::sim::rnn_brain::NEURONS);
                for _ in 0..crate::sim::rnn_brain::NEURONS {
                    r.read_exact(&mut buf4)?;
                    neurons.push(f32::from_le_bytes(buf4));
                }
                r.read_exact(&mut buf4)?;
                let plasticity = f32::from_le_bytes(buf4);
                r.read_exact(&mut buf4)?;
                let hidden_decay = f32::from_le_bytes(buf4);
                r.read_exact(&mut buf4)?;
                let trace_decay = f32::from_le_bytes(buf4);
                r.read_exact(&mut buf4)?;
                let lifetime_updates = u32::from_le_bytes(buf4);
                r.read_exact(&mut buf8)?;
                let rng_state = u64::from_le_bytes(buf8);
                Some(RnnExport {
                    genes,
                    weights,
                    neurons,
                    plasticity,
                    hidden_decay,
                    trace_decay,
                    lifetime_updates,
                    rng_state,
                })
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid brain architecture tag",
                ))
            }
        }
    } else {
        None
    };

    let mut rng = StdRng::seed_from_u64(id);
    let mut brain = if let Some(export) = recurrent {
        NeuralBrain::from_recurrent_export(export).map_err(|reason| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, reason)
        })?
    } else {
        let mut brain = NeuralBrain::new_minimal(&mut rng);
        brain.nodes = nodes;
        brain.connections = connections;
        brain.plasticity = plasticity;
        brain.trace_decay = trace_decay;
        brain.rebuild_eval_order();
        brain
    };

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
    let (proto, last_sound, last_sound_context) = if version >= 3 {
        (
            read_proto_lexicon(r)?,
            read_opt_sound(r)?,
            read_opt_context(r)?,
        )
    } else {
        (ProtoLexicon::new(), None, None)
    };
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
        proto,
        last_sound,
        last_sound_context,
    })
}

fn write_sound<W: Write>(w: &mut W, s: SoundSeq) -> std::io::Result<()> {
    w.write_all(&[s.len])?;
    w.write_all(&s.phones[..s.len as usize])
}

fn read_sound<R: Read>(r: &mut R) -> std::io::Result<SoundSeq> {
    let mut len = [0u8; 1];
    r.read_exact(&mut len)?;
    let len = len[0];
    if len == 0 || len as usize > MAX_SEQ {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid sound length in checkpoint",
        ));
    }
    let mut phones = [0u8; MAX_SEQ];
    let mut buf = [0u8; 1];
    for p in phones.iter_mut().take(len as usize) {
        r.read_exact(&mut buf)?;
        if buf[0] as usize >= PHONEMES.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid phoneme in checkpoint",
            ));
        }
        *p = buf[0];
    }
    SoundSeq::from_parts(len, phones).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid sound in checkpoint",
        )
    })
}

fn write_opt_sound<W: Write>(w: &mut W, s: Option<SoundSeq>) -> std::io::Result<()> {
    match s {
        Some(sound) => {
            w.write_all(&[1])?;
            write_sound(w, sound)
        }
        None => w.write_all(&[0]),
    }
}

fn read_opt_sound<R: Read>(r: &mut R) -> std::io::Result<Option<SoundSeq>> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag)?;
    match tag[0] {
        0 => Ok(None),
        1 => Ok(Some(read_sound(r)?)),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid sound option in checkpoint",
        )),
    }
}

fn write_context<W: Write>(w: &mut W, c: ContextVec) -> std::io::Result<()> {
    for v in c.v {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_context<R: Read>(r: &mut R) -> std::io::Result<ContextVec> {
    let mut v = [0i16; CONTEXT_DIM];
    let mut buf = [0u8; 2];
    for x in &mut v {
        r.read_exact(&mut buf)?;
        *x = i16::from_le_bytes(buf);
    }
    Ok(ContextVec::new(v))
}

fn write_opt_context<W: Write>(w: &mut W, c: Option<ContextVec>) -> std::io::Result<()> {
    match c {
        Some(ctx) => {
            w.write_all(&[1])?;
            write_context(w, ctx)
        }
        None => w.write_all(&[0]),
    }
}

fn read_opt_context<R: Read>(r: &mut R) -> std::io::Result<Option<ContextVec>> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag)?;
    match tag[0] {
        0 => Ok(None),
        1 => Ok(Some(read_context(r)?)),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid context option in checkpoint",
        )),
    }
}

fn write_proto_lexicon<W: Write>(w: &mut W, lex: &ProtoLexicon) -> std::io::Result<()> {
    let n = lex.entries.len().min(MAX_ENTRIES);
    w.write_all(&(n as u32).to_le_bytes())?;
    for entry in lex.entries.iter().take(n) {
        write_sound(w, entry.sound)?;
        write_context(w, entry.context)?;
        w.write_all(&entry.strength.clamp(0.0, 1.0).to_le_bytes())?;
        w.write_all(&entry.uses.to_le_bytes())?;
    }
    w.write_all(&lex.invented.to_le_bytes())?;
    w.write_all(&lex.learned.to_le_bytes())
}

fn read_proto_lexicon<R: Read>(r: &mut R) -> std::io::Result<ProtoLexicon> {
    let mut buf4 = [0u8; 4];
    r.read_exact(&mut buf4)?;
    let n = u32::from_le_bytes(buf4) as usize;
    if n > MAX_ENTRIES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "lexicon exceeds checkpoint bound",
        ));
    }
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let sound = read_sound(r)?;
        let context = read_context(r)?;
        r.read_exact(&mut buf4)?;
        let strength = f32::from_le_bytes(buf4).clamp(0.0, 1.0);
        r.read_exact(&mut buf4)?;
        let uses = u32::from_le_bytes(buf4);
        entries.push(LexEntry {
            sound,
            context,
            strength,
            uses,
            confidence: strength * 0.5,
        });
    }
    let mut buf8 = [0u8; 8];
    r.read_exact(&mut buf8)?;
    let invented = u64::from_le_bytes(buf8);
    r.read_exact(&mut buf8)?;
    let learned = u64::from_le_bytes(buf8);
    Ok(ProtoLexicon {
        entries,
        invented,
        learned,
    })
}
