#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use tinyasr::{DEFAULT_BEAM, Event, Models, Options, SAMPLE_RATE, Session, Transcription, Word};

const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    File,
    Stream,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::File => "file",
            Mode::Stream => "stream",
        }
    }
}

struct CliArgs {
    model: PathBuf,
    audio: PathBuf,
    vad: Option<PathBuf>,
    lang: Option<String>,
    mode: Mode,
    threads: usize,
    repeat: usize,
    beam: usize,
    chunk_ms: u32,
    low_cpu: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SampleFmt {
    Pcm16,
    Float32,
}

impl SampleFmt {
    fn as_str(self) -> &'static str {
        match self {
            SampleFmt::Pcm16 => "PCM16",
            SampleFmt::Float32 => "FLOAT32",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct WavFmt {
    sample_fmt: SampleFmt,
    channels: u16,
    sample_rate: u32,
    block_align: usize,
}

struct WavAudio {
    samples: Vec<f32>,
    src_fmt: SampleFmt,
    src_channels: u16,
    src_sample_rate: u32,
    resampled: bool,
    truncated_tail_bytes: usize,
}

struct RunMetrics {
    wall_ms: f64,
    first_partial_ms: Option<f64>,
    first_commit_ms: Option<f64>,
    chunk_count: usize,
    push_avg_ms: f64,
    push_max_ms: f64,
    finish_ms: f64,
    words: Vec<Word>,
    text: String,
}

fn usage(program: &str) -> String {
    format!(
        "Usage: {program} <model.tzf> <audio.wav> [OPTIONS]\n\
         \n\
         Options:\n\
           --mode <file|stream>  Recognition mode (default: file)\n\
           --threads <N>         Worker threads, >= 1 (default: 1)\n\
           --repeat <N>          Number of transcription runs, >= 1 (default: 1)\n\
           --vad <path.onnx>     Path to silero_vad.onnx (auto-detected if omitted)\n\
           --lang <code>         Language code (default: \"id\" if present, else first model lang)\n\
           --beam <N>            Full-context beam width, >= 1 (default: {DEFAULT_BEAM})\n\
           --chunk-ms <N>        Stream push chunk size in ms, >= 1 (default: 100)\n\
           --low-cpu             Enable Options::low_cpu in stream mode\n\
           -h, --help            Show this help message"
    )
}

fn parse_positive_usize(flag: &str, val: &str) -> Result<usize, String> {
    let n = val
        .parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {val}"))?;
    if n == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(n)
}

fn parse_positive_u32(flag: &str, val: &str) -> Result<u32, String> {
    let n = val
        .parse::<u32>()
        .map_err(|_| format!("invalid integer for {flag}: {val}"))?;
    if n == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(n)
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut it = env::args();
    let program = it.next().unwrap_or_else(|| "tinyasr-cli".to_string());

    let mut positional = Vec::new();
    let mut mode = Mode::File;
    let mut threads = 1usize;
    let mut repeat = 1usize;
    let mut vad = None;
    let mut lang = None;
    let mut beam = DEFAULT_BEAM;
    let mut chunk_ms = 100u32;
    let mut low_cpu = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage(&program));
                return Ok(None);
            }
            "--mode" => {
                let v = it.next().ok_or("missing value for --mode")?;
                mode = match v.as_str() {
                    "file" => Mode::File,
                    "stream" => Mode::Stream,
                    _ => return Err(format!("invalid --mode value: {v} (expected file or stream)")),
                };
            }
            "--threads" => {
                let v = it.next().ok_or("missing value for --threads")?;
                threads = parse_positive_usize("--threads", &v)?;
            }
            "--repeat" => {
                let v = it.next().ok_or("missing value for --repeat")?;
                repeat = parse_positive_usize("--repeat", &v)?;
            }
            "--vad" => {
                let v = it.next().ok_or("missing value for --vad")?;
                vad = Some(PathBuf::from(v));
            }
            "--lang" => {
                let v = it.next().ok_or("missing value for --lang")?;
                lang = Some(v);
            }
            "--beam" => {
                let v = it.next().ok_or("missing value for --beam")?;
                beam = parse_positive_usize("--beam", &v)?;
            }
            "--chunk-ms" => {
                let v = it.next().ok_or("missing value for --chunk-ms")?;
                chunk_ms = parse_positive_u32("--chunk-ms", &v)?;
            }
            "--low-cpu" => low_cpu = true,
            s if s.starts_with('-') => {
                return Err(format!("unknown option: {s}\n\n{}", usage(&program)));
            }
            _ => positional.push(arg),
        }
    }

    if positional.len() != 2 {
        return Err(format!(
            "expected <model.tzf> and <audio.wav>, got {} positional arg(s)\n\n{}",
            positional.len(),
            usage(&program)
        ));
    }

    let mut pos = positional.into_iter();
    Ok(Some(CliArgs {
        model: PathBuf::from(pos.next().unwrap()),
        audio: PathBuf::from(pos.next().unwrap()),
        vad,
        lang,
        mode,
        threads,
        repeat,
        beam,
        chunk_ms,
        low_cpu,
    }))
}

fn find_vad_path(model_path: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("VAD file not found: {}", p.display()));
    }

    let mut candidates = Vec::new();
    if let Some(dir) = model_path.parent() {
        let base = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        candidates.push(base.join("silero_vad.onnx"));
        if let Some(parent) = base.parent() {
            if !parent.as_os_str().is_empty() {
                candidates.push(parent.join("silero_vad.onnx"));
                candidates.push(parent.join("models").join("silero_vad.onnx"));
            }
        }
    }
    candidates.push(PathBuf::from("test_data/silero_vad.onnx"));
    candidates.push(PathBuf::from("models/silero_vad.onnx"));
    candidates.push(PathBuf::from("silero_vad.onnx"));

    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }

    let checked = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "silero_vad.onnx not found (pass --vad <path.onnx>); checked: {checked}"
    ))
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let end = off
        .checked_add(2)
        .ok_or("WAV header offset overflow reading u16")?;
    let s = bytes
        .get(off..end)
        .ok_or("WAV header truncated reading u16")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let end = off
        .checked_add(4)
        .ok_or("WAV header offset overflow reading u32")?;
    let s = bytes
        .get(off..end)
        .ok_or("WAV header truncated reading u32")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_fmt_chunk(payload: &[u8]) -> Result<WavFmt, String> {
    if payload.len() < 16 {
        return Err(format!(
            "WAV fmt chunk too short: {} bytes (need >= 16)",
            payload.len()
        ));
    }
    let audio_format = read_u16_le(payload, 0)?;
    let channels = read_u16_le(payload, 2)?;
    let sample_rate = read_u32_le(payload, 4)?;
    let block_align = read_u16_le(payload, 12)? as usize;
    let bits_per_sample = read_u16_le(payload, 14)?;

    let sample_fmt = match audio_format {
        1 => {
            if bits_per_sample != 16 {
                return Err(format!(
                    "unsupported PCM bit depth: {bits_per_sample} (supported: 16)"
                ));
            }
            SampleFmt::Pcm16
        }
        3 => {
            if bits_per_sample != 32 {
                return Err(format!(
                    "unsupported IEEE float bit depth: {bits_per_sample} (supported: 32)"
                ));
            }
            SampleFmt::Float32
        }
        0xFFFE => {
            let subfmt = payload
                .get(24..40)
                .ok_or("WAV extensible fmt chunk too short (need >= 40 bytes)")?;
            if subfmt == KSDATAFORMAT_SUBTYPE_PCM && bits_per_sample == 16 {
                SampleFmt::Pcm16
            } else if subfmt == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits_per_sample == 32 {
                SampleFmt::Float32
            } else {
                return Err(format!(
                    "unsupported WAV extensible format (bits={bits_per_sample})"
                ));
            }
        }
        other => {
            return Err(format!(
                "unsupported WAV format tag: {other} (supported: 1 PCM16, 3 IEEE float32)"
            ));
        }
    };

    if channels != 1 && channels != 2 {
        return Err(format!(
            "unsupported channel count: {channels} (supported: 1 mono or 2 stereo)"
        ));
    }
    if sample_rate == 0 {
        return Err("invalid WAV sample rate: 0".to_string());
    }
    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let expected_align = (channels as usize)
        .checked_mul(bytes_per_sample)
        .ok_or("WAV block align overflow")?;
    if block_align != expected_align || block_align == 0 {
        return Err(format!(
            "invalid WAV block_align: {block_align} (expected {expected_align})"
        ));
    }

    Ok(WavFmt {
        sample_fmt,
        channels,
        sample_rate,
        block_align,
    })
}

fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || samples.is_empty() {
        return samples.to_vec();
    }
    if samples.len() == 1 {
        let out_len = ((dst_rate as f64 / src_rate as f64).round() as usize).max(1);
        return vec![samples[0]; out_len];
    }
    let out_len = (((samples.len() as u128) * (dst_rate as u128)) / (src_rate as u128)).max(1)
        as usize;
    let ratio = src_rate as f64 / dst_rate as f64;
    let last = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos as usize;
        if idx >= last {
            out.push(samples[last]);
        } else {
            let frac = (pos - idx as f64) as f32;
            out.push(samples[idx] + (samples[idx + 1] - samples[idx]) * frac);
        }
    }
    out
}

fn parse_wav(bytes: &[u8]) -> Result<WavAudio, String> {
    if bytes.len() < 12 {
        return Err("WAV file too short (< 12 bytes)".to_string());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_string());
    }

    let mut off = 12usize;
    let mut fmt: Option<WavFmt> = None;
    let mut data: Option<&[u8]> = None;

    while off < bytes.len() {
        let header_end = off
            .checked_add(8)
            .ok_or("WAV chunk header offset overflow")?;
        if header_end > bytes.len() {
            if fmt.is_some() && data.is_some() {
                break;
            }
            return Err("WAV chunk header truncated".to_string());
        }
        let id = &bytes[off..off + 4];
        let size = read_u32_le(bytes, off + 4)? as usize;
        let payload_end = header_end
            .checked_add(size)
            .ok_or("WAV chunk size overflow")?;
        let payload = bytes
            .get(header_end..payload_end)
            .ok_or("WAV chunk extends past end of file")?;

        if id == b"fmt " {
            fmt = Some(parse_fmt_chunk(payload)?);
        } else if id == b"data" {
            data = Some(payload);
        }

        let padded = size.checked_add(size & 1).ok_or("WAV chunk padding overflow")?;
        off = header_end
            .checked_add(padded)
            .ok_or("WAV next chunk offset overflow")?;
        if fmt.is_some() && data.is_some() && off >= bytes.len() {
            break;
        }
    }

    let fmt = fmt.ok_or("WAV file missing fmt chunk")?;
    let data = data.ok_or("WAV file missing data chunk")?;

    let truncated_tail_bytes = data.len() % fmt.block_align;
    let aligned = &data[..data.len() - truncated_tail_bytes];
    let frame_count = aligned.len() / fmt.block_align;
    let mut mono = Vec::with_capacity(frame_count);

    match (fmt.sample_fmt, fmt.channels) {
        (SampleFmt::Pcm16, 1) => {
            for frame in aligned.chunks_exact(2) {
                mono.push(i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0);
            }
        }
        (SampleFmt::Pcm16, 2) => {
            for frame in aligned.chunks_exact(4) {
                let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
                let r = i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0;
                mono.push(0.5 * (l + r));
            }
        }
        (SampleFmt::Float32, 1) => {
            for frame in aligned.chunks_exact(4) {
                let s = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                mono.push(if s.is_finite() { s } else { 0.0 });
            }
        }
        (SampleFmt::Float32, 2) => {
            for frame in aligned.chunks_exact(8) {
                let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
                let l = if l.is_finite() { l } else { 0.0 };
                let r = if r.is_finite() { r } else { 0.0 };
                mono.push(0.5 * (l + r));
            }
        }
        _ => unreachable!("validated by parse_fmt_chunk"),
    }

    let resampled = fmt.sample_rate != SAMPLE_RATE;
    let samples = if resampled {
        resample_linear(&mono, fmt.sample_rate, SAMPLE_RATE)
    } else {
        mono
    };

    Ok(WavAudio {
        samples,
        src_fmt: fmt.sample_fmt,
        src_channels: fmt.channels,
        src_sample_rate: fmt.sample_rate,
        resampled,
        truncated_tail_bytes,
    })
}

fn format_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn env_or_unset(name: &str) -> String {
    match env::var(name) {
        Ok(v) if !v.is_empty() => v,
        Ok(_) => "(empty)".to_string(),
        Err(_) => "(unset)".to_string(),
    }
}

fn print_backend_diagnostics(out: &mut impl Write) -> io::Result<()> {
    let arch = env::consts::ARCH;
    let os = env::consts::OS;
    writeln!(out, "platform: {os}/{arch}")?;
    writeln!(
        out,
        "backend_note: tinyasr::kernels is private; effective path is inferred from CPU features and env overrides"
    )?;
    writeln!(
        out,
        "env: TINYASR_INT8={} TINYASR_X86={} TINYASR_INT_X86={} TINYASR_KERNEL={}",
        env_or_unset("TINYASR_INT8"),
        env_or_unset("TINYASR_X86"),
        env_or_unset("TINYASR_INT_X86"),
        env_or_unset("TINYASR_KERNEL"),
    )?;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mut feats = Vec::new();
        if std::arch::is_x86_feature_detected!("sse2") {
            feats.push("sse2");
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            feats.push("ssse3");
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            feats.push("sse4.1");
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            feats.push("sse4.2");
        }
        if std::arch::is_x86_feature_detected!("avx") {
            feats.push("avx");
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma");
        }
        if std::arch::is_x86_feature_detected!("avxvnni") {
            feats.push("avxvnni");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f");
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            feats.push("avx512vnni");
        }
        writeln!(out, "cpu_x86_features: {}", feats.join(", "))?;
    }

    writeln!(
        out,
        "stdout_utf8: ok (native Rust UTF-8 output; sample punctuation: \".,?!—…\")"
    )?;
    Ok(())
}

fn select_lang(models: &Models, requested: Option<&str>) -> Result<String, String> {
    if let Some(code) = requested {
        return Ok(code.to_string());
    }
    let langs = models.langs();
    if langs.is_empty() {
        return Err("model exposes no languages".to_string());
    }
    if let Some(&id) = langs.iter().find(|c| c.eq_ignore_ascii_case("id")) {
        return Ok(id.to_string());
    }
    Ok(langs[0].to_string())
}

fn run_file_mode(models: &Models, lang: &str, beam: usize, samples: &[f32]) -> Result<RunMetrics, String> {
    let t0 = Instant::now();
    let mut tx = Transcription::new(models, lang, beam)?;
    tx.push(samples);
    tx.finish();
    let mut words = Vec::new();
    for piece in tx {
        words.extend(piece);
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let text = format_words(&words);
    Ok(RunMetrics {
        wall_ms,
        first_partial_ms: None,
        first_commit_ms: None,
        chunk_count: 1,
        push_avg_ms: 0.0,
        push_max_ms: 0.0,
        finish_ms: 0.0,
        words,
        text,
    })
}

fn run_stream_mode(
    models: &Models,
    lang: &str,
    beam: usize,
    low_cpu: bool,
    chunk_ms: u32,
    samples: &[f32],
) -> Result<RunMetrics, String> {
    let chunk_samples = ((chunk_ms as u64 * SAMPLE_RATE as u64) / 1000).max(1) as usize;
    let t0 = Instant::now();
    let opt = Options {
        clock: Some(Box::new(move || t0.elapsed().as_secs_f64())),
        decode_rtf: 0.1,
        beam,
        low_cpu,
    };
    let mut session = Session::new(models, lang, opt)?;
    let mut committed: Vec<Word> = Vec::new();
    let mut first_partial_ms: Option<f64> = None;
    let mut first_commit_ms: Option<f64> = None;
    let mut chunk_count = 0usize;
    let mut push_total_ms = 0.0f64;
    let mut push_max_ms = 0.0f64;

    let mut apply_events = |events: Vec<Event>, now_ms: f64| {
        for ev in events {
            match ev {
                Event::Commit(ws) => {
                    if !ws.is_empty() {
                        if first_partial_ms.is_none() {
                            first_partial_ms = Some(now_ms);
                        }
                        if first_commit_ms.is_none() {
                            first_commit_ms = Some(now_ms);
                        }
                        committed.extend(ws);
                    }
                }
                Event::Replace(ws) => {
                    committed = ws;
                }
                Event::Partial { open, tail } => {
                    if (!open.is_empty() || !tail.is_empty()) && first_partial_ms.is_none() {
                        first_partial_ms = Some(now_ms);
                    }
                }
                Event::Eou { .. } => {}
            }
        }
    };

    for chunk in samples.chunks(chunk_samples) {
        let tc = Instant::now();
        let events = session.push(chunk);
        let dt = tc.elapsed().as_secs_f64() * 1000.0;
        let now_ms = t0.elapsed().as_secs_f64() * 1000.0;
        chunk_count += 1;
        push_total_ms += dt;
        if dt > push_max_ms {
            push_max_ms = dt;
        }
        apply_events(events, now_ms);
    }

    let tf = Instant::now();
    let events = session.finish();
    let finish_ms = tf.elapsed().as_secs_f64() * 1000.0;
    let end_ms = t0.elapsed().as_secs_f64() * 1000.0;
    apply_events(events, end_ms);

    let push_avg_ms = if chunk_count > 0 {
        push_total_ms / chunk_count as f64
    } else {
        0.0
    };
    let text = format_words(&committed);
    Ok(RunMetrics {
        wall_ms: end_ms,
        first_partial_ms,
        first_commit_ms,
        chunk_count,
        push_avg_ms,
        push_max_ms,
        finish_ms,
        words: committed,
        text,
    })
}

fn fmt_rtf_and_speed(wall_ms: f64, audio_s: f64) -> (String, String) {
    if audio_s <= 0.0 || wall_ms <= 0.0 {
        return ("n/a".to_string(), "n/a".to_string());
    }
    let wall_s = wall_ms / 1000.0;
    let rtf = wall_s / audio_s;
    let speed = audio_s / wall_s;
    (format!("{rtf:.4}"), format!("{speed:.2}x realtime"))
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    let vad_path = find_vad_path(&args.model, args.vad.as_deref())?;

    let mut out = io::stdout().lock();
    print_backend_diagnostics(&mut out).map_err(|e| format!("stdout error: {e}"))?;

    let wav_bytes = fs::read(&args.audio)
        .map_err(|e| format!("failed to read audio {}: {e}", args.audio.display()))?;
    let wav = parse_wav(&wav_bytes)?;
    let audio_s = wav.samples.len() as f64 / SAMPLE_RATE as f64;

    if wav.truncated_tail_bytes > 0 {
        writeln!(
            out,
            "wav_warning: ignored {} trailing unaligned byte(s) in data chunk",
            wav.truncated_tail_bytes
        )
        .map_err(|e| format!("stdout error: {e}"))?;
    }

    let t_load = Instant::now();
    let mut models =
        Models::load_file(&args.model, &vad_path).map_err(|e| format!("model load failed: {e}"))?;
    models.set_threads(args.threads);
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let langs = models.langs();
    let lang = select_lang(&models, args.lang.as_deref())?;

    writeln!(out, "model: {}", args.model.display()).map_err(|e| format!("stdout error: {e}"))?;
    writeln!(out, "vad: {}", vad_path.display()).map_err(|e| format!("stdout error: {e}"))?;
    writeln!(out, "model_langs: [{}]", langs.join(", "))
        .map_err(|e| format!("stdout error: {e}"))?;
    writeln!(
        out,
        "selected_lang: {lang} (model_chunk_ms={}, threads={}, beam={}, mode={}, repeat={})",
        models.chunk_ms(),
        args.threads,
        args.beam,
        args.mode.as_str(),
        args.repeat
    )
    .map_err(|e| format!("stdout error: {e}"))?;
    writeln!(out, "model_load_ms: {load_ms:.2}").map_err(|e| format!("stdout error: {e}"))?;
    writeln!(
        out,
        "audio: {} ({}, {} ch, {} Hz{} -> {} samples @ {} Hz, {:.3} s)",
        args.audio.display(),
        wav.src_fmt.as_str(),
        wav.src_channels,
        wav.src_sample_rate,
        if wav.resampled { ", resampled" } else { "" },
        wav.samples.len(),
        SAMPLE_RATE,
        audio_s
    )
    .map_err(|e| format!("stdout error: {e}"))?;
    if args.mode == Mode::Stream {
        writeln!(
            out,
            "stream_config: chunk_ms={} ({} samples, unpaced), low_cpu={}",
            args.chunk_ms,
            ((args.chunk_ms as u64 * SAMPLE_RATE as u64) / 1000).max(1),
            args.low_cpu
        )
        .map_err(|e| format!("stdout error: {e}"))?;
    }

    let mut wall_times = Vec::with_capacity(args.repeat);
    let mut last_metrics: Option<RunMetrics> = None;

    for i in 1..=args.repeat {
        let m = match args.mode {
            Mode::File => run_file_mode(&models, &lang, args.beam, &wav.samples)?,
            Mode::Stream => run_stream_mode(
                &models,
                &lang,
                args.beam,
                args.low_cpu,
                args.chunk_ms,
                &wav.samples,
            )?,
        };
        let (rtf, speed) = fmt_rtf_and_speed(m.wall_ms, audio_s);
        if args.mode == Mode::Stream {
            let fp = m
                .first_partial_ms
                .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2} ms"));
            let fc = m
                .first_commit_ms
                .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2} ms"));
            writeln!(
                out,
                "run {i}/{}: wall_ms={:.2} rtf={rtf} speed={speed} words={} chunks={} push_avg_ms={:.2} push_max_ms={:.2} finish_ms={:.2} first_partial={fp} first_commit={fc}",
                args.repeat,
                m.wall_ms,
                m.words.len(),
                m.chunk_count,
                m.push_avg_ms,
                m.push_max_ms,
                m.finish_ms,
            )
            .map_err(|e| format!("stdout error: {e}"))?;
        } else {
            writeln!(
                out,
                "run {i}/{}: wall_ms={:.2} rtf={rtf} speed={speed} words={}",
                args.repeat,
                m.wall_ms,
                m.words.len()
            )
            .map_err(|e| format!("stdout error: {e}"))?;
        }
        wall_times.push(m.wall_ms);
        last_metrics = Some(m);
    }

    if args.repeat > 1 {
        let best_ms = wall_times
            .iter()
            .copied()
            .min_by(|a, b| a.total_cmp(b))
            .unwrap_or(0.0);
        let med_ms = median(wall_times);
        let (best_rtf, best_speed) = fmt_rtf_and_speed(best_ms, audio_s);
        let (med_rtf, med_speed) = fmt_rtf_and_speed(med_ms, audio_s);
        writeln!(
            out,
            "summary_best: wall_ms={best_ms:.2} rtf={best_rtf} speed={best_speed}"
        )
        .map_err(|e| format!("stdout error: {e}"))?;
        writeln!(
            out,
            "summary_median: wall_ms={med_ms:.2} rtf={med_rtf} speed={med_speed}"
        )
        .map_err(|e| format!("stdout error: {e}"))?;
    }

    if let Some(m) = last_metrics {
        let non_ascii = !m.text.is_ascii();
        writeln!(out, "transcript_utf8_non_ascii: {non_ascii}")
            .map_err(|e| format!("stdout error: {e}"))?;
        writeln!(out, "transcript: {}", m.text).map_err(|e| format!("stdout error: {e}"))?;
    }

    out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(format: u16, channels: u16, sample_rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let byte_rate = sample_rate * block_align as u32;
        let pad = data.len() & 1;
        let riff_size = 4 + (8 + 16) + (8 + data.len() + pad);
        let mut out = Vec::with_capacity(8 + riff_size);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        if pad == 1 {
            out.push(0);
        }
        out
    }

    #[test]
    fn parses_pcm16_mono_and_stereo() {
        let mut data = Vec::new();
        for s in [0i16, 16384, -32768] {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let wav = parse_wav(&make_wav(1, 1, 16000, 16, &data)).unwrap();
        assert_eq!(wav.src_fmt, SampleFmt::Pcm16);
        assert!(!wav.resampled);
        assert_eq!(wav.samples.len(), 3);
        assert!((wav.samples[1] - 0.5).abs() < 1e-6);
        assert!((wav.samples[2] + 1.0).abs() < 1e-6);

        let mut stereo = Vec::new();
        stereo.extend_from_slice(&16384i16.to_le_bytes());
        stereo.extend_from_slice(&(-16384i16).to_le_bytes());
        let wav_st = parse_wav(&make_wav(1, 2, 16000, 16, &stereo)).unwrap();
        assert_eq!(wav_st.src_channels, 2);
        assert_eq!(wav_st.samples.len(), 1);
        assert!(wav_st.samples[0].abs() < 1e-6);
    }

    #[test]
    fn parses_float32_and_resamples() {
        let mut data = Vec::new();
        for s in [0.0f32, 1.0f32, f32::NAN] {
            data.extend_from_slice(&s.to_le_bytes());
        }
        let wav = parse_wav(&make_wav(3, 1, 8000, 32, &data)).unwrap();
        assert_eq!(wav.src_fmt, SampleFmt::Float32);
        assert!(wav.resampled);
        assert_eq!(wav.samples.len(), 6);
        assert!((wav.samples[0] - 0.0).abs() < 1e-6);
        assert!((wav.samples[1] - 0.5).abs() < 1e-6);
        assert!((wav.samples[2] - 1.0).abs() < 1e-6);
        assert!(wav.samples[4].is_finite() && wav.samples[4].abs() < 1e-6);
    }

    #[test]
    fn rejects_malformed_wav_without_panicking() {
        assert!(parse_wav(b"").is_err());
        assert!(parse_wav(b"RIFF1234WAVE").is_err());
        assert!(parse_wav(b"RIFF1234WAVEfmt \x10\x00\x00\x00").is_err());
        assert!(parse_wav(&make_wav(1, 1, 0, 16, &[0, 0])).is_err());
        assert!(parse_wav(&make_wav(1, 3, 16000, 16, &[0; 6])).is_err());
        assert!(parse_wav(&make_wav(7, 1, 16000, 8, &[0])).is_err());
        let mut bad_len = make_wav(1, 1, 16000, 16, &[0, 0, 0, 0]);
        let trunc = bad_len.len() - 2;
        bad_len.truncate(trunc);
        assert!(parse_wav(&bad_len).is_err());
    }

    #[test]
    fn median_and_join_format() {
        assert_eq!(median(vec![30.0, 10.0, 20.0]), 20.0);
        assert_eq!(median(vec![40.0, 10.0, 30.0, 20.0]), 25.0);
        let ws = vec![
            Word { text: "Halo".into(), start: 0.0, end: 0.2, join: false },
            Word { text: "dunia.".into(), start: 0.2, end: 0.5, join: false },
            Word { text: "!".into(), start: 0.5, end: 0.6, join: true },
        ];
        assert_eq!(format_words(&ws), "Halo dunia.!");
    }
}
