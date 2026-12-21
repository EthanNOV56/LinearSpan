//! Zero-`build.rs`, OSS-clean runtime hardware and git provenance collection.
//!
//! All metadata is gathered strictly at runtime using only `std` (no `build.rs`,
//! no extra crate dependencies, `#![forbid(unsafe_code)]` inherited from crate root).
//! Values are sanitized so hostnames, usernames, local paths, IPs, MAC addresses,
//! emails, and machine serials are never emitted.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;

/// Runtime provenance snapshot attached to benchmark and oracle outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Provenance {
    pub(crate) git_sha: String,
    pub(crate) git_dirty: String,
    pub(crate) git_commit_date: String,
    pub(crate) crate_version: String,
    pub(crate) cpu_model: String,
    pub(crate) arch: String,
    pub(crate) os_kernel: String,
    pub(crate) logical_cpus: String,
    pub(crate) cpu_affinity: String,
    pub(crate) scaling_governor: String,
    pub(crate) isa_features: String,
    pub(crate) rustc_version: String,
    pub(crate) rayon_num_threads: String,
    pub(crate) openblas_num_threads: String,
}

impl Provenance {
    /// Collect runtime provenance on a best-effort basis with `"unknown"` fallbacks.
    pub(crate) fn collect() -> Self {
        let git_sha = collect_git_sha();
        let git_dirty = collect_git_dirty();
        let git_commit_date = collect_git_commit_date();
        let crate_version = sanitize_value(env!("CARGO_PKG_VERSION"));
        let cpu_model = collect_cpu_model();
        let arch = sanitize_value(env::consts::ARCH);
        let os_kernel = collect_os_kernel();
        let logical_cpus = collect_logical_cpus();
        let cpu_affinity = collect_cpu_affinity();
        let scaling_governor = collect_scaling_governor();
        let isa_features = collect_isa_features();
        let rustc_version = collect_rustc_version();
        let rayon_num_threads = read_env_setting("RAYON_NUM_THREADS");
        let openblas_num_threads = read_env_setting("OPENBLAS_NUM_THREADS");

        Self {
            git_sha,
            git_dirty,
            git_commit_date,
            crate_version,
            cpu_model,
            arch,
            os_kernel,
            logical_cpus,
            cpu_affinity,
            scaling_governor,
            isa_features,
            rustc_version,
            rayon_num_threads,
            openblas_num_threads,
        }
    }

    /// Return ordered `(key, value)` pairs for header and JSON serialization.
    pub(crate) fn fields(&self) -> [(&'static str, &str); 14] {
        [
            ("git_sha", self.git_sha.as_str()),
            ("git_dirty", self.git_dirty.as_str()),
            ("git_commit_date", self.git_commit_date.as_str()),
            ("crate_version", self.crate_version.as_str()),
            ("cpu_model", self.cpu_model.as_str()),
            ("arch", self.arch.as_str()),
            ("os_kernel", self.os_kernel.as_str()),
            ("logical_cpus", self.logical_cpus.as_str()),
            ("cpu_affinity", self.cpu_affinity.as_str()),
            ("scaling_governor", self.scaling_governor.as_str()),
            ("isa_features", self.isa_features.as_str()),
            ("rustc_version", self.rustc_version.as_str()),
            ("rayon_num_threads", self.rayon_num_threads.as_str()),
            ("openblas_num_threads", self.openblas_num_threads.as_str()),
        ]
    }

    /// Format as `# key=value` comment lines terminated by `\n`.
    pub(crate) fn to_comment_header(&self) -> String {
        let mut out = String::with_capacity(512);
        for (key, value) in self.fields() {
            let clean = sanitize_value(value);
            let _ = writeln!(out, "# {key}={clean}");
        }
        out
    }

    /// Print the `# key=value` comment header directly to stdout.
    #[allow(
        clippy::print_stdout,
        reason = "CLI benchmark harness emits provenance comment headers to stdout"
    )]
    pub(crate) fn print_comment_header(&self) {
        print!("{}", self.to_comment_header());
    }

    /// Serialize to a formatted RFC-8259 JSON object using pure `std`.
    pub(crate) fn to_json(&self) -> String {
        let fields = self.fields();
        let mut out = String::with_capacity(512);
        out.push_str("{\n");
        for (idx, (key, value)) in fields.iter().enumerate() {
            let clean = sanitize_value(value);
            out.push_str("  \"");
            push_json_escaped(&mut out, key);
            out.push_str("\": \"");
            push_json_escaped(&mut out, &clean);
            out.push('"');
            if idx + 1 < fields.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push('}');
        out
    }
}

fn push_json_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn run_command(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn collect_git_sha() -> String {
    let Some(raw) = run_command("git", &["rev-parse", "--short=12", "HEAD"]) else {
        return "unknown".to_owned();
    };
    let trimmed = raw.trim();
    if (4..=40).contains(&trimmed.len()) && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        trimmed.to_ascii_lowercase()
    } else {
        "unknown".to_owned()
    }
}

fn collect_git_dirty() -> String {
    let Some(raw) = run_command("git", &["status", "--porcelain"]) else {
        return "unknown".to_owned();
    };
    if raw.trim().is_empty() {
        "false".to_owned()
    } else {
        "true".to_owned()
    }
}

fn collect_git_commit_date() -> String {
    let Some(raw) = run_command("git", &["show", "-s", "--format=%cI", "HEAD"]) else {
        return "unknown".to_owned();
    };
    sanitize_value(raw.trim())
}

fn collect_cpu_model() -> String {
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo")
        && let Some(model) = parse_cpuinfo_model(&cpuinfo)
    {
        return sanitize_value(&model);
    }
    #[cfg(target_os = "macos")]
    if let Some(raw) = run_command("sysctl", &["-n", "machdep.cpu.brand_string"]) {
        return sanitize_value(raw.trim());
    }
    "unknown".to_owned()
}

fn parse_cpuinfo_model(cpuinfo: &str) -> Option<String> {
    for prefix in ["model name", "Model", "Hardware", "Processor"] {
        for line in cpuinfo.lines() {
            let Some((key, val)) = line.split_once(':') else {
                continue;
            };
            if key.trim() == prefix {
                let candidate = val.trim();
                if !candidate.is_empty() {
                    return Some(candidate.to_owned());
                }
            }
        }
    }
    None
}

fn collect_os_kernel() -> String {
    // Strictly `-srm` (kernel name, release, machine). Never `-n` (hostname) or `-a`.
    if let Some(raw) = run_command("uname", &["-srm"]) {
        let clean = sanitize_value(raw.trim());
        if clean != "unknown" {
            return clean;
        }
    }
    sanitize_value(&format!("{} {}", env::consts::OS, env::consts::ARCH))
}

fn collect_logical_cpus() -> String {
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        let count = cpuinfo
            .lines()
            .filter(|line| {
                line.split_once(':')
                    .is_some_and(|(key, _)| key.trim() == "processor")
            })
            .count();
        if count > 0 {
            return count.to_string();
        }
    }
    std::thread::available_parallelism().map_or_else(|_| "unknown".to_owned(), |n| n.to_string())
}

fn collect_cpu_affinity() -> String {
    if let Ok(status) = fs::read_to_string("/proc/self/status")
        && let Some(mask) = parse_proc_status_affinity(&status)
    {
        return sanitize_value(&mask);
    }
    "unknown".to_owned()
}

fn parse_proc_status_affinity(status: &str) -> Option<String> {
    for line in status.lines() {
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        if key.trim() == "Cpus_allowed_list" {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn collect_scaling_governor() -> String {
    let mut governors = BTreeSet::new();
    let cpu_root = Path::new("/sys/devices/system/cpu");
    if let Ok(entries) = fs::read_dir(cpu_root) {
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            if let Some(suffix) = name.strip_prefix("cpu")
                && !suffix.is_empty()
                && suffix.chars().all(|c| c.is_ascii_digit())
            {
                let gov_path = entry.path().join("cpufreq/scaling_governor");
                if let Ok(raw) = fs::read_to_string(gov_path) {
                    let cleaned = sanitize_value(raw.trim());
                    if cleaned != "unknown" {
                        governors.insert(cleaned);
                    }
                }
            }
        }
    }
    if governors.is_empty() {
        if let Ok(raw) = fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        {
            return sanitize_value(raw.trim());
        }
        return "unknown".to_owned();
    }
    let joined: Vec<String> = governors.into_iter().collect();
    joined.join(",")
}

fn collect_isa_features() -> String {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mut feats = Vec::new();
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
        if std::arch::is_x86_feature_detected!("f16c") {
            feats.push("f16c");
        }
        if std::arch::is_x86_feature_detected!("bmi2") {
            feats.push("bmi2");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f");
        }
        if std::arch::is_x86_feature_detected!("avx512dq") {
            feats.push("avx512dq");
        }
        if std::arch::is_x86_feature_detected!("avx512bw") {
            feats.push("avx512bw");
        }
        if std::arch::is_x86_feature_detected!("avx512vl") {
            feats.push("avx512vl");
        }
        if std::arch::is_x86_feature_detected!("avx512cd") {
            feats.push("avx512cd");
        }
        if feats.is_empty() {
            "none".to_owned()
        } else {
            feats.join(",")
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let mut feats = Vec::new();
        if std::arch::is_aarch64_feature_detected!("neon") {
            feats.push("neon");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            feats.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            feats.push("fp16");
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            feats.push("sve");
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            feats.push("sve2");
        }
        if feats.is_empty() {
            "none".to_owned()
        } else {
            feats.join(",")
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "unknown".to_owned()
    }
}

fn collect_rustc_version() -> String {
    let Some(raw) = run_command("rustc", &["--version"]) else {
        return "unknown".to_owned();
    };
    let first_line = raw.lines().next().unwrap_or("");
    sanitize_value(first_line)
}

fn read_env_setting(name: &str) -> String {
    match env::var(name) {
        Ok(val) if !val.trim().is_empty() => sanitize_value(&val),
        _ => "unset".to_owned(),
    }
}

/// Normalize whitespace and reject OSS-unclean values (paths, emails, private IPs, MACs).
pub(crate) fn sanitize_value(raw: &str) -> String {
    let mut normalized = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_ascii_whitespace() || ch.is_control() {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    let trimmed = normalized.trim();
    if trimmed.is_empty() || !find_oss_violations(trimmed).is_empty() {
        return "unknown".to_owned();
    }
    trimmed.to_owned()
}

/// Scan `text` for local paths, emails, private/loopback IPs, or MAC addresses.
pub(crate) fn find_oss_violations(text: &str) -> Vec<&'static str> {
    let mut findings = Vec::new();
    let lower = text.to_ascii_lowercase();

    for prefix in [
        "/home/",
        "/users/",
        "/root/",
        "/mnt/",
        "/tmp/",
        "/var/",
        "/opt/",
        "/usr/",
        "/etc/",
        "/proc/",
        "/sys/",
        "/project/",
    ] {
        if lower.contains(prefix) {
            findings.push("unix-local-path");
            break;
        }
    }

    if contains_windows_path(&lower) {
        findings.push("windows-local-path");
    }

    if contains_email(text) {
        findings.push("email-address");
    }

    if contains_private_or_loopback_ipv4(text) {
        findings.push("private-or-loopback-ipv4");
    }

    if contains_mac_address(text) {
        findings.push("mac-address");
    }

    findings
}

fn contains_windows_path(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    for i in 0..bytes.len().saturating_sub(2) {
        if bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
        {
            return true;
        }
    }
    lower.contains("\\\\")
}

fn contains_email(text: &str) -> bool {
    for token in text
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ',' | ';'))
    {
        if let Some((local, domain)) = token.split_once('@')
            && !local.is_empty()
            && domain.contains('.')
            && !domain.starts_with('.')
            && !domain.ends_with('.')
            && domain
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
        {
            return true;
        }
    }
    false
}

fn contains_private_or_loopback_ipv4(text: &str) -> bool {
    for token in text.split(|c: char| !c.is_ascii_digit() && c != '.') {
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() != 4 {
            continue;
        }
        let mut octets = [0_u8; 4];
        let mut valid = true;
        for (idx, part) in parts.iter().enumerate() {
            if part.is_empty() || part.len() > 3 {
                valid = false;
                break;
            }
            match part.parse::<u8>() {
                Ok(v) => octets[idx] = v,
                Err(_) => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid {
            continue;
        }
        let is_private_or_local = octets[0] == 10
            || octets[0] == 127
            || (octets[0] == 192 && octets[1] == 168)
            || (octets[0] == 172 && (16..=31).contains(&octets[1]))
            || (octets[0] == 169 && octets[1] == 254);
        if is_private_or_local {
            return true;
        }
    }
    false
}

fn contains_mac_address(text: &str) -> bool {
    for token in text.split(|c: char| !c.is_ascii_hexdigit() && c != ':' && c != '-') {
        for sep in [':', '-'] {
            let parts: Vec<&str> = token.split(sep).collect();
            if parts.len() == 6
                && parts
                    .iter()
                    .all(|p| p.len() == 2 && p.chars().all(|c| c.is_ascii_hexdigit()))
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{
        Provenance, find_oss_violations, parse_cpuinfo_model, parse_proc_status_affinity,
        sanitize_value,
    };

    #[test]
    fn sanitize_collapses_whitespace_and_blocks_pii() {
        assert_eq!(
            sanitize_value("  Intel(R)  Core(TM)\n\tUltra 9  "),
            "Intel(R) Core(TM) Ultra 9"
        );
        assert_eq!(sanitize_value(""), "unknown");
        assert_eq!(sanitize_value("   \n\t "), "unknown");
        let unix_home = format!("/{}/alice/LinearSpan", "home");
        let mac_home = format!("/{}/bob/work", "Users");
        let win_home = format!("C:\\{}\\{}\\proj", "Users", "carol");
        let mount_path = format!("/{}/d/benchmarks", "mnt");
        let rfc1918_192 = format!("{}.{}.1.42", 192, 168);
        let rfc1918_10 = format!("{}.0.0.7", 10);
        let rfc1918_172 = format!("{}.16.4.9", 172);
        assert_eq!(sanitize_value(&unix_home), "unknown");
        assert_eq!(sanitize_value(&mac_home), "unknown");
        assert_eq!(sanitize_value(&win_home), "unknown");
        assert_eq!(sanitize_value(&mount_path), "unknown");
        assert_eq!(sanitize_value("/opt/openblas/lib"), "unknown");
        assert_eq!(sanitize_value("alice@example.com"), "unknown");
        assert_eq!(sanitize_value(&rfc1918_192), "unknown");
        assert_eq!(sanitize_value(&rfc1918_10), "unknown");
        assert_eq!(sanitize_value(&rfc1918_172), "unknown");
        assert_eq!(sanitize_value("127.0.0.1"), "unknown");
        assert_eq!(sanitize_value("aa:bb:cc:dd:ee:ff"), "unknown");
    }

    #[test]
    fn sanitize_allows_legitimate_versions_and_timestamps() {
        assert_eq!(
            sanitize_value("2026-12-21T14:35:00+00:00"),
            "2026-12-21T14:35:00+00:00"
        );
        assert_eq!(
            sanitize_value("rustc 1.94.0 (4a4ef493e 2026-03-02)"),
            "rustc 1.94.0 (4a4ef493e 2026-03-02)"
        );
        assert_eq!(
            sanitize_value("Linux 7.0.0-48-generic x86_64"),
            "Linux 7.0.0-48-generic x86_64"
        );
        assert_eq!(sanitize_value("0.3.34.237.2"), "0.3.34.237.2");
    }

    #[test]
    fn parsers_extract_cpu_model_and_affinity() {
        let cpuinfo =
            "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) Gold\n";
        assert_eq!(
            parse_cpuinfo_model(cpuinfo).as_deref(),
            Some("Intel(R) Xeon(R) Gold")
        );
        let status = "Name:\tlinearspan-bench\nCpus_allowed_list:\t0-3,8\n";
        assert_eq!(parse_proc_status_affinity(status).as_deref(), Some("0-3,8"));
    }

    #[test]
    fn collected_provenance_header_and_json_are_oss_clean() {
        let prov = Provenance::collect();
        let header = prov.to_comment_header();
        let json = prov.to_json();

        assert!(
            find_oss_violations(&header).is_empty(),
            "header violations: {header}"
        );
        assert!(
            find_oss_violations(&json).is_empty(),
            "json violations: {json}"
        );

        let lines: Vec<&str> = header.lines().collect();
        assert_eq!(lines.len(), prov.fields().len());
        for line in &lines {
            assert!(line.starts_with("# "), "expected `# ` prefix: {line}");
            assert!(line.contains('='), "expected `key=value`: {line}");
        }

        assert!(json.starts_with("{\n"));
        assert!(json.ends_with("\n}"));
        for (key, _) in prov.fields() {
            assert!(
                json.contains(&format!("\"{key}\": ")),
                "missing JSON key {key}"
            );
        }

        // Verify runtime username/hostname do not leak into collected output.
        if let Ok(user) = std::env::var("USER") {
            let generic = [
                "root", "user", "admin", "runner", "linux", "intel", "amd", "arm",
            ];
            if user.len() >= 4 && !generic.contains(&user.to_ascii_lowercase().as_str()) {
                assert!(
                    !json
                        .to_ascii_lowercase()
                        .contains(&user.to_ascii_lowercase()),
                    "username leaked into provenance JSON"
                );
            }
        }
    }

    #[test]
    fn json_escapes_special_characters() {
        let mut prov = Provenance::collect();
        prov.cpu_model = "CPU \"Quoted\" \\ Test".to_owned();
        let json = prov.to_json();
        assert!(json.contains("\"cpu_model\": \"CPU \\\"Quoted\\\" \\\\ Test\""));
    }
}
