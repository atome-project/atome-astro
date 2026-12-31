// SPDX-License-Identifier: MIT

//! # Shared CLI Error & Structured Logging Support
//!
//! Provides the unified [`AstroCliError`] taxonomy and `stderr`-only
//! [`tracing_subscriber`] configuration shared by `atome-astro`,
//! `atome-galaxy`, and `atome-stars` so machine-parsed `stdout` contracts
//! remain strictly clean across text and JSON logging modes.

use atome_mc_kernel::error::McError;
use std::env;
use std::io::{self, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing_subscriber::EnvFilter;

// - constants section                                                                - //

/// Exit code for successful command completion.
pub const EXIT_OK: u8 = 0;

/// Exit code for runtime, I/O, kernel, or GPU-unavailable failures.
pub const EXIT_RUNTIME: u8 = 1;

/// Exit code for CLI argument or usage errors.
pub const EXIT_USAGE: u8 = 2;

/// Exit code for failed verification, parity, or oracle gates.
pub const EXIT_GATE_FAILED: u8 = 3;

static LOG_INITIALIZED: AtomicBool = AtomicBool::new(false);
static LOG_LEVEL_OFF: AtomicBool = AtomicBool::new(false);

// - error taxonomy section                                                           - //

/// Unified error type for all `atome-astro` CLI binaries.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::cli::{AstroCliError, EXIT_GATE_FAILED, EXIT_USAGE};
///
/// let usage = AstroCliError::Usage("missing --width".into());
/// assert_eq!(usage.exit_code_u8(), EXIT_USAGE);
/// assert_eq!(usage.kind(), "usage");
///
/// let gate = AstroCliError::GateFailed("parity mismatch".into());
/// assert_eq!(gate.exit_code_u8(), EXIT_GATE_FAILED);
/// ```
#[derive(Debug, thiserror::Error)]
pub enum AstroCliError {
    /// Invalid CLI flag, missing argument value, or invalid option range.
    #[error("{0}")]
    Usage(String),
    /// Filesystem or stdio I/O failure annotated with operation context.
    #[error("{context}: {source}")]
    Io {
        /// Human-readable operation description.
        context: String,
        /// Underlying operating-system I/O error.
        #[source]
        source: io::Error,
    },
    /// Verified Monte Carlo kernel or CUDA driver/launch error.
    #[error("{0}")]
    Kernel(#[from] McError),
    /// `--gpu` was requested when CUDA support or hardware is unavailable.
    #[error("{0}")]
    GpuUnavailable(String),
    /// A parity, verification, or quantitative oracle gate failed.
    #[error("{0}")]
    GateFailed(String),
    /// Any other runtime failure.
    #[error("{0}")]
    Runtime(String),
}

impl AstroCliError {
    /// Wraps an [`io::Error`] with human-readable operation context.
    #[must_use]
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// Returns the numeric process exit code associated with this error.
    #[must_use]
    pub const fn exit_code_u8(&self) -> u8 {
        match self {
            Self::Usage(_) => EXIT_USAGE,
            Self::GateFailed(_) => EXIT_GATE_FAILED,
            Self::Io { .. }
            | Self::Kernel(_)
            | Self::GpuUnavailable(_)
            | Self::Runtime(_) => EXIT_RUNTIME,
        }
    }

    /// Returns the [`ExitCode`] associated with this error.
    pub fn exit_code(&self) -> ExitCode {
        ExitCode::from(self.exit_code_u8())
    }

    /// Returns a stable machine-readable category tag for structured logs.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Usage(_) => "usage",
            Self::Io { .. } => "io",
            Self::Kernel(_) => "kernel",
            Self::GpuUnavailable(_) => "gpu_unavailable",
            Self::GateFailed(_) => "gate_failed",
            Self::Runtime(_) => "runtime",
        }
    }
}

/// Logs `err` to `stderr` via `tracing::error!` (or writes directly when the
/// subscriber is uninitialized) and returns the corresponding [`ExitCode`].
pub fn report_and_exit(err: &AstroCliError) -> ExitCode {
    let code = err.exit_code_u8();
    if LOG_INITIALIZED.load(Ordering::Acquire) {
        if !LOG_LEVEL_OFF.load(Ordering::Acquire) {
            tracing::error!(error_kind = err.kind(), exit_code = code, "{err}");
        }
    } else {
        // Fallback before init_logging() succeeds (e.g. invalid --log-level).
        let _ = writeln!(io::stderr().lock(), "error: {err}");
    }
    ExitCode::from(code)
}

// - logging configuration section                                                    - //

/// Output encoding for structured `stderr` logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogFormat {
    /// Human-readable plain text lines.
    #[default]
    Text,
    /// Single-line JSON objects (newline-delimited JSON).
    Json,
}

/// Parsed global logging settings shared by all `atome-astro` CLIs.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::cli::{LogConfig, LogFormat};
///
/// let cfg = LogConfig::default();
/// assert_eq!(cfg.level, "info");
/// assert_eq!(cfg.format, LogFormat::Text);
/// assert!(cfg.timestamps);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogConfig {
    /// Effective level directive (`trace|debug|info|warn|error|off`).
    pub level: String,
    /// Output format on `stderr`.
    pub format: LogFormat,
    /// Whether to emit wall-clock timestamps on log lines.
    pub timestamps: bool,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: "info".to_owned(),
            format: LogFormat::Text,
            timestamps: true,
        }
    }
}

fn validate_level(raw: &str) -> Result<String, AstroCliError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "trace" | "debug" | "info" | "warn" | "error" | "off" => Ok(lower),
        _ => Err(AstroCliError::Usage(format!(
            "invalid --log-level '{raw}'; expected trace|debug|info|warn|error|off"
        ))),
    }
}

fn validate_format(raw: &str) -> Result<LogFormat, AstroCliError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(LogFormat::Text),
        "json" => Ok(LogFormat::Json),
        _ => Err(AstroCliError::Usage(format!(
            "invalid --log-format '{raw}'; expected text|json"
        ))),
    }
}

fn apply_atome_log_env(cfg: &mut LogConfig, raw: &str) -> Result<(), AstroCliError> {
    let mut level_set = false;
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((k, v)) = tok.split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "level" => {
                    cfg.level = validate_level(v)?;
                    level_set = true;
                }
                "format" => cfg.format = validate_format(v)?,
                "time" | "timestamps" => match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "false" | "off" | "no" => cfg.timestamps = false,
                    "1" | "true" | "on" | "yes" => cfg.timestamps = true,
                    _ => {
                        return Err(AstroCliError::Usage(format!(
                            "invalid ATOME_LOG time value '{v}'"
                        )));
                    }
                },
                other => {
                    return Err(AstroCliError::Usage(format!(
                        "unknown ATOME_LOG key '{other}'"
                    )));
                }
            }
        } else {
            match tok.to_ascii_lowercase().as_str() {
                "text" => cfg.format = LogFormat::Text,
                "json" => cfg.format = LogFormat::Json,
                "no-time" | "notime" => cfg.timestamps = false,
                "time" => cfg.timestamps = true,
                _ => {
                    cfg.level = validate_level(tok)?;
                    level_set = true;
                }
            }
        }
    }
    let _ = level_set;
    Ok(())
}

fn apply_env_defaults(cfg: &mut LogConfig) -> Result<(), AstroCliError> {
    let mut atome_has_level = false;
    if let Ok(raw) = env::var("ATOME_LOG")
        && !raw.trim().is_empty()
    {
        let prev = cfg.level.clone();
        apply_atome_log_env(cfg, &raw)?;
        if cfg.level != prev
            || raw.to_ascii_lowercase().contains("level=")
            || raw.split(',').any(|t| validate_level(t).is_ok())
        {
            atome_has_level = true;
        }
    }
    if !atome_has_level
        && let Ok(rust_log) = env::var("RUST_LOG")
        && !rust_log.trim().is_empty()
    {
        rust_log.trim().clone_into(&mut cfg.level);
    }
    Ok(())
}

/// Strips global logging flags from `args`, returning `(cfg, remaining_args)`.
///
/// Honors `ATOME_LOG` and `RUST_LOG` environment defaults before applying CLI
/// overrides (`--log-level`, `--log-format`, `--quiet`/`-q`, `--log-no-time`).
///
/// # Errors
///
/// Returns [`AstroCliError::Usage`] if a logging flag lacks a value or carries
/// an invalid level or format name.
pub fn parse_global_log_args(
    args: &[String],
) -> Result<(LogConfig, Vec<String>), AstroCliError> {
    let mut cfg = LogConfig::default();
    apply_env_defaults(&mut cfg)?;
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0_usize;
    let mut passthrough = false;
    while let Some(arg) = args.get(i) {
        if passthrough {
            rest.push(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--" {
            passthrough = true;
            rest.push(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--log-level" {
            let val = args.get(i + 1).ok_or_else(|| {
                AstroCliError::Usage("--log-level requires a value".to_owned())
            })?;
            cfg.level = validate_level(val)?;
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--log-level=") {
            cfg.level = validate_level(val)?;
            i += 1;
            continue;
        }
        if arg == "--log-format" {
            let val = args.get(i + 1).ok_or_else(|| {
                AstroCliError::Usage("--log-format requires a value".to_owned())
            })?;
            cfg.format = validate_format(val)?;
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--log-format=") {
            cfg.format = validate_format(val)?;
            i += 1;
            continue;
        }
        if arg == "--quiet" || arg == "-q" {
            "error".clone_into(&mut cfg.level);
            i += 1;
            continue;
        }
        if arg == "--log-no-time" {
            cfg.timestamps = false;
            i += 1;
            continue;
        }
        rest.push(arg.clone());
        i += 1;
    }
    Ok((cfg, rest))
}

/// Installs the global `tracing_subscriber` writing exclusively to `stderr`.
///
/// Repeated calls in the same process are ignored cleanly after the first
/// successful initialization.
///
/// # Errors
///
/// Returns [`AstroCliError::Usage`] if `cfg.level` is not a valid filter
/// directive.
pub fn init_logging(cfg: &LogConfig) -> Result<(), AstroCliError> {
    let filter = EnvFilter::try_new(cfg.level.as_str()).map_err(|e| {
        AstroCliError::Usage(format!("invalid log filter '{}': {e}", cfg.level))
    })?;
    let is_off = cfg.level.eq_ignore_ascii_case("off");
    let init_res = match (cfg.format, cfg.timestamps) {
        (LogFormat::Text, true) => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(io::stderr)
            .with_target(false)
            .with_ansi(false)
            .try_init(),
        (LogFormat::Text, false) => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(io::stderr)
            .with_target(false)
            .with_ansi(false)
            .without_time()
            .try_init(),
        (LogFormat::Json, true) => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(io::stderr)
            .json()
            .with_current_span(false)
            .try_init(),
        (LogFormat::Json, false) => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(io::stderr)
            .json()
            .with_current_span(false)
            .without_time()
            .try_init(),
    };
    if init_res.is_ok() {
        LOG_LEVEL_OFF.store(is_off, Ordering::Release);
        LOG_INITIALIZED.store(true, Ordering::Release);
    }
    Ok(())
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn parses_and_strips_global_log_flags() -> Result<(), AstroCliError> {
        let input = s(&[
            "--log-level",
            "debug",
            "--mode",
            "parity",
            "--log-format=json",
            "--log-no-time",
            "-q",
        ]);
        let (cfg, rest) = parse_global_log_args(&input)?;
        assert_eq!(cfg.level, "error");
        assert_eq!(cfg.format, LogFormat::Json);
        assert!(!cfg.timestamps);
        assert_eq!(rest, s(&["--mode", "parity"]));
        Ok(())
    }

    #[test]
    fn rejects_invalid_log_level_and_format() {
        assert!(parse_global_log_args(&s(&["--log-level", "verbose"])).is_err());
        assert!(parse_global_log_args(&s(&["--log-format=xml"])).is_err());
        assert!(parse_global_log_args(&s(&["--log-level"])).is_err());
    }

    #[test]
    fn maps_exit_codes_deterministically() {
        assert_eq!(AstroCliError::Usage("x".into()).exit_code_u8(), 2);
        assert_eq!(AstroCliError::GateFailed("x".into()).exit_code_u8(), 3);
        assert_eq!(AstroCliError::GpuUnavailable("x".into()).exit_code_u8(), 1);
        assert_eq!(AstroCliError::Runtime("x".into()).exit_code_u8(), 1);
    }
}
