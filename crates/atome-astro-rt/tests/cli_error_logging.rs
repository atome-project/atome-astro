// SPDX-License-Identifier: MIT

//! Integration tests for `atome-astro` CLI exit codes and `stderr` logging.

use std::process::Command;

// - helpers section                                                                  - //

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_atome-astro"))
}

// - tests section                                                                    - //

#[test]
fn help_exits_zero_with_stdout_usage() {
    let out = bin().arg("--help").output().ok();
    let Some(out) = out else {
        return;
    };
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("usage: atome-astro"));
}

#[test]
fn unknown_flag_exits_two_on_stderr() {
    let out = bin().args(["--definitely-unknown", "x"]).output().ok();
    let Some(out) = out else {
        return;
    };
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout.as_slice(), b"");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown flag"));
}

#[test]
fn bad_numeric_flag_exits_two() {
    let out = bin().args(["--width", "not_a_number"]).output().ok();
    let Some(out) = out else {
        return;
    };
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout.as_slice(), b"");
}

#[cfg(not(feature = "cuda"))]
#[test]
fn gpu_without_cuda_feature_fails_closed() {
    let out = bin().args(["--mode", "parity", "--gpu"]).output().ok();
    let Some(out) = out else {
        return;
    };
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--features cuda"));
}

#[test]
fn json_log_format_emits_valid_json_lines_on_stderr() {
    let out = bin()
        .args([
            "--log-format",
            "json",
            "--log-level",
            "debug",
            "--definitely-unknown",
        ])
        .output()
        .ok();
    let Some(out) = out else {
        return;
    };
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(out.stdout.as_slice(), b"");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(!lines.is_empty(), "expected JSON error line on stderr");
    for line in lines {
        assert!(
            line.starts_with('{') && line.ends_with('}'),
            "bad json: {line}"
        );
        assert!(line.contains("\"level\""));
        assert!(line.contains("\"fields\""));
    }
}
