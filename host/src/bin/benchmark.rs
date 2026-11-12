use anyhow::{bail, ensure, Context, Result};
use std::{ffi::OsString, path::PathBuf};
use voxelf::gpu::benchmark::{default_presets, run_benchmark, BenchmarkOptions};

const HELP: &str = "Reproducible GPU ReSTIR benchmark

Usage: cargo run --release -p voxelf --bin benchmark -- [OPTIONS]

With no arguments, runs the complete preset matrix with full measurement budgets.

Options:
  --quick               Reduced budgets for a smoke run, not a full comparison
  --output DIR          Save timings.csv, results.csv, and report.md in DIR
  --preset NAME         Measure this preset (repeat to select several)
  --environment PATH    Use this HDR environment map
  --size WIDTHxHEIGHT   Set nonzero image dimensions
  --list-presets        List available presets without initializing the GPU
  --help                Show this help without initializing the GPU

Output files are never overwritten. Each default run gets a new output directory.
";

enum Command {
    Run(BenchmarkOptions),
    Help,
    ListPresets,
}

fn main() -> Result<()> {
    match parse_args(std::env::args_os().skip(1))
        .context("invalid benchmark arguments; use --help for usage")?
    {
        Command::Help => print!("{HELP}"),
        Command::ListPresets => {
            for preset in default_presets() {
                println!("{}", preset.name);
            }
        }
        Command::Run(options) => {
            println!(
                "Benchmark output directory: {}",
                options.output_dir.display()
            );
            if options.quick {
                println!("Quick mode: reduced budgets; not comparable to a full sweep.");
            }
            let report = run_benchmark(options)?;
            println!(
                "Completed {} view/preset measurements.",
                report.results.len()
            );
            println!("Output directory: {}", report.output_dir.display());
            for name in ["report.md", "results.csv", "timings.csv"] {
                println!("  {}", report.output_dir.join(name).display());
            }
        }
    }
    Ok(())
}

fn parse_args(args: impl IntoIterator<Item = OsString>) -> Result<Command> {
    let mut args = args.into_iter();
    let mut quick = false;
    let mut output = None;
    let mut environment = None;
    let mut extent = None;
    let mut presets = Vec::new();
    let mut help = false;
    let mut list = false;
    while let Some(argument) = args.next() {
        let flag = argument
            .to_str()
            .context("option names must be valid UTF-8")?;
        match flag {
            "--quick" => quick = true,
            "--help" => help = true,
            "--list-presets" => list = true,
            "--output" => output = Some(PathBuf::from(value(&mut args, flag)?)),
            "--environment" => environment = Some(PathBuf::from(value(&mut args, flag)?)),
            "--preset" => {
                let name = value(&mut args, flag)?
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("--preset requires a UTF-8 preset name"))?;
                ensure!(
                    default_presets().iter().any(|preset| preset.name == name),
                    "unknown preset {name:?}; use --list-presets to see available names"
                );
                presets.push(name);
            }
            "--size" => {
                let size = value(&mut args, flag)?;
                extent = Some(parse_extent(
                    size.to_str().context("--size requires WIDTHxHEIGHT")?,
                )?);
            }
            _ => bail!("unknown argument {flag:?}; use --help for supported options"),
        }
    }
    ensure!(!(help && list), "choose either --help or --list-presets");
    if help {
        return Ok(Command::Help);
    }
    if list {
        return Ok(Command::ListPresets);
    }
    // Apply overrides after selecting budgets so --quick is order-independent.
    let mut options = if quick {
        BenchmarkOptions::quick()
    } else {
        BenchmarkOptions::default()
    };
    if let Some(output) = output {
        options.output_dir = output;
    }
    if let Some(environment) = environment {
        options.environment = Some(environment);
    }
    if let Some(extent) = extent {
        options.extent = extent;
    }
    options.selected_presets = presets;
    options.validate()?;
    Ok(Command::Run(options))
}

fn value(args: &mut impl Iterator<Item = OsString>, flag: &str) -> Result<OsString> {
    let value = args
        .next()
        .with_context(|| format!("{flag} requires a value"))?;
    ensure!(
        !value.is_empty() && !value.to_string_lossy().starts_with('-'),
        "{flag} requires a value, not another option (prefix paths starting with '-' with './')"
    );
    Ok(value)
}

fn parse_extent(value: &str) -> Result<[u32; 2]> {
    let (width, height) = value
        .split_once('x')
        .with_context(|| format!("invalid size {value:?}; expected WIDTHxHEIGHT"))?;
    let parse = |dimension: &str| -> Result<u32> {
        ensure!(
            !dimension.is_empty() && dimension.bytes().all(|byte| byte.is_ascii_digit()),
            "invalid size {value:?}; dimensions must be positive integers"
        );
        let dimension: u32 = dimension
            .parse()
            .with_context(|| format!("size {value:?} exceeds the u32 dimension range"))?;
        ensure!(
            dimension > 0,
            "invalid size {value:?}; dimensions must be nonzero"
        );
        Ok(dimension)
    };
    Ok([parse(width)?, parse(height)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(arguments: &[&str]) -> Result<Command> {
        parse_args(arguments.iter().map(|argument| OsString::from(*argument)))
    }

    fn run(arguments: &[&str]) -> BenchmarkOptions {
        match parse(arguments).expect("valid arguments") {
            Command::Run(options) => options,
            _ => panic!("expected a benchmark run"),
        }
    }

    #[test]
    fn no_arguments_selects_full_run() {
        let options = run(&[]);
        assert!(!options.quick);
        assert!(options.selected_presets.is_empty());
        assert!(options.validate().is_ok());
    }

    #[test]
    fn missing_values_and_unknown_arguments_are_errors() {
        for flag in ["--output", "--environment", "--preset", "--size"] {
            assert!(parse(&[flag]).is_err(), "{flag}");
            assert!(parse(&[flag, "--quick"]).is_err(), "{flag}");
            assert!(parse(&[flag, ""]).is_err(), "{flag}");
        }
        for arguments in [
            &["--unknown"][..],
            &["unexpected"],
            &["--quick", "--unknown"],
        ] {
            assert!(parse(arguments).is_err(), "{arguments:?}");
        }
    }

    #[test]
    fn malformed_dimensions_and_unknown_presets_are_rejected() {
        for size in [
            "0x1",
            "1x0",
            "640",
            "x480",
            "640x",
            "-1x480",
            "1.5x2",
            "1x2x3",
            "4294967296x1",
            "1X2",
            "+1x2",
        ] {
            assert!(parse(&["--size", size]).is_err(), "{size}");
        }
        assert!(parse(&["--preset", "not-a-benchmark-preset"]).is_err());
    }

    #[test]
    fn quick_budgets_and_overrides_are_order_independent() {
        let presets = default_presets();
        let first = &presets[0].name;
        let second = &presets[1].name;
        let options = run(&[
            "--output",
            "measurements with spaces",
            "--size",
            "320x240",
            "--preset",
            first,
            "--environment",
            "lighting map.hdr",
            "--quick",
            "--preset",
            second,
        ]);
        let quick = BenchmarkOptions::quick();
        assert!(options.quick);
        assert_eq!(options.extent, [320, 240]);
        assert_eq!(
            options.output_dir,
            PathBuf::from("measurements with spaces")
        );
        assert_eq!(options.environment, Some(PathBuf::from("lighting map.hdr")));
        assert_eq!(
            options.selected_presets,
            vec![first.clone(), second.clone()]
        );
        assert_eq!(
            (
                options.timed_frames,
                options.rounds,
                options.warmup_frames,
                options.quality_frames,
                options.quality_warmup_frames,
                options.reference_frames,
                options.reference_samples_per_frame
            ),
            (
                quick.timed_frames,
                quick.rounds,
                quick.warmup_frames,
                quick.quality_frames,
                quick.quality_warmup_frames,
                quick.reference_frames,
                quick.reference_samples_per_frame
            )
        );
        let reordered = run(&["--quick", "--size", "320x240"]);
        assert_eq!(reordered.extent, options.extent);
        assert_eq!(reordered.timed_frames, options.timed_frames);
    }

    #[test]
    fn informational_commands_do_not_produce_a_run() {
        assert!(matches!(parse(&["--help"]).unwrap(), Command::Help));
        assert!(matches!(
            parse(&["--list-presets"]).unwrap(),
            Command::ListPresets
        ));
        assert!(parse(&["--help", "--list-presets"]).is_err());
        assert!(parse(&["--help", "--unknown"]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_paths_preserve_non_utf8_bytes() {
        use std::os::unix::ffi::OsStringExt;
        let path = OsString::from_vec(vec![b'o', b'u', b't', 0xff]);
        let command = parse_args([OsString::from("--output"), path.clone()]).unwrap();
        match command {
            Command::Run(options) => assert_eq!(options.output_dir.into_os_string(), path),
            _ => panic!("expected a run"),
        }
    }
}
