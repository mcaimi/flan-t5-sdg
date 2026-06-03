#!/usr/bin/env python3
"""Run the SDG Hub pipeline to synthesize Italian PII anonymization pairs.

Loads seed JSON with {"source","target"} rows, expands each seed, calls an LLM via
sdg-hub, and writes JSON whose primary fields are ``source`` / ``target`` (unless
``--keep-metadata`` is set).
"""

try:
    import argparse
    import json
    import logging
    import os
    import sys
    from pathlib import Path

    # for DataFrame operations
    import pandas as pd

    # for progress bars
    from tqdm import tqdm

    # for SDG Hub operations
    from sdg_hub import BlockRegistry, Flow

except ImportError:
    print("sdg_hub is not installed. Please install it using the following command:")
    print("pip install sdg-hub")
    exit(1)

# Configure logging
def _setup_logger(verbose: bool = False, quiet: bool = False) -> logging.Logger:
    """Configure module logger with appropriate handlers and level."""
    logger = logging.getLogger("sdg_pipeline")
    logger.setLevel(logging.DEBUG)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stderr)

    if quiet:
        console_handler.setLevel(logging.WARNING)
    elif verbose:
        console_handler.setLevel(logging.DEBUG)
    else:
        console_handler.setLevel(logging.INFO)

    # Format: timestamp, level, message
    formatter = logging.Formatter(
        fmt='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

# Module-level logger (initialized in main)
logger = None

# get the root of the repository
def _repo_root() -> Path:
    rootpath = Path(os.getcwd()).resolve()
    while not (rootpath / "pyproject.toml").exists():
        rootpath = rootpath.parent
    return rootpath

# load seeds from JSON file (examples for the SDG flow)
def _load_seeds(path: Path, max_rows: int | None) -> pd.DataFrame:
    # load file as JSON
    try:
        with path.open(encoding="utf-8") as f:
            rows = json.load(f)
    except json.JSONDecodeError:
        raise ValueError(f"Failed to parse JSON from {path}")

    # check if rows is a list
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON list in {path}")
    
    # convert to pandas DataFrame
    df = pd.DataFrame(rows)
    if not {"source", "target"}.issubset(df.columns):
        raise ValueError("Seed JSON must contain 'source' and 'target' columns")

    # rename columns to seed_source and seed_target to be consistent with the flow
    df = df.rename(columns={"source": "seed_source", "target": "seed_target"})

    # limit to max_rows if specified
    if max_rows is not None:
        df = df.head(max_rows).reset_index(drop=True)
    return df

# validate output quality
def _validate_output(
    df: pd.DataFrame,
    strict: bool = False,
    logger: logging.Logger = None
) -> tuple[bool, list[str]]:
    """Validate generated output quality.

    Args:
        df: DataFrame with gen_source and gen_target columns
        strict: If True, treat warnings as errors
        logger: Logger for reporting issues

    Returns:
        (is_valid, issues) where issues is a list of problem descriptions
    """
    issues = []

    # 1. Check for null/NaN values
    null_sources = df["gen_source"].isna().sum()
    null_targets = df["gen_target"].isna().sum()

    if null_sources > 0:
        issues.append(f"Found {null_sources} null/NaN values in gen_source")
    if null_targets > 0:
        issues.append(f"Found {null_targets} null/NaN values in gen_target")

    # 2. Check for empty strings
    empty_sources = (df["gen_source"].str.strip() == "").sum()
    empty_targets = (df["gen_target"].str.strip() == "").sum()

    if empty_sources > 0:
        issues.append(f"Found {empty_sources} empty strings in gen_source")
    if empty_targets > 0:
        issues.append(f"Found {empty_targets} empty strings in gen_target")

    # 3. Check text lengths (based on flow schema: minLength: 8)
    short_sources = (df["gen_source"].str.len() < 8).sum()
    short_targets = (df["gen_target"].str.len() < 8).sum()

    if short_sources > 0:
        issues.append(f"Found {short_sources} source texts shorter than 8 chars")
    if short_targets > 0:
        issues.append(f"Found {short_targets} target texts shorter than 8 chars")

    # 4. Check for reasonable max length (suspiciously long = likely error)
    long_sources = (df["gen_source"].str.len() > 2000).sum()
    long_targets = (df["gen_target"].str.len() > 2000).sum()

    if long_sources > 0:
        issues.append(f"Found {long_sources} source texts longer than 2000 chars (suspicious)")
    if long_targets > 0:
        issues.append(f"Found {long_targets} target texts longer than 2000 chars (suspicious)")

    # 5. Check for duplicates (exact matches)
    dup_pairs = df[["gen_source", "gen_target"]].duplicated().sum()

    if dup_pairs > 0:
        issues.append(f"Found {dup_pairs} duplicate source+target pairs")

    # 6. Check for suspiciously similar outputs (same source repeated)
    if len(df) > 10:  # Only for larger datasets
        most_common = df["gen_source"].value_counts().iloc[0] if len(df) > 0 else 0
        if most_common > len(df) * 0.1:  # More than 10% identical
            issues.append(
                f"Most common source appears {most_common} times "
                f"({most_common/len(df)*100:.1f}% of data)"
            )

    # Report issues
    if logger and issues:
        logger.warning(f"Output validation found {len(issues)} issue(s):")
        for issue in issues:
            logger.warning(f"  - {issue}")

    # In strict mode, any issue is a failure
    is_valid = len(issues) == 0 if strict else True

    return is_valid, issues

# main function to run the flow
def main() -> None:
    # parse arguments from the command line
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        type=Path,
        default=_repo_root() / "datasets" / "ita_dataset" / "1" / "ita_dataset.json",
        help="Path to seed JSON list of {source,target} objects",
    )
    parser.add_argument(
        "--flow",
        type=Path,
        default=_repo_root() / "sdg_hub_flows" / "ita_pii_synthetic" / "flow.yaml",
        help="Path to SDG Hub flow YAML",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_repo_root() / "outputs" / "ita_dataset" / "1" / "ita_dataset_synthetic_sdg.json",
        help="Where to write generated rows as JSON",
    )

    # model configuration
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("SDG_MODEL", "openai/gpt-4o-mini"),
        help="Model id (default: env SDG_MODEL or openai/gpt-4o-mini)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.environ.get("API_KEY", None),
        help="API key for the model (env API_KEY, default: None)",
    )
    parser.add_argument(
        "--api_base",
        type=str,
        default=os.environ.get("API_BASE", None),
        help="API base for the model (env API_BASE, default: None)",
    )
    
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Override RowMultiplierBlock num_samples (synthetic rows per seed)",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=None,
        help="Only use the first N rows from the seed file",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Cap concurrent LLM calls (passed to Flow.generate / dry_run)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run SDG Hub dry_run on a small subset instead of full generation",
    )
    parser.add_argument(
        "--dry-sample-size",
        type=int,
        default=2,
        help="Rows for dry_run when --dry-run is set",
    )
    parser.add_argument(
        "--drop-seed-columns",
        action="store_true",
        help="Drop seed_source/seed_target from the saved JSON",
    )
    parser.add_argument(
        "--keep-metadata",
        action="store_true",
        help="Write all result columns; default writes only source/target from gen_*",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed logging (DEBUG level)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress bars and non-essential output",
    )
    parser.add_argument(
        "--validate-output",
        action="store_true",
        help="Perform quality checks on generated data (length, nulls, duplicates)",
    )
    args = parser.parse_args()

    # Initialize logger
    global logger
    logger = _setup_logger(verbose=args.verbose, quiet=args.quiet)

    # discover blocks in the SDG Hub Registry
    BlockRegistry.discover_blocks()

    # Log configuration
    logger.info("=" * 60)
    logger.info("SDG Hub Pipeline - Italian PII Synthetic Data Generation")
    logger.info("=" * 60)
    logger.info(f"Seeds: {args.seeds}")
    logger.info(f"Flow: {args.flow}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Max concurrency: {args.max_concurrency or 'default'}")
    logger.info(f"Num samples per seed: {args.num_samples or 'flow default (3)'}")
    logger.info(f"Max seeds: {args.max_seeds or 'all'}")
    logger.info(f"Dry run: {args.dry_run}")
    logger.debug(f"API key configured: {args.api_key is not None}")
    logger.debug(f"API base: {args.api_base or 'default'}")
    logger.debug(f"Drop seed columns: {args.drop_seed_columns}")
    logger.debug(f"Keep metadata: {args.keep_metadata}")

    # resolve the flow path
    flow_path = args.flow.resolve()
    if not flow_path.is_file():
        raise FileNotFoundError(f"Flow YAML not found: {flow_path}")

    # load seeds from JSON file
    seeds_path = args.seeds.resolve()
    if not seeds_path.is_file():
        raise FileNotFoundError(f"Seed JSON not found: {seeds_path}")
    logger.info(f"Loading seeds from {seeds_path}")
    df = _load_seeds(seeds_path, args.max_seeds)
    logger.info(f"Loaded {len(df)} seed rows")
    # check if the seed dataset is empty
    if df.empty:
        raise SystemExit("Seed dataset is empty; nothing to generate.")

    # load the flow from the YAML file
    logger.info(f"Loading SDG flow from {flow_path}")
    flow = Flow.from_yaml(str(flow_path))
    logger.debug(f"Flow metadata: {flow.metadata if hasattr(flow, 'metadata') else 'N/A'}")
    # set the model configuration
    flow.set_model_config(model=args.model, api_key=args.api_key, api_base=args.api_base)
    logger.debug(f"Model configured: {args.model}")

    # set the runtime parameters
    runtime_params = None
    if args.num_samples is not None:
        runtime_params = {
            "expand_seeds": {"num_samples": max(1, args.num_samples)},
        }

    gen_kwargs: dict = {}
    if args.max_concurrency is not None:
        gen_kwargs["max_concurrency"] = args.max_concurrency

    if args.dry_run:
        logger.info(f"Running dry run with {min(args.dry_sample_size, len(df))} samples")
        result = flow.dry_run(
            df,
            sample_size=min(args.dry_sample_size, len(df)),
            runtime_params=runtime_params,
            **gen_kwargs,
        )
        logger.info("Dry run completed successfully")
        logger.debug("Dry run results (excluding dataset):")
        print(json.dumps({k: v for k, v in result.items() if k != "final_dataset"}, indent=2))
        final = result.get("final_dataset")
        if hasattr(final, "to_dict"):
            print(json.dumps(final.to_dict(orient="records")[:5], indent=2, ensure_ascii=False))
        return

    # generate the synthetic pairs by running the flow
    try:
        logger.info(f"Starting generation: {len(df)} seeds × {args.num_samples or 3} samples")
        logger.debug(f"Runtime params: {runtime_params}")
        logger.debug(f"Generation kwargs: {gen_kwargs}")

        if not args.quiet:
            expected_rows = len(df) * (args.num_samples or 3)
            print(f"Generating {len(df)} seeds × {args.num_samples or 3} samples = ~{expected_rows} rows...")

        with tqdm(
            total=None,
            desc="Running SDG pipeline",
            unit=" batches",
            disable=args.quiet,
            bar_format="{desc}: {elapsed} elapsed"
        ) as pbar:
            out = flow.generate(df, runtime_params=runtime_params, **gen_kwargs)
            pbar.update(1)

        logger.info("Generation completed successfully")

    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=args.verbose)
        logger.error("Pipeline interrupted. No output was saved.")

        # Provide actionable guidance
        if "API" in str(e) or "timeout" in str(e).lower():
            logger.error("API error detected. Suggestions:")
            logger.error("  - Check your API key and network connection")
            logger.error("  - Reduce --max-concurrency to avoid rate limits")
            logger.error("  - Try --dry-run first to test the configuration")
        elif "model" in str(e).lower():
            logger.error("Model error detected. Suggestions:")
            logger.error(f"  - Verify model '{args.model}' is available")
            logger.error(f"  - Check API base URL: {args.api_base or 'default'}")

        raise SystemExit(1) from e
    # check if the output is a pandas DataFrame
    if isinstance(out, pd.DataFrame):
        result_df = out
        logger.debug(f"Output is DataFrame with {len(result_df)} rows")
    else:
        result_df = out.to_pandas()
        logger.debug(f"Converted output to DataFrame with {len(result_df)} rows")

    # Validate row count
    expected_count = len(df) * (args.num_samples if args.num_samples else 3)
    if len(result_df) != expected_count:
        logger.warning(
            f"Row count mismatch: expected {expected_count}, got {len(result_df)}"
        )
        logger.warning("Some rows may have failed generation")

    # Run quality validation if requested
    if args.validate_output:
        logger.info("Running output validation checks")

        # Check columns exist first
        if {"gen_source", "gen_target"}.issubset(result_df.columns):
            is_valid, issues = _validate_output(result_df, strict=False, logger=logger)

            if not is_valid:
                logger.error("Output validation failed. Data may be unreliable.")
                if not args.keep_metadata:
                    logger.error("Consider running with --keep-metadata to inspect raw data")
                raise SystemExit("Output validation failed")
            elif issues:
                logger.warning("Validation passed with warnings. Review data quality.")
            else:
                logger.info("Output validation passed: no issues detected")
        else:
            logger.warning("Skipping validation: gen_source/gen_target columns not found")

    logger.debug(f"Processing output columns: {list(result_df.columns)}")

    # check if the output columns are as expected
    if not args.keep_metadata:
        logger.debug("Extracting gen_source and gen_target columns")
        if not {"gen_source", "gen_target"}.issubset(result_df.columns):
            raise SystemExit(
                "Expected columns gen_source and gen_target from the flow output; "
                "use --keep-metadata to inspect raw columns."
            )
        slim = pd.DataFrame(
            {
                "source": result_df["gen_source"],
                "target": result_df["gen_target"],
            }
        )
        if not args.drop_seed_columns:
            logger.debug("Including seed columns in output")
            slim["seed_source"] = result_df.get("seed_source")
            slim["seed_target"] = result_df.get("seed_target")

        # resulting json
        result_df = slim
        logger.info(f"Output schema: {list(result_df.columns)}")
    elif args.drop_seed_columns:
        logger.debug("Dropping seed columns from full output")
        drop_cols = [c for c in ("seed_source", "seed_target") if c in result_df.columns]
        result_df = result_df.drop(columns=drop_cols, errors="ignore")

    # create the output directory if it doesn't exist
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logger.debug(f"Output directory: {args.output.parent}")

    # convert the DataFrame to a list of dictionaries
    records = result_df.to_dict(orient="records")
    logger.info(f"Writing {len(records)} rows to {args.output}")

    # write the records to the output file
    try:
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

        # Add validation summary if validation was enabled
        if args.validate_output and 'gen_source' in result_df:
            logger.info("Validation summary:")
            logger.info(f"  Total rows: {len(records)}")
            logger.info(f"  Unique sources: {result_df['gen_source'].nunique()}")
            logger.info(f"  Avg source length: {result_df['gen_source'].str.len().mean():.1f} chars")
            logger.info(f"  Avg target length: {result_df['gen_target'].str.len().mean():.1f} chars")

        logger.info(f"Successfully wrote {len(records)} rows to {args.output}")

    except IOError as e:
        logger.error(f"File I/O error: {e}")
        logger.error(f"Check permissions and disk space for: {args.output.parent}")
        raise SystemExit(f"Failed to write output: {e}") from e

    except Exception as e:
        logger.error(f"Unexpected error writing output: {e}", exc_info=args.verbose)

        # Save to fallback location
        fallback = Path("/tmp") / f"sdg_output_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
        logger.warning(f"Attempting to save to fallback location: {fallback}")

        try:
            with fallback.open("w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved to fallback location: {fallback}")
            logger.info(f"Please move the file to desired location: {args.output}")
        except Exception as fallback_error:
            logger.error(f"Fallback save also failed: {fallback_error}")
            raise SystemExit("Failed to save output to any location") from e

# RUN!
if __name__ == "__main__":
    main()
