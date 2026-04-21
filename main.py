#!/usr/bin/env python3
"""Run the SDG Hub pipeline to synthesize Italian PII anonymization pairs.

Loads seed JSON with {"source","target"} rows, expands each seed, calls an LLM via
sdg-hub, and writes JSON whose primary fields are ``source`` / ``target`` (unless
``--keep-metadata`` is set).
"""

try:
    import argparse
    import json
    import os
    from pathlib import Path

    # for DataFrame operations
    import pandas as pd

    # for SDG Hub operations
    from sdg_hub import BlockRegistry, Flow

except ImportError:
    print("sdg_hub is not installed. Please install it using the following command:")
    print("pip install sdg-hub")
    exit(1)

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
    args = parser.parse_args()

    # discover blocks in the SDG Hub Registry
    BlockRegistry.discover_blocks()

    # resolve the flow path
    flow_path = args.flow.resolve()
    if not flow_path.is_file():
        raise FileNotFoundError(f"Flow YAML not found: {flow_path}")

    # load seeds from JSON file
    seeds_path = args.seeds.resolve()
    if not seeds_path.is_file():
        raise FileNotFoundError(f"Seed JSON not found: {seeds_path}")
    df = _load_seeds(seeds_path, args.max_seeds)
    # check if the seed dataset is empty
    if df.empty:
        raise SystemExit("Seed dataset is empty; nothing to generate.")

    # load the flow from the YAML file
    flow = Flow.from_yaml(str(flow_path))
    # set the model configuration
    flow.set_model_config(model=args.model, api_key=args.api_key, api_base=args.api_base)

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
        result = flow.dry_run(
            df,
            sample_size=min(args.dry_sample_size, len(df)),
            runtime_params=runtime_params,
            **gen_kwargs,
        )
        print(json.dumps({k: v for k, v in result.items() if k != "final_dataset"}, indent=2))
        final = result.get("final_dataset")
        if hasattr(final, "to_dict"):
            print(json.dumps(final.to_dict(orient="records")[:5], indent=2, ensure_ascii=False))
        return

    # generate the synthetic pairs by running the flow
    out = flow.generate(df, runtime_params=runtime_params, **gen_kwargs)
    # check if the output is a pandas DataFrame
    if isinstance(out, pd.DataFrame):
        result_df = out
    else:
        result_df = out.to_pandas()

    # check if the output columns are as expected
    if not args.keep_metadata:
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
        if args.drop_seed_columns:
            slim["seed_source"] = result_df.get("seed_source")
            slim["seed_target"] = result_df.get("seed_target")
        
        # resulting json
        result_df = slim
    elif args.drop_seed_columns:
        drop_cols = [c for c in ("seed_source", "seed_target") if c in result_df.columns]
        result_df = result_df.drop(columns=drop_cols, errors="ignore")

    # create the output directory if it doesn't exist
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # convert the DataFrame to a list of dictionaries
    records = result_df.to_dict(orient="records")
    # write the records to the output file
    try:
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    except Exception as e:
        raise ValueError(f"Failed to write to {args.output}: {e}")
 
    # done.
    print(f"Wrote {len(records)} rows to {args.output}")

# RUN!
if __name__ == "__main__":
    main()
