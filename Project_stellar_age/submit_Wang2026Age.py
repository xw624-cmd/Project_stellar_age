#!/usr/bin/env python3
"""Generate and run all twelve independent CAPPIBARAS fits locally.
"""

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path

import yaml

# Allow this script to run from Project_stellar_age/.
CAPPIBARAS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAPPIBARAS_ROOT))

from config import CAPPIBARAS_PATH, OUTPUT_PATH


AGE_WEIGHTS = ("lightW", "massW")
POPULATIONS = ("young", "old")
RUNS = [(mass_bin, age_weight, population)
        for age_weight in AGE_WEIGHTS
        for mass_bin in range(3)
        for population in POPULATIONS]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--template",
        default="Wang2026Age",
        help="Base YAML name in CAPPIBARAS/yamls (without .yaml)",
    )
    p.add_argument("--job-prefix", default="Wang2026Age_gnfw")
    p.add_argument("--threads-per-fit", type=int, default=2)
    p.add_argument("--age-weight", choices=["all", *AGE_WEIGHTS], default="all")
    p.add_argument("--profile-file", help="Override path to stellar_age_cap_results.npz")
    p.add_argument("--catalog-file", help="Override original FIREFLY catalog path")
    p.add_argument("--beam-file", help="Override beam path (see MapData convention)")
    p.add_argument("--max-concurrent", type=int, default=6,
                   help="Maximum simultaneous fits (default: 6)")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def load_template(name):
    path = Path(CAPPIBARAS_PATH) / "yamls" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path) as f:
        doc = yaml.safe_load(f)
    if len(doc.get("likelihood", {})) != 1:
        raise ValueError("Template must contain exactly one likelihood")
    return path, doc


def make_run_yaml(template_doc, mass_bin, age_weight, population, out_path):
    doc = copy.deepcopy(template_doc)
    _, like = next(iter(doc["likelihood"].items()))
    new_name = f"Wang2026Age_{age_weight}_bin{mass_bin}_{population}"

    for key in ("Measurement", "TargetData"):
        like[key]["mass_bin"] = int(mass_bin)
        like[key]["age_weight"] = age_weight
        like[key]["population"] = population
    doc["likelihood"] = {new_name: like}

    with open(out_path, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)


def main():
    args = parse_args()
    if args.threads_per_fit < 1:
        raise ValueError("--threads-per-fit must be >= 1")

    if args.max_concurrent < 1:
        raise ValueError("--max-concurrent must be >= 1")
    runs = [r for r in RUNS if args.age_weight == "all" or r[1] == args.age_weight]
    template_path, template_doc = load_template(args.template)
    like = next(iter(template_doc["likelihood"].values()))
    profile = Path(args.profile_file or like["Measurement"]["profile_file"]).expanduser().resolve()
    catalog = Path(args.catalog_file or like["TargetData"]["catalog_file"]).expanduser().resolve()
    beam = Path(args.beam_file or template_doc["shared"]["MapData"]["beam_file"]).expanduser().resolve()
    like["Measurement"]["profile_file"] = str(profile)
    like["TargetData"]["profile_file"] = str(profile)
    like["TargetData"]["catalog_file"] = str(catalog)
    template_doc["shared"]["MapData"]["beam_file"] = str(beam)
    for label, path in (("Profile NPZ", profile), ("FIREFLY catalog", catalog), ("Beam", beam)):
        print(f"{label}: {path}")
        if not path.is_file():
            if args.dry_run:
                print(f"  WARNING: missing file: {path}")
            else:
                raise FileNotFoundError(path)

    papers_file = Path(CAPPIBARAS_PATH) / "Models" / "Papers" / "Wang2026Age.py"
    if not papers_file.exists():
        raise FileNotFoundError(
            f"{papers_file} is missing. Copy Wang2026Age.py there before running."
        )

    runchains = Path(CAPPIBARAS_PATH) / "runchains.py"
    if not runchains.exists():
        raise FileNotFoundError(runchains)

    # runchains.py uses OUTPUT_PATH/job_name and force=True, but refusing to
    # reuse an existing run directory avoids accidentally mixing old/new chains.
    collisions = []
    for mass_bin, age_weight, population in runs:
        job = f"{args.job_prefix}_{age_weight}_b{mass_bin}_{population}"
        if (Path(OUTPUT_PATH) / job).exists():
            collisions.append(str(Path(OUTPUT_PATH) / job))
    if collisions:
        raise FileExistsError(
            "Existing run directories found. Use a new --job-prefix or move/remove "
            "these first:\n  " + "\n  ".join(collisions)
        )

    generated = []
    for mass_bin, age_weight, population in runs:
        yaml_stem = f"{args.job_prefix}_{age_weight}_b{mass_bin}_{population}"
        yaml_path = Path(CAPPIBARAS_PATH) / "yamls" / f"{yaml_stem}.yaml"
        make_run_yaml(template_doc, mass_bin, age_weight, population, yaml_path)
        generated.append((mass_bin, age_weight, population, yaml_stem, yaml_path))

    print(f"Template: {template_path}")
    print(f"Generated {len(generated)} independent YAMLs:")
    for _, _, _, stem, path in generated:
        print(f"  {stem}: {path}")

    commands = []
    for mass_bin, age_weight, population, yaml_stem, _ in generated:
        job_name = f"{args.job_prefix}_{age_weight}_b{mass_bin}_{population}"
        cmd = [sys.executable, str(runchains), job_name, yaml_stem]
        commands.append((job_name, cmd))
        print("\nCommand:", " ".join(cmd))

    if args.dry_run:
        print("\nDry run only; no fits were started.")
        return

    env = os.environ.copy()
    nthread = str(args.threads_per_fit)
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = nthread

    failures = []
    print(f"\nStarting {len(commands)} fits (up to {args.max_concurrent} concurrently)...")
    # Keep the original subprocess/logging approach, in bounded batches.
    for start in range(0, len(commands), args.max_concurrent):
        processes = []
        try:
            for job_name, cmd in commands[start:start + args.max_concurrent]:
                run_dir = Path(OUTPUT_PATH) / job_name
                run_dir.mkdir(parents=True, exist_ok=False)
                stdout_path = run_dir / "stdout.log"
                stderr_path = run_dir / "stderr.log"
                with open(stdout_path, "w") as stdout, open(stderr_path, "w") as stderr:
                    proc = subprocess.Popen(cmd, cwd=str(CAPPIBARAS_PATH), env=env,
                                            stdout=stdout, stderr=stderr)
                processes.append((job_name, proc, stderr_path))
                print(f"  started {job_name} (PID {proc.pid})", flush=True)
            for job_name, proc, stderr_path in processes:
                returncode = proc.wait()
                if returncode == 0:
                    print(f"  completed {job_name}")
                else:
                    failures.append((job_name, returncode, stderr_path))
                    print(f"  FAILED {job_name} (exit {returncode}); see {stderr_path}")
        except BaseException:
            for _, proc, _ in processes:
                if proc.poll() is None:
                    proc.terminate()
            for _, proc, _ in processes:
                proc.wait()
            raise

    if failures:
        details = "\n".join(
            f"  {job}: exit {code}, stderr={path}"
            for job, code, path in failures
        )
        raise RuntimeError(f"One or more fits failed:\n{details}")

    print(f"\nAll selected fits completed. Outputs are under: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
