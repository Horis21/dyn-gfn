"""Epidemic benchmark: one (method, grid cell, seed) run, or a Hydra multirun over a
grid. See the README ("Epidemic benchmark") and docs/epidemic_extension.md.

    python benchmark.py                               # one run (quick settings)
    python benchmark.py -m grid=quick                 # quick grid, CPU, minutes
    python benchmark.py -m grid=full launcher=mila_cluster   # full grid on SLURM
    python benchmark_report.py logs/benchmark/multiruns/<name>/<date>
"""

import dotenv
import hydra
from omegaconf import DictConfig

dotenv.load_dotenv(override=True)


@hydra.main(config_path="configs/", config_name="benchmark.yaml", version_base="1.2")
def main(config: DictConfig):
    from src.eval.epidemic_benchmark import run_benchmark

    table = run_benchmark(config)
    final = table[table["t"] == table["t"].max()].set_index("metric")["value"]
    # the value returned to Hydra (e.g. for a sweeper): expected SHD at the last t
    return float(final.get("shd_all", float("nan")))


if __name__ == "__main__":
    main()
