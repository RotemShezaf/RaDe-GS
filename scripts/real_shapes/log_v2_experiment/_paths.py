"""Paths of the Figure-5 replication on a real-shape dataset (plans/plan_smal_log_v2_fig5_2026-12-23.md).

One dataset name (SMAL_r, FAUST_r) fixes every path, so the generators below are copies of
scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/* with only the paths changed:
    mesh root     TrainData/<D>/mesh_multilevel_log_v2
    splits        TrainData/<D>/splits/{train,heldout}.txt (plan_faust_smal_log_v2 decision 6)
    dataset cfg   DataSets/configs/<d>/mesh_multilevel_log_v2_k4/   (d = D lower-case)
    patches       TrainData/datasets/gaussian_patches/<p>_log_v2_k4   (p = smal | faust)
    model cfg     models/configs/<d>/mesh_multilevel_log_v2/combined_<p>_log_v2_k4_<model>.yaml
    checkpoints   checkpoints/<d>/mesh_multilevel_log_v2/<p>_log_v2_k4_<model>/best_model.pth
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PREFIX = {"SMAL_r": "smal", "FAUST_r": "faust"}


class P:
    def __init__(self, dataset: str):
        if dataset not in PREFIX:
            raise SystemExit(f"dataset must be one of {sorted(PREFIX)}, got {dataset!r}")
        self.dataset = dataset
        self.d = dataset.lower()
        self.name = f"{PREFIX[dataset]}_log_v2_k4"
        self.mesh_root = Path("TrainData") / dataset / "mesh_multilevel_log_v2"
        self.splits = ROOT / "TrainData" / dataset / "splits"
        self.shapes_txt = ROOT / "TrainData" / dataset / "shapes.txt"
        self.cfg_dir = ROOT / "DataSets/configs" / self.d / "mesh_multilevel_log_v2_k4"
        self.sources = self.cfg_dir / "gaussian_sources"
        self.selector = self.sources / f"{self.name}_all.txt"
        self.patches = Path("TrainData/datasets/gaussian_patches") / self.name
        self.model_dir = ROOT / "models/configs" / self.d / "mesh_multilevel_log_v2"
        self.ckpt_dir = Path("checkpoints") / self.d / "mesh_multilevel_log_v2"
        self.n_categories = self._n_categories()

    def _n_categories(self) -> int:
        """Number of classes (SMAL_r: species; FAUST_r: subjects) from the `class` column of
        TrainData/<D>/name_map.tsv; the digit-stripping rule on the shape names is the fallback
        (it gives 1 for FAUST_r, whose shapes are all called faust<n>; fixed 2026-12-25)."""
        nm = ROOT / "TrainData" / self.dataset / "name_map.tsv"
        if nm.exists():
            rows = [l.split("\t") for l in nm.read_text().splitlines() if l.strip()]
            head = rows[0]
            if "class" in head:
                c = head.index("class")
                return len({r[c] for r in rows[1:] if len(r) > c})
        return len({s.rstrip("0123456789") for s in self.read_list(self.shapes_txt)})

    @staticmethod
    def read_list(p: Path) -> list[str]:
        return [l.split()[0] for l in Path(p).read_text().splitlines() if l.strip() and not l.startswith("#")]

    def model_cfg(self, model: str) -> Path:
        return self.model_dir / f"combined_{self.name}_{model}.yaml"
