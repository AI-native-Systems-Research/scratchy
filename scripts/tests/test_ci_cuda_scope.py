"""scripts/ci-cuda-scope.sh: the CUDA job is skipped only for a diff confined to crates outside the
CUDA workspace's graph, and runs for everything else (it fails closed)."""

import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci-cuda-scope.sh"


def scope(*paths):
    out = subprocess.run(
        [str(SCRIPT), "files"],
        input="".join(p + "\n" for p in paths),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    return out.stdout.strip()


class CudaScope(unittest.TestCase):
    def test_a_crate_cuda_builds_on_runs_the_job(self):
        # Two crates outside any hand list: the CLI core and the TLS client, both in the lock's graph.
        for path in (
            "backends/cuda/crates/worker/src/serving.rs",
            "crates/cli/scr/src/run.rs",
            "crates/core/tls/src/lib.rs",
            "crates/serving/api/src/engine.rs",
        ):
            self.assertEqual(scope(path), "cuda=true", path)

    def test_a_file_in_no_crate_runs_the_job(self):
        for path in (
            "clippy.toml",
            "Cargo.lock",
            ".github/workflows/rust.yml",
            "docs/BUILD.md",
            "backends/cuda/kernels/gemm_fp8.cu",
            "backends/cuda/Cargo.lock",
        ):
            self.assertEqual(scope(path), "cuda=true", path)

    def test_crates_outside_the_graph_skip_it(self):
        self.assertEqual(
            scope("crates/targets/metal/src/lib.rs", "backends/spyre/crates/compiler/src/bake.rs"),
            "cuda=false",
        )

    def test_one_file_in_the_graph_runs_it_beside_others(self):
        self.assertEqual(
            scope("crates/targets/metal/src/lib.rs", "crates/compiler/subtile/src/lib.rs"),
            "cuda=true",
        )

    def test_no_files_runs_it(self):
        self.assertEqual(scope(), "cuda=true")


if __name__ == "__main__":
    unittest.main()
