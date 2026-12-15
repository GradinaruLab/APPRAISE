import json
import logging
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANUAL_REF = "c2811bfc35f00fb7995e6a9db73c33c23afebdb6:Colab_APPRAISE.ipynb"


class ArchivedManualNotebookRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The public guide links to this immutable manual. Exercise it with today's package.
        source = subprocess.run(["git", "show", MANUAL_REF], cwd=REPO_ROOT, capture_output=True)
        if source.returncode and not os.environ.get("CI"):
            raise unittest.SkipTest("Archived manual regression tests require this revision in the Git checkout.")
        source.check_returncode()
        cls.notebook = json.loads(source.stdout)
        cls.cell_sources = ["".join(cell.get("source", [])) for cell in cls.notebook["cells"]]

    def _find_cell(self, expected_text):
        for source in self.cell_sources:
            if expected_text in source:
                return source
        self.fail(f"Could not find notebook cell containing: {expected_text!r}")

    def test_step0_installs_appraise_from_pypi(self):
        self._find_cell("### **0.2 Install APPRAISE package**")
        install_cell = self._find_cell('"https://pypi.org/simple", "appraise==1.5.0"')

        self.assertIn("Install APPRAISE 1.5.0 from PyPI", install_cell)
        self.assertIn("recommended path for the public notebook", install_cell)
        self.assertIn("replace this command with a GitHub install manually", install_cell)
        self.assertIn('"-m", "pip", "install", "-q", "--no-cache-dir"', install_cell)
        self.assertNotIn("git+https://github.com/xz-ding/APPRAISE.git", install_cell)

    def test_step1_backend_selector_lists_new_backends(self):
        source = self._find_cell("modeling_backend = 'colabfold'")
        self.assertIn("['colabfold', 'boltz1', 'chai1', 'openfold3']", source)
        self.assertIn("Boltz-1 uses YAML inputs", source)
        self.assertIn("Chai-1 uses multichain FASTA inputs", source)
        self.assertIn("OpenFold3 uses JSON query files", source)

    def test_step1_passes_backend_into_input_preparation(self):
        source = self._find_cell("get_complex_fastas(")
        self.assertIn("modeling_backend=modeling_backend", source)

        calls = []

        def prepare(**settings):
            calls.append((settings["random_seed"], settings["prepare_receptor_model"]))
            return [], []

        scope = dict(load_peptides=lambda _: (["candidate"], ["AG"]), get_complex_fastas=prepare,
                     csv_file_path="unused", competition_mode="pooled", number_of_groupings=2, square_matrix=True,
                     receptor_name="example", receptor_seq="CG", pool_size=4, folder_path_for_fastas="unused",
                     use_glycine_linker=False, glycine_linker_length=30, random_seed=42,
                     modeling_backend="colabfold", prepare_receptor_model=True)
        for _ in range(2):
            exec(compile(source, "prepare inputs", "exec"), scope)
        self.assertEqual(calls, [(42, True), (43, False)] * 2)

    def test_unselected_modeling_cells_skip_setup_and_execution(self):
        guarded = [source for source in self.cell_sources if source.startswith('if globals().get("modeling_backend"')
                   or '\nif globals().get("modeling_backend"' in source]
        self.assertEqual(len(guarded), 16)
        for source in guarded:
            exec(compile(source, "unselected backend", "exec"), {"modeling_backend": "openfold3"})

    def test_step2_includes_boltz_and_chai_blocks(self):
        boltz_step = self._find_cell("### **Step 2C - Predict structures with Boltz-1**")
        chai_step = self._find_cell("### **Step 2D - Predict structures with Chai-1**")
        boltz_run = self._find_cell("boltz_executable = shutil.which('boltz')")
        chai_run = self._find_cell("chai_executable = shutil.which('chai-lab')")

        self.assertIn("official `boltz predict` CLI", boltz_step)
        self.assertIn("**BETA support:**", boltz_step)
        self.assertIn("official `chai-lab fold` CLI", chai_step)
        self.assertIn("**BETA support:**", chai_step)
        self.assertIn("glob.glob(os.path.join(input_dir, '*.yaml'))", boltz_run)
        self.assertIn("command = [", boltz_run)
        self.assertIn("'predict'", boltz_run)
        self.assertIn("glob.glob(os.path.join(input_dir, '*.fasta'))", chai_run)
        self.assertIn("command = [chai_executable, 'fold']", chai_run)

    def test_step2a_preserves_legacy_alphafold_multimer_flow(self):
        settings = self._find_cell('model_type = "alphafold2_multimer_v2"')
        run_cell = self._find_cell("download_alphafold_params(selected_model_type, Path(default_data_dir))")

        self.assertIn(
            '["alphafold2_multimer_v1", "alphafold2_multimer_v2", "alphafold2_multimer_v3"]',
            settings,
        )
        self.assertIn("keep `modeling_backend='colabfold'` in Step 1.3", self._find_cell("### **Step 2A - Predict structures with AlphaFold-multimer**"))
        self.assertIn("from colabfold.batch import get_queries, run", run_cell)
        self.assertIn("num_relax = 1 if use_amber else 0", run_cell)
        self.assertIn('user_agent="colabfold/appraise-colab"', run_cell)

    def test_colabfold_installer_exercises_template_and_amber_options(self):
        from unittest.mock import patch

        cell = self._find_cell("#@title Install ColabFold dependencies")
        code = compile(cell, "ColabFold installer", "exec")
        for templates, amber in [(True, False), (False, True), (False, False)]:
            with self.subTest(templates=templates, amber=amber):
                with patch("pathlib.Path.write_text") as write_constraints, patch(
                    "importlib.metadata.version", return_value="0.11.1"
                ), patch("subprocess.run") as calls:
                    exec(code, {"use_templates": templates, "use_amber": amber})
                self.assertEqual(write_constraints.call_args.args[0], "jax==0.11.1\njaxlib==0.11.1\n")
                commands = calls.call_args_list
                package = commands[0].args[0][-1]
                self.assertIn("84c27d9cc500489fd9b97545d2325b9d00f251d5", package)
                self.assertEqual("openmm" in package, amber)
                self.assertEqual(any("hhsearch" in repr(call.args[0]) for call in commands[1:]), templates)
                self.assertEqual(any("import openmm" in repr(call.args[0]) for call in commands[1:]), amber)
                self.assertTrue(all(call.kwargs["check"] for call in commands))

    def test_step2b_preserves_legacy_esmfold_flow(self):
        step = self._find_cell("### **Step 2B - Predict structures with ESMFold**")
        install = self._find_cell("Transformers-based ESMFold workflow")
        run_cell = self._find_cell("pdb_filename = result_dir.joinpath(f\"{jobname}_unrelaxed_ptm")

        self.assertIn("select `legacy_engine='ESMFold v1'` in Step 1.3", step)
        self.assertIn("def safe_filename", install)
        self.assertIn("def setup_logging", install)
        self.assertIn("default_data_dir = Path.home() / '.cache' / 'huggingface'", install)
        self.assertIn('tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")', self._find_cell('tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")'))
        self.assertIn("if 'logging_setup' not in globals():", run_cell)
        self.assertIn('with open(pdb_filename,"w") as out:', run_cell)

    def test_legacy_esmfold_reader_skips_unrelated_files(self):
        import ast

        import pandas

        source = self._find_cell("def get_queries(")
        guard = ast.parse(source).body[0]
        reader = ast.Module(body=[node for node in guard.body if isinstance(node, ast.FunctionDef)
                                  and node.name in {"parse_fasta", "get_queries"}], type_ignores=[])
        from typing import List, Optional, Tuple, Union
        scope = dict(Path=Path, pandas=pandas, logger=logging.getLogger(__name__),
                     List=List, Optional=Optional, Tuple=Tuple, Union=Union)
        exec(compile(reader, "ESMFold query reader", "exec"), scope)
        self.assertLess(source.index("logger = logging.getLogger"), source.index("def get_queries("))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "test.fasta").write_text(">test\nAG:CG\n")
            (folder / "unrelated.txt").write_text("Notes")
            self.assertEqual(scope["get_queries"](folder), ([("test", ["AG", "CG"], None)], True))

    def test_step2_guide_mentions_external_openfold3(self):
        source = self._find_cell("**Guide to step 2**")
        self.assertIn("`openfold3` for external OpenFold3 runs followed by Step 3", source)
        self.assertIn("do **not** embed OpenFold3 directly", source)
        self.assertIn("currently **BETA** only", source)

    def test_step3_documents_modern_structure_outputs(self):
        source = self._find_cell("**Guide to Step 3**")
        self.assertIn("nested `.cif` and `.mmcif` outputs", source)
        self.assertIn("currently **BETA**", source)
        notes = self._find_cell("<font color=\"grey\">**Notes:**")
        self.assertIn("Support beyond AlphaFold-multimer and ESMFold is currently **BETA**", notes)
        self.assertIn("usually do **not** need to rename structure outputs", notes)
        self.assertNotIn("14 characters", notes)

    def test_step32_surfaces_structure_discovery_and_script_output(self):
        step32 = self._find_cell("APPRAISE> Found {len(structure_files)} structure files")
        self.assertIn("from appraise.modeling_backends import discover_structure_files", step32)
        self.assertIn("No APPRAISE-compatible structure files were found", step32)
        self.assertIn("except subprocess.CalledProcessError as exc", step32)
        self.assertIn("APPRAISE Step 3.2 failed", step32)
        self.assertIn("capture_output=True", step32)
        self.assertIn("APPRAISE> Step 3.2 completed successfully.", step32)

    def test_step4_reports_empty_database_more_helpfully(self):
        pairwise_cell = self._find_cell("No rows in the selected database match receptor_of_interest")
        self.assertIn("read_appraise_database(database_path)", pairwise_cell)
        self.assertIn("0 peptide variants were detected after parsing model names", pairwise_cell)
        self.assertIn("contains only receptor-only models", pairwise_cell)


if __name__ == "__main__":
    unittest.main()
