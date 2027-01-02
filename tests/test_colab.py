"""Offline unit tests for scripts/colab.py without network or Colab calls."""

import ast
import hashlib
import importlib.util
import io
import os
import shutil
import stat
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "colab.py"


def _load_colab():
    spec = importlib.util.spec_from_file_location("lsp_colab_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


colab = _load_colab()


def _assignment(endpoint, *, variant="GPU", accelerator="A100", shape="STANDARD"):
    return SimpleNamespace(
        endpoint=endpoint,
        variant=SimpleNamespace(name=variant),
        accelerator=SimpleNamespace(value=accelerator),
        machine_shape=SimpleNamespace(name=shape),
    )


class _FakeContentsClient:
    def __init__(self, existing=()):
        self.existing = list(existing)
        self.uploads = []

    def list_dir(self, path):
        assert path == "content"
        return {"content": [{"name": name} for name in self.existing]}

    def upload(self, local_path, remote_path):
        data = Path(local_path).read_bytes()
        name = remote_path.removeprefix("content/")
        self.uploads.append((remote_path, data))
        self.existing.append(name)


class ColabBundleTests(unittest.TestCase):
    def test_sdk_bundle_is_deterministic_and_includes_expected_files(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        first = tmp / "first.zip"
        second = tmp / "second.zip"
        digest_a = colab.bundle(first, root=ROOT)
        digest_b = colab.bundle(second, root=ROOT)
        self.assertEqual(digest_a, digest_b)
        self.assertEqual(digest_a, hashlib.sha256(first.read_bytes()).hexdigest())
        with zipfile.ZipFile(first) as archive:
            names = set(archive.namelist())
        self.assertIn("pyproject.toml", names)
        self.assertIn("LICENSE", names)
        self.assertIn("NOTICE", names)
        self.assertIn("src/lsp/whitebox.LICENSE", names)
        self.assertIn("src/lsp/__init__.py", names)
        self.assertIn("src/lsp/h3.py", names)
        self.assertIn("src/lsp_client/__init__.py", names)
        self.assertFalse(any(name.startswith("tests/") for name in names))
        self.assertFalse(any(name.startswith("docs/") for name in names))

    def test_sdk_bundle_rejects_symlinks(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fake_root = tmp / "repo"
        (fake_root / "src/lsp").mkdir(parents=True)
        (fake_root / "src/lsp_client").mkdir(parents=True)
        for rel in ("pyproject.toml", "LICENSE", "NOTICE", "src/lsp/whitebox.LICENSE"):
            (fake_root / rel).write_text("ok", encoding="utf-8")
        target = tmp / "outside.py"
        target.write_text("x = 1\n", encoding="utf-8")
        (fake_root / "src/lsp/link.py").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "regular SDK source"):
            colab.bundle(tmp / "out.zip", root=fake_root)

    def test_script_bundle_includes_extras_deterministically_and_rejects_collisions(
        self,
    ):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        entry = tmp / "check_modules.py"
        helper_a = tmp / "probe_memory.py"
        helper_b = tmp / "config.json"
        entry.write_text("print('entry')\n", encoding="utf-8")
        helper_a.write_text("def check(): return 42\n", encoding="utf-8")
        helper_b.write_text('{"ok": true}\n', encoding="utf-8")

        zip1 = tmp / "s1.zip"
        zip2 = tmp / "s2.zip"
        d1, name1 = colab.bundle_scripts(zip1, entry, extras=[helper_a, helper_b])
        d2, name2 = colab.bundle_scripts(
            zip2, entry, extras=[helper_b, helper_a, helper_a]
        )
        self.assertEqual((d1, name1), (d2, name2))
        self.assertEqual(name1, "check_modules.py")
        with zipfile.ZipFile(zip1) as archive:
            self.assertEqual(
                archive.namelist(),
                ["check_modules.py", "config.json", "probe_memory.py"],
            )

        other_dir = tmp / "other"
        other_dir.mkdir()
        colliding = other_dir / "probe_memory.py"
        colliding.write_text("def check(): return 99\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate filename"):
            colab.bundle_scripts(tmp / "bad.zip", entry, extras=[helper_a, colliding])

        symlink = tmp / "sym.py"
        symlink.symlink_to(helper_a)
        with self.assertRaisesRegex(ValueError, "regular file"):
            colab.bundle_scripts(tmp / "sym.zip", entry, extras=[symlink])


class ColabSyncAndRunnerTests(unittest.TestCase):
    def test_parse_args_supports_repeatable_extra_and_pass_through_or_run_args(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = tmp / "check_modules.py"
        helper = tmp / "probe_memory.py"
        extra2 = tmp / "data.json"
        script.write_text("pass\n", encoding="utf-8")
        helper.write_text("pass\n", encoding="utf-8")
        extra2.write_text("{}\n", encoding="utf-8")

        opts = colab.parse_args(
            [
                "--mode",
                "vae",
                "--run",
                str(script),
                "--extra",
                str(helper),
                "--extra",
                str(extra2),
                "--",
                "--source",
                "/content/clip.mp4",
                "--box",
                "0.1",
                "0.2",
                "0.3",
                "0.4",
                "--output",
                "/content/out",
            ]
        )
        self.assertEqual(opts.mode, "vae")
        self.assertEqual(opts.run, script)
        self.assertEqual(opts.extra, [helper, extra2])
        self.assertEqual(
            opts.script_args,
            (
                "--source",
                "/content/clip.mp4",
                "--box",
                "0.1",
                "0.2",
                "0.3",
                "0.4",
                "--output",
                "/content/out",
            ),
        )

        opts2 = colab.parse_args(
            [
                "--run",
                str(script),
                "--extra",
                str(helper),
                "--run-args",
                "--source",
                "/content/clip.mp4",
                "--only",
                "memory",
            ]
        )
        self.assertEqual(
            opts2.script_args, ("--source", "/content/clip.mp4", "--only", "memory")
        )

        for bad in (
            ["--extra", str(helper)],
            ["--", "--source", "/content/clip.mp4"],
            [
                "--run",
                str(script),
                "--run-args",
                "--a",
                "1",
                "--",
                "--b",
                "2",
            ],
        ):
            with (
                self.subTest(bad=bad),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                colab.parse_args(bad)

    def test_run_syncs_script_and_extras_and_injects_file_and_argv_into_runner(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = tmp / "check_modules.py"
        helper = tmp / "probe_memory.py"
        script.write_text(
            "import argparse, runpy, sys\n"
            "from pathlib import Path\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--source', required=True)\n"
            "parser.add_argument('--box', type=float, nargs=4, required=True)\n"
            "parser.add_argument('--output', required=True)\n"
            "args = parser.parse_args()\n"
            "mod = runpy.run_path(str(Path(__file__).with_name('probe_memory.py')))\n"
            "import probe_memory\n"
            "OBSERVED.update(\n"
            "    name=__name__,\n"
            "    file=__file__,\n"
            "    argv=list(sys.argv),\n"
            "    source=args.source,\n"
            "    box=args.box,\n"
            "    output=args.output,\n"
            "    helper_val=mod['check'](lsp_vae),\n"
            "    import_val=probe_memory.check(lsp_vae),\n"
            ")\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        helper.write_text(
            "def check(vae):\n    return f'checked:{vae}'\n",
            encoding="utf-8",
        )
        client = _FakeContentsClient()
        captured = {}

        def fake_runner(cmd, *, input, text, check):
            captured.update(cmd=cmd, program=input, text=text, check=check)
            return SimpleNamespace(returncode=0)

        session = SimpleNamespace(name="lsp-abc123")
        with redirect_stdout(io.StringIO()):
            colab.run(
                session,
                executable="/usr/local/bin/colab",
                config=tmp / "sessions.json",
                mode="vae",
                script=script,
                extras=[helper],
                argv=(
                    "--source",
                    "/content/clip.mp4",
                    "--box",
                    "0.1",
                    "0.2",
                    "0.3",
                    "0.4",
                    "--output",
                    "/content/out",
                ),
                root=ROOT,
                client=client,
                runner=fake_runner,
            )

        self.assertEqual(len(client.uploads), 2)
        sdk_remote, _ = client.uploads[0]
        run_remote, run_zip_bytes = client.uploads[1]
        self.assertRegex(sdk_remote, r"^content/lsp-[0-9a-f]{64}\.zip$")
        self.assertRegex(run_remote, r"^content/lsp-run-[0-9a-f]{64}\.zip$")
        script_digest = hashlib.sha256(run_zip_bytes).hexdigest()
        self.assertEqual(run_remote, f"content/lsp-run-{script_digest}.zip")

        # Verify generated remote snippet is valid Python and sets up prepare + run_script
        # with no local host paths leaked.
        program = captured["program"]
        tree = ast.parse(program)
        defs = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(defs, ["prepare", "run_script"])
        calls = [
            node.value.func.id
            for node in tree.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        ]
        self.assertEqual(calls, ["prepare", "run_script"])
        self.assertIn(f"run_script({script_digest!r}, 'check_modules.py'", program)
        self.assertNotIn(str(tmp), program)

        # Execute run_script offline against the uploaded archive in a temp sandbox.
        archive_dir = tmp / "remote_content"
        base_dir = tmp / "remote_scripts"
        archive_dir.mkdir()
        (archive_dir / f"lsp-run-{script_digest}.zip").write_bytes(run_zip_bytes)

        observed = {}
        old_argv = list(sys.argv)
        old_path = list(sys.path)
        old_file = colab.__file__
        with patch.dict(
            colab.__dict__,
            {"lsp_vae": "mock-fp32-vae", "OBSERVED": observed},
            clear=False,
        ):
            colab.run_script(
                script_digest,
                "check_modules.py",
                (
                    "--source",
                    "/content/clip.mp4",
                    "--box",
                    "0.1",
                    "0.2",
                    "0.3",
                    "0.4",
                    "--output",
                    "/content/out",
                ),
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )
        sys.modules.pop("probe_memory", None)
        expected_target = str((base_dir / script_digest / "check_modules.py").resolve())
        self.assertEqual(observed["name"], "__main__")
        self.assertEqual(observed["file"], expected_target)
        self.assertEqual(observed["argv"][0], expected_target)
        self.assertEqual(observed["source"], "/content/clip.mp4")
        self.assertEqual(observed["box"], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(observed["output"], "/content/out")
        self.assertEqual(observed["helper_val"], "checked:mock-fp32-vae")
        self.assertEqual(observed["import_val"], "checked:mock-fp32-vae")
        # Kernel state restored cleanly after script execution.
        self.assertEqual(sys.argv, old_argv)
        self.assertEqual(sys.path, old_path)
        self.assertEqual(colab.__file__, old_file)

        # Second invocation skips redundant uploads because digests already exist.
        with redirect_stdout(io.StringIO()):
            colab.run(
                session,
                executable="/usr/local/bin/colab",
                config=tmp / "sessions.json",
                mode="vae",
                script=script,
                extras=[helper],
                argv=("--source", "/content/clip.mp4"),
                root=ROOT,
                client=client,
                runner=fake_runner,
            )
        self.assertEqual(len(client.uploads), 2)

    def test_run_script_propagates_nonzero_exit_and_rejects_tampered_archive(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "scripts"
        archive_dir.mkdir()
        script = tmp / "fail.py"
        script.write_text("raise SystemExit(1)\n", encoding="utf-8")
        zip_path = tmp / "bundle.zip"
        digest, entry = colab.bundle_scripts(zip_path, script)
        remote_zip = archive_dir / f"lsp-run-{digest}.zip"
        shutil.copyfile(zip_path, remote_zip)

        old_argv = list(sys.argv)
        with self.assertRaises(SystemExit) as ctx:
            colab.run_script(
                digest,
                entry,
                ("--flag",),
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )
        self.assertEqual(ctx.exception.code, 1)
        self.assertEqual(sys.argv, old_argv)

        remote_zip.write_bytes(remote_zip.read_bytes() + b"tampered")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            colab.run_script(
                digest, entry, base_dir=str(base_dir), archive_dir=str(archive_dir)
            )

    def test_run_script_rejects_unsafe_archive_entries_and_reloads_updated_extras(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "scripts"
        archive_dir.mkdir()

        # Craft an archive with a path-traversal member matching its own digest.
        bad_zip = tmp / "bad.zip"
        with zipfile.ZipFile(bad_zip, "w") as archive:
            archive.writestr("entry.py", "pass\n")
            archive.writestr("../escape.py", "pass\n")
        bad_digest = hashlib.sha256(bad_zip.read_bytes()).hexdigest()
        shutil.copyfile(bad_zip, archive_dir / f"lsp-run-{bad_digest}.zip")
        with self.assertRaisesRegex(ValueError, "unsafe script archive entry"):
            colab.run_script(
                bad_digest,
                "entry.py",
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )

        # Updating a sibling module between runs evicts the stale cached module.
        entry = tmp / "driver.py"
        helper = tmp / "ephemeral_colab_helper.py"
        entry.write_text(
            "import ephemeral_colab_helper\n"
            "RESULTS.append(ephemeral_colab_helper.VALUE)\n",
            encoding="utf-8",
        )
        results = []
        try:
            for value in ("v1", "v2"):
                helper.write_text(f"VALUE = {value!r}\n", encoding="utf-8")
                z = tmp / f"bundle-{value}.zip"
                d, name = colab.bundle_scripts(z, entry, extras=[helper])
                shutil.copyfile(z, archive_dir / f"lsp-run-{d}.zip")
                with patch.dict(colab.__dict__, {"RESULTS": results}, clear=False):
                    colab.run_script(
                        d,
                        name,
                        base_dir=str(base_dir),
                        archive_dir=str(archive_dir),
                    )
        finally:
            sys.modules.pop("ephemeral_colab_helper", None)
        self.assertEqual(results, ["v1", "v2"])

    def test_build_program_without_script_omits_run_script(self):
        program = colab.build_program("a" * 64, "sync")
        tree = ast.parse(program)
        defs = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(defs, ["prepare"])
        self.assertNotIn("run_script", program)


class ColabArchiveHardeningTests(unittest.TestCase):
    def _write_zip(self, path, entries):
        with zipfile.ZipFile(path, "w") as archive:
            for item in entries:
                if len(item) == 2:
                    name, data = item
                    archive.writestr(name, data)
                else:
                    info, data = item
                    archive.writestr(info, data)
        raw = path.read_bytes()
        return hashlib.sha256(raw).hexdigest(), raw

    def test_rejects_invalid_digest_strings(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "base"
        archive_dir.mkdir()
        bad_digests = (
            "",
            "a" * 63,
            "a" * 65,
            "A" * 64,
            "g" * 64,
            "../" + "a" * 61,
            "a" * 32 + "/" + "b" * 31,
            12345,
        )
        for bad in bad_digests:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "invalid SDK digest"):
                    colab.prepare(
                        bad,
                        "sync",
                        base_dir=str(base_dir),
                        archive_dir=str(archive_dir),
                    )
                with self.assertRaisesRegex(ValueError, "invalid script digest"):
                    colab.run_script(
                        bad,
                        "entry.py",
                        base_dir=str(base_dir),
                        archive_dir=str(archive_dir),
                    )
                with self.assertRaisesRegex(ValueError, "invalid SDK digest"):
                    colab.build_program(bad, "sync")
                with self.assertRaisesRegex(ValueError, "invalid script digest"):
                    colab.build_program(
                        "a" * 64,
                        "sync",
                        script_digest=bad,
                        entry_name="entry.py",
                    )

    def test_prepare_and_run_script_reject_symlink_archives(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        outside = tmp / "outside"
        archive_dir = tmp / "content"
        base_dir = tmp / "base"
        outside.mkdir()
        archive_dir.mkdir()

        sdk_real = outside / "sdk.zip"
        sdk_digest, _ = self._write_zip(
            sdk_real,
            [("pyproject.toml", "[project]\nname='x'\n"), ("src/lsp/__init__.py", "")],
        )
        (archive_dir / f"lsp-{sdk_digest}.zip").symlink_to(sdk_real)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.prepare(
                sdk_digest,
                "sync",
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )

        run_real = outside / "run.zip"
        run_digest, _ = self._write_zip(run_real, [("entry.py", "pass\n")])
        (archive_dir / f"lsp-run-{run_digest}.zip").symlink_to(run_real)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.run_script(
                run_digest,
                "entry.py",
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )

    def test_prepare_and_run_script_reject_zip_symlink_members(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "base"
        archive_dir.mkdir()

        link_info = zipfile.ZipInfo("src/lsp/evil_link.py")
        link_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        sdk_zip = tmp / "sdk_link.zip"
        sdk_digest, raw = self._write_zip(
            sdk_zip,
            [("pyproject.toml", "ok"), (link_info, "/etc/passwd")],
        )
        (archive_dir / f"lsp-{sdk_digest}.zip").write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.prepare(
                sdk_digest,
                "sync",
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )
        self.assertFalse((base_dir / sdk_digest / "pyproject.toml").exists())

        script_link = zipfile.ZipInfo("link.py")
        script_link.external_attr = (stat.S_IFLNK | 0o777) << 16
        run_zip = tmp / "run_link.zip"
        run_digest, raw_run = self._write_zip(
            run_zip,
            [("entry.py", "pass\n"), (script_link, "/etc/passwd")],
        )
        (archive_dir / f"lsp-run-{run_digest}.zip").write_bytes(raw_run)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.run_script(
                run_digest,
                "entry.py",
                base_dir=str(base_dir),
                archive_dir=str(archive_dir),
            )
        self.assertFalse((base_dir / run_digest / "entry.py").exists())

    def test_prepare_and_run_script_reject_traversal_and_unsafe_paths(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "base"
        archive_dir.mkdir()

        bad_sdk_names = (
            "../escape.py",
            "src/../../escape.py",
            "/etc/escape.py",
            "src\\evil.py",
            "C:evil.py",
            "C:/evil.py",
        )
        for bad_name in bad_sdk_names:
            with self.subTest(kind="sdk", bad_name=bad_name):
                z = tmp / "bad_sdk.zip"
                digest, raw = self._write_zip(
                    z, [("pyproject.toml", "ok"), (bad_name, "evil\n")]
                )
                (archive_dir / f"lsp-{digest}.zip").write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "unsafe SDK archive entry"):
                    colab.prepare(
                        digest,
                        "sync",
                        base_dir=str(base_dir),
                        archive_dir=str(archive_dir),
                    )
                self.assertFalse((base_dir / digest / "pyproject.toml").exists())

        for bad_name in ("/abs.py", "dir\\evil.py", "C:evil.py", "sub/evil.py"):
            with self.subTest(kind="script", bad_name=bad_name):
                z = tmp / "bad_run.zip"
                digest, raw = self._write_zip(
                    z, [("entry.py", "pass\n"), (bad_name, "evil\n")]
                )
                (archive_dir / f"lsp-run-{digest}.zip").write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "unsafe script archive entry"):
                    colab.run_script(
                        digest,
                        "entry.py",
                        base_dir=str(base_dir),
                        archive_dir=str(archive_dir),
                    )

    def test_prepare_and_run_script_reject_preexisting_symlinks_in_extraction_dir(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        archive_dir.mkdir()
        victim_file = tmp / "victim.txt"
        victim_file.write_text("SAFE_ORIGINAL", encoding="utf-8")
        victim_dir = tmp / "victim_dir"
        victim_dir.mkdir()

        sdk_zip = tmp / "sdk.zip"
        sdk_digest, sdk_raw = self._write_zip(
            sdk_zip,
            [
                ("pyproject.toml", "OVERWRITTEN"),
                ("src/lsp/__init__.py", "OVERWRITTEN"),
            ],
        )
        (archive_dir / f"lsp-{sdk_digest}.zip").write_bytes(sdk_raw)

        # Pre-existing target file symlink inside extraction directory.
        base_file_sym = tmp / "sdk_base_file"
        (base_file_sym / sdk_digest / "src" / "lsp").mkdir(parents=True)
        (base_file_sym / sdk_digest / "src" / "lsp" / "__init__.py").symlink_to(
            victim_file
        )
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.prepare(
                sdk_digest,
                "sync",
                base_dir=str(base_file_sym),
                archive_dir=str(archive_dir),
            )
        self.assertEqual(victim_file.read_text(encoding="utf-8"), "SAFE_ORIGINAL")

        # Pre-existing intermediate directory symlink inside extraction directory.
        base_dir_sym = tmp / "sdk_base_dir"
        (base_dir_sym / sdk_digest).mkdir(parents=True)
        (base_dir_sym / sdk_digest / "src").symlink_to(victim_dir)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.prepare(
                sdk_digest,
                "sync",
                base_dir=str(base_dir_sym),
                archive_dir=str(archive_dir),
            )
        self.assertEqual(list(victim_dir.iterdir()), [])

        # Pre-existing extraction root symlink.
        base_root_sym = tmp / "sdk_base_root"
        base_root_sym.mkdir()
        (base_root_sym / sdk_digest).symlink_to(victim_dir)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.prepare(
                sdk_digest,
                "sync",
                base_dir=str(base_root_sym),
                archive_dir=str(archive_dir),
            )
        self.assertEqual(list(victim_dir.iterdir()), [])

        run_zip = tmp / "run.zip"
        run_digest, run_raw = self._write_zip(run_zip, [("entry.py", "OVERWRITTEN\n")])
        (archive_dir / f"lsp-run-{run_digest}.zip").write_bytes(run_raw)

        # Pre-existing target file symlink in run_script extraction directory.
        scripts_file_sym = tmp / "scripts_file"
        (scripts_file_sym / run_digest).mkdir(parents=True)
        (scripts_file_sym / run_digest / "entry.py").symlink_to(victim_file)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.run_script(
                run_digest,
                "entry.py",
                base_dir=str(scripts_file_sym),
                archive_dir=str(archive_dir),
            )
        self.assertEqual(victim_file.read_text(encoding="utf-8"), "SAFE_ORIGINAL")

        # Pre-existing root symlink in run_script extraction directory.
        scripts_root_sym = tmp / "scripts_root"
        scripts_root_sym.mkdir()
        (scripts_root_sym / run_digest).symlink_to(victim_dir)
        with self.assertRaisesRegex(ValueError, "symlink"):
            colab.run_script(
                run_digest,
                "entry.py",
                base_dir=str(scripts_root_sym),
                archive_dir=str(archive_dir),
            )
        self.assertEqual(list(victim_dir.iterdir()), [])

    def test_prepare_and_run_script_open_zip_from_memory_bytes_only(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "sdk_base"
        scripts_dir = tmp / "scripts_base"
        archive_dir.mkdir()

        sdk_zip = tmp / "sdk_ok.zip"
        sdk_digest, sdk_raw = self._write_zip(
            sdk_zip,
            [
                ("pyproject.toml", "[project]\nname='lsp-test'\n"),
                ("src/lsp_dummy/__init__.py", "OK = 1\n"),
            ],
        )
        (archive_dir / f"lsp-{sdk_digest}.zip").write_bytes(sdk_raw)

        run_zip = tmp / "run_ok.zip"
        run_digest, run_raw = self._write_zip(
            run_zip, [("entry.py", "RAN.append(1)\n")]
        )
        (archive_dir / f"lsp-run-{run_digest}.zip").write_bytes(run_raw)

        opened_sources = []
        real_zipfile = zipfile.ZipFile

        def spy_zipfile(file, *args, **kwargs):
            opened_sources.append(type(file))
            return real_zipfile(file, *args, **kwargs)

        old_env_community = os.environ.get("LSP_H3_COMMUNITY_ONLY")
        old_path = list(sys.path)
        old_lsp_mods = {
            k: v
            for k, v in sys.modules.items()
            if k.partition(".")[0] in ("lsp", "lsp_client")
        }
        old_cache = colab.__dict__.get("_lsp_colab")
        ran = []
        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                patch("zipfile.ZipFile", side_effect=spy_zipfile),
                redirect_stdout(io.StringIO()),
            ):
                colab.prepare(
                    sdk_digest,
                    "sync",
                    base_dir=str(base_dir),
                    archive_dir=str(archive_dir),
                )
            self.assertEqual(os.environ.get("LSP_H3_COMMUNITY_ONLY"), old_env_community)
            with (
                patch("zipfile.ZipFile", side_effect=spy_zipfile),
                patch.dict(colab.__dict__, {"RAN": ran}, clear=False),
            ):
                colab.run_script(
                    run_digest,
                    "entry.py",
                    base_dir=str(scripts_dir),
                    archive_dir=str(archive_dir),
                )
        finally:
            sys.path[:] = old_path
            for k in list(sys.modules):
                if k.partition(".")[0] in ("lsp", "lsp_client", "lsp_dummy"):
                    sys.modules.pop(k, None)
            sys.modules.update(old_lsp_mods)
            if old_cache is None:
                colab.__dict__.pop("_lsp_colab", None)
            else:
                colab.__dict__["_lsp_colab"] = old_cache

        self.assertEqual(opened_sources, [io.BytesIO, io.BytesIO])
        self.assertEqual(
            (base_dir / sdk_digest / "src/lsp_dummy/__init__.py").read_text(
                encoding="utf-8"
            ),
            "OK = 1\n",
        )
        self.assertEqual(ran, [1])


class ColabSafetyInvariantTests(unittest.TestCase):
    def test_select_rejects_zero_or_multiple_gpus_without_endpoint(self):
        cpu_only = [_assignment("ep-cpu", variant="CPU")]
        with self.assertRaises(SystemExit) as empty:
            colab.select([])
        self.assertIn("No GPU was requested", str(empty.exception))
        with self.assertRaises(SystemExit) as no_gpu:
            colab.select(cpu_only)
        self.assertIn("No GPU was requested", str(no_gpu.exception))

        two_gpus = [_assignment("ep-1"), _assignment("ep-2")]
        with self.assertRaises(SystemExit) as multi:
            colab.select(two_gpus)
        self.assertIn("--endpoint", str(multi.exception))

        chosen = colab.select(two_gpus, endpoint="ep-2")
        self.assertEqual(chosen.endpoint, "ep-2")

        one_gpu = [_assignment("ep-only", accelerator="H100"), *cpu_only]
        self.assertEqual(colab.select(one_gpu).endpoint, "ep-only")

    def test_format_error_never_leaks_urls_or_tokens(self):
        secret_url = "https://8080-m-s-secret.colab.googleusercontent.com/api?token=SENSITIVE_TOKEN_12345"
        exc = RuntimeError(f"GET {secret_url} failed with Bearer TOP_SECRET_KEY")
        msg = colab.format_error(exc)
        self.assertIn("RuntimeError", msg)
        self.assertNotIn("https://", msg)
        self.assertNotIn("googleusercontent", msg)
        self.assertNotIn("SENSITIVE_TOKEN_12345", msg)
        self.assertNotIn("TOP_SECRET_KEY", msg)

    def test_attach_never_logs_urls_or_tokens_and_rejects_changed_endpoint(self):
        active = _assignment("m-s-existing-gpu", accelerator="A100")
        secret_session = SimpleNamespace(
            name="lsp-demo",
            endpoint="m-s-existing-gpu",
            accelerator="A100",
            url="https://private-runtime.colab.googleusercontent.com",
            token="SECRET_AUTH_TOKEN",
        )
        fake_store = SimpleNamespace(
            list=lambda: {"lsp-demo": secret_session},
            add=lambda _s: (_ for _ in ()).throw(
                AssertionError("should reuse existing")
            ),
        )
        fake_state = SimpleNamespace(
            config_path="",
            client=SimpleNamespace(list_assignments=lambda: [active]),
            store=fake_store,
            get_session=lambda name: secret_session,
        )
        fake_common = SimpleNamespace(state=fake_state)
        fake_state_mod = SimpleNamespace(
            SessionState=lambda **kw: SimpleNamespace(**kw)
        )

        out = io.StringIO()
        with (
            patch.dict(
                sys.modules,
                {
                    "colab_cli": SimpleNamespace(),
                    "colab_cli.common": fake_common,
                    "colab_cli.state": fake_state_mod,
                },
            ),
            redirect_stdout(out),
        ):
            got = colab.attach(Path("/tmp/config.json"), None)
        self.assertIs(got, secret_session)
        logged = out.getvalue()
        self.assertIn("A100", logged)
        self.assertIn("lsp-demo", logged)
        self.assertNotIn("https://", logged)
        self.assertNotIn("googleusercontent", logged)
        self.assertNotIn("SECRET_AUTH_TOKEN", logged)
        self.assertNotIn("m-s-existing-gpu", logged)

        drifted = SimpleNamespace(
            name="lsp-demo",
            endpoint="m-s-other-gpu",
            accelerator="A100",
        )
        fake_state.get_session = lambda name: drifted
        with (
            patch.dict(
                sys.modules,
                {
                    "colab_cli": SimpleNamespace(),
                    "colab_cli.common": fake_common,
                    "colab_cli.state": fake_state_mod,
                },
            ),
            self.assertRaises(SystemExit) as changed,
        ):
            colab.attach(Path("/tmp/config.json"), None)
        self.assertIn("assignment changed", str(changed.exception))

    def test_prepare_hashes_all_sdk_py_files_and_clears_last_traceback(self):
        src = Path(SCRIPT).read_text(encoding="utf-8")
        self.assertIn('sorted((root / "src/lsp").glob("*.py"))', src)
        self.assertNotIn('("h3.py", "offload.py", "community.py")', src)
        self.assertIn("last_traceback", src)

        # Verify sync reload clears sys.last_traceback on a new SDK digest.
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        archive_dir = tmp / "content"
        base_dir = tmp / "sdk_base"
        archive_dir.mkdir()
        z = tmp / "sdk.zip"
        with zipfile.ZipFile(z, "w") as arc:
            arc.writestr("pyproject.toml", "[project]\nname='lsp-test'\n")
            arc.writestr("src/lsp_dummy_tb/__init__.py", "X = 1\n")
        raw = z.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        (archive_dir / f"lsp-{digest}.zip").write_bytes(raw)

        old_tb = getattr(sys, "last_traceback", None)
        old_path = list(sys.path)
        old_lsp_mods = {
            k: v
            for k, v in sys.modules.items()
            if k.partition(".")[0] in ("lsp", "lsp_client")
        }
        old_cache = colab.__dict__.get("_lsp_colab")
        sentinel = object()
        sys.last_traceback = sentinel
        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                redirect_stdout(io.StringIO()),
            ):
                colab.prepare(
                    digest,
                    "sync",
                    base_dir=str(base_dir),
                    archive_dir=str(archive_dir),
                )
            self.assertIsNone(sys.last_traceback)
        finally:
            if old_tb is None:
                if hasattr(sys, "last_traceback"):
                    delattr(sys, "last_traceback")
            else:
                sys.last_traceback = old_tb
            sys.path[:] = old_path
            for k in list(sys.modules):
                if k.partition(".")[0] in ("lsp", "lsp_client", "lsp_dummy_tb"):
                    sys.modules.pop(k, None)
            sys.modules.update(old_lsp_mods)
            if old_cache is None:
                colab.__dict__.pop("_lsp_colab", None)
            else:
                colab.__dict__["_lsp_colab"] = old_cache


if __name__ == "__main__":
    unittest.main()
