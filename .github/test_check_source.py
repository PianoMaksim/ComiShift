"""Exercise the source guard in throwaway repositories with synthetic files."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class SourceCheckTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        subprocess.run(["git", "init", "-q", "--template="], cwd=self.root, check=True)
        folder = self.root / ".github"
        folder.mkdir()
        shutil.copyfile(Path(__file__).with_name("check_source.py"), folder / "check_source.py")

    def stage(self, name, text="example"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        subprocess.run(["git", "add", "-f", "--", name], cwd=self.root, check=True)
        return path

    def check(self, expected):
        result = subprocess.run(
            [sys.executable, ".github/check_source.py"], cwd=self.root,
            env=dict(os.environ, GITHUB_ACTIONS="true", PYTHONUTF8="1"),
            capture_output=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        return result.stderr

    def test_source_and_existing_resource_paths_pass(self):
        self.stage("tools/example.py")
        self.stage("app/resources/themes.json", "{}")
        self.stage("app/resources/icons/cursor_rotate_0.png")
        self.check(0)

    def test_private_and_force_added_files_fail_without_printing_paths(self):
        self.stage(".gitignore", "*.private")
        self.stage("sample.private")
        self.stage("工程/示例/台词.txt")
        self.stage("sample.jpg")
        self.stage("sample.gguf")
        report = self.check(1)
        self.assertIn("tracked despite .gitignore: 1", report)
        self.assertIn("private data or unapproved asset: 3", report)
        self.assertNotIn("sample", report)
        self.assertNotIn("示例", report)

    def test_only_staged_content_is_checked_and_secrets_are_redacted(self):
        token = "ghp_" + "x" * 36
        path = self.stage("example.txt", token)
        path.write_text("clean working copy", encoding="utf-8")
        report = self.check(1)
        self.assertIn("possible personal path or credential: 1", report)
        self.assertNotIn(token, report)
        self.stage("example.txt", "clean")
        path.write_text(token, encoding="utf-8")
        self.check(0)
