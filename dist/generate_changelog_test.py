#!/usr/bin/env python3
# Copyright 2026 The XLS Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for dist/generate_changelog.py."""

import unittest

import generate_changelog as gc


class GenerateChangelogTest(unittest.TestCase):

  def test_classify_by_subject_and_paths(self):
    cases = [
        (
            gc.Commit(
                sha="a" * 40,
                short_sha="aaaaaaa",
                subject="Integrate LLVM at llvm/llvm-project@51ff0e04f4bb",
                files=("dependency_support/llvm/llvm.bzl",),
            ),
            "LLVM Integrations",
        ),
        (
            gc.Commit(
                sha="b" * 40,
                short_sha="bbbbbbb",
                subject="[DSLX] Add derived Default trait for structs",
                files=("xls/dslx/type_system/typecheck_module.cc",),
            ),
            "DSLX",
        ),
        (
            gc.Commit(
                sha="c" * 40,
                short_sha="ccccccc",
                subject="Derive pipelined register names from Register::name().",
                files=("xls/codegen_v_1_5/pipeline_register_insertion_pass.cc",),
            ),
            "Codegen & Estimators",
        ),
        (
            gc.Commit(
                sha="d" * 40,
                short_sha="ddddddd",
                subject="Automated Code Change",
                files=("xls/passes/BUILD", "xls/ir/BUILD"),
            ),
            "Other & Maintenance",
        ),
        (
            gc.Commit(
                sha="e" * 40,
                short_sha="eeeeeee",
                subject="Package libxls.so in release archive",
                files=("dist/BUILD", "xls/public/BUILD"),
            ),
            "Release & Packaging",
        ),
    ]
    for commit, expected in cases:
      with self.subTest(subject=commit.subject):
        self.assertEqual(gc.classify_commit(commit), expected)

  def test_parse_git_log(self):
    raw = (
        "\x1e"
        + "1" * 40
        + "\x1f1111111\x1fFirst commit\x1f\n"
        + "dist/BUILD\nxls/public/BUILD\n\n"
        + "\x1e"
        + "2" * 40
        + "\x1f2222222\x1fSecond commit\x1f\n"
        + "xls/dslx/fmt/ast_fmt.cc\n"
    )
    commits = gc.parse_git_log(raw)
    self.assertEqual(len(commits), 2)
    self.assertEqual(commits[0].short_sha, "1111111")
    self.assertEqual(commits[0].files, ("dist/BUILD", "xls/public/BUILD"))
    self.assertEqual(commits[1].subject, "Second commit")
    self.assertEqual(commits[1].files, ("xls/dslx/fmt/ast_fmt.cc",))

  def test_render_changelog_groups_and_compare_link(self):
    commits = [
        gc.Commit("1" * 40, "1111111", "Integrate LLVM at abc", ()),
        gc.Commit("2" * 40, "2222222", "[DSLX] Fix parser", ("xls/dslx/a.cc",)),
        gc.Commit("3" * 40, "3333333", "xls/passes: Fix opt", ("xls/passes/a.cc",)),
    ]
    md = gc.render_changelog(
        commits,
        repo="proppy/xls",
        from_tag="v0.0.0-100-g0000000",
        to_tag="v0.0.0-103-g3333333",
    )
    self.assertIn("_3 commits since `v0.0.0-100-g0000000`._", md)
    self.assertIn("### DSLX (1)", md)
    self.assertIn("### IR & Optimization Passes (1)", md)
    self.assertIn("### LLVM Integrations (1)", md)
    self.assertLess(md.index("### DSLX"), md.index("### LLVM Integrations"))
    self.assertIn(
        "**Full Changelog**:"
        " https://github.com/proppy/xls/compare/v0.0.0-100-g0000000...v0.0.0-103-g3333333",
        md,
    )

  def test_render_changelog_truncates_preserving_footer(self):
    commits = [
        gc.Commit(f"{i:040x}", f"{i:07x}", f"[DSLX] Commit number {i}", ())
        for i in range(50)
    ]
    md = gc.render_changelog(
        commits,
        repo="proppy/xls",
        from_tag="v0.0.0-1-g0000001",
        to_tag="v0.0.0-50-g0000050",
        max_chars=400,
    )
    self.assertLessEqual(len(md), 400)
    self.assertIn("Changelog truncated", md)
    self.assertIn(
        "https://github.com/proppy/xls/compare/v0.0.0-1-g0000001...v0.0.0-50-g0000050",
        md,
    )


if __name__ == "__main__":
  unittest.main()
