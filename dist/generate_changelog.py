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
"""Generates a grouped Markdown changelog for GitHub Release metadata."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import pathlib
import re
import subprocess
import sys
from typing import Iterable, Sequence

# Display order of changelog sections.
SECTION_ORDER: tuple[str, ...] = (
    "Release & Packaging",
    "DSLX",
    "XLS[cc]",
    "IR & Optimization Passes",
    "Scheduling",
    "Codegen & Estimators",
    "JIT, Interpreter & Simulation",
    "Solvers & Formal Verification",
    "Tools, Public C API & Visualization",
    "LLVM Integrations",
    "Other & Maintenance",
)

# Priority-ordered path prefix rules used when subject alone is ambiguous.
PATH_PREFIX_RULES: tuple[tuple[str, str], ...] = (
    ("dist/", "Release & Packaging"),
    (".github/workflows/", "Release & Packaging"),
    ("docs_src/releases.md", "Release & Packaging"),
    ("docs_src/releasing.md", "Release & Packaging"),
    ("xls/dslx/", "DSLX"),
    ("xls/contrib/xlscc/", "XLS[cc]"),
    ("xls/scheduling/", "Scheduling"),
    ("xls/codegen_v_1_5/", "Codegen & Estimators"),
    ("xls/codegen/", "Codegen & Estimators"),
    ("xls/estimators/", "Codegen & Estimators"),
    ("xls/synthesis/", "Codegen & Estimators"),
    ("xls/passes/", "IR & Optimization Passes"),
    ("xls/ir/", "IR & Optimization Passes"),
    ("xls/data_structures/", "IR & Optimization Passes"),
    ("xls/jit/", "JIT, Interpreter & Simulation"),
    ("xls/interpreter/", "JIT, Interpreter & Simulation"),
    ("xls/simulation/", "JIT, Interpreter & Simulation"),
    ("xls/tests/", "JIT, Interpreter & Simulation"),
    ("xls/solvers/", "Solvers & Formal Verification"),
    ("xls/fuzzer/", "Solvers & Formal Verification"),
    ("xls/public/", "Tools, Public C API & Visualization"),
    ("xls/tools/", "Tools, Public C API & Visualization"),
    ("xls/dev_tools/", "Tools, Public C API & Visualization"),
    ("xls/visualization/", "Tools, Public C API & Visualization"),
    ("xls/examples/", "Tools, Public C API & Visualization"),
    ("xls/modules/", "Tools, Public C API & Visualization"),
)

# Priority-ordered subject regex rules.
SUBJECT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^Integrate LLVM at\b", re.IGNORECASE), "LLVM Integrations"),
    (re.compile(r"^Automated Code Change\b", re.IGNORECASE), "Other & Maintenance"),
    (re.compile(r"(^|[\[\s/])dslx\b", re.IGNORECASE), "DSLX"),
    (re.compile(r"(^|[\[\s/])(xls\[cc\]|xlscc)\b", re.IGNORECASE), "XLS[cc]"),
    (re.compile(r"^xls/scheduling\b", re.IGNORECASE), "Scheduling"),
    (
        re.compile(r"(\[codegen|^xls/codegen|^xls/estimators|gf180mcu)", re.IGNORECASE),
        "Codegen & Estimators",
    ),
    (
        re.compile(r"(\[opt\]|\[bdd\]|^xls/passes|^xls/ir\b)", re.IGNORECASE),
        "IR & Optimization Passes",
    ),
    (
        re.compile(r"(\[solvers|^xls/solvers|\bZ3\b|\bBitwuzla\b)", re.IGNORECASE),
        "Solvers & Formal Verification",
    ),
    (
        re.compile(r"(\[c_api\]|^xls/public|^xls/tools|^xls/dev_tools)", re.IGNORECASE),
        "Tools, Public C API & Visualization",
    ),
    (
        re.compile(r"(^xls/jit|^xls/interpreter|\bJIT\b)", re.IGNORECASE),
        "JIT, Interpreter & Simulation",
    ),
    (
        re.compile(r"(^dist/|continuous-release|release archive)", re.IGNORECASE),
        "Release & Packaging",
    ),
)

_RECORD_SEP = "\x1e"
_FIELD_SEP = "\x1f"


@dataclass(frozen=True)
class Commit:
  """Represents a single git commit and its modified paths."""

  sha: str
  short_sha: str
  subject: str
  files: tuple[str, ...] = ()


def classify_commit(commit: Commit) -> str:
  """Assigns a commit to a single changelog section."""
  for pattern, section in SUBJECT_RULES:
    if pattern.search(commit.subject):
      return section

  # Fall back to the majority section across touched files.
  counts: dict[str, int] = defaultdict(int)
  for path in commit.files:
    for prefix, section in PATH_PREFIX_RULES:
      if path.startswith(prefix):
        counts[section] += 1
        break

  if counts:
    # Break ties deterministically using SECTION_ORDER.
    order_index = {name: i for i, name in enumerate(SECTION_ORDER)}
    return max(
        counts.keys(),
        key=lambda section: (counts[section], -order_index[section]),
    )

  return "Other & Maintenance"


def parse_git_log(raw_output: str) -> list[Commit]:
  """Parses output of `git log --format=%x1e%H%x1f%h%x1f%s%x1f --name-only`."""
  commits: list[Commit] = []
  for record in raw_output.split(_RECORD_SEP):
    record = record.strip()
    if not record:
      continue
    parts = record.split(_FIELD_SEP)
    if len(parts) < 3:
      continue
    sha = parts[0].strip()
    short_sha = parts[1].strip()
    subject = parts[2].strip()
    rest = parts[3] if len(parts) > 3 else ""
    files = tuple(line.strip() for line in rest.splitlines() if line.strip())
    commits.append(
        Commit(sha=sha, short_sha=short_sha, subject=subject, files=files)
    )
  return commits


def detect_previous_tag(to_ref: str, repo_dir: str | None = None) -> str:
  """Returns the nearest v0.0.0-* tag reachable from `<to_ref>^`, or ''."""
  result = subprocess.run(
      [
          "git",
          "describe",
          "--tags",
          "--abbrev=0",
          "--match=v0.0.0-*",
          f"{to_ref}^",
      ],
      cwd=repo_dir,
      capture_output=True,
      text=True,
      check=False,
  )
  if result.returncode != 0:
    return ""
  return result.stdout.strip()


def read_commits(
    from_tag: str,
    to_ref: str,
    fallback_count: int = 50,
    repo_dir: str | None = None,
) -> list[Commit]:
  """Reads non-merge commits from git history."""
  cmd = [
      "git",
      "log",
      "--no-merges",
      "--name-only",
      f"--format={_RECORD_SEP}%H{_FIELD_SEP}%h{_FIELD_SEP}%s{_FIELD_SEP}",
  ]
  if from_tag:
    cmd.append(f"{from_tag}..{to_ref}")
  else:
    cmd.extend(["-n", str(fallback_count), to_ref])

  result = subprocess.run(
      cmd,
      cwd=repo_dir,
      capture_output=True,
      text=True,
      check=True,
  )
  return parse_git_log(result.stdout)


def format_commit_line(commit: Commit, repo: str | None) -> str:
  """Formats a single commit as a Markdown list item."""
  if repo:
    link = f"[`{commit.short_sha}`](https://github.com/{repo}/commit/{commit.sha})"
  else:
    link = f"`{commit.short_sha}`"
  return f"- {commit.subject} ({link})"


def render_changelog(
    commits: Iterable[Commit],
    *,
    repo: str | None,
    from_tag: str,
    to_tag: str,
    max_chars: int = 120_000,
) -> str:
  """Renders grouped Markdown release notes within GitHub's body size limit."""
  commit_list = list(commits)
  grouped: dict[str, list[Commit]] = defaultdict(list)
  for commit in commit_list:
    grouped[classify_commit(commit)].append(commit)

  lines: list[str] = ["## What's Changed", ""]
  count = len(commit_list)
  noun = "commit" if count == 1 else "commits"
  if from_tag:
    lines.append(f"_{count} {noun} since `{from_tag}`._")
  else:
    lines.append(f"_{count} recent {noun}._")
  lines.append("")

  for section in SECTION_ORDER:
    items = grouped.get(section)
    if not items:
      continue
    lines.append(f"### {section} ({len(items)})")
    lines.append("")
    for commit in items:
      lines.append(format_commit_line(commit, repo))
    lines.append("")

  footer_lines: list[str] = []
  if repo:
    if from_tag and to_tag:
      footer_lines.append(
          f"**Full Changelog**: https://github.com/{repo}/compare/{from_tag}...{to_tag}"
      )
    elif to_tag:
      footer_lines.append(
          f"**Full Changelog**: https://github.com/{repo}/commits/{to_tag}"
      )

  footer = "\n".join(footer_lines)
  body = "\n".join(lines).rstrip()
  full_text = f"{body}\n\n{footer}\n" if footer else f"{body}\n"

  if len(full_text) <= max_chars:
    return full_text

  notice = "\n\n_(Changelog truncated to fit GitHub Release size limits.)_"
  suffix = f"{notice}\n\n{footer}\n" if footer else f"{notice}\n"
  budget = max(0, max_chars - len(suffix))
  trimmed = body[:budget].rsplit("\n", 1)[0].rstrip()
  return f"{trimmed}{suffix}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses CLI arguments."""
  parser = argparse.ArgumentParser(
      description="Generate grouped Markdown changelog for a GitHub Release."
  )
  parser.add_argument(
      "--repo",
      default="",
      help="GitHub repository in owner/repo format (used for links).",
  )
  parser.add_argument(
      "--from-tag",
      default="",
      help=(
          "Previous release tag. If omitted, auto-detects the nearest"
          " v0.0.0-* tag before --to-ref."
      ),
  )
  parser.add_argument(
      "--to-ref",
      default="HEAD",
      help="Git ref for the upper bound of the changelog (default: HEAD).",
  )
  parser.add_argument(
      "--to-tag",
      default="",
      help="Release tag name to use in the Full Changelog link.",
  )
  parser.add_argument(
      "--fallback-count",
      type=int,
      default=50,
      help="Max commits to include when no previous tag exists.",
  )
  parser.add_argument(
      "--max-chars",
      type=int,
      default=120_000,
      help="Maximum output length in characters (default: 120000).",
  )
  parser.add_argument(
      "--output",
      default="-",
      help="Output file path, or '-' for stdout (default: '-').",
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  from_tag = args.from_tag.strip()
  if not from_tag:
    from_tag = detect_previous_tag(args.to_ref)
  to_tag = args.to_tag.strip() or args.to_ref

  commits = read_commits(
      from_tag=from_tag,
      to_ref=args.to_ref,
      fallback_count=args.fallback_count,
  )
  markdown = render_changelog(
      commits,
      repo=args.repo.strip() or None,
      from_tag=from_tag,
      to_tag=to_tag,
      max_chars=args.max_chars,
  )

  if args.output == "-":
    sys.stdout.write(markdown)
  else:
    pathlib.Path(args.output).write_text(markdown, encoding="utf-8")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
