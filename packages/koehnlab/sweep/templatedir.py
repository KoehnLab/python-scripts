"""Template directories: whole directory trees (e.g. the input of a TURBOMOLE calculation) that are copied into every case

Text files get their {{ key }} placeholders replaced, as do the names of files and directories. Files that are not valid UTF-8 and files
matching one of the `no_render` patterns are copied unchanged.
"""

import fnmatch
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass
class TemplateFile:
    path: str  # relative to the template directory, separated by '/'
    source: str  # path of the file in the template directory
    text: Optional[str]  # None: to be copied unchanged
    executable: bool = False


@dataclass
class TemplateDirectory:
    files: List[TemplateFile] = field(default_factory=list)
    directories: List[str] = field(
        default_factory=list
    )  # relative paths of all subdirectories (also the empty ones)


def read_template_directory(
    path: str, no_render: Sequence[str] = ()
) -> Tuple[TemplateDirectory, List[str]]:
    """Reads the directory. `no_render` are fnmatch patterns that are matched against the relative path and the file name"""
    template = TemplateDirectory()
    problems: List[str] = []
    if not os.path.isdir(path):
        return template, ["The template directory '%s' does not exist" % path]

    for root, dirs, files in os.walk(path):
        dirs.sort()
        relative_root = os.path.relpath(root, path)
        prefix = (
            "" if relative_root == "." else relative_root.replace(os.sep, "/") + "/"
        )
        for d in dirs:
            if os.path.islink(os.path.join(root, d)):
                problems.append(
                    "Symbolic links to directories are not supported in the template directory: '%s'"
                    % os.path.join(root, d)
                )
        template.directories.extend(prefix + d for d in dirs)
        for name in sorted(files):
            source = os.path.join(root, name)
            relative = prefix + name
            if not os.path.isfile(source):  # e.g. a broken link
                problems.append(
                    "Cannot use '%s' from the template directory (not a regular file)"
                    % source
                )
                continue
            text: Optional[str] = None
            if not any(
                fnmatch.fnmatchcase(relative, p) or fnmatch.fnmatchcase(name, p)
                for p in no_render
            ):
                try:
                    with open(source, encoding="utf-8", newline="") as f:
                        text = f.read()
                except UnicodeDecodeError:
                    text = None
                except OSError as e:
                    problems.append("Cannot read '%s': %s" % (source, e))
                    continue
            template.files.append(
                TemplateFile(relative, source, text, os.access(source, os.X_OK))
            )
    return template, problems
