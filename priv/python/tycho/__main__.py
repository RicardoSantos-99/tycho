"""The command `tycho` (`python -m tycho`): the recordings of trainings, from a shell.

    tycho watch runs                  # follow the training in the browser, as it trains
    tycho report runs/mlp.tycho       # its report, in one HTML file
    tycho diagnose runs/mlp.tycho     # what was found in it, as text
    tycho runs runs                   # the trainings recorded in a folder

What reads a recording is the Elixir library, run here as a script: Elixir has to be installed
(https://elixir-lang.org/install.html). The first time, it fetches the library and what it needs
from Hex, the packages of Elixir, and compiles them, which takes about a minute; then it
starts in a second.
"""

import os
import shutil
import subprocess
import sys
import tempfile

from . import __version__

# It takes itself away: this process becomes Elixir's, and is not there to do it.
SCRIPT = """
File.rm_rf(__DIR__)
Mix.install([{:tycho, %s}, {:kino, "~> 0.19"}])
Tycho.CLI.main(System.argv())
"""

NO_ELIXIR = """tycho: this command needs Elixir, which was not found.

Install it (https://elixir-lang.org/install.html): brew install elixir, or your system's package.
Recording needs none of it: the training goes on writing its .tycho file, which can be read later,
or on another machine."""


def source():
    """Where the Elixir library comes from: Hex, or, in a checkout of its repository, there."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    try:
        with open(os.path.join(root, "mix.exs"), encoding="utf-8") as f:
            if "app: :tycho," in f.read():
                return 'path: %s' % quoted(root)
    except OSError:
        pass
    return '"~> %s"' % __version__


def quoted(text):
    """A string of Elixir."""
    return '"%s"' % text.replace("\\", "\\\\").replace('"', '\\"').replace("#{", "\\#{")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    elixir = shutil.which("elixir")
    if elixir is None:
        print(NO_ELIXIR, file=sys.stderr)
        return 1
    script = os.path.join(tempfile.mkdtemp(prefix="tycho-"), "tycho.exs")
    with open(script, "w", encoding="utf-8") as f:
        f.write(SCRIPT % source())
    # Ctrl+C ends it, without the menu of the Erlang shell.
    command = [elixir, "--erl", "+Bd", script, *argv]
    if os.name == "posix":
        # In the place of this process, so that what stops it stops Elixir.
        sys.stdout.flush()
        os.execv(elixir, command)
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
