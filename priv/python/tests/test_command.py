"""The command `tycho`, up to where Elixir takes over."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import contextlib
import io
import shutil
import unittest
from unittest import mock

from tycho import __main__ as command
from tycho import __version__


class Command(unittest.TestCase):
    def test_without_elixir_it_says_what_is_missing(self):
        said = io.StringIO()
        with mock.patch.object(command.shutil, "which", return_value=None), \
                contextlib.redirect_stderr(said):
            self.assertEqual(command.main(["watch", "runs"]), 1)
        self.assertIn("needs Elixir", said.getvalue())
        self.assertIn("https://elixir-lang.org/install.html", said.getvalue())

    def test_the_library_comes_from_the_checkout_or_from_hex(self):
        self.assertTrue(command.source().startswith('path: "'))
        with mock.patch.object(command, "__file__", "/nowhere/lib/python3/tycho/__main__.py"):
            self.assertEqual(command.source(), '"~> %s"' % __version__)
        self.assertEqual(command.quoted('a "b" \\ #{c}'), '"a \\"b\\" \\\\ \\#{c}"')

    @unittest.skipUnless(os.name == "posix", "another process, elsewhere")
    def test_elixir_takes_the_place_of_this_process(self):
        with mock.patch.object(command.shutil, "which", return_value="/bin/elixir"), \
                mock.patch.object(command.os, "execv") as execv, \
                mock.patch.object(command.subprocess, "call", return_value=0):
            command.main(["watch", "my runs", "--open"])
        path, args = execv.call_args[0]
        self.assertEqual(path, "/bin/elixir")
        self.assertEqual(args[:3] + args[4:],
                         ["/bin/elixir", "--erl", "+Bd", "watch", "my runs", "--open"])
        folder = os.path.dirname(args[3])
        self.addCleanup(shutil.rmtree, folder)
        with open(args[3], encoding="utf-8") as f:
            script = f.read()
        self.assertIn("File.rm_rf(__DIR__)", script)
        self.assertIn("Tycho.CLI.main(System.argv())", script)


if __name__ == "__main__":
    unittest.main()
