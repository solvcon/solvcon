# Copyright (c) 2020, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import os
import unittest

import solvcon


class CommandLineInfoTC(unittest.TestCase):

    def setUp(self):
        self.cmdline = solvcon.ProcessInfo.instance.command_line

    def test_populated(self):
        if "pilot" in solvcon.clinfo.executable_basename:
            self.assertTrue(self.cmdline.populated)
            self.assertNotEqual(len(self.cmdline.populated_argv), 0)
        else:
            self.assertFalse(self.cmdline.populated)


class MetalTC(unittest.TestCase):

    # Github Actions macos-12 does not support GPU yet.
    @unittest.skipUnless(solvcon.METAL_BUILT and "TEST_METAL" in os.environ,
                         "Metal is not built")
    def test_metal_status(self):
        self.assertEqual(True, solvcon.metal_running())

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
