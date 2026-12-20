"""Tests for ScreenCapture."""

import os
import subprocess
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from sniptext.capture import ScreenCapture
from sniptext.config import Config


def _make_capture(which_map: dict, config: Optional[Config] = None, env: Optional[dict] = None):
    """Return a ScreenCapture with shutil.which and os.environ stubbed."""
    cfg = config or Config()
    env = env or {}
    with patch("sniptext.capture.shutil.which", side_effect=lambda cmd: which_map.get(cmd)):
        with patch.dict(os.environ, env, clear=True):
            return ScreenCapture(cfg)


class TestDetectDisplayServer:
    def test_explicit_wayland_config(self):
        cap = _make_capture(
            {"slurp": "/usr/bin/slurp", "grim": "/usr/bin/grim"},
            config=Config(display_server="wayland"),
        )
        assert cap.display_server == "wayland"

    def test_explicit_x11_config(self):
        cap = _make_capture({"maim": "/usr/bin/maim"}, config=Config(display_server="x11"))
        assert cap.display_server == "x11"

    def test_auto_detects_wayland_from_env(self):
        cap = _make_capture(
            {"slurp": "/usr/bin/slurp", "grim": "/usr/bin/grim"},
            env={"WAYLAND_DISPLAY": "wayland-0"},
        )
        assert cap.display_server == "wayland"

    def test_auto_detects_x11_without_env(self):
        cap = _make_capture({"maim": "/usr/bin/maim"})
        assert cap.display_server == "x11"


class TestDetectCaptureTools:
    def test_wayland_prefers_slurp_grim(self):
        cap = _make_capture(
            {"slurp": "/usr/bin/slurp", "grim": "/usr/bin/grim", "grimshot": "/usr/bin/grimshot"},
            config=Config(display_server="wayland"),
        )
        assert cap.capture_method == "slurp_grim"

    def test_wayland_falls_back_to_grimshot(self):
        cap = _make_capture(
            {"grimshot": "/usr/bin/grimshot"},
            config=Config(display_server="wayland"),
        )
        assert cap.capture_method == "grimshot"

    @pytest.mark.parametrize(
        "desktop,tool",
        [("ubuntu:GNOME", "gnome-screenshot"), ("KDE", "spectacle"), ("Hyprland", "slurp_grim")],
    )
    def test_each_desktop_uses_the_tool_it_supports(self, desktop, tool):
        names = ("slurp", "grim", "gnome-screenshot", "spectacle")
        cap = _make_capture(
            {name: f"/usr/bin/{name}" for name in names},
            env={"WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": desktop},
        )
        assert cap.capture_method == tool

    def test_wayland_raises_when_no_tool(self):
        with pytest.raises(RuntimeError, match="Wayland screenshot"):
            _make_capture({}, config=Config(display_server="wayland"))

    def test_x11_prefers_maim(self):
        cap = _make_capture(
            {"maim": "/usr/bin/maim", "scrot": "/usr/bin/scrot"},
            config=Config(display_server="x11"),
        )
        assert cap.capture_method == "maim"

    def test_x11_falls_back_to_scrot(self):
        cap = _make_capture({"scrot": "/usr/bin/scrot"}, config=Config(display_server="x11"))
        assert cap.capture_method == "scrot"

    def test_x11_falls_back_to_import(self):
        cap = _make_capture({"import": "/usr/bin/import"}, config=Config(display_server="x11"))
        assert cap.capture_method == "import"

    def test_x11_raises_when_no_tool(self):
        with pytest.raises(RuntimeError, match="X11 screenshot"):
            _make_capture({}, config=Config(display_server="x11"))


class TestCaptureRegion:
    def test_returns_none_when_capture_fails(self):
        cap = _make_capture({"maim": "/usr/bin/maim"}, config=Config(display_server="x11"))
        with patch.object(cap, "_capture_to_file", return_value=False):
            assert cap.capture_region() is None

    def test_returns_array_on_success(self, tmp_path):
        cap = _make_capture({"maim": "/usr/bin/maim"}, config=Config(display_server="x11"))
        img_path = tmp_path / "test.png"
        Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(img_path)

        def fake_capture(path):
            import shutil

            shutil.copy(img_path, path)
            return True

        with patch.object(cap, "_capture_to_file", side_effect=fake_capture):
            result = cap.capture_region()
        assert isinstance(result, np.ndarray)
        assert result.shape[:2] == (10, 10)


class TestCaptureToFile:
    """Tests for _capture_to_file() subprocess dispatch."""

    def _cap(self, method_name, tool):
        cap = _make_capture({tool: f"/usr/bin/{tool}"}, config=Config(display_server="x11"))
        cap.capture_method = method_name
        return cap

    def _run_ok(self):
        m = MagicMock()
        m.returncode = 0
        return m

    def _run_fail(self):
        m = MagicMock()
        m.returncode = 1
        return m

    def test_maim_success(self, tmp_path):
        cap = self._cap("maim", "maim")
        with patch("sniptext.capture.subprocess.run", return_value=self._run_ok()):
            assert cap._capture_to_file(tmp_path / "out.png") is True

    def test_maim_failure(self, tmp_path):
        cap = self._cap("maim", "maim")
        with patch("sniptext.capture.subprocess.run", return_value=self._run_fail()):
            assert cap._capture_to_file(tmp_path / "out.png") is False

    def test_scrot_success(self, tmp_path):
        cap = self._cap("scrot", "scrot")
        with patch("sniptext.capture.subprocess.run", return_value=self._run_ok()):
            assert cap._capture_to_file(tmp_path / "out.png") is True

    def test_import_success(self, tmp_path):
        cap = self._cap("import", "import")
        with patch("sniptext.capture.subprocess.run", return_value=self._run_ok()):
            assert cap._capture_to_file(tmp_path / "out.png") is True

    def test_grimshot_success(self, tmp_path):
        cap = _make_capture(
            {"grimshot": "/usr/bin/grimshot"}, config=Config(display_server="wayland")
        )
        with patch("sniptext.capture.subprocess.run", return_value=self._run_ok()):
            assert cap._capture_to_file(tmp_path / "out.png") is True

    @pytest.mark.parametrize("method", ["gnome-screenshot", "spectacle"])
    def test_desktop_tools_write_to_the_given_file(self, method, tmp_path):
        cap = _make_capture({"maim": "/usr/bin/maim"}, config=Config(display_server="x11"))
        cap.capture_method = method
        result = MagicMock(returncode=0)
        with patch("sniptext.capture.subprocess.run", return_value=result) as run:
            assert cap._capture_to_file(tmp_path / "out.png")
        command = run.call_args[0][0]
        assert command[0] == method and str(tmp_path / "out.png") in command[-1]

    def test_slurp_grim_success(self, tmp_path):
        cap = _make_capture(
            {"slurp": "/usr/bin/slurp", "grim": "/usr/bin/grim"},
            config=Config(display_server="wayland"),
        )
        slurp_result = self._run_ok()
        slurp_result.stdout = "10,20 300x200"
        grim_result = self._run_ok()
        with patch("sniptext.capture.subprocess.run", side_effect=[slurp_result, grim_result]):
            assert cap._capture_to_file(tmp_path / "out.png") is True

    def test_slurp_user_cancel_returns_false(self, tmp_path):
        cap = _make_capture(
            {"slurp": "/usr/bin/slurp", "grim": "/usr/bin/grim"},
            config=Config(display_server="wayland"),
        )
        with patch("sniptext.capture.subprocess.run", return_value=self._run_fail()):
            assert cap._capture_to_file(tmp_path / "out.png") is False

    def test_timeout_returns_false(self, tmp_path):
        cap = self._cap("maim", "maim")
        with patch(
            "sniptext.capture.subprocess.run", side_effect=subprocess.TimeoutExpired("maim", 60)
        ):
            assert cap._capture_to_file(tmp_path / "out.png") is False

    def test_unknown_method_returns_false(self, tmp_path):
        cap = self._cap("maim", "maim")
        cap.capture_method = "unknown_tool"
        assert cap._capture_to_file(tmp_path / "out.png") is False
