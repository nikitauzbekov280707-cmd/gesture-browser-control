import unittest
from unittest.mock import Mock, patch

import app


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.desktop = Mock()
        self.controller = app.Controller(self.desktop)

    def hold(self, name, now=0):
        for _ in range(app.STABLE_FRAMES):
            self.controller.update(name, now)

    def test_interrupt_resets_stability(self):
        for gesture in ["fist", "fist", None, "fist"]:
            self.controller.update(gesture, 0)
        self.desktop.click.assert_not_called()

    def test_click_cooldown(self):
        self.hold("fist")
        self.hold("fist", 0.1)
        self.desktop.click.assert_called_once()
        self.hold("fist", 1)
        self.assertEqual(self.desktop.click.call_count, 2)

    def test_pause_and_resume(self):
        self.hold("palm")
        self.hold("like", 2)
        self.hold("one", 3)
        self.assertFalse(self.desktop.mock_calls)
        self.hold("palm", 4)
        self.hold("like", 6)
        self.desktop.press.assert_called_once_with("enter")

    def test_tabs(self):
        self.hold("peace")
        self.desktop.hotkey.assert_called_with("ctrl", "tab")
        self.hold("call", 2)
        self.desktop.hotkey.assert_called_with("ctrl", "shift", "tab")

    def test_scroll_direction_and_cap(self):
        self.hold("one")
        self.desktop.scroll.assert_called_once_with(app.SCROLL_MIN_AMOUNT)
        self.controller.update("one", 5)
        self.desktop.scroll.assert_called_with(app.SCROLL_MAX_AMOUNT)
        self.hold("dislike", 6)
        self.desktop.scroll.assert_called_with(-app.SCROLL_MIN_AMOUNT)

    def test_preview_skips_capture(self):
        self.controller = app.Controller()
        with patch("app.Path.mkdir") as mkdir:
            self.hold("take_picture")
            mkdir.assert_not_called()

    def test_screen_bounds(self):
        self.assertEqual(
            app.map_camera_to_screen(640, 480, 640, 480, 1920, 1080), (1919, 1079)
        )
        self.assertEqual(app.map_camera_to_screen(0, 0, 640, 480, 1920, 1080), (0, 0))

    def test_cursor_filter(self):
        self.assertEqual(app.median_point([(1, 2), (2, 3), (400, 500)]), (2, 3))
        self.assertEqual(app.limit_step(30, 40, 0, 0, 10), (6, 8))
