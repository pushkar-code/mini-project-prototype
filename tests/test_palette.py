"""
Tests for ml/palette.py's light and dark UI chrome.

This exists because of a real bug: the app's custom CSS originally had only
light-mode hex baked in (h1/h2/h3 forced near-black text with no background
of its own), so on Streamlit's actual dark theme the headings sat dark-text-
on-dark-page — unreadable. These tests check contrast with the WCAG formula,
not by eye, so a future palette edit cannot silently reintroduce that bug.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.palette import PILLS_DARK, PILLS_LIGHT, UI_DARK, UI_LIGHT

AA_NORMAL_TEXT = 4.5   # WCAG 2.1 AA, text under ~18pt / 14pt-bold
AA_LARGE_TEXT = 3.0    # WCAG 2.1 AA, text at or above that size


def _luminance(hex_color: str) -> float:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = lin(r), lin(g), lin(b)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(hex_a: str, hex_b: str) -> float:
    """WCAG 2.1 contrast ratio between two colours, in [1, 21]."""
    la, lb = _luminance(hex_a), _luminance(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def test_light_and_dark_have_the_same_keys():
    assert set(UI_LIGHT) == set(UI_DARK), "a palette is missing a key the other has"
    assert set(PILLS_LIGHT) == set(PILLS_DARK)
    print(f"  {len(UI_LIGHT)} UI keys, {len(PILLS_LIGHT)} pill variants, matched")


def test_text_is_readable_on_both_surfaces():
    """Every text colour against both the page background and the card surface."""
    worst = None
    for name, ui in (("light", UI_LIGHT), ("dark", UI_DARK)):
        for text_key in ("slate_text", "slate_text_2", "slate_text_3"):
            for bg_key in ("slate_bg", "slate_surface"):
                ratio = contrast(ui[text_key], ui[bg_key])
                label = f"{name}:{text_key} on {bg_key}"
                if worst is None or ratio < worst[1]:
                    worst = (label, ratio)
                assert ratio >= AA_NORMAL_TEXT, (
                    f"{label} = {ratio:.2f}, below WCAG AA ({AA_NORMAL_TEXT})"
                )
    print(f"  worst case: {worst[0]} = {worst[1]:.2f} (>= {AA_NORMAL_TEXT} required)")


def test_pill_fill_vs_text_is_readable():
    """Status-pill background vs its own label text, both palettes."""
    worst = None
    for name, pills in (("light", PILLS_LIGHT), ("dark", PILLS_DARK)):
        for kind, (fill, text) in pills.items():
            ratio = contrast(fill, text)
            label = f"{name} pill-{kind}"
            if worst is None or ratio < worst[1]:
                worst = (label, ratio)
            assert ratio >= AA_LARGE_TEXT, f"{label} = {ratio:.2f}, below {AA_LARGE_TEXT}"
    print(f"  worst case: {worst[0]} = {worst[1]:.2f} (>= {AA_LARGE_TEXT} required)")


def test_dark_is_not_just_light_renamed():
    """Catches a copy-paste palette (dark == light, bug hiding as a pass)."""
    assert UI_LIGHT != UI_DARK
    assert PILLS_LIGHT != PILLS_DARK
    print("  dark palette is genuinely distinct from light")


def test_border_is_visible_against_its_surfaces():
    """Borders don't need AA text-contrast, but must not vanish (ratio ~ 1)."""
    MIN_BORDER_CONTRAST = 1.15
    for name, ui in (("light", UI_LIGHT), ("dark", UI_DARK)):
        for bg_key in ("slate_bg", "slate_surface"):
            ratio = contrast(ui["slate_border"], ui[bg_key])
            assert ratio >= MIN_BORDER_CONTRAST, (
                f"{name} border vs {bg_key} = {ratio:.2f}, border would be invisible"
            )
    print(f"  all borders clear {MIN_BORDER_CONTRAST} against both surfaces")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"\n{name}")
                fn()
                print("  PASS")
            except Exception as exc:
                failures += 1
                print(f"  FAIL: {type(exc).__name__}: {exc}")
    print("\n" + ("ALL TESTS PASSED" if not failures else f"{failures} FAILURE(S)"))
    sys.exit(1 if failures else 0)
