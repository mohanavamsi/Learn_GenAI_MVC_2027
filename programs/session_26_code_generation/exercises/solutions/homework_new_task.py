"""Session 26 homework - solution: the kind of code + tests a good agent run should produce."""
from datetime import date


def parse_date(text: str) -> date:
    """Accept DD/MM/YYYY or YYYY-MM-DD."""
    text = text.strip()
    if "-" in text:
        y, m, d = map(int, text.split("-"))
    else:
        d, m, y = map(int, text.split("/"))
    return date(y, m, d)


def test_formats():
    assert parse_date("12/10/2026") == date(2026, 10, 12)
    assert parse_date("2026-10-12") == date(2026, 10, 12)


if __name__ == "__main__":
    test_formats(); print("tests passed")
