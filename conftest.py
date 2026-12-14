"""Command-line options for the test suite (they must be defined at the repository root).
The fixtures are in tests/conftest.py."""


def pytest_addoption(parser):
    parser.addoption("--layouts", default=None,
                     help="layouts folder to test (default: synthetic layouts generated for the tests)")
    parser.addoption("--soak-minutes", type=float, default=3.0, help="length of the soak test (default 3)")
    parser.addoption("--headed", action="store_true", help="show the browser while testing")
