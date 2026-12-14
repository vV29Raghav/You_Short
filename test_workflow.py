import os
import unittest

# Ensure module-level startup checks work even in environments without a .env key.
os.environ.setdefault("GEMINI_API_KEY", "test-api-key")


def load_tests(loader, standard_tests, pattern):
    """Discover and run all feature and integration test suites under tests/."""
    suite = unittest.TestSuite()
    suite.addTests(loader.discover(start_dir="tests", pattern="test_*.py"))
    return suite


if __name__ == "__main__":
    unittest.main()
