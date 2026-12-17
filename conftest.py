def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "slow: loads the real datasets (run with -m slow)")
