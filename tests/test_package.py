import bedrl
from bedrl.cli import main


def test_version_is_a_string():
    assert isinstance(bedrl.__version__, str) and bedrl.__version__


def test_cli_runs():
    assert main([]) == 0
