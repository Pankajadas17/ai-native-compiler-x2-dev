"""Every x2c command shows its help and stops (exit 0), also on a public clone without BMsemi_Model: a command
may need BMsemi, the chip tools or an API key to RUN, never to explain itself."""
import pytest

from x2c import cli

COMMANDS = [n for g in cli.GROUPS.values() for n, (m, _, _) in g.items() if m != "@test"]
# runpy warns when a module that other tests already imported is run again in the same process; a real `x2c`
# command is a fresh process, so the warning says nothing about the commands
pytestmark = pytest.mark.filterwarnings("ignore:.*found in sys.modules after import of package:RuntimeWarning")


@pytest.mark.parametrize("name", COMMANDS)
def test_help_works_everywhere(name, capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert cli.run(name, ["--help"]) == 0
    out = capsys.readouterr()
    assert len(out.out + out.err) > 30, name
