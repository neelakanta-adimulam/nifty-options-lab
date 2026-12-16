from optionslab.cli import main


def test_price_command(capsys):
    assert main(["price", "--spot", "100", "--strike", "100", "--days", "365", "--vol", "0.2",
                 "--rate", "0.05"]) == 0
    out = capsys.readouterr().out
    assert "BSM price" in out and "10.45" in out


def test_iv_command(capsys):
    assert main(["iv", "--premium", "10.4506", "--spot", "100", "--strike", "100", "--days", "365",
                 "--rate", "0.05"]) == 0
    assert "20.00" in capsys.readouterr().out
    assert main(["iv", "--premium", "0.0", "--spot", "100", "--strike", "100", "--days", "365"]) == 1
