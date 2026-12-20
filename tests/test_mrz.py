from datetime import date

from kyc_assistant.reading import mrz

TODAY = date(2026, 12, 7)
# ICAO Doc 9303 specimens (Part 4, Appendix A; Part 5, Appendix A)
TD3 = ["P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]
TD1 = ["I<UTOD231458907<<<<<<<<<<<<<<<", "7408122F1204159UTO<<<<<<<<<<<6", "ERIKSSON<<ANNA<MARIA<<<<<<<<<<"]


def test_check_digit_examples():
    assert mrz.check_digit("L898902C3") == "6"
    assert mrz.check_digit("740812") == "2"
    assert mrz.check_digit("120415") == "9"


def test_build_reproduces_icao_specimens():
    assert (
        mrz.build_td3(
            "UTO",
            "L898902C3",
            date(1974, 8, 12),
            "F",
            date(2012, 4, 15),
            "UTO",
            "ERIKSSON",
            "ANNA MARIA",
            "ZE184226B",
        )
        == TD3
    )
    assert (
        mrz.build_td1(
            "I<",
            "UTO",
            "D23145890",
            date(1974, 8, 12),
            "F",
            date(2012, 4, 15),
            "UTO",
            "ERIKSSON",
            "ANNA MARIA",
        )
        == TD1
    )


def test_parse_specimens():
    for lines, fmt in [(TD3, "TD3"), (TD1, "TD1")]:
        r = mrz.parse(lines, TODAY)
        assert r.format == fmt and r.valid
        assert (r.surname, r.given_names) == ("ERIKSSON", "ANNA MARIA")
        assert r.birth_date == date(1974, 8, 12) and r.expiry_date == date(2012, 4, 15)


def test_ocr_confusions_are_corrected():
    noisy = ["p<UT0ERIKSS0N<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", "L898902C36UT07408122F1204159ZE184226B<<<<<10"]
    r = mrz.parse(noisy, TODAY)
    assert r.valid and r.surname == "ERIKSSON" and r.nationality == "UTO"


def test_dropped_fillers_are_realigned():
    short = [TD1[0], "7408122F1204159UTO6", TD1[2].rstrip("<")]
    assert mrz.parse(short, TODAY).valid


def test_tampered_check_digit_fails():
    bad = [TD3[0], TD3[1].replace("L898902C3", "L898912C3")]
    r = mrz.parse(bad, TODAY)
    assert not r.valid and "document_number" in r.failed_checks()


def test_find_mrz_lines_in_ocr_output():
    lines = ["UTOPIA PASSPORT", "Surname | ERIKSSON", TD3[0], TD3[1]]
    assert mrz.find_mrz_lines(lines) == TD3


def test_transliteration():
    assert mrz.transliterate("Müller-Lüdenscheidt") == "MUELLER<LUEDENSCHEIDT"
    assert mrz.transliterate("Hélène D'Arc") == "HELENE<DARC"
