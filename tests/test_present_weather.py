from mverify import present_weather as W

ZERO = 1_800_057_600 // 86400 * 86400  # a midnight


def at(minute, weather, remarks="", celsius=0.0):
    """A report some minutes from the hour."""
    return W.read(ZERO + 60 * minute, weather, f"KXXX 010000Z {weather} RMK AO2 {remarks}", celsius + 273.15)


def test_code():
    for text, code in {
        "": 0, "BR": 0, "-RA BR": 1, "+TSRA": 1, "SHSN": 2, "-SN BLSN": 2, "BLSN": 0, "DRSN": 0, "VCSH": 0, "RESN": 0,
        "RASN": 5, "-RA -SN": 5, "FZRA": 3, "-FZDZ": 3, "FZFG": 0, "PL": 4, "RAPL": 4, "UP": 9, "FZUP": 3, "FZRAPL": 3,
        "SG": 2, "TS": 0, "IC": 0, "UPSN": 2,
    }.items():  # fmt: skip
        assert W.code(at(0, text).falling) == code, text


def test_remarks():
    r = at(53, "-SN", "SLP123 RAB05E48SNB48 P0003 T10001010")
    minutes = [((t - ZERO) / 60, began, k) for t, began, k in r.changes]
    assert minutes == [(5, True, "RA"), (48, False, "RA"), (48, True, "SN")]
    r = at(10, "FZRA", "FZRAB2355UPB2340E2355 I1003 FZRANO")
    assert {((t - ZERO) / 60, b, k) for t, b, k in r.changes} == {
        (-20, True, "UP"),
        (-5, False, "UP"),
        (-5, True, "FZRA"),
    }
    assert r.accretion and r.unfrozen and not r.blind
    assert at(0, "", "SNOW DEPTH 4 PRESFR SNINCR 1/4 VIRGA NO PL TSNO").named == set()
    assert at(0, "-RA", "OCNL PL").named == {"PL"} and at(0, "", "PWINO").blind


def test_timeline():
    """What changed between the last report and the hour is in the next report's remarks"""
    before, after = at(-7, "-RA"), at(53, "-SN", "RAE2358SNB2358")
    assert W.falling([before, after], ZERO)[::2] == (W.SNOW, "remarks")
    assert W.falling([before, at(53, "-SN", "RAE05SNB05")], ZERO)[::2] == (W.RAIN, "report")
    # a special report counts as any other: the later one before the hour says it
    assert W.falling([before, at(-2, "PL"), after], ZERO)[0] == W.PELLETS
    # no report before the hour: back from the first one after it
    assert W.falling([at(10, "-SN", "SNB05")], ZERO)[::2] == (W.NONE, "remarks")
    assert W.falling([at(10, "", "SNE05")], ZERO)[::2] == (W.SNOW, "remarks")
    assert W.falling([at(-45, "SN")], ZERO)[0] == W.UNKNOWN


def test_unknown_precipitation():
    up = at(-7, "UP", celsius=-1)
    assert W.falling([up], ZERO)[::2] == (W.WINTRY, "cold")
    assert W.falling([at(-7, "UP", celsius=12)], ZERO)[0] == W.UNKNOWN
    assert W.falling([up, at(53, "", "I1002", -1)], ZERO)[::2] == (W.FREEZING, "accretion")
    assert W.falling([up, at(20, "-SN", "UPE12SNB12", -1)], ZERO)[::2] == (W.SNOW, "nearby")
    assert W.falling([at(-20, "-RA"), up, at(20, "-SN")], ZERO)[::2] == (W.WINTRY, "cold")  # two types near it
    assert W.falling([at(-7, "UP", "UPB45 PL", -1)], ZERO)[0] == W.PELLETS


def test_sensors():
    assert W.falling([at(-7, "", "PWINO")], ZERO)[::2] == (W.UNKNOWN, "sensor")
    assert W.falling([at(-7, "")], ZERO)[0] == W.NONE
    assert W.falling([at(-7, "-RA", "FZRANO", -2)], ZERO)[0] == W.WINTRY
    assert W.falling([at(-7, "-RA", "FZRANO", 5)], ZERO)[0] == W.RAIN
    assert W.falling([at(-7, "-RA", "PL", 1)], ZERO)[0] == W.PELLETS
