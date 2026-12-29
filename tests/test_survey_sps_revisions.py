"""SPS 1.0 and 2.1 files are read with one revision's columns, like Sauce."""

import warnings

import numpy as np
import pytest

from frequensolve import ureg as u
from frequensolve.seismic import ReceiverNode, Survey

POINT = {
    "1.0": {"line": (2, 17), "point": (18, 25), "index": (26, 26), "depth": (33, 36)},
    "2.1": {"line": (2, 11), "point": (12, 21), "index": (24, 24), "depth": (31, 34)},
}
RELATION = {
    "1.0": [(8, 11), (14, 29), (30, 37), (38, 38), (39, 42), (43, 46), (47, 47)]
    + [(48, 63), (64, 71), (72, 79), (80, 80)],
    "2.1": [(8, 15), (18, 27), (28, 37), (38, 38), (39, 43), (44, 48), (49, 49)]
    + [(50, 59), (60, 69), (70, 79), (80, 80)],
}
HEADER = {
    "1.0": "H00 SPS format version num.     SPS001\n",
    "2.1": "H00 SPS format version num.     SPS 2.1\n",
}


def _record(fields, kind):
    line = [" "] * 80
    line[0] = kind
    for (first, last), value in fields:
        width = last - first + 1
        line[first - 1 : last] = f"{value!s:>{width}}"[-width:]
    return "".join(line) + "\n"


def _point(rev, kind, line, point, *, easting, northing, elevation, depth):
    c = POINT[rev]
    return _record(
        [
            (c["line"], line),
            (c["point"], f"{point:.2f}"),
            (c["index"], 2),
            (c["depth"], f"{depth:.1f}"),
            ((47, 55), f"{easting:.1f}"),
            ((56, 65), f"{northing:.1f}"),
            ((66, 71), f"{elevation:.1f}"),
        ],
        kind,
    )


def _relation(rev, record, source, receivers):
    values = [record, "1001", f"{source:.2f}", 2, 1, 3, 1, "2001"]
    values += [f"{receivers[0]:.2f}", f"{receivers[1]:.2f}", 2]
    return _record(list(zip(RELATION[rev], values)), "X")


def _files(tmp_path, rev, *, header=True):
    head = HEADER[rev] if header else ""
    sps, spr, spx = (tmp_path / f"line.{ext}" for ext in ("sps", "spr", "spx"))
    sps.write_text(
        head
        + _point(
            rev,
            "S",
            "1001",
            12345,
            easting=500.0,
            northing=7.0,
            elevation=12.0,
            depth=4.5,
        )
    )
    spr.write_text(
        head
        + "".join(
            _point(
                rev,
                "R",
                "2001",
                point,
                easting=100.0 * i,
                northing=3.0,
                elevation=10.0,
                depth=2.5,
            )
            for i, point in enumerate([20001, 20003, 20005])
        )
    )
    spx.write_text(head + _relation(rev, 77, 12345, (20001, 20005)))
    return sps, spr, spx


@pytest.mark.parametrize("rev", ["1.0", "2.1"])
@pytest.mark.parametrize("header", [True, False])
def test_both_revisions_read_points_relations_and_depths(tmp_path, rev, header):
    survey = Survey.from_sps(*_files(tmp_path, rev, header=header), name="line")

    assert survey.sps_revision == rev
    assert survey.source_names.tolist() == ["1001_12345_2"]
    assert survey.receiver_names.tolist() == [
        "2001_20001_2",
        "2001_20003_2",
        "2001_20005_2",
    ]
    # 2D is (easting, elevation - point depth), Sauce's convention.
    assert survey.sources.tolist() == [[500.0, 7.5]]
    assert survey.receivers.tolist() == [[0.0, 7.5], [100.0, 7.5], [200.0, 7.5]]
    relations = survey.relations
    assert relations["field_record"].tolist() == [77, 77, 77]
    assert relations["receiver_id"].tolist() == [1, 2, 3]  # spread steps by 2
    assert relations["channel_number"].tolist() == [1, 2, 3]

    volume = Survey.from_sps(*_files(tmp_path, rev), dimension=3)
    assert volume.sources.tolist() == [[500.0, 7.0, 7.5]]


def test_the_revision_reaches_the_solver_survey(tmp_path):
    files = _files(tmp_path, "1.0", header=False)
    survey = Survey.from_sps(*files, name="line")
    device = ReceiverNode(name="geophone")
    device.add_component(name="z", field="velocity", direction=[0.0, 1.0])

    payload = survey.to_acquisition(device).to_fs()

    assert payload["surveys"][0]["sps_revision"] == "1.0"


def test_mixed_revisions_raise_and_an_explicit_revision_wins(tmp_path):
    sps, spr, spx = _files(tmp_path, "2.1")
    spx.write_text(HEADER["1.0"] + _relation("1.0", 77, 12345, (20001, 20005)))
    with pytest.raises(ValueError, match="mix revisions"):
        Survey.from_sps(sps, spr, spx)
    spx.write_text(_relation("2.1", 77, 12345, (20001, 20005)))
    sps.write_text(HEADER["1.0"] + sps.read_text())
    with pytest.raises(ValueError, match="mix revisions"):
        Survey.from_sps(sps, spr, spx)
    assert Survey.from_sps(sps, spr, spx, revision="2.1").sps_revision == "2.1"


def test_undetectable_revision_warns_and_reads_2_1(tmp_path):
    files = [tmp_path / name for name in ("a.sps", "a.spr", "a.spx")]
    for file in files:
        file.write_text("H26 no revision here\n")
    with pytest.warns(UserWarning, match="revision 2.1"):
        survey = Survey.from_sps(*files)
    assert survey.sps_revision == "2.1"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Survey.from_sps(*files, revision="1.0")


@pytest.mark.parametrize("revision", ["1.0", "2.1"])
def test_sps_round_trip_preserves_catalogs_and_trace_keys(tmp_path, revision):
    original = Survey.from_sps(*_files(tmp_path, revision), dimension=3)
    paths = original.to_sps(tmp_path / "copy")
    assert [p.name for p in paths] == ["copy.s", "copy.r", "copy.x"]
    assert all(
        len(line) == 80 for p in paths for line in p.read_text().splitlines()[1:]
    )
    loaded = Survey.from_sps(*paths, dimension=3)
    assert loaded.sps_revision == revision
    np.testing.assert_equal(loaded.sources, original.sources)
    np.testing.assert_equal(loaded.receivers, original.receivers)
    np.testing.assert_equal(loaded.relations, original.relations)


def test_sps_offset_spreads_follow_live_channels_and_units(tmp_path):
    survey = Survey.offset_domain(
        sources=[[0, 10], [200, 10]] * u.m,
        receivers=[[0.1, 0.03], [0.3, 0.03], [0.0, 0.03]] * u.km,
        max=0.1 * u.km,
    )
    files = survey.to_sps(tmp_path / "line", field_records=[101, 203])
    result = Survey.from_sps(*files, units="m")
    np.testing.assert_equal(result.receivers, [[100, 30], [300, 30], [0, 30]])
    rows = result.relations
    np.testing.assert_equal(rows["source_id"], [1, 1, 2, 2])
    np.testing.assert_equal(rows["receiver_id"], [1, 3, 1, 2])
    np.testing.assert_equal(rows["field_record"], [101, 101, 203, 203])
    np.testing.assert_equal(rows["channel_number"], [1, 2, 1, 2])
    assert len(files[2].read_text().splitlines()) == 4  # header + three contiguous runs
    with pytest.raises(FileExistsError):
        survey.to_sps(tmp_path / "line")
    with pytest.raises(ValueError, match="one integer"):
        survey.to_sps(tmp_path / "line", field_records=[1], overwrite=True)
    assert Survey.from_sps(*files).relations.tolist() == rows.tolist()


@pytest.mark.parametrize(
    ("metric", "opts", "want"),
    [("euclidean", {}, [2]), ("axis", {"axis": [2, 0], "absolute": False}, [2, 3])],
)
def test_sps_signed_and_euclidean_selection(tmp_path, metric, opts, want):
    survey = Survey.offset_domain(
        sources=[[0, 0]],
        receivers=[[-4, 0], [1, 0], [2, 4]],
        metric=metric,
        min=0,
        max=2,
        **opts,
    )
    rows = Survey.from_sps(*survey.to_sps(tmp_path / "line")).relations
    np.testing.assert_equal(rows["receiver_id"], want)


def test_dense_sps_uses_catalog_order_and_checks_column_width(tmp_path):
    survey = Survey.dense(
        sources=[[2, 3]],
        receivers=[[1, 0], [4, 0]],
        source_ids=[32],
        receiver_ids=[71, 82],
    )
    line = tmp_path / "dense"
    paths = survey.to_sps(line)
    rows = Survey.from_sps(*paths).relations
    np.testing.assert_equal(rows["field_record"], [32, 32])
    np.testing.assert_equal(rows["receiver_id"], [1, 2])
    before = [p.read_bytes() for p in paths]
    with pytest.raises(ValueError, match="exceeds columns"):
        survey.to_sps(line, field_records=[123456789], overwrite=True)
    assert [p.read_bytes() for p in paths] == before


def test_sps_rejects_empty_spreads_and_missing_station_ids(tmp_path):
    empty = Survey.offset_domain(sources=[[10, 0]], receivers=[[0, 0]], max=1)
    with pytest.raises(ValueError, match="No source-receiver"):
        empty.to_sps(tmp_path / "empty")
    survey = Survey.from_sps(*_files(tmp_path, "2.1"))
    survey.relations["receiver_id"][1] = 900
    with pytest.raises(ValueError, match="unknown receiver_id"):
        survey.to_sps(tmp_path / "copy")
