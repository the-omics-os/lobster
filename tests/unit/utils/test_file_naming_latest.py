"""find_latest_file picks the newest timestamped file.

A matching file without a parsable timestamp got the stem tail as its timestamp,
which sorts after every digit string, so it was returned as the newest.
"""

from lobster.utils.file_naming import BioinformaticsFileNaming


def test_a_file_without_a_timestamp_is_not_the_latest(tmp_path):
    for name in (
        "GEO_GSE1_filtered_20250101_120000.csv",
        "GEO_GSE1_filtered_20250815_120530.csv",
        "GEO_GSE1_filtered_backup.csv",
    ):
        (tmp_path / name).touch()

    latest = BioinformaticsFileNaming.find_latest_file(
        tmp_path, "geo", "GSE1", "filtered", extension="csv"
    )

    assert latest.name == "GEO_GSE1_filtered_20250815_120530.csv"
