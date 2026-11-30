"""Download the official GMHI/GMWI2 tables for the public demo."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import zipfile
from pathlib import Path

from .runtime import file_sha256, write_json

GMHI_COMMIT = "87fe9f6eb96b154683c454067456be48a96bbd9c"
GMWI2_COMMIT = "9850ec74d9ba88c2589cf3e25696b14a846acda2"


def download(url, dest, expected_sha256=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        temporary = dest.with_name(dest.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "TaxoMFM-public-demo/0.2"})
        print(f"Downloading {dest.name}", flush=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as f:
                    while block := response.read(256 * 1024):
                        f.write(block)
                break
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2)
        temporary.replace(dest)
    digest = file_sha256(dest)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Source checksum mismatch: {dest}. Move the file aside and retry the pinned download.")
    return {"url": url, "sha256": digest, "bytes": dest.stat().st_size}


def write_tsv(frame, path, index=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=index, compression={"method": "gzip", "mtime": 0})


def export_gmhi(raw, root):
    import pandas as pd
    for abundance_name, metadata_name, abundance_dest, metadata_dest in (
        ("4347_final_relative_abundances.txt", "Final_metadata_4347.csv", "species.tsv.gz", "sample_metadata.tsv.gz"),
        ("validation_abundance.csv", "validation_metadata.csv", "validation_species.tsv.gz", "validation_sample_metadata.tsv.gz"),
    ):
        abundance = pd.read_csv(raw / abundance_name, sep="\t" if abundance_name.endswith(".txt") else ",", index_col=0)
        metadata = pd.read_csv(raw / metadata_name, index_col=0, encoding="utf-8-sig", low_memory=False)
        if abundance_name.endswith(".txt"):
            # GMHI metadata also contain a normalized 313-species subset. It
            # checks the order of individuals, including those with equal labels.
            import numpy as np
            shared = abundance.index.intersection(metadata.index)
            if len(shared) != 313:
                raise ValueError("Unexpected GMHI metadata abundance signature")
            a = abundance.loc[shared].to_numpy(dtype=float)
            b = metadata.loc[shared].to_numpy(dtype=float)
            a, b = a / a.sum(axis=0), b / b.sum(axis=0)
            if not np.allclose(a, b, rtol=1e-6, atol=1e-8):
                raise ValueError("GMHI individual sample order does not match metadata abundance signatures")
        # The authors' GMHI metadata use a sample-ordered, transposed layout.
        if metadata.shape[1] == abundance.shape[1]:
            metadata = metadata.T.copy()
        elif metadata.shape[0] != abundance.shape[1]:
            raise ValueError("GMHI metadata dimensions do not match the authors' abundance table")
        if "Phenotype" not in metadata.columns:
            raise ValueError("GMHI metadata are missing Phenotype")
        if abundance_name.endswith(".txt"):
            expected = [s.rsplit("_", 1)[0].replace("_", " ").lower() for s in abundance.columns]
            observed = metadata["Phenotype"].str.replace("_", " ").str.lower().tolist()
            synonyms = {"crohns disease": "crohn's disease", "crc": "colorectal cancer", "advanced adenoma": "adenoma"}
            expected = [synonyms.get(x, x) for x in expected]
            observed = [synonyms.get(x, x) for x in observed]
            # The fixed upstream table includes 41 CRC-named columns annotated
            # as advanced adenoma in metadata. Labels always come from metadata.
            disagreements = [(a, b) for a, b in zip(expected, observed) if a != b]
            if disagreements != [("colorectal cancer", "adenoma")] * 41:
                raise ValueError("GMHI sample order cannot be validated against phenotype-labelled columns")
        else:
            if metadata.index.astype(str).tolist() != abundance.columns.astype(str).tolist():
                raise ValueError("GMHI validation metadata sample IDs are not aligned")
        metadata.index = abundance.columns.astype(str)
        metadata.index.name = "sample_id"
        metadata = metadata[[c for c in metadata.columns if not str(c).startswith(("k__", "p__", "c__", "o__", "f__", "g__", "s__"))]]
        abundance.index.name = "taxon"
        write_tsv(abundance, root / "GMHI/abundance" / abundance_dest)
        write_tsv(metadata, root / "GMHI/metadata" / metadata_dest)


def export_gmwi(frame, root, test=False):
    if "Sample Accession" not in frame.columns:
        raise ValueError("GMWI2 input is missing Sample Accession")
    ids = frame["Sample Accession"].astype(str)
    if ids.duplicated().any():
        raise ValueError("Duplicate sample accessions in GMWI2")
    tax_columns = [c for c in frame.columns if str(c).startswith("k__")]
    species_columns = [c for c in tax_columns if c.split("|")[-1].startswith("s__")]
    if not species_columns:
        raise ValueError("No species columns in GMWI2 table")
    abundance = frame[species_columns].T
    abundance.columns, abundance.index.name = ids, "taxon"
    metadata = frame.drop(columns=tax_columns).rename(columns={"Sample Accession": "sample_id"})
    metadata["disease"] = metadata["Phenotype"]
    write_tsv(abundance, root / ("GMWI2/abundance/test_dataset/species.tsv.gz" if test else "GMWI2/abundance/species.tsv.gz"))
    write_tsv(metadata, root / ("GMWI2/metadata/test_dataset_sample_metadata.tsv.gz" if test else "GMWI2/metadata/sample_metadata.tsv.gz"), False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        import pandas as pd
    except ImportError as e:
        raise SystemExit("Install the data extra first: python -m pip install -e '.[data]'") from e
    root = Path(args.output)
    raw = root / "downloads"
    files = {}
    locked = json.loads((Path(__file__).parent / "resources/source_downloads.json").read_text())
    for name in ("4347_final_relative_abundances.txt", "Final_metadata_4347.csv", "validation_abundance.csv", "validation_metadata.csv"):
        path = raw / "GMHI" / name
        url = f"https://raw.githubusercontent.com/jaeyunsung/GMHI_2020/{GMHI_COMMIT}/{name}"
        files[str(path.relative_to(root))] = download(url, path, locked[url])
    for name in ("data.zip", "Test_dataset_metaphlan3.csv"):
        path = raw / "GMWI2" / name
        url = f"https://raw.githubusercontent.com/danielchang2002/GMWI2/{GMWI2_COMMIT}/manuscript/{name}"
        files[str(path.relative_to(root))] = download(url, path, locked[url])
    export_gmhi(raw / "GMHI", root)
    with zipfile.ZipFile(raw / "GMWI2/data.zip") as archive:
        matches = [n for n in archive.namelist() if n.endswith("/training_set.csv") or n == "training_set.csv"]
        if len(matches) != 1:
            raise ValueError("Could not locate a unique GMWI2 training_set.csv")
        with archive.open(matches[0]) as f:
            export_gmwi(pd.read_csv(f, low_memory=False), root)
    export_gmwi(pd.read_csv(raw / "GMWI2/Test_dataset_metaphlan3.csv", low_memory=False), root, test=True)
    write_json(root / "download_manifest.json", files)
    print(json.dumps({"output": str(root), "downloaded_files": len(files), "next": "Run scripts/download_cmd.R for cMD"}))


if __name__ == "__main__":
    main()
