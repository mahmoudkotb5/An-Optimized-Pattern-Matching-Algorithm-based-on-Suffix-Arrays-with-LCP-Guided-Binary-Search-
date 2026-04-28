"""
fetch_myco.py
=============
Downloads Mycobacterium species complete genome sequences from NCBI
via the Entrez E-utilities API, then saves:

  mycobacterium_sequences.fasta   — multi-FASTA (one record per species)
  mycobacterium_metadata.csv      — accession, organism, length, GC%

This matches the 75-species dataset used in the paper:
  Diab, M.K. et al. "A novel in silico molecular tool for comprehensive
  differentiation of Mycobacterium species", Scientific Reports 2025.
  DOI: 10.1038/s41598-025-89148-0

Requirements:
    pip install biopython

Run BEFORE compiling losa.cpp:
    python fetch_myco.py
    g++ -O2 -std=c++17 -pthread losa.cpp -o losa
    ./losa mycobacterium_sequences.fasta
"""

import time
import csv
import sys
from Bio import Entrez, SeqIO

# ── Configuration ─────────────────────────────────────────────────────────────
Entrez.email = "mahmoudkotb@aun.edu.eg"
Entrez.tool  = "LOSA_Myco_Pipeline"

FASTA_OUT    = "mycobacterium_sequences.fasta"
CSV_OUT      = "mycobacterium_metadata.csv"
SLEEP        = 0.34        # stay within NCBI's 3 requests/sec limit
BATCH        = 5           # sequences per EFetch call

# ── 75 Mycobacterium species  (name → preferred RefSeq accession or None) ────
# Accessions with None → automatically searched in NCBI nucleotide DB.
SPECIES = [
    ("Mycobacterium tuberculosis H37Rv",    "NC_000962"),
    ("Mycobacterium bovis AF2122/97",        "NC_002945"),
    ("Mycobacterium africanum GM041182",     "NC_015758"),
    ("Mycobacterium microti OV254",          "NC_010333"),
    ("Mycobacterium pinnipedii",             "NC_012207"),
    ("Mycobacterium caprae Allgaeu",         "NC_008769"),
    ("Mycobacterium leprae TN",              "NC_002677"),
    ("Mycobacterium lepromatosis FJ924",     "NC_031284"),
    ("Mycobacterium avium 104",              "NC_008595"),
    ("Mycobacterium intracellulare ATCC13950","NC_016946"),
    ("Mycobacterium abscessus ATCC19977",    "NC_010397"),
    ("Mycobacterium chelonae CCUG47445",     "NZ_CP007149"),
    ("Mycobacterium fortuitum CT6",          "NZ_CP011269"),
    ("Mycobacterium smegmatis MC2 155",      "NC_008596"),
    ("Mycobacterium marinum M",              "NC_010612"),
    ("Mycobacterium ulcerans Agy99",         "NC_008611"),
    ("Mycobacterium kansasii ATCC12478",     "NC_022663"),
    ("Mycobacterium gilvum PYR-GCK",        "NC_008705"),
    ("Mycobacterium vanbaalenii PYR-1",      "NC_008726"),
    ("Mycobacterium neoaurum ATCC25795",     None),
    ("Mycobacterium aurum ATCC23366",        None),
    ("Mycobacterium vaccae ATCC15483",       None),
    ("Mycobacterium phlei RIVM601174",       None),
    ("Mycobacterium thermoresistibile",      None),
    ("Mycobacterium flavescens",             None),
    ("Mycobacterium triviale ATCC23292",     None),
    ("Mycobacterium terrae ATCC15755",       None),
    ("Mycobacterium nonchromogenicum",       None),
    ("Mycobacterium gastri ATCC15754",       None),
    ("Mycobacterium gordonae ATCC14470",     None),
    ("Mycobacterium szulgai ATCC35799",      None),
    ("Mycobacterium simiae ATCC25275",       None),
    ("Mycobacterium malmoense ATCC29571",    None),
    ("Mycobacterium haemophilum ATCC29548",  None),
    ("Mycobacterium xenopi ATCC19250",       None),
    ("Mycobacterium genavense ATCC51234",    None),
    ("Mycobacterium celatum ATCC51131",      None),
    ("Mycobacterium conspicuum ATCC49727",   None),
    ("Mycobacterium lentiflavum ATCC49758",  None),
    ("Mycobacterium triplex ATCC58765",      None),
    ("Mycobacterium peregrinum ATCC14467",   None),
    ("Mycobacterium septicum ATCC700731",    None),
    ("Mycobacterium mageritense ATCC700351", None),
    ("Mycobacterium houstonense ATCC49403",  None),
    ("Mycobacterium conceptionense ATCC700910", None),
    ("Mycobacterium boenickei ATCC700351",   None),
    ("Mycobacterium massiliense ATCC49797",  None),
    ("Mycobacterium bolletii ATCC700773",    None),
    ("Mycobacterium immunogenum ATCC700505", None),
    ("Mycobacterium mucogenicum ATCC49650",  None),
    ("Mycobacterium wolinskyi ATCC700010",   None),
    ("Mycobacterium goodii ATCC700504",      None),
    ("Mycobacterium cosmeticum ATCC700918",  None),
    ("Mycobacterium senegalense ATCC35796",  None),
    ("Mycobacterium parafortuitum ATCC19686",None),
    ("Mycobacterium frederiksbergense",      None),
    ("Mycobacterium chlorophenolicum",       None),
    ("Mycobacterium pyrenivorans",           None),
    ("Mycobacterium rhodesiae",              None),
    ("Mycobacterium pallens",                None),
    ("Mycobacterium chubuense",              None),
    ("Mycobacterium dioxanotrophicus",       None),
    ("Mycobacterium sphagni",                None),
    ("Mycobacterium brumae",                 None),
    ("Mycobacterium agri",                   None),
    ("Mycobacterium alvei",                  None),
    ("Mycobacterium arosiense",              None),
    ("Mycobacterium barrassiae",             None),
    ("Mycobacterium bourgelatii",            None),
    ("Mycobacterium canariasense",           None),
    ("Mycobacterium colombiense",            None),
    ("Mycobacterium florentinum",            None),
    ("Mycobacterium heidelbergense",         None),
    ("Mycobacterium hiberniae",              None),
    ("Mycobacterium kumamotonense",          None),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def search_accession(species_name: str) -> str | None:
    """Search NCBI nucleotide for the best complete genome accession."""
    query = f'"{species_name}"[Organism] AND complete genome[Title]'
    try:
        handle = Entrez.esearch(db="nucleotide", term=query,
                                retmax=5, idtype="acc")
        rec = Entrez.read(handle)
        handle.close()
        time.sleep(SLEEP)
        ids = rec.get("IdList", [])
        if ids:
            return ids[0]
        # Fallback: broader search
        query2 = f'"{species_name}"[Organism]'
        handle2 = Entrez.esearch(db="nucleotide", term=query2,
                                 retmax=5, idtype="acc")
        rec2 = Entrez.read(handle2)
        handle2.close()
        time.sleep(SLEEP)
        ids2 = rec2.get("IdList", [])
        return ids2[0] if ids2 else None
    except Exception as e:
        print(f"    [WARN] Search failed for '{species_name}': {e}")
        return None


def fetch_fasta(accession: str) -> SeqIO.SeqRecord | None:
    """Fetch a single GenBank/RefSeq record in FASTA format."""
    try:
        handle = Entrez.efetch(db="nucleotide", id=accession,
                               rettype="fasta", retmode="text")
        records = list(SeqIO.parse(handle, "fasta"))
        handle.close()
        time.sleep(SLEEP)
        return records[0] if records else None
    except Exception as e:
        print(f"    [WARN] Fetch failed for {accession}: {e}")
        return None


def gc_content(seq: str) -> float:
    s = seq.upper()
    gc = s.count('G') + s.count('C')
    return round(100.0 * gc / len(s), 2) if s else 0.0


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  NCBI Mycobacterium Genome Fetcher")
    print("  Targeting 75 species — LOSA paper dataset")
    print("=" * 60)

    fetched_records = []
    metadata_rows   = []

    for i, (species, accession) in enumerate(SPECIES, 1):
        print(f"\n[{i:2d}/{len(SPECIES)}] {species}")

        # Resolve accession if not hard-coded
        if accession is None:
            print(f"         Searching NCBI ...", end=" ", flush=True)
            accession = search_accession(species)
            if accession is None:
                print("NOT FOUND — skipped")
                continue
            print(f"found {accession}")

        # Fetch FASTA
        print(f"         Fetching {accession} ...", end=" ", flush=True)
        rec = fetch_fasta(accession)
        if rec is None:
            print("FAILED — skipped")
            continue

        seq_str = str(rec.seq).upper()
        length  = len(seq_str)
        gc      = gc_content(seq_str)

        # Clean up description for use as FASTA header
        rec.id          = accession
        rec.description = species

        fetched_records.append(rec)
        metadata_rows.append({
            "accession": accession,
            "species":   species,
            "length_bp": length,
            "gc_pct":    gc,
        })
        print(f"OK  ({length:,} bp, GC={gc}%)")

    # ── Write FASTA ────────────────────────────────────────────────────────
    print(f"\nWriting {len(fetched_records)} sequences → {FASTA_OUT}")
    with open(FASTA_OUT, "w") as fh:
        SeqIO.write(fetched_records, fh, "fasta")

    # ── Write CSV metadata ─────────────────────────────────────────────────
    print(f"Writing metadata → {CSV_OUT}")
    with open(CSV_OUT, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["accession","species",
                                                 "length_bp","gc_pct"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    # ── Summary ───────────────────────────────────────────────────────────
    total_bp = sum(r["length_bp"] for r in metadata_rows)
    print("\n" + "=" * 60)
    print(f"  Done. {len(fetched_records)} / {len(SPECIES)} species fetched.")
    print(f"  Total bases: {total_bp:,} bp")
    print(f"  Output: {FASTA_OUT}")
    print(f"  Metadata: {CSV_OUT}")
    print("=" * 60)
    print("\nNext steps:")
    print("  g++ -O2 -std=c++17 -pthread losa.cpp -o losa")
    print("  ./losa mycobacterium_sequences.fasta")


if __name__ == "__main__":
    main()
