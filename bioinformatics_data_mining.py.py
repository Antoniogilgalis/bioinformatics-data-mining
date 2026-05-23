"""
Bioinformatics Data Mining Project
Protein and Chemical Data Analysis using Python
"""

import os
import requests
import pandas as pd

# Biopython
from Bio.PDB import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

# PubChem
import pubchempy as pcp

# RDKit
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem


# =============================================================================
# PART 1. PROTEIN AND CHEMICAL DATA RETRIEVAL
# =============================================================================

def download_cif_files(pdb_ids, output_folder="cif_files"):
    """
    Download .cif files from the Protein Data Bank (PDB).
    Handles errors without stopping program execution.
    """
    os.makedirs(output_folder, exist_ok=True)

    for pdb_id in pdb_ids:
        pdb_id = pdb_id.lower()
        url = f"https://files.rcsb.org/download/{pdb_id}.cif"
        output_path = os.path.join(output_folder, f"{pdb_id}.cif")

        try:
            response = requests.get(url, timeout=30)

            if response.status_code == 200 and "data_" in response.text[:100]:
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(response.text)
                print(f"[OK] {pdb_id}.cif downloaded successfully.")
            else:
                print(f"[ERROR] Failed to download {pdb_id}.cif")

        except Exception as e:
            print(f"[EXCEPTION] {pdb_id}: {e}")


def get_uniprot_info(uniprot_id):
    """
    Query the UniProt REST API and return the requested information.
    """
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    # Reviewed or unreviewed entry
    entry_type = data.get("entryType", "")
    reviewed = "Swiss-Prot" if "reviewed" in entry_type.lower() else "TrEMBL"

    # -------------------------------------------------------------------------
    # Gene information
    # -------------------------------------------------------------------------
    genes = data.get("genes", [])
    gene_name = ""
    synonyms = []

    if genes:
        gene = genes[0]

        if "geneName" in gene:
            gene_name = gene["geneName"]["value"]

        for syn in gene.get("synonyms", []):
            synonyms.append(syn["value"])

    # -------------------------------------------------------------------------
    # Organism
    # -------------------------------------------------------------------------
    organism = data.get("organism", {}).get("scientificName", "")

    # -------------------------------------------------------------------------
    # Protein full name
    # -------------------------------------------------------------------------
    protein_name = ""
    protein_description = data.get("proteinDescription", {})

    if "recommendedName" in protein_description:
        protein_name = (
            protein_description["recommendedName"]["fullName"]["value"]
        )

    # -------------------------------------------------------------------------
    # Amino acid sequence
    # -------------------------------------------------------------------------
    sequence = data.get("sequence", {}).get("value", "")

    # -------------------------------------------------------------------------
    # Associated PDB IDs
    # -------------------------------------------------------------------------
    pdb_ids = []

    for xref in data.get("uniProtKBCrossReferences", []):
        if xref.get("database") == "PDB":
            pdb_ids.append(xref.get("id"))

    # -------------------------------------------------------------------------
    # Entry dates
    # -------------------------------------------------------------------------
    dates = data.get("entryAudit", {})

    # Create DataFrame
    df = pd.DataFrame([{
        "Uniprot_id": uniprot_id,
        "Publication_date": dates.get("firstPublicDate", ""),
        "Last_modification": dates.get("lastAnnotationUpdateDate", ""),
        "Reviewed": reviewed,
        "Gene_name": gene_name,
        "Synonyms": "; ".join(synonyms),
        "Organism": organism,
        "PDB_ids": "; ".join(sorted(set(pdb_ids))),
    }])

    return df, data, protein_name, sequence


def get_uniprot_from_pdb(pdb_id):
    """
    Retrieve the UniProt identifier associated with a PDB ID
    using the RCSB Protein Data Bank API.
    """
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    polymer_ids = data.get(
        "rcsb_entry_container_identifiers", {}
    ).get("polymer_entity_ids", [])

    for poly_id in polymer_ids:

        entity_url = (
            f"https://data.rcsb.org/rest/v1/core/polymer_entity/"
            f"{pdb_id}/{poly_id}"
        )

        entity_response = requests.get(entity_url, timeout=30)

        if entity_response.status_code != 200:
            continue

        entity_data = entity_response.json()

        refs = entity_data.get(
            "rcsb_polymer_entity_container_identifiers", {}
        ).get("reference_sequence_identifiers", [])

        for ref in refs:
            if ref.get("database_name") == "UniProt":
                return ref.get("database_accession")

    return None


def get_cofactor_from_uniprot(uniprot_json):
    """
    Search for cofactor information in a UniProt entry.
    Returns the first cofactor found.
    """
    for comment in uniprot_json.get("comments", []):

        if comment.get("commentType") == "COFACTOR":

            for cofactor in comment.get("cofactors", []):

                if "name" in cofactor:
                    return cofactor["name"]

    return None


def get_pubchem_info(compound_name):
    """
    Retrieve chemical information from PubChem
    and return it as a DataFrame.
    """
    try:
        compounds = pcp.get_compounds(compound_name, "name")

        if not compounds and compound_name == "Zn(2+)":
            compounds = pcp.get_compounds("Zinc ion", "name")

        if not compounds:
            return pd.DataFrame()

        compound = compounds[0]

        df = pd.DataFrame([{
            "Compound": compound_name,
            "Pubchem_id": compound.cid,
            "Molecular_weight": compound.exact_mass,
            "Inchi": compound.inchi,
            "Inchikey": compound.inchikey,
            "Iupac_name": compound.iupac_name,
        }])

        return df

    except Exception as e:
        print(f"Error querying PubChem: {e}")
        return pd.DataFrame()


# =============================================================================
# PART 2. BIOLOGICAL DATA MANIPULATION
# =============================================================================

def parse_heteromolecules(cif_file):
    """
    Retrieve heteromolecules excluding water using MMCIFParser().
    """
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("structure", cif_file)

    heteromolecules = set()

    for model in structure:
        for chain in model:
            for residue in chain:
                hetflag = residue.id[0]
                name = residue.resname.strip()

                if hetflag.startswith("H_") and name not in {"HOH", "WAT"}:
                    heteromolecules.add(name)

    return sorted(heteromolecules)


def get_heteromolecules_dict(cif_file):
    """
    Retrieve _pdbx_entity_nonpoly information using MMCIF2Dict().
    """
    mmcif_dict = MMCIF2Dict(cif_file)

    names = mmcif_dict.get("_pdbx_entity_nonpoly.name", [])
    comp_ids = mmcif_dict.get("_pdbx_entity_nonpoly.comp_id", [])

    if isinstance(names, str):
        names = [names]

    if isinstance(comp_ids, str):
        comp_ids = [comp_ids]

    df = pd.DataFrame({
        "Comp_id": comp_ids,
        "Name": names,
    })

    return df


def add_smiles(df):
    """
    Add SMILES representations to the DataFrame
    using PubChem queries.
    """
    smiles_list = []

    for name in df["Name"]:
        try:
            compounds = pcp.get_compounds(name, "name")

            if compounds:
                smiles = compounds[0].canonical_smiles
            else:
                smiles = None

        except Exception:
            smiles = None

        smiles_list.append(smiles)

    df = df.copy()
    df["SMILES"] = smiles_list

    return df


def generate_sdf(df, output_sdf="heteromolecules_4ogq.sdf"):
    """
    Generate an SDF file containing all molecules and add
    the Molecular_weight property.
    """
    writer = Chem.SDWriter(output_sdf)

    for _, row in df.iterrows():
        smiles = row["SMILES"]

        if pd.isna(smiles):
            continue

        smiles = str(smiles).strip()

        if smiles == "":
            continue

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            continue

        AllChem.Compute2DCoords(mol)

        molecular_weight = Descriptors.MolWt(mol)

        mol.SetProp("_Name", str(row["Name"]))
        mol.SetProp("Comp_id", str(row["Comp_id"]))
        mol.SetProp("Molecular_weight", f"{molecular_weight:.4f}")

        writer.write(mol)

    writer.close()

    supplier = Chem.SDMolSupplier(output_sdf)
    valid_molecules = sum(1 for mol in supplier if mol is not None)

    print(f"SDF file generated successfully: {output_sdf}")
    print(f"Number of valid molecules read by RDKit: {valid_molecules}")


# =============================================================================
# MAIN PROGRAM
# =============================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("PART 1 - DATA RETRIEVAL")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # 1A. CIF file download
    # -------------------------------------------------------------------------
    pdb_ids = [
        '1tup', '2xyz', '3def', '4ogq', '5jkl',
        '6mno', '7pqr', '8stu', '9vwx', '10yza'
    ]

    download_cif_files(pdb_ids)

    # -------------------------------------------------------------------------
    # 1B. UniProt information for 1tup
    # -------------------------------------------------------------------------
    print("\nRetrieving UniProt ID associated with 1tup...")
    uniprot_id = get_uniprot_from_pdb("1tup")
    print("UniProt ID:", uniprot_id)

    if uniprot_id:
        df_uniprot, uniprot_json, protein_name, sequence = \
            get_uniprot_info(uniprot_id)

        print("\nUniProt DataFrame:")
        print(df_uniprot)

        print("\nProtein full name:")
        print(protein_name)

        print("\nAmino acid sequence (first 100 residues):")
        print(sequence[:100] + "...")

        df_uniprot.to_csv("uniprot_1tup.csv", index=False)

        # ---------------------------------------------------------------------
        # 1C. Cofactor information
        # ---------------------------------------------------------------------
        print("\nSearching for cofactor information...")
        cofactor = get_cofactor_from_uniprot(uniprot_json)

        if cofactor:
            print("Cofactor found:", cofactor)
            print("Cofactor identified in comments -> COFACTOR.")

            df_cofactor = get_pubchem_info(cofactor)

            print("\nPubChem DataFrame:")
            print(df_cofactor)

            df_cofactor.to_csv("cofactor_pubchem.csv", index=False)

        else:
            print("No cofactor information found.")

    # =========================================================================
    # PART 2 - BIOLOGICAL DATA MANIPULATION
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 2 - BIOLOGICAL DATA MANIPULATION")
    print("=" * 70)

    cif_4ogq = os.path.join("cif_files", "4ogq.cif")

    if not os.path.exists(cif_4ogq):
        cif_4ogq = "4ogq.cif"

    if os.path.exists(cif_4ogq):

        # ---------------------------------------------------------------------
        # 2A. Heteromolecules using MMCIFParser
        # ---------------------------------------------------------------------
        heteromolecules = parse_heteromolecules(cif_4ogq)

        print("\nHeteromolecules found (excluding water):")
        print(heteromolecules)

        # ---------------------------------------------------------------------
        # 2B. _pdbx_entity_nonpoly information
        # ---------------------------------------------------------------------
        df_heteromolecules = get_heteromolecules_dict(cif_4ogq)

        print("\nHeteromolecules DataFrame:")
        print(df_heteromolecules)

        # ---------------------------------------------------------------------
        # 2C. Retrieve SMILES from PubChem
        # ---------------------------------------------------------------------
        df_heteromolecules = add_smiles(df_heteromolecules)

        print("\nDataFrame with SMILES column:")
        print(df_heteromolecules)

        df_heteromolecules.to_csv("heteromolecules_4ogq.csv", index=False)

        # ---------------------------------------------------------------------
        # 2D. Generate SDF file
        # ---------------------------------------------------------------------
        generate_sdf(df_heteromolecules)

    else:
        print("4ogq.cif file not found.")