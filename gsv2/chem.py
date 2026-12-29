"""The chemical identity rules used by GS and the recovery metric."""
from collections import Counter
from functools import lru_cache

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


def _mol(smiles, *, generated=False):
    if not smiles or any(ch.isspace() or ch in ">|" for ch in smiles) or not all(smiles.split(".")):
        raise ValueError("Expected a non-empty SMILES side")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid SMILES")
    for atom in mol.GetAtoms():
        if not atom.GetAtomicNum() or (generated and atom.GetAtomMapNum()):
            raise ValueError("Wildcard or mapped prediction")
        atom.SetAtomMapNum(0)
    return mol


@lru_cache(maxsize=16384)
def canonical(side):
    """Whole-side model input. Keep stereochemistry and remove atom maps."""
    return Chem.MolToSmiles(_mol(side), canonical=True, isomericSmiles=True)


@lru_cache(maxsize=32768)
def components(side, generated=False):
    """A sorted multiset. Never turn duplicate molecules into a set."""
    return ".".join(sorted(
        Chem.MolToSmiles(_mol(piece, generated=generated), isomericSmiles=True)
        for piece in side.split(".")
    ))


def reaction_key(rxn):
    if not isinstance(rxn, str) or rxn.count(">>") != 1:
        raise ValueError("Expected reactants>>products")
    left, right = rxn.split(">>")
    return components(left), components(right)


@lru_cache(maxsize=8192)
def fingerprint(side):
    return MORGAN.GetFingerprint(_mol(side))


def similarity(a, b):
    return DataStructs.TanimotoSimilarity(fingerprint(a), fingerprint(b))


def retain(left, retro):
    """Keep surplus original molecules only when the two sides can be aligned."""
    old = Counter(components(left).split("."))
    new = Counter(components(retro).split("."))
    missing = list((new - old).elements())
    extra = list((old - new).elements())
    if not missing or len(extra) <= len(missing):
        return None
    anchored = bool(old & new)
    for target in sorted(missing, key=len, reverse=True):
        # The last matching position wins a tie, as in the original implementation.
        score, index = max((similarity(target, mol), i) for i, mol in enumerate(extra))
        if score < 0.12:
            return None
        anchored |= score >= 0.4
        extra.pop(index)
    return ".".join(sorted([*new.elements(), *extra])) if anchored else None
