import numpy as np
import pandas as pd
from pymatgen.core import Element


# Electronic descriptors(d and f electrons)
def d_electrons(el):
    """Total number of d electrons."""
    return sum(num for n, orb, num in el.full_electronic_structure if orb == "d")
def f_electrons(el):
    """Total number of f electrons."""
    return sum(num for n, orb, num in el.full_electronic_structure if orb == "f")

# Generic weighted statistics

def weighted_property(comp, property_func):
    """
    Compute weighted statistics for any elemental property.Statistics
    returned:mean, avg_dev (weighted average absolute deviation),std, min, max, range
    """
    values = []
    weights = []
    for el, amt in comp.items():
        try:
            val = property_func(el)
            if val is None or np.isnan(val):
                continue
            values.append(float(val))
            weights.append(float(amt))
        except Exception:
            continue
    if len(values) == 0:
        return {"mean": np.nan,"avg_dev": np.nan,"std": np.nan,"min": np.nan,
            "max": np.nan,"range": np.nan}

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mean = np.average(values, weights=weights)  # Weighted mean
    avg_dev = np.average(np.abs(values - mean), weights=weights)  # Weighted average deviation
    variance = np.average((values - mean) ** 2, weights=weights)    # Weighted variance
    std = np.sqrt(variance)
    return {"mean": mean,"avg_dev": avg_dev,"std": std,"min": values.min(),
        "max": values.max(),"range": values.max() - values.min()}
# Elemental properties
properties = {
    "atomic_number": lambda e: e.Z,
    "atomic_mass": lambda e: float(e.atomic_mass),
    "electronegativity": lambda e: e.X,
    "group": lambda e: e.group,
    "period": lambda e: e.row,
    "first_ionization_energy":
        lambda e: e.ionization_energies[0] if len(e.ionization_energies) > 0 else np.nan,
    "d_electrons": d_electrons,
    "f_electrons": f_electrons}

# check descriptors for ONE composition

def compute_descriptors(comp):
    descriptors = {}
    for prop_name, prop_func in properties.items():
        stats = weighted_property(comp, prop_func)
        for stat_name, value in stats.items():
            descriptors[f"{prop_name}_{stat_name}"] = value
    return descriptors
#Estimate the number of unpaired electrons in the ground-state neutral atom using Hund's rule.
def count_unpaired_electrons(el):
    unpaired = 0
    orbital_capacity = {"s": 2,"p": 6,"d": 10,"f": 14}
    orbital_count = {"s": 1,"p": 3,"d": 5,"f": 7}
    for n, orb, electrons in el.full_electronic_structure:
        if orb not in orbital_capacity:
            continue
        norb = orbital_count[orb]
        # Hund filling
        if electrons <= norb:
            # each electron occupies a different orbital
            unpaired += electrons
        else:
            # remaining electrons start pairing
            unpaired += 2 * norb - electrons
    return max(unpaired, 0)
#Spin-only magnetic moment
def spin_only_moment(el):
    n = count_unpaired_electrons(el)
    return np.sqrt(n * (n + 2))
from matminer.featurizers.composition import (ElementProperty,ElementFraction,Stoichiometry,)

def add_composition_descriptors(df,composition_col="composition",
    use_magpie=True,use_deml=True,use_element_fraction=True,use_stoichiometry=True,
    ignore_errors=True):
    df = df.copy()
    if use_magpie:
        print("Adding Magpie descriptors...")
        magpie = ElementProperty.from_preset("magpie")
        df = magpie.featurize_dataframe(df,col_id=composition_col,ignore_errors=ignore_errors)
    if use_deml:
        print("Adding Deml descriptors...")
        deml = ElementProperty.from_preset("deml")
        df = deml.featurize_dataframe(df,col_id=composition_col,ignore_errors=ignore_errors)
    if use_element_fraction:
        print("Adding ElementFraction descriptors...")
        ef = ElementFraction()
        df = ef.featurize_dataframe(df,col_id=composition_col,ignore_errors=ignore_errors)
    if use_stoichiometry:
        print("Adding Stoichiometry descriptors...")
        stoich = Stoichiometry()
        df = stoich.featurize_dataframe(df,col_id=composition_col,ignore_errors=ignore_errors)
    print(f"\nTotal number of features: {df.shape[1]}")
    return df

from pymatgen.core import Composition
from matminer.featurizers.conversions import StrToComposition
MAGNETIC_NAMES = ["spin_moment_mean", "spin_moment_avg_dev", "spin_moment_std",
                  "spin_moment_min", "spin_moment_max", "spin_moment_range"]

def generate_features(formulas):
    if isinstance(formulas, str):
        formulas = [formulas]
    df = pd.DataFrame({"Material_Name": list(formulas)})
    if df.empty:
        raise ValueError("Supply at least one chemical formula.")
    stc = StrToComposition()
    df = stc.featurize_dataframe(df, "Material_Name")
    descriptor_df = df["composition"].apply(compute_descriptors).apply(pd.Series)
    magnetic_df = df["composition"].apply(lambda x: weighted_property(x, spin_only_moment)).apply(pd.Series)
    magnetic_df.columns = MAGNETIC_NAMES
    df = pd.concat([df, descriptor_df, magnetic_df], axis=1)
    df = add_composition_descriptors(df, composition_col="composition")
    raw = df.drop(columns=["Material_Name", "composition"])
    return raw

