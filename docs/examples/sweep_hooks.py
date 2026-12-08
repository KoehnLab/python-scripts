"""Example hook file for create_sweep.py"""


def derive(parameters):
    # Anything that is too involved for the 'derived' section of the sweep description
    return {"memory_bytes": parameters["memory"] * 8 * 1024 * 1024}


def exclude(parameters):
    return parameters["basis"] == "cc-pVDZ" and parameters["scf"].startswith("{mcscf")
