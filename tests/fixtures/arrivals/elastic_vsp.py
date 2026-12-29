import frequensolve as fs

CONTACT = 900.0
COVER = dict(Vp=3000.0, Vs=1550.0, Rho=2200.0)
BASE = dict(Vp=4300.0, Vs=2450.0, Rho=2500.0)
PHASES = ("P", "S", "PP", "PS", "SP", "SS")


def branches():
    face = fs.RayInterface("contact", CONTACT, 1, 2)
    phases = []
    for name in PHASES:
        phase = fs.RayPhase(name, mode=name[0])
        if len(name) > 1:
            phase = phase.reflect(face, outgoing=name[1])
        phases.append(phase)
    return phases
