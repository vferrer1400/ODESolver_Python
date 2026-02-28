# AtheroscleroticPlaques Model
from dataclasses import dataclass
import numpy as np

@dataclass
class PrimitiveParameters:
    gamma_0: float
    L_th: float
    d_L: float
    d_m: float

@dataclass
class ATSScaledParameters:
    a: float
    b: float
    e: float
    f: float
    epsilon: float
    c: float
    d: float
    stress: float



# gamma_0 = 1.0  # baseline shear stress
# L_th = 50.0
# d_L = 2.4e-5
# d_m = 5.75e-6

BulezaiFig3Case= ATSScaledParameters(
    a = 1.0, b = 1.0, e = 1.0, f = 1.0, epsilon = 0.01, c = 0.05, d = 0.40, stress = 1.0
)

def k11(case: ATSScaledParameters):
    op1 = case.epsilon + case.c
    return op1

def k12(case: ATSScaledParameters):
    op1 = 0
    return op1

def k13(case: ATSScaledParameters):
    op1 = case.a / ( 1 + case.stress)
    return op1

def k14(case: ATSScaledParameters):
    op1 = 0
    return op1

def k21(case: ATSScaledParameters):
    op1 = case.c
    return op1

def K22(case: ATSScaledParameters):
    op1 = case.b
    return op1

def k23(case: ATSScaledParameters):
    op1 = 0
    return op1

def k24(case: ATSScaledParameters):
    op1 = 0
    return op1

def k31(case: ATSScaledParameters):
    op1 = case.d
    return op1

def k32(case: ATSScaledParameters):
    op1 = case.e
    return op1

def k33(case: ATSScaledParameters):
    op1 = 1
    return op1

def k34(case: ATSScaledParameters):
    op1 = 0
    return op1

def k41(case: ATSScaledParameters):
    op1 = 0
    return op1

def k42(case: ATSScaledParameters):
    op1 = case.b
    return op1

def k43(case: ATSScaledParameters):
    op1 = 0
    return op1

def k44(case: ATSScaledParameters):
    op1 = 0
    return op1

paramms = {
    'k11': k11(BulezaiFig3Case),
    'k12': k12(BulezaiFig3Case),
    'k13': k13(BulezaiFig3Case),
    'k14': k14(BulezaiFig3Case),
    'k21': k21(BulezaiFig3Case),
    'k22': K22(BulezaiFig3Case) ,
    'k23': k23(BulezaiFig3Case),
    'k24': k24(BulezaiFig3Case),
    'k31': k31(BulezaiFig3Case),
    'k32': k32(BulezaiFig3Case),
    'k33': k33(BulezaiFig3Case),
    'k34': k34(BulezaiFig3Case),
    'k41': k41(BulezaiFig3Case),
    'k42': k42(BulezaiFig3Case),
    'k43': k43(BulezaiFig3Case),
    'k44': k44(BulezaiFig3Case)
}
#Time evolution of atherosclerotic plaques
# y = [m,M,L,F] withg parameters to define within the model
def atherosclerotic_plaques(t, y, 
                            k11, k12, k13, k14,
                            k21, k22, k23, k24,
                            k31, k32, k33, k34,
                            k41, k42, k43, k44):
    """
    System of ODEs for atherosclerotic plaques model.
    y = [P, I, M] where P=plaque size, I=inflammation level, M=macrophage count
    """
    m, M, L, F = y

    L_sat = L / (1 + L)  # Saturation function for LDL
    m_sat = m / (BulezaiFig3Case.f + m)  # Saturation function for macrophages

    dmdt = - k11 * m + k12 * M + k13 * L_sat * m + k14 * F
    dMdt =   k21 * m - k22 * L_sat * M + k23 * L + k24 * F
    dLdt =   k31 * m_sat - k32 * L * M - k33 * L + k34 * F
    dFdt =   k41 * m + k42 * L_sat * M + k43 * L + k44 * F

    return np.array([dmdt, dMdt, dLdt, dFdt])