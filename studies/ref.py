"""Dimensional reference exchanger."""
import numpy as np
R0 = 0.075          # borehole radius, m
RP = 0.016          # pipe outer radius, m (32 mm PE)
XC = 0.040          # half shank spacing (centre offset), m
KS = 2.4            # ground conductivity W/mK
CS = 2.4e6          # ground volumetric capacity J/m3K
KG = 1.6            # grout conductivity
CG = 3.0e6          # grout volumetric capacity
CW = 4.18e6         # water volumetric capacity
E = 0.09            # fluid-to-outer-pipe-wall resistance per pipe, mK/W
H = 100.0           # borehole length m
MCP = 2090.0        # total capacity rate W/K (0.5 kg/s water)
AS = KS/CS; AG = KG/CG
T0S = R0**2/AS      # s
lam = KG/KS; gamma = AS/AG
rp = RP/R0; xc = XC/R0
beta = 2*np.pi*KG*E*rp
psi = H/(E*MCP)
C = 2*np.pi*KG*H/MCP
def pe_of(darcy_m_day): return CW*darcy_m_day/86400*R0/KS
def darcy_of(pe): return pe*KS/(CW*R0)*86400
if __name__ == "__main__":
    print(dict(lam=lam, gamma=gamma, rp=rp, xc=xc, beta=beta, psi=psi, C=C, t0_s=T0S, t0_h=T0S/3600,
               pe01=pe_of(0.1), pe1=pe_of(1.0)))
