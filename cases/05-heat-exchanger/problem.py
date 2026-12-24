"""One passage of a counter-flow plate heat exchanger: data shared by the FEM and PINN scripts.

    y = 2 H + t  +--------------------------------------+  insulated
       hot  --->  |  u(y) =  6 U s (1 - s)               |  --->
    y = H + t     +======================================+
       steel plate|  thickness t                         |
    y = H         +======================================+
       <---       |  u(y) = -6 U s (1 - s)               |  <--- cold
    y = 0         +--------------------------------------+  insulated
                 x = 0                                 x = L

s is the distance from the wall of the channel divided by H. Temperatures are scaled to
T = 1 at the hot inlet and T = 0 at the cold inlet. Lengths are scaled as X = x / L and Y = y / H,
which gives, with beta = (H / L)^2 and P = U H^2 / (alpha L):

    fluid   P (u / U) T_X = T_YY + beta T_XX
    plate   0 = T_YY + beta T_XX
    joint   T and k T_Y are continuous
"""
H, THICK, L = 2.0e-3, 0.5e-3, 0.1       # channel height, plate thickness, length [m]
U = 0.01                                # mean velocity [m/s]
K, RHO_CP = 0.6, 4.18e6                 # water: conductivity [W/m K], heat capacity [J/m3 K]
K_WALL = 16.0                           # stainless steel [W/m K]

RATIO = K_WALL / K
Y1, Y2, Y3 = 1.0, 1.0 + THICK / H, 2.0 + THICK / H      # cold | plate | hot


def groups(length=L):
    """The two numbers in the scaled equations: P = U H^2 / (alpha L) and beta = (H / L)^2."""
    return U * H ** 2 * RHO_CP / (K * length), (H / length) ** 2


def cold_speed(y):
    """Velocity / U in the cold channel; negative because it flows to the left."""
    return -6 * y * (1 - y)


def hot_speed(y):
    return 6 * (y - Y2) * (Y3 - y)


def textbook(length=L):
    """NTU and effectiveness with fully developed flow over the whole length.

    A balanced counter-flow exchanger has the same temperature difference everywhere, so each
    channel sees one wall with uniform flux and one insulated wall: Nu = 140 / 26 = 5.385
    on the hydraulic diameter 2 H.
    """
    h = 140 / 26 * K / (2 * H)
    overall = 1 / (2 / h + THICK / K_WALL)
    ntu = overall * length / (RHO_CP * U * H)
    return {"h": h, "overall": overall, "ntu": ntu, "effectiveness": ntu / (1 + ntu)}
