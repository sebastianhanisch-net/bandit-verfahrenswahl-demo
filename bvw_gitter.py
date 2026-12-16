"""Das Gitter der Messungen „Nur den Besten finden“: Instanzfamilien, Armzahlen, Abstände, Züge je Arm, Läufe und Zufalls-Seeds.

Familien: „ga“ (eine Station 0,5, alle anderen 0,5 - D), „e“ (0,6; 0,6 - D; Rest 0,3), „z“ (Vehikel der Demo „Bandits“: 30 Instanzen mit je 100 Läufen),
„gross“ (wie „ga“ mit 32 bis 128 Armen). Budget T = c · K Züge."""

CGRID = (10, 20, 50, 100, 200, 500, 1000)
CGRID_GROSS = (10, 20, 50, 100, 200)


def instanzen() -> list:
    aus = []
    for K in (2, 3, 4, 8, 16):
        for D in (0.05, 0.1, 0.2):
            aus.append(dict(gruppe="ga", familie="ga", K=K, D=D, c=CGRID, R=2000, seed=5000 + K * 10 + int(D * 100)))
    for K in (4, 8, 16):
        for D in (0.05, 0.1):
            aus.append(dict(gruppe="e", familie="e", K=K, D=D, c=CGRID, R=2000, seed=6000 + K * 10 + int(D * 100)))
    for K in (8, 10):
        for D in (0.02, 0.05, 0.1, 0.2):
            aus.append(dict(gruppe="z", familie="z", K=K, D=D, c=CGRID, R=3000, seed=7000 + K * 10 + int(D * 100)))
    for K in (32, 64, 128):
        for D in (0.1, 0.2):
            aus.append(dict(gruppe="gross", familie="ga", K=K, D=D, c=CGRID_GROSS, R=1000, seed=10000 + K + int(D * 100)))
    return aus
