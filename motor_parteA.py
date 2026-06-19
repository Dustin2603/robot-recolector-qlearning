"""
motor_parteA.py  -  Mecánica del episodio (MDP) para la Parte A.

Estado = (fila, col, mascara_basura)
  donde mascara_basura es un entero de 10 bits:
  bit i = 1 → la basura i AÚN está en el tablero (no recogida).

Acciones: 0=Arriba 1=Abajo 2=Izquierda 3=Derecha

Recompensas:
  Recoger basura        → +10
  Llegar al centro carga→ +30  (solo cuando toda la basura fue recogida)
  Chocar obstáculo/borde→  -5  (el agente se queda en su sitio, no muere)
  Movimiento normal     →  -1

Fin del episodio:
  - El agente llega al centro de carga con TODAS las basuras recogidas.
  - Se supera el límite de pasos (truncado).

Diferencia con el motor original:
  - Chocar NO termina el episodio (el agente simplemente no se mueve y
    recibe -5). Esto es más realista para un robot de limpieza.
  - El episodio termina únicamente cuando llega al centro habiendo
    recogido todo, o por truncamiento.
"""
from entorno_parteA import (
    ACCIONES, N_BASURA, R_BASURA, R_CARGA, R_OBSTACULO, R_MOVIMIENTO,
    en_bounds, transitable
)

# Límite de pasos para evitar episodios infinitos
# (un recorrido óptimo en 10×10 con 60% obstáculos no pasa de ~400 pasos)
LIMITE_PASOS = 600

# Máscara con todos los bits a 1 (las 10 basuras presentes)
MASCARA_COMPLETA = (1 << N_BASURA) - 1


def limite_pasos():
    return LIMITE_PASOS


class JuegoA:
    """
    Entorno estilo Gym para la Parte A.

    Uso:
        juego = JuegoA(lab)
        estado = juego.reset()
        estado, recompensa, terminado, truncado, info = juego.step(accion)
    """

    def __init__(self, lab):
        self.lab = lab
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, inicio=None, mascara_inicial=None):
        """Reinicia el episodio. Permite exploring starts."""
        self.robot_pos  = inicio if inicio is not None else self.lab.robot
        # mascara: bit i=1 → basura i sigue en el tablero
        self.mascara    = mascara_inicial if mascara_inicial is not None \
                          else MASCARA_COMPLETA
        self.pasos      = 0
        self.recompensa_total = 0
        self.terminado  = False
        self.truncado   = False
        self.n_basuras_recogidas = N_BASURA - bin(self.mascara).count('1')
        return self._estado()

    # ------------------------------------------------------------------
    def _estado(self):
        r, c = self.robot_pos
        return (r, c, self.mascara)

    # ------------------------------------------------------------------
    def step(self, accion):
        if self.terminado or self.truncado:
            return self._estado(), 0, self.terminado, self.truncado, {}

        dr, dc = ACCIONES[accion]
        destino = (self.robot_pos[0] + dr, self.robot_pos[1] + dc)

        # --- CHOQUE: fuera de límites o es obstáculo ---
        if not en_bounds(destino) or not transitable(self.lab.board, destino):
            recompensa = R_OBSTACULO        # -5, el robot no se mueve
            self.recompensa_total += recompensa
            self.pasos += 1
            self._check_truncado()
            return self._estado(), recompensa, False, self.truncado, \
                   {'evento': 'choque'}

        # --- MOVIMIENTO VÁLIDO ---
        self.robot_pos = destino
        self.pasos += 1
        recompensa = R_MOVIMIENTO           # -1 por moverse
        evento = 'movimiento'

        # ¿Hay basura en esta celda?
        for i, pos_b in enumerate(self.lab.basuras):
            if pos_b == destino and (self.mascara >> i) & 1:
                self.mascara &= ~(1 << i)   # recoger basura i
                recompensa += R_BASURA      # +10
                self.n_basuras_recogidas += 1
                evento = 'basura'
                break

        # ¿Llegó al centro de carga con toda la basura?
        if destino == self.lab.carga and self.mascara == 0:
            recompensa += R_CARGA           # +30
            self.terminado = True
            evento = 'meta'

        self.recompensa_total += recompensa
        self._check_truncado()
        return self._estado(), recompensa, self.terminado, self.truncado, \
               {'evento': evento}

    def _check_truncado(self):
        if not self.terminado and self.pasos >= LIMITE_PASOS:
            self.truncado = True

    # ------------------------------------------------------------------
    @property
    def gano(self):
        return self.terminado and self.mascara == 0

    @property
    def basuras_restantes(self):
        """Conjunto de índices de basuras que aún no fueron recogidas."""
        return frozenset(i for i in range(N_BASURA) if (self.mascara >> i) & 1)

    def acciones_validas(self):
        """Acciones que no chocan desde la posición actual."""
        validas = []
        for a, (dr, dc) in enumerate(ACCIONES):
            d = (self.robot_pos[0] + dr, self.robot_pos[1] + dc)
            if en_bounds(d) and transitable(self.lab.board, d):
                validas.append(a)
        return validas


# ---------------------------------------------------------------------------
# Prueba rápida
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import random
    from entorno_parteA import generar, render

    lab = generar(rng=random.Random(42))
    juego = JuegoA(lab)
    estado = juego.reset()
    print("Estado inicial:", estado)
    print(render(lab, juego.robot_pos, juego.basuras_restantes))
    print(f"\nBasuras: {N_BASURA}  |  máscara: {bin(juego.mascara)}")
    print(f"Acciones válidas: {juego.acciones_validas()}")
