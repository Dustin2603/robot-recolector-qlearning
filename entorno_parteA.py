"""
entorno_parteA.py  -  Entorno Parte A: Robot Recolector de Basura.

Tablero 10x10 con:
  - ~60% de celdas como obstáculos (X)
  - Exactamente 10 elementos de basura (B)
  - Robot (R) en posición fija (0,0)
  - Centro de carga (C) en posición fija (9,9)

El tablero se genera aleatoriamente pero siempre se valida con BFS
que exista camino desde el robot hasta TODAS las basuras y hasta el
centro de carga. Si no se puede con 60%, se reduce la densidad.

Representación interna del board (numpy int8):
  LIBRE=0   OBSTACULO=1   BASURA=2

Las posiciones del robot (R) y centro de carga (C) son fijas y
se almacenan como atributos aparte (no en el board).

Estado del agente = (fila, col, basuras_restantes_frozenset)
  -> Usa una máscara de bits para compactar el frozenset en entero.
"""
import random
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# Constantes del tablero
# ---------------------------------------------------------------------------
LIBRE     = 0
OBSTACULO = 1
BASURA    = 2

# Acciones: 0=Arriba 1=Abajo 2=Izquierda 3=Derecha
ACCIONES     = [(-1, 0), (1, 0), (0, -1), (0, 1)]
NOMBRES_ACC  = ["Arriba", "Abajo", "Izquierda", "Derecha"]

# Recompensas según el enunciado
R_BASURA   = +10
R_CARGA    = +30
R_OBSTACULO = -5
R_MOVIMIENTO = -1

# Configuración Parte A
TAMANO       = 10
N_BASURA     = 10
PCT_OBSTACULOS = 0.60
POS_ROBOT    = (0, 0)
POS_CARGA    = (9, 9)


# ---------------------------------------------------------------------------
# Utilidades de navegación
# ---------------------------------------------------------------------------
def en_bounds(pos):
    r, c = pos
    return 0 <= r < TAMANO and 0 <= c < TAMANO


def transitable(board, pos):
    """True si la posición es válida y no es obstáculo."""
    if not en_bounds(pos):
        return False
    return board[pos[0], pos[1]] != OBSTACULO


def celdas_alcanzables(board, origen):
    """BFS: conjunto de celdas no-obstáculo alcanzables desde origen."""
    vistas = {origen}
    q = deque([origen])
    while q:
        r, c = q.popleft()
        for dr, dc in ACCIONES:
            nb = (r + dr, c + dc)
            if nb not in vistas and transitable(board, nb):
                vistas.add(nb)
                q.append(nb)
    return vistas


def distancia_bfs(board, origen, destino):
    """Distancia mínima (pasos) de origen a destino en el board, o inf."""
    if origen == destino:
        return 0
    dist = {origen: 0}
    q = deque([origen])
    while q:
        pos = q.popleft()
        for dr, dc in ACCIONES:
            nb = (pos[0] + dr, pos[1] + dc)
            if nb not in dist and transitable(board, nb):
                dist[nb] = dist[pos] + 1
                if nb == destino:
                    return dist[nb]
                q.append(nb)
    return float('inf')


# ---------------------------------------------------------------------------
# Clase LaberintoA
# ---------------------------------------------------------------------------
class LaberintoA:
    """Mapa de la Parte A con robot, basuras y centro de carga."""

    def __init__(self, board, basuras, robot=POS_ROBOT, carga=POS_CARGA):
        """
        board   : np.array (10,10) int8 — solo LIBRE/OBSTACULO (sin basura)
        basuras : lista de (fila,col) — posiciones de los 10 ítems de basura
        """
        self.board   = board               # estructura fija
        self.basuras = list(basuras)       # posiciones originales
        self.robot   = robot
        self.carga   = carga
        self.size    = TAMANO

    def es_obstaculo(self, pos):
        return self.board[pos[0], pos[1]] == OBSTACULO


# ---------------------------------------------------------------------------
# Generación aleatoria validada
# ---------------------------------------------------------------------------
def generar(rng=None, max_intentos=500):
    """
    Genera un LaberintoA con ~60% obstáculos y 10 basuras.
    Garantiza que:
      - Robot (0,0) y Centro (9,9) son siempre libres.
      - Todas las basuras son alcanzables desde (0,0).
      - El centro de carga es alcanzable desde todas las basuras.
      - Si no se logra con 60%, reduce obstáculos hasta lograrlo.
    """
    rng = rng or random.Random()

    robot, carga = POS_ROBOT, POS_CARGA
    # Celdas candidatas (excluye robot y carga)
    todas = [(r, c) for r in range(TAMANO) for c in range(TAMANO)
             if (r, c) not in (robot, carga)]

    n_obs = int(round(TAMANO * TAMANO * PCT_OBSTACULOS))

    while n_obs >= 0:
        for _ in range(max_intentos):
            board = np.zeros((TAMANO, TAMANO), dtype=np.int8)
            candidatas = list(todas)
            rng.shuffle(candidatas)
            # Colocar obstáculos (sin tocar robot/carga)
            for pos in candidatas[:n_obs]:
                board[pos[0], pos[1]] = OBSTACULO

            # Validar: robot y carga deben estar conectados
            alcanzables = celdas_alcanzables(board, robot)
            if carga not in alcanzables:
                continue

            # Celdas libres disponibles para basura (alcanzables, no robot/carga)
            libres_acc = [p for p in alcanzables
                          if p not in (robot, carga)]
            if len(libres_acc) < N_BASURA:
                continue

            # Colocar exactamente 10 basuras en celdas libres alcanzables
            basuras = rng.sample(libres_acc, N_BASURA)
            return LaberintoA(board, basuras)

        n_obs -= 1  # aflojar densidad

    raise RuntimeError("No se pudo generar un laberinto válido para Parte A.")


# ---------------------------------------------------------------------------
# Carga de mapas desde archivo
# ---------------------------------------------------------------------------
def cargar_mapa(ruta):
    """
    Carga un mapa 10x10 desde un archivo de texto.

    Simbolos aceptados:
      R = robot
      C = centro de carga
      B = basura
      X, # = obstaculo
      ., -, _ = celda libre

    Se aceptan filas con espacios ("R . X") o sin espacios ("R.X...").
    El archivo debe contener exactamente 1 R, 1 C y 10 B.
    """
    with open(ruta, "r", encoding="utf-8") as f:
        filas = []
        for raw in f:
            linea = raw.strip()
            if not linea or linea.startswith("//"):
                continue
            tokens = linea.split() if " " in linea else list(linea)
            filas.append(tokens)

    if len(filas) != TAMANO:
        raise ValueError(f"El mapa debe tener {TAMANO} filas.")
    if any(len(fila) != TAMANO for fila in filas):
        raise ValueError(f"Cada fila del mapa debe tener {TAMANO} columnas.")

    board = np.zeros((TAMANO, TAMANO), dtype=np.int8)
    basuras = []
    robot = None
    carga = None

    libres = {".", "-", "_", "0"}
    obstaculos = {"X", "#", "1"}

    for r, fila in enumerate(filas):
        for c, token in enumerate(fila):
            sym = token.upper()
            pos = (r, c)
            if sym in libres:
                continue
            if sym in obstaculos:
                board[r, c] = OBSTACULO
            elif sym == "B":
                basuras.append(pos)
            elif sym == "R":
                if robot is not None:
                    raise ValueError("El mapa solo puede tener un robot R.")
                robot = pos
            elif sym == "C":
                if carga is not None:
                    raise ValueError("El mapa solo puede tener un centro C.")
                carga = pos
            else:
                raise ValueError(f"Simbolo no valido en fila {r + 1}, columna {c + 1}: {token}")

    if robot is None:
        raise ValueError("El mapa debe incluir un robot R.")
    if carga is None:
        raise ValueError("El mapa debe incluir un centro de carga C.")
    if len(basuras) != N_BASURA:
        raise ValueError(f"El mapa debe tener exactamente {N_BASURA} basuras B.")
    if board[robot[0], robot[1]] == OBSTACULO or board[carga[0], carga[1]] == OBSTACULO:
        raise ValueError("R y C deben estar en celdas libres.")

    alcanzables = celdas_alcanzables(board, robot)
    faltantes = [p for p in basuras + [carga] if p not in alcanzables]
    if faltantes:
        raise ValueError("Todas las basuras y el centro de carga deben ser alcanzables desde R.")

    return LaberintoA(board, basuras, robot=robot, carga=carga)


# ---------------------------------------------------------------------------
# Render ASCII
# ---------------------------------------------------------------------------
_SIMBOLOS = {
    LIBRE: '.',
    OBSTACULO: 'X',
    BASURA: 'B',
}


def render(lab, robot_pos=None, basuras_restantes=None):
    """
    Devuelve el tablero como string ASCII.
    robot_pos        : posición actual del robot (sobreescribe 'R')
    basuras_restantes: set/frozenset de índices de basura aún no recogidas
                       (None = mostrar todas)
    """
    if robot_pos is None:
        robot_pos = lab.robot
    if basuras_restantes is None:
        basuras_restantes = set(range(len(lab.basuras)))

    # Construir mapa de posiciones especiales
    mapa_basura = {lab.basuras[i]: i for i in basuras_restantes}

    lineas = []
    for r in range(lab.size):
        fila = []
        for c in range(lab.size):
            pos = (r, c)
            if pos == robot_pos:
                sym = 'R'
            elif pos == lab.carga:
                sym = 'C'
            elif pos in mapa_basura:
                sym = 'B'
            elif lab.board[r, c] == OBSTACULO:
                sym = 'X'
            else:
                sym = '.'
        
            fila.append(sym)
        lineas.append(' '.join(fila))
    return '\n'.join(lineas)


# ---------------------------------------------------------------------------
# Prueba rápida
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import random as _r
    lab = generar(rng=_r.Random(42))
    n_obs = int(np.sum(lab.board == OBSTACULO))
    total = TAMANO * TAMANO
    pct = n_obs / total * 100
    print(f"Tablero {TAMANO}x{TAMANO}  |  Obstáculos: {n_obs}/{total} ({pct:.1f}%)")
    print(f"Basuras: {len(lab.basuras)}  |  Robot: {lab.robot}  |  Carga: {lab.carga}")
    print()
    print(render(lab))
