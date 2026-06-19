"""
agente_parteA.py  -  Agente Q-Learning para la Parte A.

El espacio de estados (fila, col, mascara) es demasiado grande para una
tabla Q clásica (10×10×2^10 = 102 400 estados × 4 acciones). Por eso
se usa una Q-Table con dict (sparse), igual que el agente original, que
solo guarda los estados visitados.

Además se expone un agente GREEDY-BFS que usa búsqueda BFS pura (sin
aprendizaje) como referencia y como política de evaluación rápida.

Clase principal: AgenteQ   — Q-Learning tabular
Clase auxiliar : AgenteBFS — planificador BFS (no aprende, siempre óptimo)
"""
import pickle
import random

from entorno_parteA import (
    ACCIONES, N_BASURA, distancia_bfs, celdas_alcanzables
)

N_ACCIONES = len(ACCIONES)
Q_VERSION  = 2          # versión del formato .pkl

# ---------------------------------------------------------------------------
# Agente Q-Learning
# ---------------------------------------------------------------------------
class AgenteQ:
    """Q-Learning tabular con dict sparse.

    Estado = (fila, col, mascara_int).
    La máscara de 10 bits hace que el espacio sea manejable con un dict.

    Se usa inicialización optimista (q_inicial alto) para que el agente
    explore de forma sistemática.
    """

    def __init__(self, alpha=0.15, gamma=0.97, q_inicial=50.0):
        self.q = {}                            # {estado: [q0,q1,q2,q3]}
        self.alpha = alpha
        self.gamma = gamma
        self.q_inicial = q_inicial
        self._fila0 = [q_inicial] * N_ACCIONES

    # -- acceso a la tabla -------------------------------------------------
    def _fila(self, estado):
        """Fila Q del estado; crea con valores iniciales si no existe."""
        if estado not in self.q:
            self.q[estado] = list(self._fila0)
        return self.q[estado]

    def qvals(self, estado):
        return self.q.get(estado, self._fila0)

    # -- política ----------------------------------------------------------
    def elegir_accion(self, estado, epsilon, rng):
        if rng.random() < epsilon:
            return rng.randrange(N_ACCIONES)
        return self.mejor_accion(estado, rng)

    def mejor_accion(self, estado, rng=None):
        qv = self.qvals(estado)
        mejor = max(qv)
        candidatas = [i for i, v in enumerate(qv) if v == mejor]
        return (rng.choice(candidatas) if rng else candidatas[0])

    # -- actualización -----------------------------------------------------
    def update(self, estado, accion, recompensa, sig_estado, terminal):
        fila = self._fila(estado)
        if terminal:
            objetivo = recompensa
        else:
            objetivo = recompensa + self.gamma * max(self.qvals(sig_estado))
        fila[accion] += self.alpha * (objetivo - fila[accion])

    # -- persistencia ------------------------------------------------------
    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({
                'version': Q_VERSION,
                'q': self.q,
                'alpha': self.alpha,
                'gamma': self.gamma,
                'q_inicial': self.q_inicial,
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        ag = cls(alpha=data.get('alpha', 0.15),
                 gamma=data.get('gamma', 0.97),
                 q_inicial=data.get('q_inicial', 50.0))
        ag.q = data['q']
        return ag


# ---------------------------------------------------------------------------
# Agente BFS (planificador puro — sin aprendizaje)
# ---------------------------------------------------------------------------
class AgenteBFS:
    """
    Planifica la ruta óptima usando BFS repetido:
      1. Encuentra la basura más cercana alcanzable.
      2. Navega hasta ella.
      3. Repite hasta recoger todo.
      4. Regresa al centro de carga.

    Es determinista y siempre encuentra solución si existe.
    Sirve para comparación y para la evaluación final.
    """

    def planificar(self, lab):
        """
        Devuelve la lista de acciones completa para limpiar el tablero.
        lab: LaberintoA
        """
        from entorno_parteA import distancia_bfs
        board = lab.board
        pos   = lab.robot
        pendientes = list(range(len(lab.basuras)))
        acciones_total = []

        while pendientes:
            # Basura más cercana por BFS
            mejor = min(pendientes,
                        key=lambda i: distancia_bfs(board, pos, lab.basuras[i]))
            destino = lab.basuras[mejor]
            ruta = self._bfs_ruta(board, pos, destino)
            if ruta is None:
                break          # inalcanzable (no debería ocurrir)
            acciones_total.extend(ruta)
            pos = destino
            pendientes.remove(mejor)

        # Regresar al centro de carga
        ruta_carga = self._bfs_ruta(board, pos, lab.carga)
        if ruta_carga:
            acciones_total.extend(ruta_carga)

        return acciones_total

    def _bfs_ruta(self, board, origen, destino):
        """
        BFS que devuelve la lista de acciones (índices) para ir de
        origen a destino, o None si es inalcanzable.
        """
        if origen == destino:
            return []
        padre = {origen: None}
        accion_usada = {origen: None}
        q = [origen]
        idx = 0
        while idx < len(q):
            pos = q[idx]; idx += 1
            for a, (dr, dc) in enumerate(ACCIONES):
                nb = (pos[0] + dr, pos[1] + dc)
                if nb not in padre:
                    from entorno_parteA import en_bounds, transitable
                    if en_bounds(nb) and transitable(board, nb):
                        padre[nb] = pos
                        accion_usada[nb] = a
                        if nb == destino:
                            return self._reconstruir(padre, accion_usada,
                                                     origen, destino)
                        q.append(nb)
        return None

    def _reconstruir(self, padre, accion_usada, origen, destino):
        acciones = []
        pos = destino
        while pos != origen:
            acciones.append(accion_usada[pos])
            pos = padre[pos]
        acciones.reverse()
        return acciones


# ---------------------------------------------------------------------------
# Ejecutar política aprendida (greedy, sin actualizar)
# ---------------------------------------------------------------------------
def resolver_q(juego, agente, rng=None):
    """Corre un episodio con la política greedy del AgenteQ."""
    estado = juego.reset()
    trayectoria = [juego.robot_pos]
    eventos = []
    recompensa_total = 0

    while not (juego.terminado or juego.truncado):
        accion = agente.mejor_accion(estado, rng)
        estado, r, term, trunc, info = juego.step(accion)
        trayectoria.append(juego.robot_pos)
        eventos.append(info.get('evento'))
        recompensa_total += r

    return {
        'trayectoria'  : trayectoria,
        'eventos'      : eventos,
        'recompensa'   : juego.recompensa_total,
        'pasos'        : juego.pasos,
        'gano'         : juego.gano,
        'basuras_recogidas': juego.n_basuras_recogidas,
        'truncado'     : juego.truncado,
    }


def resolver_bfs(juego, lab):
    """Corre el episodio con el AgenteBFS (planificación pura)."""
    bfs = AgenteBFS()
    plan = bfs.planificar(lab)
    estado = juego.reset()
    trayectoria = [juego.robot_pos]
    eventos = []

    for accion in plan:
        if juego.terminado or juego.truncado:
            break
        estado, r, term, trunc, info = juego.step(accion)
        trayectoria.append(juego.robot_pos)
        eventos.append(info.get('evento'))

    return {
        'trayectoria'  : trayectoria,
        'eventos'      : eventos,
        'recompensa'   : juego.recompensa_total,
        'pasos'        : juego.pasos,
        'gano'         : juego.gano,
        'basuras_recogidas': juego.n_basuras_recogidas,
        'truncado'     : juego.truncado,
        'plan_bfs'     : plan,
    }
