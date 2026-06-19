"""
entrenar_parteA.py  -  Bucle de entrenamiento Q-Learning para la Parte A.

Uso:
    python entrenar_parteA.py                       # 50 000 episodios, modo estándar
    python entrenar_parteA.py --episodios 80000
    python entrenar_parteA.py --semilla 42
    python entrenar_parteA.py --semilla 7 --grafica

El script:
  1. Genera el laberinto (10×10, 60% obs, 10 basuras).
  2. Entrena el agente Q-Learning.
  3. Evalúa la política greedy y la compara con BFS.
  4. Guarda el modelo en modelo_parteA.pkl.
  5. (Opcional) Genera curvas de aprendizaje en figuras/curvas_parteA.png.
"""
import argparse
import math
import os
import pickle
import random
import time

from entorno_parteA import generar, render, N_BASURA
from motor_parteA   import JuegoA, MASCARA_COMPLETA, LIMITE_PASOS
from agente_parteA  import AgenteQ, resolver_q, resolver_bfs

EPISODIOS_DEFECTO = 50_000

# Hiperparámetros del entrenamiento
ALPHA       = 0.15
GAMMA       = 0.97
EPS_INICIO  = 1.0
EPS_FINAL   = 0.05
Q_INICIAL   = 50.0     # inicialización optimista


# ---------------------------------------------------------------------------
# Entrenador
# ---------------------------------------------------------------------------
class EntrenadorA:
    """Entrena un AgenteQ sobre un LaberintoA fijo."""

    def __init__(self, lab, total_episodios, semilla=None,
                 alpha=ALPHA, gamma=GAMMA,
                 eps_inicio=EPS_INICIO, eps_final=EPS_FINAL,
                 q_inicial=Q_INICIAL, p_exploring=0.6):

        self.lab     = lab
        self.juego   = JuegoA(lab)
        self.agente  = AgenteQ(alpha=alpha, gamma=gamma, q_inicial=q_inicial)
        self.rng     = random.Random(semilla)
        self.total   = total_episodios

        self.eps_inicio = eps_inicio
        self.eps_final  = eps_final
        self.tau = max(1.0, total_episodios / 6.0)   # decaimiento exponencial

        self.episodio = 0
        self.p_exploring = p_exploring

        # Celdas libres para exploring starts
        import numpy as np
        from entorno_parteA import OBSTACULO
        self.celdas_libres = [
            (r, c) for r in range(lab.size) for c in range(lab.size)
            if lab.board[r, c] != OBSTACULO and (r, c) != lab.carga
        ]

        # Históricos (solo episodios desde el inicio real)
        self.hist_recompensa = []
        self.hist_pasos      = []
        self.hist_basuras    = []
        self.hist_exito      = []

    # -- epsilon actual ----------------------------------------------------
    def epsilon(self):
        return self.eps_final + (self.eps_inicio - self.eps_final) * \
               math.exp(-self.episodio / self.tau)

    # -- un episodio -------------------------------------------------------
    def _correr_episodio(self):
        eps = self.epsilon()

        # Exploring start: algunas veces comenzar en posición y máscara aleatorias
        explorando = (self.p_exploring > 0 and
                      self.rng.random() < self.p_exploring)
        if explorando:
            inicio = self.rng.choice(self.celdas_libres)
            # Máscara aleatoria (al menos una basura pendiente)
            n_pendientes = self.rng.randint(1, N_BASURA)
            bits = self.rng.sample(range(N_BASURA), n_pendientes)
            mascara = sum(1 << b for b in bits)
            s = self.juego.reset(inicio=inicio, mascara_inicial=mascara)
        else:
            s = self.juego.reset()

        r_total = 0
        while not (self.juego.terminado or self.juego.truncado):
            a  = self.agente.elegir_accion(s, eps, self.rng)
            s2, r, terminal, truncado, _ = self.juego.step(a)
            # No hacer bootstrap en terminal o truncado
            self.agente.update(s, a, r, s2, terminal or truncado)
            s = s2
            r_total += r

        # Solo guardar métricas de episodios reales (desde el inicio)
        if not explorando:
            self.hist_recompensa.append(r_total)
            self.hist_pasos.append(self.juego.pasos)
            self.hist_basuras.append(self.juego.n_basuras_recogidas)
            self.hist_exito.append(1 if self.juego.gano else 0)

        self.episodio += 1

    # -- lote --------------------------------------------------------------
    def entrenar_lote(self, n):
        objetivo = min(self.total, self.episodio + n)
        while self.episodio < objetivo:
            self._correr_episodio()

    @property
    def terminado(self):
        return self.episodio >= self.total

    def metricas(self):
        return {
            'recompensa'  : self.hist_recompensa,
            'pasos'       : self.hist_pasos,
            'basuras'     : self.hist_basuras,
            'exito'       : self.hist_exito,
            'episodios'   : self.episodio,
        }


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------
def guardar_modelo(path, lab, agente, metricas):
    with open(path, 'wb') as f:
        pickle.dump({
            'lab'     : lab,
            'q'       : agente.q,
            'alpha'   : agente.alpha,
            'gamma'   : agente.gamma,
            'metricas': metricas,
        }, f)
    print(f"Modelo guardado en: {path}")


def cargar_modelo(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    ag = AgenteQ(alpha=data.get('alpha', ALPHA),
                 gamma=data.get('gamma', GAMMA))
    ag.q = data['q']
    return data['lab'], ag, data.get('metricas', {})


# ---------------------------------------------------------------------------
# Gráficas de aprendizaje
# ---------------------------------------------------------------------------
def generar_graficas(metricas, salida='figuras/curvas_parteA.png'):
    """Genera curvas de recompensa, pasos y basuras recolectadas."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[AVISO] matplotlib no disponible; no se generan gráficas.")
        return

    def suavizar(datos, ventana=200):
        if len(datos) < ventana:
            return datos
        return np.convolve(datos, np.ones(ventana)/ventana, mode='valid')

    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    fig.suptitle('Parte A — Robot Recolector (Q-Learning)', fontsize=14,
                 fontweight='bold')

    ep = range(len(metricas['recompensa']))

    # Recompensa
    ax = axes[0]
    ax.plot(ep, metricas['recompensa'], alpha=0.2, color='steelblue')
    suav = suavizar(metricas['recompensa'])
    ax.plot(range(len(suav)), suav, color='steelblue', linewidth=2)
    ax.set_ylabel('Recompensa acumulada')
    ax.set_title('Recompensa por episodio')
    ax.grid(True, alpha=0.3)

    # Basuras recogidas
    ax = axes[1]
    ax.plot(ep, metricas['basuras'], alpha=0.2, color='green')
    suav = suavizar(metricas['basuras'])
    ax.plot(range(len(suav)), suav, color='green', linewidth=2)
    ax.set_ylabel('Basuras recogidas')
    ax.set_ylim(0, N_BASURA + 0.5)
    ax.axhline(N_BASURA, color='red', linestyle='--', alpha=0.5,
               label=f'Máximo ({N_BASURA})')
    ax.legend()
    ax.set_title('Basuras recolectadas por episodio')
    ax.grid(True, alpha=0.3)

    # Tasa de éxito
    ax = axes[2]
    suav = suavizar(metricas['exito'])
    ax.plot(range(len(suav)), [v * 100 for v in suav],
            color='orange', linewidth=2)
    ax.set_ylabel('% Éxito')
    ax.set_ylim(0, 105)
    ax.set_xlabel('Episodio')
    ax.set_title('Tasa de éxito (limpieza completa)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(salida) if os.path.dirname(salida) else '.',
                exist_ok=True)
    plt.savefig(salida, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Gráficas guardadas en: {salida}")


# ---------------------------------------------------------------------------
# Utilidades de reporte
# ---------------------------------------------------------------------------
def _media_final(lista, ventana=200):
    cola = lista[-ventana:] if len(lista) >= ventana else lista
    return sum(cola) / len(cola) if cola else 0.0


def _imprimir_resultado(res, etiqueta):
    gano  = '✓ SÍ' if res['gano'] else '✗ NO'
    print(f"  [{etiqueta}]  Éxito: {gano}  |  "
          f"Basuras: {res['basuras_recogidas']}/{N_BASURA}  |  "
          f"Pasos: {res['pasos']}  |  "
          f"Recompensa: {res['recompensa']:+.0f}")


# ---------------------------------------------------------------------------
# CLI principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='Entrena el agente Q-Learning para la Parte A.')
    ap.add_argument('--episodios', type=int, default=EPISODIOS_DEFECTO)
    ap.add_argument('--semilla',   type=int, default=None)
    ap.add_argument('--alpha',     type=float, default=ALPHA)
    ap.add_argument('--gamma',     type=float, default=GAMMA)
    ap.add_argument('--salida',    default='modelo_parteA.pkl')
    ap.add_argument('--grafica',   action='store_true',
                    help='Generar gráficas de aprendizaje')
    args = ap.parse_args()

    # 1) Generar laberinto
    print("=" * 60)
    print("  PARTE A — Robot Recolector de Basura (10×10, 60% obs)")
    print("=" * 60)
    rng_lab = random.Random(args.semilla)
    lab = generar(rng=rng_lab)
    import numpy as np
    from entorno_parteA import OBSTACULO
    n_obs = int(np.sum(lab.board == OBSTACULO))
    pct   = n_obs / (lab.size ** 2) * 100
    print(f"\nLaberinto generado:")
    print(f"  Tamaño       : {lab.size}×{lab.size}")
    print(f"  Obstáculos   : {n_obs} ({pct:.1f}%)")
    print(f"  Basuras      : {len(lab.basuras)}")
    print(f"  Robot (inicio): {lab.robot}")
    print(f"  Centro carga : {lab.carga}")
    print()
    print(render(lab))
    print()

    # 2) Evaluación previa con BFS (referencia óptima)
    juego = JuegoA(lab)
    res_bfs = resolver_bfs(juego, lab)
    print("--- Referencia BFS (planificación óptima) ---")
    _imprimir_resultado(res_bfs, 'BFS')
    print()

    # 3) Entrenamiento Q-Learning
    print(f"Entrenando Q-Learning durante {args.episodios:,} episodios...")
    print(f"  alpha={args.alpha}  gamma={args.gamma}")
    t0 = time.time()
    e = EntrenadorA(lab, args.episodios, semilla=args.semilla,
                    alpha=args.alpha, gamma=args.gamma)
    paso = max(1, args.episodios // 10)
    while not e.terminado:
        e.entrenar_lote(paso)
        pct_exito = _media_final(e.hist_exito) * 100
        med_basuras = _media_final(e.hist_basuras)
        med_rec = _media_final(e.hist_recompensa)
        print(f"  ep {e.episodio:6d}/{args.episodios}  "
              f"eps={e.epsilon():.3f}  "
              f"basuras_med={med_basuras:.1f}/{N_BASURA}  "
              f"recomp={med_rec:+.1f}  "
              f"éxito={pct_exito:.1f}%")
    t1 = time.time()
    print(f"\nEntrenamiento completado en {t1 - t0:.1f}s")

    # 4) Evaluación final — política greedy
    print("\n--- Política Q-Learning aprendida (greedy) ---")
    res_q = resolver_q(juego, e.agente)
    _imprimir_resultado(res_q, 'Q-Learning')
    print()

    # 5) Tablero final con trayectoria marcada (ASCII)
    if res_q['gano'] or res_q['basuras_recogidas'] > 0:
        print("Trayectoria del agente (últimas posiciones):")
        # Mostrar el estado final del tablero
        juego2 = JuegoA(lab)
        juego2.reset()
        for ac in _extraer_acciones(res_q['trayectoria']):
            if juego2.terminado or juego2.truncado:
                break
            juego2.step(ac)
        print(render(lab, juego2.robot_pos, juego2.basuras_restantes))
        print()

    # 6) Resumen comparativo
    print("=" * 60)
    print("  RESUMEN COMPARATIVO")
    print("=" * 60)
    print(f"{'Métrica':<25} {'BFS':>10} {'Q-Learning':>12}")
    print("-" * 50)
    print(f"{'Basuras recogidas':<25} {res_bfs['basuras_recogidas']:>10}/{N_BASURA} "
          f"{res_q['basuras_recogidas']:>10}/{N_BASURA}")
    print(f"{'Pasos realizados':<25} {res_bfs['pasos']:>10} {res_q['pasos']:>12}")
    print(f"{'Recompensa total':<25} {res_bfs['recompensa']:>+10.0f} "
          f"{res_q['recompensa']:>+12.0f}")
    print(f"{'Limpieza completa':<25} {'Sí' if res_bfs['gano'] else 'No':>10} "
          f"{'Sí' if res_q['gano'] else 'No':>12}")
    if res_bfs['pasos'] > 0:
        efic = res_bfs['pasos'] / max(1, res_q['pasos']) * 100
        print(f"{'Eficiencia Q vs BFS':<25} {'':>10} {efic:>11.1f}%")
    print("=" * 60)

    # 7) Guardar modelo
    guardar_modelo(args.salida, lab, e.agente, e.metricas())

    # 8) Gráficas (opcional)
    if args.grafica:
        generar_graficas(e.metricas())


def _extraer_acciones(trayectoria):
    """Convierte lista de posiciones en lista de acciones (índices)."""
    from entorno_parteA import ACCIONES
    acciones = []
    for i in range(len(trayectoria) - 1):
        r0, c0 = trayectoria[i]
        r1, c1 = trayectoria[i + 1]
        dr, dc = r1 - r0, c1 - c0
        if (dr, dc) in ACCIONES:
            acciones.append(ACCIONES.index((dr, dc)))
    return acciones


if __name__ == '__main__':
    main()
