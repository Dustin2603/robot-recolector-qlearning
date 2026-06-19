"""
jugar_parteA.py  -  Demo por consola para la Parte A.

Entrena (o carga) el agente y anima paso a paso la solución en terminal.

Uso:
    python jugar_parteA.py                          # genera, entrena, anima
    python jugar_parteA.py --semilla 42
    python jugar_parteA.py --bfs                    # usa planificación BFS pura
    python jugar_parteA.py --cargar modelo_parteA.pkl
    python jugar_parteA.py --semilla 7 --paso-a-paso
    python jugar_parteA.py --episodios 30000
"""
import argparse
import os
import random
import time

from entorno_parteA import (
    generar, render, N_BASURA, NOMBRES_ACC
)
from motor_parteA   import JuegoA
from agente_parteA  import AgenteQ, AgenteBFS
from entrenar_parteA import EntrenadorA, cargar_modelo, EPISODIOS_DEFECTO


# ---------------------------------------------------------------------------
# Utilidades de pantalla
# ---------------------------------------------------------------------------
def _limpiar():
    os.system('cls' if os.name == 'nt' else 'clear')


def _frame(lab, juego, accion=None, recompensa=None, evento=None,
           modo='Q-Learning'):
    """Dibuja un fotograma de la animación."""
    _limpiar()
    print("=" * 50)
    print(f"  PARTE A — Robot Recolector  [{modo}]")
    print("=" * 50)
    print(render(lab, juego.robot_pos, juego.basuras_restantes))
    print()
    print("  R=Robot  B=Basura  X=Obstáculo  C=Centro Carga")
    print("  " + "-" * 46)
    mov = NOMBRES_ACC[accion] if accion is not None else '(inicio)'
    rec_str = f'{recompensa:+d}' if recompensa is not None else '  0'
    print(f"  Paso : {juego.pasos:3d}  │  Movimiento : {mov:<10s}")
    print(f"  Recmp: {rec_str:>4s}  │  Evento     : {evento or 'inicio'}")
    print(f"  Basuras recogidas : {juego.n_basuras_recogidas}/{N_BASURA}")
    print(f"  Recompensa total  : {juego.recompensa_total:+d}")
    print("  " + "-" * 46)


def _esperar(retardo, paso_a_paso):
    if paso_a_paso:
        try:
            input("  [ENTER → siguiente paso]")
        except EOFError:
            time.sleep(retardo)
    else:
        time.sleep(retardo)


# ---------------------------------------------------------------------------
# Animación Q-Learning
# ---------------------------------------------------------------------------
def animar_q(lab, agente, retardo=0.25, paso_a_paso=False):
    juego = JuegoA(lab)
    juego.reset()
    _frame(lab, juego, modo='Q-Learning')
    _esperar(retardo, paso_a_paso)

    while not (juego.terminado or juego.truncado):
        estado  = juego._estado()
        accion  = agente.mejor_accion(estado)
        _, r, _, _, info = juego.step(accion)
        _frame(lab, juego, accion, r, info.get('evento'), modo='Q-Learning')
        _esperar(retardo, paso_a_paso)

    _resumen(juego, 'Q-Learning')


# ---------------------------------------------------------------------------
# Animación BFS
# ---------------------------------------------------------------------------
def animar_bfs(lab, retardo=0.25, paso_a_paso=False):
    bfs   = AgenteBFS()
    plan  = bfs.planificar(lab)
    juego = JuegoA(lab)
    juego.reset()
    _frame(lab, juego, modo='BFS')
    _esperar(retardo, paso_a_paso)

    for accion in plan:
        if juego.terminado or juego.truncado:
            break
        _, r, _, _, info = juego.step(accion)
        _frame(lab, juego, accion, r, info.get('evento'), modo='BFS')
        _esperar(retardo, paso_a_paso)

    _resumen(juego, 'BFS')


# ---------------------------------------------------------------------------
# Resumen final
# ---------------------------------------------------------------------------
def _resumen(juego, modo):
    print()
    print("  " + "=" * 46)
    if juego.gano:
        print(f"  ✓ ÉXITO — Limpieza completa en {juego.pasos} pasos.")
    elif juego.truncado:
        print(f"  ✗ INCOMPLETO — Límite de pasos alcanzado.")
    else:
        print(f"  ✗ FIN DE EPISODIO.")
    pct = juego.n_basuras_recogidas / N_BASURA * 100
    print(f"  Basuras recogidas : {juego.n_basuras_recogidas}/{N_BASURA} "
          f"({pct:.0f}%)")
    print(f"  Pasos realizados  : {juego.pasos}")
    print(f"  Recompensa final  : {juego.recompensa_total:+d}")
    print(f"  Modo              : {modo}")
    print("  " + "=" * 46)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='Demo consola — Parte A Robot Recolector.')
    ap.add_argument('--semilla',     type=int,   default=None)
    ap.add_argument('--episodios',   type=int,   default=EPISODIOS_DEFECTO)
    ap.add_argument('--cargar',      default=None,
                    help='Modelo ya entrenado (.pkl)')
    ap.add_argument('--bfs',         action='store_true',
                    help='Usar planificación BFS en vez de Q-Learning')
    ap.add_argument('--retardo',     type=float, default=0.25,
                    help='Segundos entre pasos de la animación')
    ap.add_argument('--paso-a-paso', action='store_true',
                    help='Avanzar con ENTER')
    args = ap.parse_args()

    # --- Obtener laberinto + agente ---
    if args.cargar and not args.bfs:
        lab, agente, _ = cargar_modelo(args.cargar)
        print(f"Modelo cargado desde {args.cargar}.")
        time.sleep(0.8)
    else:
        lab = generar(rng=random.Random(args.semilla))
        if not args.bfs:
            print(f"Entrenando {args.episodios:,} episodios... (espera)")
            e = EntrenadorA(lab, args.episodios, semilla=args.semilla)
            e.entrenar_lote(args.episodios)
            agente = e.agente
            print("¡Listo!")
            time.sleep(0.6)

    # --- Mostrar tablero inicial ---
    _limpiar()
    print("=" * 50)
    print("  PARTE A — Robot Recolector de Basura")
    print("=" * 50)
    print(render(lab))
    print()
    import numpy as np
    from entorno_parteA import OBSTACULO
    n_obs = int(np.sum(lab.board == OBSTACULO))
    pct   = n_obs / (lab.size ** 2) * 100
    print(f"  Obstáculos: {n_obs} ({pct:.0f}%)  │  Basuras: {N_BASURA}")
    print(f"  Robot: {lab.robot}  │  Centro carga: {lab.carga}")
    _esperar(1.5, False)

    # --- Animar ---
    if args.bfs:
        animar_bfs(lab, retardo=args.retardo, paso_a_paso=args.paso_a_paso)
    else:
        animar_q(lab, agente, retardo=args.retardo,
                 paso_a_paso=args.paso_a_paso)


if __name__ == '__main__':
    main()
