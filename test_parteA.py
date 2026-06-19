"""
test_parteA.py  -  Pruebas de humo para la Parte A.

Verifica:
  1. Generación del laberinto (tamaño, densidad obstáculos, n basuras).
  2. Mecánica del juego (movimientos, choques, recolección, fin).
  3. Agente BFS (encuentra solución óptima).
  4. Agente Q-Learning (aprende a recolectar basura).
  5. Persistencia del modelo (guardar / cargar).

Ejecutar:   python test_parteA.py
"""
import os
import random
import tempfile

from entorno_parteA  import (generar, render, N_BASURA, TAMANO,
                              OBSTACULO, POS_ROBOT, POS_CARGA,
                              celdas_alcanzables)
from motor_parteA    import JuegoA, MASCARA_COMPLETA
from agente_parteA   import AgenteQ, AgenteBFS, resolver_bfs, resolver_q
from entrenar_parteA import EntrenadorA, guardar_modelo, cargar_modelo

PASS = "✓"
FAIL = "✗"


def check(nombre, condicion, detalle=""):
    status = PASS if condicion else FAIL
    print(f"  {status}  {nombre}" + (f"  ({detalle})" if detalle else ""))
    if not condicion:
        raise AssertionError(nombre)


# ---------------------------------------------------------------------------
def test_generacion():
    print("\n[1] Generación del laberinto")
    rng = random.Random(42)
    lab = generar(rng=rng)

    n_obs = int(sum(lab.board[r, c] == OBSTACULO
                    for r in range(TAMANO) for c in range(TAMANO)))
    pct = n_obs / (TAMANO * TAMANO)

    check("Tamaño 10×10", lab.size == TAMANO, f"{lab.size}")
    check("Exactamente 10 basuras", len(lab.basuras) == N_BASURA,
          str(len(lab.basuras)))
    check("Densidad obstáculos ≥ 40%", pct >= 0.40, f"{pct:.1%}")
    check("Robot en (0,0)", lab.robot == POS_ROBOT)
    check("Centro carga en (9,9)", lab.carga == POS_CARGA)
    check("Robot NO es obstáculo", lab.board[0, 0] != OBSTACULO)
    check("Carga NO es obstáculo", lab.board[9, 9] != OBSTACULO)

    # Todas las basuras alcanzables desde el robot
    alcanzables = celdas_alcanzables(lab.board, lab.robot)
    check("Centro carga alcanzable", lab.carga in alcanzables)
    for i, b in enumerate(lab.basuras):
        check(f"Basura {i} alcanzable", b in alcanzables, str(b))

    print(f"     Obstáculos: {n_obs}/{TAMANO*TAMANO} ({pct:.1%})")
    return lab


def test_mecanica(lab):
    print("\n[2] Mecánica del juego")
    juego = JuegoA(lab)
    estado = juego.reset()

    check("Estado inicial válido", isinstance(estado, tuple) and len(estado) == 3)
    check("Máscara inicial completa", juego.mascara == MASCARA_COMPLETA)
    check("Pasos = 0", juego.pasos == 0)
    check("No terminado al inicio", not juego.terminado)

    # Intentar moverse fuera del límite (robot en (0,0), ir arriba = choque)
    s, r, term, trunc, info = juego.step(0)  # Arriba → fuera
    check("Choque da -5", r == -5, str(r))
    check("Choque NO termina episodio", not term)
    check("Robot no se mueve en choque", juego.robot_pos == lab.robot)

    return juego


def test_bfs(lab):
    print("\n[3] Agente BFS")
    juego = JuegoA(lab)
    res   = resolver_bfs(juego, lab)

    check("BFS gana", res['gano'])
    check("BFS recoge 10 basuras", res['basuras_recogidas'] == N_BASURA,
          str(res['basuras_recogidas']))
    check("BFS pasos > 0", res['pasos'] > 0, str(res['pasos']))
    check("Recompensa BFS > 0", res['recompensa'] > 0, str(res['recompensa']))
    print(f"     BFS: {res['basuras_recogidas']}/{N_BASURA} basuras  "
          f"{res['pasos']} pasos  recomp={res['recompensa']:+d}")
    return res


def test_qlearning(lab):
    print("\n[4] Agente Q-Learning (entrenamiento rápido)")
    e = EntrenadorA(lab, total_episodios=5000, semilla=7)
    e.entrenar_lote(5000)

    check("Entrenador terminó", e.terminado)
    check("Historial de recompensa no vacío", len(e.hist_recompensa) > 0)
    check("Agente tiene Q-Table", len(e.agente.q) > 0)

    # Media de basuras en los últimos 500 ep
    ultimas = e.hist_basuras[-500:] if len(e.hist_basuras) >= 500 \
              else e.hist_basuras
    media_b = sum(ultimas) / max(1, len(ultimas))
    check("Media basuras ≥ 3 (con 5k eps)", media_b >= 3,
          f"{media_b:.1f}")

    # Ejecutar política greedy
    juego = JuegoA(lab)
    res   = resolver_q(juego, e.agente)
    check("Q-agent recoge al menos 1 basura", res['basuras_recogidas'] >= 1,
          str(res['basuras_recogidas']))
    print(f"     Q: {res['basuras_recogidas']}/{N_BASURA} basuras  "
          f"{res['pasos']} pasos  recomp={res['recompensa']:+d}")
    return e.agente


def test_persistencia(lab, agente):
    print("\n[5] Persistencia del modelo")
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        path = f.name

    try:
        metricas = {'recompensa': [1, 2, 3], 'pasos': [10], 'basuras': [5],
                    'exito': [0], 'episodios': 100}
        guardar_modelo(path, lab, agente, metricas)
        check("Archivo creado", os.path.exists(path))

        lab2, ag2, met2 = cargar_modelo(path)
        check("Lab cargado", lab2 is not None)
        check("Agente cargado", ag2 is not None)
        check("Q-Table preservada", len(ag2.q) == len(agente.q))
    finally:
        os.unlink(path)


def test_render(lab):
    print("\n[6] Render ASCII")
    txt = render(lab)
    check("Render no vacío", len(txt) > 0)
    check("Contiene R", 'R' in txt)
    check("Contiene C", 'C' in txt)
    check("Contiene B", 'B' in txt)
    check("Contiene X", 'X' in txt)


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 55)
    print("  TEST Parte A — Robot Recolector de Basura")
    print("=" * 55)

    lab    = test_generacion()
    test_mecanica(lab)
    test_bfs(lab)
    agente = test_qlearning(lab)
    test_persistencia(lab, agente)
    test_render(lab)

    print("\n" + "=" * 55)
    print("  Todos los tests pasaron ✓")
    print("=" * 55)
