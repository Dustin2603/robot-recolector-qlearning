"""
jugar_gui_parteA.py  -  Interfaz gráfica (pygame) para la Parte A.

Ventana con:
  · Tablero 10×10 con obstáculos, basuras, robot y centro de carga.
  · Panel lateral con progreso del entrenamiento + métricas en vivo.
  · Botones: [Resolver Q-Learning] [Resolver BFS] [Nuevo mapa] [Menú]
  · Animación del robot limpiando el tablero paso a paso.
  · Contador de basuras recogidas y recompensa acumulada.

Ejecutar:   python jugar_gui_parteA.py
Test headless: python jugar_gui_parteA.py --test
"""
import argparse
import math
import os
import sys
import random

import pygame

from entorno_parteA  import (generar, cargar_mapa, render, N_BASURA, NOMBRES_ACC, OBSTACULO)
from motor_parteA    import JuegoA
from agente_parteA   import AgenteQ, AgenteBFS
from entrenar_parteA import EntrenadorA, EPISODIOS_DEFECTO

# ---------------------------------------------------------------------------
# Layout y colores
# ---------------------------------------------------------------------------
ANCHO, ALTO  = 1020, 700
LAB_X        = 30
LAB_Y        = 90
LAB_LADO     = 540
PANEL_X      = 610
FPS          = 60

C_FONDO      = (245, 247, 242)
C_PANEL      = (230, 235, 226)
C_LIBRE      = (252, 252, 248)
C_OBST       = (52, 61, 70)
C_BASURA     = (218, 166, 48)
C_CARGA      = (34, 145, 104)
C_ROBOT      = (27, 102, 171)
C_RASTRO     = (121, 176, 196)
C_BORDE      = (182, 192, 184)
C_TXT        = (29, 36, 43)
C_TENUE      = (86, 99, 106)
C_BOTON      = (36, 94, 130)
C_BOTON_HOV  = (29, 122, 149)
C_BOTON_OFF  = (176, 184, 181)
C_BOTON_TXT  = (248, 251, 249)
C_OK         = (34, 145, 104)
C_ERROR      = (184, 57, 54)
C_BARRA      = (218, 166, 48)


# ---------------------------------------------------------------------------
# Botón
# ---------------------------------------------------------------------------
class Boton:
    def __init__(self, rect, texto, idn, habilitado=True):
        self.rect = pygame.Rect(rect)
        self.texto = texto
        self.idn = idn
        self.habilitado = habilitado

    def dibujar(self, surf, fuente, mouse):
        if not self.habilitado:
            color = C_BOTON_OFF
        elif self.rect.collidepoint(mouse):
            color = C_BOTON_HOV
        else:
            color = C_BOTON
        pygame.draw.rect(surf, color, self.rect, border_radius=8)
        col_txt = C_BOTON_TXT if self.habilitado else C_TENUE
        img = fuente.render(self.texto, True, col_txt)
        surf.blit(img, img.get_rect(center=self.rect.center))

    def clic(self, pos):
        return self.habilitado and self.rect.collidepoint(pos)


# ---------------------------------------------------------------------------
# Aplicación principal
# ---------------------------------------------------------------------------
class AppA:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((ANCHO, ALTO))
        pygame.display.set_caption("Parte A - Robot Recolector Q-Learning")
        self.clock = pygame.font.SysFont("Arial", 14)   # guardado después
        self.clock = pygame.time.Clock()

        self.f_titulo  = pygame.font.SysFont("Arial", 28, bold=True)
        self.f_sub     = pygame.font.SysFont("Arial", 20, bold=True)
        self.f_normal  = pygame.font.SysFont("Arial", 17)
        self.f_chico   = pygame.font.SysFont("Arial", 14)
        self.f_micro   = pygame.font.SysFont("Arial", 12)

        # Estado de la app
        self.lab        = None
        self.entrenador = None
        self.agente     = None
        self.total_eps  = EPISODIOS_DEFECTO
        self.juego      = None
        self.rastro     = []
        self.fase       = "inicio"   # inicio|entrenando|listo|resolviendo|fin
        self.modo_res   = None       # "q" | "bfs"
        self.msg        = ""
        self.t_ultimo   = 0
        self.intervalo  = 150        # ms entre pasos

        self._construir_botones()
        self._nuevo_mapa()

    # -----------------------------------------------------------------------
    def _construir_botones(self):
        bx, bw, bh = PANEL_X, 370, 42
        self.botones = [
            Boton((bx, 300, bw, bh), "Comenzar", "res_q", habilitado=False),
            Boton((bx, 352, bw, bh), "Resolver BFS (optimo)", "res_bfs",
                  habilitado=False),
            Boton((bx, 404, bw, bh), "Nuevo mapa", "nuevo"),
            Boton((bx, 456, bw, bh), "Cargar mapa", "cargar"),
            Boton((bx, 508, bw, bh), "Salir", "salir"),
        ]

    def _boton(self, idn):
        for b in self.botones:
            if b.idn == idn:
                return b

    # -----------------------------------------------------------------------
    def _nuevo_mapa(self):
        self._preparar_mapa(generar(), "Entrenando agente Q-Learning...")

    def _preparar_mapa(self, lab, msg):
        self.lab        = lab
        self.entrenador = EntrenadorA(self.lab, self.total_eps)
        self.agente     = None
        self.juego      = None
        self.rastro     = []
        self.fase       = "entrenando"
        self.msg        = msg
        self._boton("res_q").habilitado   = False
        self._boton("res_bfs").habilitado = False

    def _cargar_mapa(self):
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            ruta = filedialog.askopenfilename(
                title="Selecciona un mapa",
                filetypes=(("Mapas de texto", "*.txt"), ("Todos los archivos", "*.*")),
            )
            root.destroy()
        except Exception as exc:
            self.msg = f"No se pudo abrir el selector de archivos: {exc}"
            return

        if not ruta:
            return

        try:
            self._preparar_mapa(cargar_mapa(ruta),
                                "Mapa cargado. Entrenando agente Q-Learning...")
        except Exception as exc:
            self.msg = f"Mapa no valido: {exc}"

    def _iniciar_resolver(self, modo):
        self.juego  = JuegoA(self.lab)
        self.juego.reset()
        self.rastro = [self.juego.robot_pos]
        self.fase   = "resolviendo"
        self.modo_res = modo
        self.t_ultimo = pygame.time.get_ticks()
        self.msg    = f"Resolviendo con {'Q-Learning' if modo=='q' else 'BFS'}..."
        self._plan_bfs = None

        if modo == 'bfs':
            bfs = AgenteBFS()
            self._plan_bfs = bfs.planificar(self.lab)
            self._idx_bfs  = 0

    # -----------------------------------------------------------------------
    def update(self):
        if self.fase == "entrenando" and self.entrenador:
            lote = max(1, self.total_eps // 300)
            self.entrenador.entrenar_lote(lote)
            if self.entrenador.terminado:
                self.agente = self.entrenador.agente
                self.fase   = "listo"
                self.msg    = "Agente listo. Elige como resolver."
                self._boton("res_q").habilitado   = True
                self._boton("res_bfs").habilitado = True

        elif self.fase == "resolviendo":
            ahora = pygame.time.get_ticks()
            if ahora - self.t_ultimo >= self.intervalo:
                self.t_ultimo = ahora
                self._paso_resolucion()

    def _paso_resolucion(self):
        if self.juego.terminado or self.juego.truncado:
            self.fase = "fin"
            self._msg_final()
            return

        if self.modo_res == 'q':
            estado  = self.juego._estado()
            accion  = self.agente.mejor_accion(estado)
            self.juego.step(accion)
        else:  # BFS
            if self._idx_bfs < len(self._plan_bfs):
                accion = self._plan_bfs[self._idx_bfs]
                self._idx_bfs += 1
                self.juego.step(accion)
            else:
                self.fase = "fin"
                self._msg_final()
                return

        self.rastro.append(self.juego.robot_pos)

    def _msg_final(self):
        j = self.juego
        if j.gano:
            self.msg = (f"EXITO - {j.n_basuras_recogidas}/{N_BASURA} basuras "
                        f"en {j.pasos} pasos  (recomp: {j.recompensa_total:+d})")
        elif j.truncado:
            self.msg = (f"Limite de pasos - "
                        f"{j.n_basuras_recogidas}/{N_BASURA} basuras recogidas")
        else:
            self.msg = f"Fin. {j.n_basuras_recogidas}/{N_BASURA} basuras."

    # -----------------------------------------------------------------------
    def manejar_clic(self, pos):
        for b in self.botones:
            if b.clic(pos):
                if b.idn == "res_q":
                    self._iniciar_resolver("q")
                elif b.idn == "res_bfs":
                    self._iniciar_resolver("bfs")
                elif b.idn == "nuevo":
                    self._nuevo_mapa()
                elif b.idn == "cargar":
                    self._cargar_mapa()
                elif b.idn == "salir":
                    pygame.quit()
                    sys.exit()
                return

    # -----------------------------------------------------------------------
    def dibujar(self):
        self.screen.fill(C_FONDO)
        self._dibujar_titulo()
        self._dibujar_tablero()
        self._dibujar_panel()
        self._dibujar_botones()
        self._dibujar_msg()
        pygame.display.flip()

    def _dibujar_titulo(self):
        self._txt("PARTE A - Robot Recolector de Basura  (Q-Learning)",
                  ANCHO // 2, 35, self.f_titulo, centrado=True)

    def _dibujar_tablero(self):
        if not self.lab:
            return
        lab  = self.lab
        cell = LAB_LADO // lab.size
        off  = (LAB_LADO - cell * lab.size) // 2

        pygame.draw.rect(self.screen, C_BORDE,
                         (LAB_X, LAB_Y, LAB_LADO, LAB_LADO), border_radius=6)

        basuras_res = self.juego.basuras_restantes if self.juego else \
                      frozenset(range(N_BASURA))
        basuras_pos = {lab.basuras[i] for i in basuras_res}

        for r in range(lab.size):
            for c in range(lab.size):
                rect = self._celda(r, c, cell, off)
                if lab.board[r, c] == OBSTACULO:
                    color = C_OBST
                else:
                    color = C_LIBRE
                pygame.draw.rect(self.screen, color, rect, border_radius=3)

        # Rastro
        for pos in self.rastro:
            rect = self._celda(pos[0], pos[1], cell, off)
            pygame.draw.rect(self.screen, C_RASTRO,
                             rect.inflate(-cell // 3, -cell // 3),
                             border_radius=3)

        # Basuras
        for pos in basuras_pos:
            rect = self._celda(pos[0], pos[1], cell, off)
            pygame.draw.rect(self.screen, C_BASURA, rect, border_radius=3)
            img = self.f_micro.render("B", True, (30, 20, 10))
            self.screen.blit(img, img.get_rect(center=rect.center))

        # Centro de carga
        rect = self._celda(lab.carga[0], lab.carga[1], cell, off)
        pygame.draw.rect(self.screen, C_CARGA, rect, border_radius=3)
        img = self.f_chico.render("C", True, (10, 40, 20))
        self.screen.blit(img, img.get_rect(center=rect.center))

        # Robot
        robot_pos = self.juego.robot_pos if self.juego else lab.robot
        rect = self._celda(robot_pos[0], robot_pos[1], cell, off)
        pygame.draw.circle(self.screen, C_ROBOT, rect.center, max(6, cell // 3))
        pygame.draw.circle(self.screen, C_TXT,   rect.center, max(6, cell // 3), 2)
        img = self.f_micro.render("R", True, C_TXT)
        self.screen.blit(img, img.get_rect(center=rect.center))

        # Leyenda
        self._txt("R=Robot  B=Basura  X=Obstaculo  C=Centro Carga",
                  LAB_X, LAB_Y + LAB_LADO + 12, self.f_chico, color=C_TENUE)

    def _celda(self, r, c, cell, off):
        return pygame.Rect(LAB_X + off + c * cell,
                           LAB_Y + off + r * cell,
                           cell - 2, cell - 2)

    def _dibujar_panel(self):
        pygame.draw.rect(self.screen, C_PANEL,
                         (PANEL_X - 10, 75, ANCHO - PANEL_X, 210),
                         border_radius=10)
        x = PANEL_X

        if self.fase == "entrenando" and self.entrenador:
            prog = self.entrenador.episodio / max(1, self.total_eps)
            self._txt("Entrenando agente...", x, 90, self.f_sub)
            pygame.draw.rect(self.screen, C_BORDE,   (x, 132, 350, 16),
                             border_radius=8)
            pygame.draw.rect(self.screen, C_BARRA,   (x, 132, int(350*prog), 16),
                             border_radius=8)
            self._txt(f"{int(prog*100)}%  (espera un momento)",
                      x, 158, self.f_chico, color=C_TENUE)
        else:
            self._txt("Agente entrenado", x, 90, self.f_sub, color=C_OK)
            if self.juego:
                j = self.juego
                self._txt(f"Basuras: {j.n_basuras_recogidas}/{N_BASURA}",
                          x, 128, self.f_normal)
                self._txt(f"Pasos : {j.pasos}", x, 155, self.f_normal)
                self._txt(f"Recomp: {j.recompensa_total:+d}", x, 182, self.f_normal)
            else:
                self._txt("Elige un modo de resolucion", x, 130,
                          self.f_normal, color=C_TENUE)

    def _dibujar_botones(self):
        mouse = pygame.mouse.get_pos()
        for b in self.botones:
            b.dibujar(self.screen, self.f_normal, mouse)

    def _dibujar_msg(self):
        if self.msg:
            self._txt_wrap(self.msg, PANEL_X, 568, self.f_chico,
                           ANCHO - PANEL_X - 20)

    # -- utilidades de texto -----------------------------------------------
    def _txt(self, texto, x, y, fuente, color=C_TXT, centrado=False):
        img = fuente.render(texto, True, color)
        r = img.get_rect()
        if centrado:
            r.center = (x, y)
        else:
            r.topleft = (x, y)
        self.screen.blit(img, r)

    def _txt_wrap(self, texto, x, y, fuente, ancho_max):
        palabras = texto.split()
        linea = ""
        for p in palabras:
            prueba = (linea + " " + p).strip()
            if fuente.size(prueba)[0] > ancho_max and linea:
                self._txt(linea, x, y, fuente, color=C_TENUE)
                y += 18
                linea = p
            else:
                linea = prueba
        if linea:
            self._txt(linea, x, y, fuente, color=C_TENUE)

    # -----------------------------------------------------------------------
    def run(self):
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    return
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self.manejar_clic(ev.pos)
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
            self.update()
            self.dibujar()
            self.clock.tick(FPS)


# ---------------------------------------------------------------------------
# Prueba headless
# ---------------------------------------------------------------------------
def _test():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    app = AppA()
    frames = 0
    while app.fase != "listo" and frames < 200_000:
        app.update()
        frames += 1
    assert app.agente is not None, "El entrenamiento no produjo agente"
    app._iniciar_resolver("bfs")
    frames = 0
    while app.fase != "fin" and frames < 20_000:
        app.update()
        frames += 1
    app.dibujar()
    j = app.juego
    print(f"[TEST GUI-A] OK  fase={app.fase}  "
          f"basuras={j.n_basuras_recogidas}/{N_BASURA}  "
          f"pasos={j.pasos}  recomp={j.recompensa_total:+d}  "
          f"gano={j.gano}")
    pygame.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        _test()
    else:
        AppA().run()


if __name__ == "__main__":
    main()
