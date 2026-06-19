# Robot recolector de basura con Q-Learning

Proyecto de aprendizaje por refuerzo para un robot recolector de basura en un tablero 10x10. El agente aprende con Q-Learning a recoger 10 basuras, evitar obstaculos y volver al centro de carga. Tambien incluye una interfaz grafica con Pygame y una opcion de resolucion por BFS para comparar rutas.

## Requisitos

- Python 3.10 o superior
- `numpy`
- `pygame`

Instala las dependencias con:

```bash
pip install numpy pygame
```

## Archivos principales

- `entorno_parteA.py`: genera, representa y valida los mapas.
- `motor_parteA.py`: contiene la mecanica del episodio, recompensas y condiciones de finalizacion.
- `agente_parteA.py`: contiene el agente Q-Learning y el planificador BFS.
- `entrenar_parteA.py`: entrena el agente y guarda el modelo.
- `jugar_gui_parteA.py`: abre la interfaz grafica para probar el agente.
- `jugar_parteA.py`: version por consola.
- `test_parteA.py`: pruebas y verificacion del funcionamiento.
- `modelo_parteA.pkl`: modelo entrenado guardado.

## Ejecutar la interfaz grafica

Desde la carpeta del proyecto:

```bash
python jugar_gui_parteA.py
```

La ventana permite:

- Generar un nuevo mapa automaticamente.
- Cargar un mapa personalizado.
- Entrenar el agente para el mapa actual.
- Presionar `Comenzar` para resolver con Q-Learning.
- Resolver con BFS para comparar una ruta planificada.

## Entrenar el modelo

Para entrenar el agente desde cero:

```bash
python entrenar_parteA.py
```

Esto puede actualizar o generar el archivo `modelo_parteA.pkl`, dependiendo de la configuracion del entrenamiento.

## Ejecutar pruebas

```bash
python test_parteA.py
```

Tambien puedes probar la GUI en modo headless:

```bash
python jugar_gui_parteA.py --test
```

## Mapas personalizados

La interfaz permite cargar un archivo `.txt` con un mapa 10x10.

Simbolos aceptados:

- `R`: posicion inicial del robot.
- `C`: centro de carga.
- `B`: basura.
- `X` o `#`: obstaculo.
- `.`, `-`, `_` o `0`: celda libre.

Reglas del mapa:

- Debe tener exactamente 10 filas.
- Cada fila debe tener exactamente 10 columnas.
- Debe incluir exactamente 1 `R`.
- Debe incluir exactamente 1 `C`.
- Debe incluir exactamente 10 `B`.
- Todas las basuras y el centro de carga deben ser alcanzables desde el robot.

Ejemplo:

```txt
RBBBBB....
.....B....
.....B....
.....B....
.....B....
.....B....
..........
..........
..........
.........C
```

## Recompensas

- Recoger basura: `+10`
- Llegar al centro de carga con toda la basura recogida: `+30`
- Chocar contra obstaculo o borde: `-5`
- Movimiento normal: `-1`

## Subir cambios a GitHub

Si ya tienes el repositorio conectado a GitHub:

```bash
git status
git add README.md
git commit -m "Agregar README con instrucciones de uso"
git push
```

Si estas trabajando en una rama nueva para hacer un Pull Request:

```bash
git checkout -b agregar-readme
git add README.md
git commit -m "Agregar README con instrucciones de uso"
git push -u origin agregar-readme
```

Luego entra a GitHub y presiona `Compare & pull request`.
