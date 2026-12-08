# Mapa semántico 3D sobre Oxford Spires

Robótica Inteligente · Práctica II · Opción 4 · Universidad de Alicante

Alexander Herasimovich · Alejandro Parra · Alejandro Martínez · Mauro Valls · Jordi Blasco

LiDAR + IMU → odometría (`rko_lio`) → nube 3D; 3 cámaras → segmentación 2D → **mapa 3D etiquetado**.

![Mapa en RViz](memoria/figuras/ros_rviz_final.jpg)

Memoria: [memoria/memoria.pdf](memoria/memoria.pdf) · Guía paso a paso: [docs/GUIA.md](docs/GUIA.md)

## Reproducir con un comando

Requisitos: Docker, la imagen del curso `robotica_inteligente_grado:latest` y unos 45 GB libres la primera vez.

```bash
./run_docker.sh
```

Construye la imagen, descarga los datos si faltan, procesa 60 s de secuencia y deja el resultado en
`outputs/ros_run/` (`semantic_map.ply`, `summary.json`, `trajectory.txt`). Va por CPU: unos 4–5 minutos.
`DURATION=0` procesa toda la secuencia.

En Linux/x86 quita la línea `platform: linux/arm64` de `docker-compose.yml`.

| Comando | Qué hace |
|---|---|
| `./run_docker.sh` | Experimento completo ROS 2 |
| `./run_rviz.sh` | Igual, viendo RViz por VNC (`open vnc://localhost:5900`, contraseña `ros`) |
| `./eval_lio.sh` | Odometría en toda la secuencia y su error (necesita antes el entorno `.venv`) |

## Nodos

| Nodo | Entrada | Salida |
|---|---|---|
| `dataset_player` | ficheros del dataset | `/camN/image_raw`, `/imu/data`, `/lidar/raw` |
| `rko_lio_online_node` | IMU y LiDAR | `/rko_lio/odom`, `/rko_lio/frame` |
| `segmentation_node` | imágenes | `/camN/semantic`, `/camN/confidence`, `/camN/semantic_viz` |
| `semantic_mapper_node` | segmentación, odometría, scans | `/semantic_map`, `/semantic_overlay`, srv `~/save_map` |

Con `lio:=false` el reproductor usa la trayectoria de referencia y las nubes preprocesadas.

## Versión Mac con GPU, sin ROS

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/jupyter lab notebooks/semantic_mapping_mac.ipynb
```

O todo seguido con `./run_mac.sh`. Esta variante usa la trayectoria de referencia, no `rko_lio`.

## Resultados

| Medida | Valor |
|---|---|
| Error de odometría (ATE RMSE, 642 m) | 0,29 m |
| Puntos etiquetados directamente (ROS 2, 60 s) | 70 % |
| Prueba sintética de la geometría | 98,6 % |

No hay verdad terreno semántica, así que no se da mIoU. Limitaciones completas en la memoria.

## Test sin datos

```bash
.venv/bin/python tests/test_synthetic.py
```

## Créditos

El núcleo de proyección y fusión parte de [semantic-spires](https://github.com/awksalexxxxx/semantic-spires).
Datos e imágenes: [Oxford Spires Dataset](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset), sujetos a su licencia.
