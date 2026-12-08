# Guía paso a paso: cómo se ha hecho

## 1. Punto de partida
Se tomó `semantic-spires`, que ya proyectaba etiquetas 2D sobre nubes y fusionaba por vóxeles
(`semantic_mapping/`). Se ejecutó con la secuencia `christ-church-02`.

## 2. GPU del Mac
`segmenters.py` elige CUDA, MPS (Metal) o CPU. Docker en Mac no accede a la GPU.

## 3. Núcleo común
El etiquetado de un barrido está en `pipeline.py` (`ScanLabeler`). Lo usan el script por lotes, el notebook
y el nodo ROS 2.

## 4. Capa ROS 2
Paquete `ros2_ws/src/semantic_mapping_ros`: reproductor, segmentación y mapa, con un launch y parámetros YAML.
Las conversiones numpy ↔ mensaje están en `ros_utils.py`.

## 5. Docker
`docker/Dockerfile.ros` parte de la imagen del curso y añade PyTorch CPU y `transformers` (`numpy<2` para no
romper OpenCV/SciPy del sistema).

## 6. Odometría propia
El reproductor publica IMU y LiDAR en bruto con tiempo por punto; `rko_lio` estima la pose y corrige cada
barrido. El mapa usa esa salida (frame `lidar`). `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` evita que dos
contenedores abiertos mezclen sus tópicos.

## 7. Sincronización
Con imágenes cada 0,5 s, subir la tolerancia imagen↔barrido de 0,05 a 0,26 s pasa de 23,5 % a 69,7 % de puntos
etiquetados (la pose compensa el desfase).

## 8. Evaluación
- Odometría: `./eval_lio.sh` (`scripts/eval_trajectory.py`).
- B0 frente a B2: `scripts/eval_segmentation.py` (acuerdo entre modelos, no acierto).
- YOLO + SAM 2: `scripts/compare_hybrid.py` (solo fuera del contenedor).
- Geometría: `tests/test_synthetic.py`.

## 9. Memoria
```bash
cd memoria && latexmk -pdf memoria.tex
```

## Para la defensa
- **¿Por qué dos poses en la proyección?** El robot se mueve entre el barrido y la imagen.
- **¿Para qué el z-buffer?** LiDAR y cámara no ven desde el mismo punto.
- **¿Qué es la confianza de un vóxel?** La fracción de votos de la clase ganadora.
- **¿Qué hace la IMU?** Predice el movimiento y permite corregir la distorsión del barrido.
- **¿Qué falla?** Madera oscura como «vehículo», retratos como «persona»; el modelo está fuera de su dominio.
