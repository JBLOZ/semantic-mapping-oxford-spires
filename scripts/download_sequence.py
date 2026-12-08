"""Descarga una secuencia de Oxford Spires desde HuggingFace (imágenes, nubes de vilens-slam y trayectorias)
y descomprime los .zip.

  python scripts/download_sequence.py --sequence 2024-03-18-christ-church-02 --out data

Si quieres ver antes qué ficheros hay:  python scripts/download_sequence.py --sequence ... --list
"""
import argparse
import zipfile
from pathlib import Path

REPO = "ori-drs/oxford_spires_dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2024-03-18-christ-church-02")
    ap.add_argument("--out", default="data")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--with_bag", action="store_true", help="descarga también los rosbags (para correr FAST-LIO)")
    args = ap.parse_args()

    from huggingface_hub import list_repo_files, snapshot_download

    prefix = f"sequences/{args.sequence}/"
    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith(prefix)]
    if args.list or not files:
        print("\n".join(files) or f"No hay ficheros con prefijo {prefix}")
        return
    patterns = [prefix + "raw/images*", prefix + "raw/imu.csv", prefix + "raw/lidar-clouds.zip",
                prefix + "processed/vilens-slam/*", prefix + "processed/trajectory/*"]
    if args.with_bag:
        patterns.append(prefix + "raw/*.bag*")
        patterns.append(prefix + "raw/rosbag*")
    print("Descargando:", *patterns, sep="\n  ")
    snapshot_download(REPO, repo_type="dataset", local_dir=args.out, allow_patterns=patterns)
    for z in Path(args.out, prefix).rglob("*.zip"):
        print("Descomprimiendo", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent)
        z.unlink()  # el zip ya no hace falta (ahorra ~16 GB)
    print("Listo. Contenido:")
    for p in sorted(Path(args.out, prefix).rglob("*")):
        if p.is_dir() or p.suffix in (".txt", ".csv", ".json", ".yaml"):
            print("  ", p)


if __name__ == "__main__":
    main()
