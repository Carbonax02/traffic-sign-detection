"""train_yolo.py
Train YOLOv5 on GTSDB dataset using the local yolov5 repository.
This script creates a simple data config and invokes yolov5/train.py using the local repo.
Usage:
    python train_yolo.py --data-dir . --epochs 50 --img-size 640 --batch 8
"""
import argparse
import logging
import subprocess
import sys
from pathlib import Path
import yaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=str, default='.', help='Project root containing GTSDB_YOLO')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--img-size', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--weights', type=str, default='yolov5s.pt',
                   help='Pretrained weights path or name (e.g. yolov5s.pt, yolov5m.pt)')
    p.add_argument('--cfg', type=str, default='',
                   help='Model config .yaml (e.g. yolov5s.yaml). '
                        'Auto-derived from --weights when omitted.')
    p.add_argument('--project', type=str, default='runs/train', help='YOLO runs project folder')
    p.add_argument('--exist-ok', action='store_true',
                   help='Overwrite existing run folder instead of incrementing name')
    p.add_argument('--workers', type=int, default=0,
                   help='Number of dataloader workers (0 is safest on Windows)')
    p.add_argument('--cache', action='store_true',
                   help='Use yolov5 cache mode (ram) to speed data loading')
    p.add_argument('--device', type=str, default='',
                   help='CUDA device, e.g. 0 or cpu; extra args can also be passed')
    # parse_known_args returns (Namespace, unknown_args)
    return p.parse_known_args()


def derive_cfg(weights: str) -> str:
    """Derive a model config name from a weights filename when --cfg is not given.

    e.g. 'yolov5s.pt' -> 'yolov5s.yaml', 'yolov5m.pt' -> 'yolov5m.yaml'.
    Returns empty string if it cannot be derived.
    """
    stem = Path(weights).stem          # 'yolov5s'
    known = {'yolov5n', 'yolov5s', 'yolov5m', 'yolov5l', 'yolov5x',
             'yolov5n6', 'yolov5s6', 'yolov5m6', 'yolov5l6', 'yolov5x6'}
    if stem in known:
        return f'{stem}.yaml'
    return ''


def main():
    args, extra_args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
    root = Path(args.data_dir).resolve()

    gtsdb_root = root / 'GTSDB' / 'GTSDB_Train_and_Test'
    yolov5_dir = root / 'yolov5'

    if not yolov5_dir.exists():
        logging.error(
            'yolov5 directory not found at %s. '
            'Please clone the yolov5 repo: git clone https://github.com/ultralytics/yolov5',
            yolov5_dir
        )
        sys.exit(1)

    train_images = gtsdb_root / 'Train' / 'images'
    train_labels = gtsdb_root / 'Train' / 'labels'
    val_images = gtsdb_root / 'Test' / 'images'

    if not train_images.exists():
        logging.error('Train images not found: %s', train_images)
        sys.exit(1)

    # Auto-detect number of classes from label files
    num_classes = 1
    if train_labels.exists():
        max_class = -1
        for label_file in train_labels.glob('*.txt'):
            try:
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            max_class = max(max_class, class_id)
            except Exception as e:
                logging.warning('Could not read %s: %s', label_file, e)
        if max_class >= 0:
            num_classes = max_class + 1
            logging.info('Auto-detected %d classes from labels', num_classes)

    class_names = [f'class_{i}' for i in range(num_classes)]

    data_config = {
        'path': str(gtsdb_root),
        'train': str(train_images),
        'val': str(val_images) if val_images.exists() else str(train_images),
        'test': str(val_images) if val_images.exists() else str(train_images),
        'nc': num_classes,
        'names': class_names        
    }
    config_path = root / 'gtsdb_data.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    logging.info('Wrote YOLO data config to %s', config_path)

    # Resolve model config (.yaml) — required by yolov5/train.py
    cfg = args.cfg if args.cfg else derive_cfg(args.weights)
    if not cfg:
        logging.warning(
            'Could not derive --cfg from weights "%s". '
            'Passing no --cfg; yolov5/train.py will use its own default.',
            args.weights
        )

    # Build train command
    train_script = yolov5_dir / 'train.py'
    if not train_script.exists():
        logging.error('yolov5/train.py not found; ensure yolov5 repo is complete at %s', yolov5_dir)
        sys.exit(1)

    cmd = [
        sys.executable, str(train_script), 
        '--data', str(config_path),
        '--epochs', str(args.epochs),
        '--img', str(args.img_size),
        '--batch', str(args.batch),
        '--weights', args.weights,
        '--project', args.project,
        '--name', 'traffic_sign_detector',
        '--workers', str(args.workers),
    ]
    if args.cache:
        cmd += ['--cache', 'ram']
    if cfg:
        cmd += ['--cfg', cfg]
    if args.exist_ok:
        cmd.append('--exist-ok')

    if extra_args:
        normalized = []
        i = 0
        while i < len(extra_args):
            a = extra_args[i]
            if a == '--device' and i + 1 < len(extra_args):
    
                normalized.append(f'--device={extra_args[i + 1]}')
                i += 2
                continue
            if a.startswith('--device='):
                normalized.append(a)
                i += 1
                continue
            normalized.append(a)
            i += 1
        cmd += normalized

    logging.info('Running YOLO training: %s', ' '.join(cmd))
    try:
        # check=True raises CalledProcessError if yolov5/train.py exits non-zero,
        # so failures are never silently swallowed.
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        logging.error('YOLO training failed with exit code %d', e.returncode)
        sys.exit(e.returncode)
    except FileNotFoundError:
        logging.error('Python interpreter or train script not found. Command: %s', cmd[0])
        sys.exit(1)


if __name__ == '__main__':
    main()
