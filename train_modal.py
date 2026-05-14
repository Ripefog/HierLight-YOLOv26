"""
Modal training script for HierLight-YOLOv26 on VisDrone2019 dataset.
Trains multiple variants for 2 epochs each for comparison.
"""
import modal

vol = modal.Volume.from_name("hierlight-yolov26-data", create_if_missing=True)

WANDB_API_KEY = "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"

image = (
    modal.Image.from_registry("nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04")
    .apt_install(
        "python3", "python3-pip", "python-is-python3",
        "git", "wget", "curl", "unzip", "libgl1-mesa-glx", "libglib2.0-0",
    )
    .pip_install(
        "torch==2.3.1",
        "torchvision==0.18.1",
        "torchaudio==2.3.1",
        index_url="https://download.pytorch.org/whl/cu118",
    )
    .pip_install(
        "opencv-python-headless",
        "Pillow",
        "tqdm",
        "pyyaml",
        "thop",
        "wandb",
    )
    .add_local_dir(
        r"D:\UAV\data\VisDrone2019-DET-train",
        remote_path="/root/data_raw/VisDrone2019-DET-train",
        copy=True,
    )
    .add_local_dir(
        r"D:\UAV\data\VisDrone2019-DET-val",
        remote_path="/root/data_raw/VisDrone2019-DET-val",
        copy=True,
    )
    .add_local_dir(
        r"D:\UAV\YOLOv26-pt\nets",
        remote_path="/root/YOLOv26-pt/nets",
        copy=True,
    )
    .add_local_dir(
        r"D:\UAV\YOLOv26-pt\utils",
        remote_path="/root/YOLOv26-pt/utils",
        copy=True,
    )
    .workdir("/root/YOLOv26-pt")
)

app = modal.App("hierlight-yolov26-train", image=image)


def train_model(model, loader, criterion, optimizer, ema, scheduler, amp_scale,
                num_steps, epochs, wandb_run, prefix=""):
    """Generic training loop for any YOLOv26 model."""
    import torch
    import tqdm
    from utils.util import AverageMeter

    global_step = 0
    epoch_losses = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        avg_box = AverageMeter()
        avg_cls = AverageMeter()
        avg_dfl = AverageMeter()

        print(f"\n{'='*60}")
        print(f"{prefix} Epoch {epoch+1}/{epochs} | Steps: {num_steps}")
        print(f"{'='*60}")

        p_bar = __import__('tqdm').tqdm(enumerate(loader), total=num_steps)

        for i, (samples, targets) in p_bar:
            step = i + num_steps * epoch
            scheduler.step(step, optimizer)

            samples = samples.cuda().float() / 255

            with torch.amp.autocast('cuda'):
                outputs = model(samples)
                loss_box, loss_cls, loss_dfl = criterion(outputs, targets)

            cur_box = loss_box.item()
            cur_cls = loss_cls.item()
            cur_dfl = loss_dfl.item()
            cur_total = cur_box + cur_cls + cur_dfl

            avg_box.update(cur_box, samples.size(0))
            avg_cls.update(cur_cls, samples.size(0))
            avg_dfl.update(cur_dfl, samples.size(0))

            total = loss_box + loss_cls + loss_dfl
            amp_scale.scale(total).backward()
            amp_scale.step(optimizer)
            amp_scale.update()
            optimizer.zero_grad()
            if ema:
                ema.update(model)

            lr = optimizer.param_groups[0]['lr']

            wandb_run.log({
                f"{prefix}/box_loss": cur_box,
                f"{prefix}/cls_loss": cur_cls,
                f"{prefix}/dfl_loss": cur_dfl,
                f"{prefix}/total_loss": cur_total,
                f"{prefix}/lr": lr,
            }, step=global_step)
            global_step += 1

            print(f"[{prefix}E{epoch+1}] {i+1:>4}/{num_steps} | "
                  f"box:{cur_box:.4f} cls:{cur_cls:.4f} dfl:{cur_dfl:.4f} "
                  f"total:{cur_total:.4f} | lr:{lr:.8f}")

            p_bar.set_description(
                f"{prefix}E{epoch+1} | box:{avg_box.avg:.4f} cls:{avg_cls.avg:.4f} dfl:{avg_dfl.avg:.4f}"
            )

        epoch_total = avg_box.avg + avg_cls.avg + avg_dfl.avg
        epoch_losses.append(epoch_total)

        wandb_run.log({
            f"{prefix}/epoch_box_loss": avg_box.avg,
            f"{prefix}/epoch_cls_loss": avg_cls.avg,
            f"{prefix}/epoch_dfl_loss": avg_dfl.avg,
            f"{prefix}/epoch_total_loss": epoch_total,
            f"{prefix}/epoch_num": epoch + 1,
        }, step=global_step)

        print(f"\n--- {prefix} Epoch {epoch+1} Summary ---")
        print(f"  box_loss: {avg_box.avg:.4f}")
        print(f"  cls_loss: {avg_cls.avg:.4f}")
        print(f"  dfl_loss: {avg_dfl.avg:.4f}")
        print(f"  total:    {epoch_total:.4f}")

    return epoch_losses


app = modal.App("hierlight-yolov26-train-v2", image=image)


@app.function(
    gpu="A10G",
    volumes={"/root/data": vol},
    timeout=7200,
    secrets=[modal.Secret.from_dict({"WANDB_API_KEY": WANDB_API_KEY})],
)
def train():
    import os
    import glob
    import copy
    import warnings
    import torch
    import yaml
    import wandb
    from torch.utils import data as torch_data
    from nets import nn
    from utils import util
    from utils.dataset import Dataset

    warnings.filterwarnings("ignore")
    os.chdir("/root/YOLOv26-pt")

    # ===========================
    # 1. Prepare VisDrone dataset
    # ===========================
    visdrone_dir = "/root/data/VisDrone2019"
    yolo_dir = f"{visdrone_dir}/yolo_format"
    os.makedirs(visdrone_dir, exist_ok=True)

    dataset_ready = os.path.exists(f"{yolo_dir}/train2017.txt") and \
                    os.path.exists(f"{yolo_dir}/val2017.txt") and \
                    os.path.getsize(f"{yolo_dir}/train2017.txt") > 1000

    if not dataset_ready:
        print("=" * 60)
        print("Converting VisDrone2019-DET to YOLO format...")
        print("=" * 60)

        os.makedirs(f"{yolo_dir}/images/train2017", exist_ok=True)
        os.makedirs(f"{yolo_dir}/images/val2017", exist_ok=True)
        os.makedirs(f"{yolo_dir}/labels/train2017", exist_ok=True)
        os.makedirs(f"{yolo_dir}/labels/val2017", exist_ok=True)

        def convert_visdrone_to_yolo(img_src, ann_src, split):
            import cv2
            img_dst = f"{yolo_dir}/images/{split}2017"
            lbl_dst = f"{yolo_dir}/labels/{split}2017"
            images = sorted(glob.glob(f"{img_src}/*.jpg"))
            file_list = []
            for img_path in images:
                name = os.path.splitext(os.path.basename(img_path))[0]
                ann_path = f"{ann_src}/{name}.txt"
                img = cv2.imread(img_path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                lines_yolo = []
                if os.path.exists(ann_path):
                    with open(ann_path, 'r', errors='ignore') as f:
                        for line in f:
                            parts = line.strip().split(',')
                            if len(parts) < 8:
                                continue
                            bbox_left, bbox_top, bbox_width, bbox_height, score, obj_cls, truncation, occlusion = parts[:8]
                            obj_cls = int(obj_cls)
                            score = int(score)
                            if obj_cls == 0 or obj_cls == 11:
                                continue
                            if score == 0:
                                continue
                            bw, bh = int(bbox_width), int(bbox_height)
                            bx, by = int(bbox_left), int(bbox_top)
                            if bw <= 0 or bh <= 0:
                                continue
                            cx = (bx + bw / 2) / w
                            cy = (by + bh / 2) / h
                            nw, nh = bw / w, bh / h
                            lines_yolo.append(f"{obj_cls - 1} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                dst_img = f"{img_dst}/{name}.jpg"
                dst_lbl = f"{lbl_dst}/{name}.txt"
                if not os.path.exists(dst_img):
                    os.symlink(img_path, dst_img)
                with open(dst_lbl, 'w') as f:
                    f.write('\n'.join(lines_yolo))
                file_list.append(dst_img)
            print(f"  [{split}] Converted {len(file_list)} images")
            return file_list

        train_files = convert_visdrone_to_yolo(
            "/root/data_raw/VisDrone2019-DET-train/images",
            "/root/data_raw/VisDrone2019-DET-train/annotations", "train")
        val_files = convert_visdrone_to_yolo(
            "/root/data_raw/VisDrone2019-DET-val/images",
            "/root/data_raw/VisDrone2019-DET-val/annotations", "val")

        with open(f"{yolo_dir}/train2017.txt", 'w') as f:
            f.write('\n'.join(train_files))
        with open(f"{yolo_dir}/val2017.txt", 'w') as f:
            f.write('\n'.join(val_files))
        vol.commit()
        print(f"Dataset ready: {len(train_files)} train, {len(val_files)} val")
    else:
        print("Dataset already exists, skipping conversion.")

    data_dir = yolo_dir

    with open('utils/args_visdrone.yaml', errors='ignore') as f:
        params = yaml.safe_load(f)

    # Prepare dataset & loader
    filenames = []
    with open(f'{data_dir}/train2017.txt') as f:
        for line in f.readlines():
            filenames.append(line.rstrip())
    print(f"Training samples: {len(filenames)}")

    cache_path = f'{os.path.dirname(filenames[0])}.cache'
    if os.path.exists(cache_path):
        os.remove(cache_path)

    dataset = Dataset(filenames, 640, params, augment=True)
    loader = torch_data.DataLoader(
        dataset, 8, True, num_workers=4,
        pin_memory=True, collate_fn=Dataset.collate_fn)
    num_steps = len(loader)
    params['warmup_epochs'] = min(params.get('warmup_epochs', 3), 0.5)

    os.makedirs('/root/data/weights', exist_ok=True)

    # ===========================
    # Train each variant for 2 epochs
    # ===========================
    variants = [
        ('hybrid_v26_n', 'Hybrid-YOLOv26-N (P2+LDown+CSP)'),
    ]

    all_results = {}

    for model_name, display_name in variants:
        print(f"\n{'='*60}")
        print(f"Training: {display_name} ({model_name})")
        print(f"{'='*60}")

        wandb_run = wandb.init(
            project="HierLight-YOLOv26",
            name=f"{model_name}_visdrone_2ep",
            config={
                "model": model_name,
                "display_name": display_name,
                "dataset": "VisDrone2019",
                "epochs": 2,
                "batch_size": 8,
                "optimizer": "MuSGD",
            },
        )

        model = nn.build_model(model_name, len(params['names']))
        model.cuda()
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

        wandb_run.config.update({"num_params": num_params})

        args_obj = type('Args', (), {
            'epochs': 2, 'batch_size': 8, 'world_size': 1,
            'local_rank': 0, 'input_size': 640
        })()

        optimizer = util.MuSGD(util.set_params(model, params))
        ema = util.EMA(model)
        scheduler = util.LinearLR(args_obj, params, num_steps)
        amp_scale = torch.amp.GradScaler()
        criterion = util.ComputeLoss(args_obj, params, model)

        # Delete stale cache
        if os.path.exists(cache_path):
            os.remove(cache_path)
        ds = Dataset(filenames, 640, params, augment=True)
        ld = torch_data.DataLoader(ds, 8, True, num_workers=4,
                                   pin_memory=True, collate_fn=Dataset.collate_fn)

        losses = train_model(
            model, ld, criterion, optimizer, ema,
            scheduler, amp_scale, num_steps, 2, wandb_run,
            prefix=model_name)

        # Save weights
        save = {'epoch': 2, 'model': copy.deepcopy(ema.ema), 'params': params}
        torch.save(save, f'/root/data/weights/{model_name}_visdrone_2ep.pt')
        vol.commit()

        all_results[model_name] = {
            'display': display_name,
            'params': num_params,
            'losses': losses,
        }

        print(f"\n{display_name} complete:")
        print(f"  Epoch 1 total: {losses[0]:.4f}")
        print(f"  Epoch 2 total: {losses[1]:.4f}")
        print(f"  Change: {losses[1] - losses[0]:+.4f}")

        wandb.finish()

        del model, optimizer, ema, scheduler, amp_scale, criterion
        torch.cuda.empty_cache()

    # ===========================
    # Summary
    # ===========================
    print(f"\n{'='*60}")
    print("ALL TRAINING COMPLETE - SUMMARY")
    print(f"{'='*60}")
    print(f"\n{'Model':<35} {'Params(M)':>10} {'Ep1 Loss':>10} {'Ep2 Loss':>10} {'Change':>10}")
    print("-" * 80)
    for name, r in all_results.items():
        p = r['params'] / 1e6
        l1, l2 = r['losses'][0], r['losses'][1]
        d = l2 - l1
        print(f"{r['display']:<35} {p:>10.2f} {l1:>10.4f} {l2:>10.4f} {d:>+10.4f}")
    print("=" * 80)


@app.local_entrypoint()
def main():
    train.remote()
