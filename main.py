"""
Main script that trains, validates, and evaluates
various models including AASIST.

AASIST
Copyright (c) 2021-present NAVER Corp.
MIT license
"""
import argparse
import json
import os
import shutil
import sys
import warnings
from importlib import import_module
from pathlib import Path
from shutil import copy
from typing import Dict, List, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchcontrib.optim import SWA

from data_utils import (Dataset_ASVspoof2019_train,
                        Dataset_ASVspoof2019_devNeval, genSpoof_list)
from evaluation import calculate_tDCF_EER
from utils import create_optimizer, seed_worker, set_seed, str_to_bool

from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)


def amp_enabled(config: Dict, device: str) -> bool:
    return device == "cuda" and str_to_bool(config.get("use_amp", "True"))


def main(args: argparse.Namespace) -> None:
    """
    Main function.
    Trains, validates, and evaluates the ASVspoof detection model.
    """
    # load experiment configurations
    with open(args.config, "r") as f_json:
        config = json.loads(f_json.read())
    config["eval_set"] = getattr(args, "eval_set", "clean")
    # command-line overrides (used for the silence-trimmed and loudness-normalized variants)
    if args.database_path:
        config["database_path"] = args.database_path
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.eval_model_weights:
        config["model_path"] = args.eval_model_weights
    model_config = config["model_config"]
    optim_config = config["optim_config"]
    optim_config["epochs"] = config["num_epochs"]
    track = config["track"]
    assert track in ["LA", "PA", "DF"], "Invalid track given"
    if "eval_all_best" not in config:
        config["eval_all_best"] = "True"
    if "freq_aug" not in config:
        config["freq_aug"] = "False"
    if "num_workers" not in config:
        config["num_workers"] = 8
    if "persistent_workers" not in config:
        config["persistent_workers"] = "True"
    if "prefetch_factor" not in config:
        config["prefetch_factor"] = 4
    if "use_amp" not in config:
        config["use_amp"] = "True"

    # make experiment reproducible
    set_seed(args.seed, config)

    # define database related paths
    output_dir = Path(args.output_dir)
    prefix_2019 = "ASVspoof2019.{}".format(track)
    database_path = Path(config["database_path"])
    dev_trial_path = (database_path / 'INFO' / 'KDFC_dev_info.txt')
    eval_dir, eval_info = EVAL_SETS[config.get("eval_set", "clean")]
    eval_trial_path = (database_path / 'INFO' / eval_info)

    # define model related paths
    if args.experiment_name:
        model_tag = output_dir / args.experiment_name
    else:
        model_tag = "{}_{}_ep{}_bs{}".format(
            track,
            os.path.splitext(os.path.basename(args.config))[0],
            config["num_epochs"], config["batch_size"])
        if args.comment:
            model_tag = model_tag + "_{}".format(args.comment)
        model_tag = output_dir / model_tag
    model_save_path = model_tag / "weights"
    if args.eval:
        # --eval scores one condition with a fixed checkpoint: <model_tag>/eval_<condition>/
        eval_score_path = model_tag / f"eval_{config['eval_set']}" / config["eval_output"]
        eval_score_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        eval_score_path = model_tag / config["eval_output"]
    writer = SummaryWriter(model_tag)
    os.makedirs(model_save_path, exist_ok=True)
    copy(args.config, model_tag / "config.conf")

    # set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: {}".format(device))
    print("AMP enabled: {}".format(amp_enabled(config, device)))
    if device == "cpu" and not args.allow_cpu:
        raise ValueError("GPU not detected!")
    if device == "cpu" and args.allow_cpu:
        warnings.warn("Running on CPU; this will be significantly slower than using a GPU.")

    # define model architecture
    model = get_model(model_config, device)

    # evaluates pretrained model and exit script
    if args.eval:
        eval_loader = get_eval_loader(database_path, config)
        model.load_state_dict(
            torch.load(config["model_path"], map_location=device))
        print("Model loaded : {}".format(config["model_path"]))
        print("Start evaluation...")
        produce_evaluation_file(eval_loader, model, device,
                                eval_score_path, eval_trial_path, config)
        print("DONE.")
        calculate_tDCF_EER(
            cm_scores_file=eval_score_path,
            asv_score_file=database_path / config["asv_score_path"],
            output_file=eval_score_path.parent / "loaded_model_t-DCF_EER.txt")
        sys.exit(0)

    # define dataloaders
    trn_loader, dev_loader, eval_loader = get_loader(
        database_path, args.seed, config)

    # get optimizer and scheduler
    optim_config["steps_per_epoch"] = len(trn_loader)
    optimizer, scheduler = create_optimizer(model.parameters(), optim_config)
    optimizer_swa = SWA(optimizer)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled(config, device))

    best_dev_eer = float("inf")
    best_eval_eer = 100.
    n_swa_update = 0  # number of snapshots of model to use in SWA
    f_log = open(model_tag / "metric_log.txt", "a")
    f_log.write("=" * 5 + "\n")

    # make directory for metric logging
    metric_path = model_tag / "metrics"
    os.makedirs(metric_path, exist_ok=True)

    # Training
    for epoch in range(config["num_epochs"]):
        print("Start training epoch{:03d}".format(epoch))
        running_loss = train_epoch(trn_loader, model, optimizer, device,
                                   scheduler, config, scaler)
        produce_evaluation_file(dev_loader, model, device,
                                metric_path/"dev_score.txt", dev_trial_path,
                                config)
        dev_eer, _ = calculate_tDCF_EER(
            cm_scores_file=metric_path/"dev_score.txt",
            asv_score_file=database_path/config["asv_score_path"],
            output_file=metric_path/"dev_t-DCF_EER_{}epo.txt".format(epoch),
            printout=False)
        print("DONE.\nLoss:{:.5f}, dev_eer: {:.3f}".format(
            running_loss, dev_eer))
        writer.add_scalar("loss", running_loss, epoch)
        writer.add_scalar("dev_eer", dev_eer, epoch)

        if best_dev_eer >= dev_eer:
            print("best model find at epoch", epoch)
            best_dev_eer = dev_eer
            epoch_path = model_save_path / "epoch_{}_{:03.3f}.pth".format(epoch, dev_eer)
            torch.save(model.state_dict(), epoch_path)
            # The submission protocol selects checkpoints using development data only.
            torch.save(model.state_dict(), model_save_path / "best.pth")
            # Keep the development scores of the selected checkpoint (dev_score.txt is overwritten every epoch).
            shutil.copyfile(metric_path / "dev_score.txt", metric_path / "best_dev_score.txt")

            # do evaluation whenever best model is renewed
            if str_to_bool(config["eval_all_best"]):
                produce_evaluation_file(eval_loader, model, device,
                                        eval_score_path, eval_trial_path,
                                        config)
                eval_eer, _ = calculate_tDCF_EER(
                    cm_scores_file=eval_score_path,
                    asv_score_file=database_path / config["asv_score_path"],
                    output_file=metric_path /
                    "t-DCF_EER_{:03d}epo.txt".format(epoch))

                log_text = "epoch{:03d}, ".format(epoch)
                if eval_eer < best_eval_eer:
                    log_text += "best eer, {:.4f}%".format(eval_eer)
                    best_eval_eer = eval_eer
                if len(log_text) > 0:
                    print(log_text)
                    f_log.write(log_text + "\n")

            print("Saving epoch {} for swa".format(epoch))
            optimizer_swa.update_swa()
            n_swa_update += 1
        writer.add_scalar("best_dev_eer", best_dev_eer, epoch)

    # Final evaluation of the SWA-averaged weights (saved as swa.pth). Reported results use best.pth,
    # scored separately with --eval (see docs/reproduce.md), so the SWA scores are written to their own file.
    print("Start final evaluation (SWA weights)")
    epoch += 1
    if n_swa_update > 0:
        optimizer_swa.swap_swa_sgd()
        optimizer_swa.bn_update(trn_loader, model, device=device)
    swa_score_path = model_tag / "eval_scores_swa.txt"
    produce_evaluation_file(eval_loader, model, device, swa_score_path,
                            eval_trial_path, config)
    eval_eer, _ = calculate_tDCF_EER(cm_scores_file=swa_score_path,
                                             asv_score_file=database_path /
                                             config["asv_score_path"],
                                             output_file=model_tag / "t-DCF_EER_swa.txt")
    f_log = open(model_tag / "metric_log.txt", "a")
    f_log.write("=" * 5 + "\n")
    f_log.write("EER: {:.3f}".format(eval_eer))
    f_log.close()

    torch.save(model.state_dict(),
               model_save_path / "swa.pth")

    print("Exp FIN. EER: {:.3f}".format(best_eval_eer))


def get_model(model_config: Dict, device: torch.device):
    """Define DNN model architecture"""
    module = import_module("models.{}".format(model_config["architecture"]))
    _model = getattr(module, "Model")
    model = _model(model_config).to(device)
    nb_params = sum([param.view(-1).size()[0] for param in model.parameters()])
    print("no. model params:{}".format(nb_params))

    return model


# KDFC evaluation conditions: (audio sub-directory, trial list under INFO/)
EVAL_SETS = {
    "clean": ("eval", "KDFC_eval_info.txt"),
    "codec": ("eval_codec", "KDFC_eval_codec_info.txt"),
    "rir": ("eval_rir", "KDFC_eval_rir_info.txt"),
    "both": ("eval_both", "KDFC_eval_both_info.txt"),
    # development set scored with the selected checkpoint (fixed-threshold analysis)
    "dev": ("dev", "KDFC_dev_info.txt"),
}


def get_eval_loader(database_path: Path, config: dict) -> DataLoader:
    """Evaluation loader only (used with --eval; train/dev lists are not needed)."""
    eval_dir, eval_info = EVAL_SETS[config.get("eval_set", "clean")]
    file_eval = genSpoof_list(dir_meta=database_path / 'INFO' / eval_info,
                              is_train=False,
                              is_eval=True)
    eval_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_eval,
                                             base_dir=database_path / eval_dir)
    return DataLoader(eval_set,
                      batch_size=config["batch_size"],
                      shuffle=False,
                      drop_last=False,
                      pin_memory=True,
                      num_workers=int(config.get("num_workers", 0)))


def get_loader(
        database_path: str,
        seed: int,
        config: dict) -> List[torch.utils.data.DataLoader]:
    """Make PyTorch DataLoaders for train / developement / evaluation"""
    track = config["track"]
    prefix_2019 = "ASVspoof2019.{}".format(track)

    trn_database_path = database_path / "train"
    dev_database_path = database_path / "dev"
    eval_dir, eval_info = EVAL_SETS[config.get("eval_set", "clean")]
    eval_database_path = database_path / eval_dir

    trn_list_path = (database_path / 'INFO' / 'KDFC_train_info.txt')
    dev_trial_path = (database_path / 'INFO' / 'KDFC_dev_info.txt')
    eval_trial_path = (database_path / 'INFO' / eval_info)

    d_label_trn, file_train = genSpoof_list(dir_meta=trn_list_path,
                                            is_train=True,
                                            is_eval=False)
    print("no. training files:", len(file_train))

    train_set = Dataset_ASVspoof2019_train(list_IDs=file_train,
                                           labels=d_label_trn,
                                           base_dir=trn_database_path)
    gen = torch.Generator()
    gen.manual_seed(seed)
    num_workers = int(config.get("num_workers", 0))
    loader_kwargs = dict(
        batch_size=config["batch_size"],
        pin_memory=True,
        num_workers=num_workers,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = str_to_bool(
            config.get("persistent_workers", "True"))
        loader_kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 2))
    trn_loader = DataLoader(train_set,
                            shuffle=True,
                            drop_last=True,
                            worker_init_fn=seed_worker,
                            generator=gen,
                            **loader_kwargs)

    _, file_dev = genSpoof_list(dir_meta=dev_trial_path,
                                is_train=False,
                                is_eval=False)
    print("no. validation files:", len(file_dev))

    dev_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_dev,
                                            base_dir=dev_database_path)
    dev_loader = DataLoader(dev_set,
                            shuffle=False,
                            drop_last=False,
                            **loader_kwargs)

    file_eval = genSpoof_list(dir_meta=eval_trial_path,
                              is_train=False,
                              is_eval=True)
    eval_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_eval,
                                             base_dir=eval_database_path)
    eval_loader = DataLoader(eval_set,
                             shuffle=False,
                             drop_last=False,
                             **loader_kwargs)

    return trn_loader, dev_loader, eval_loader


def produce_evaluation_file(
    data_loader: DataLoader,
    model,
    device: torch.device,
    save_path: str,
    trial_path: str,
    config: Dict) -> None:
    """Perform evaluation and save the score to a file"""
    model.eval()
    with open(trial_path, "r") as f_trl:
        trial_lines = f_trl.readlines()
    fname_list = []
    score_list = []
    for batch_x, utt_id in data_loader:
        batch_x = batch_x.to(device, non_blocking=True)
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=amp_enabled(config, device)):
                _, batch_out = model(batch_x)
            batch_score = (batch_out[:, 1]).data.cpu().numpy().ravel()
        # add outputs
        fname_list.extend(utt_id)
        score_list.extend(batch_score.tolist())

    assert len(trial_lines) == len(fname_list) == len(score_list)
    with open(save_path, "w") as fh:
        for fn, sco, trl in zip(fname_list, score_list, trial_lines):
            _, utt_id, _, src, key = trl.strip().split(' ')
            assert fn == utt_id
            fh.write("{} {} {} {}\n".format(utt_id, src, key, sco))
    print("Scores saved to {}".format(save_path))


def train_epoch(
    trn_loader: DataLoader,
    model,
    optim: Union[torch.optim.SGD, torch.optim.Adam],
    device: torch.device,
    scheduler: torch.optim.lr_scheduler,
    config: argparse.Namespace,
    scaler: torch.cuda.amp.GradScaler):
    """Train the model for one epoch"""
    running_loss = 0
    num_total = 0.0
    ii = 0
    model.train()

    # set objective (Loss) functions
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    for batch_x, batch_y in tqdm(trn_loader):
        batch_size = batch_x.size(0)
        num_total += batch_size
        ii += 1
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.view(-1).type(torch.int64).to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled(config, device)):
            _, batch_out = model(batch_x, Freq_aug=str_to_bool(config["freq_aug"]))
            batch_loss = criterion(batch_out, batch_y)
        running_loss += batch_loss.item() * batch_size
        optim.zero_grad(set_to_none=True)
        prev_scale = scaler.get_scale()
        scaler.scale(batch_loss).backward()
        scaler.step(optim)
        scaler.update()
        optimizer_was_run = scaler.get_scale() >= prev_scale

        if config["optim_config"]["scheduler"] in ["cosine", "keras_decay"]:
            if optimizer_was_run:
                scheduler.step()
        elif scheduler is None:
            pass
        else:
            raise ValueError("scheduler error, got:{}".format(scheduler))

    running_loss /= num_total
    return running_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASVspoof detection system")
    parser.add_argument("--config",
                        dest="config",
                        type=str,
                        help="configuration file",
                        required=True)
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        help="output directory for results",
        default="./exp_result",
    )
    parser.add_argument("--seed",
                        type=int,
                        default=1234,
                        help="random seed (default: 1234)")
    parser.add_argument(
        "--eval",
        action="store_true",
        help="when this flag is given, evaluates given model and exit")
    parser.add_argument("--comment",
                        type=str,
                        default=None,
                        help="comment to describe the saved model")
    parser.add_argument("--experiment_name",
                        type=str,
                        default=None,
                        help="exact experiment directory name under output_dir")
    parser.add_argument("--eval_model_weights",
                        type=str,
                        default=None,
                        help="model weight file for --eval (overrides model_path in the config)")
    parser.add_argument("--database_path",
                        type=str,
                        default=None,
                        help="override database_path in the config (e.g. data/KDFC_silence_trim)")
    parser.add_argument("--batch_size",
                        type=int,
                        default=None,
                        help="override batch_size in the config")
    parser.add_argument("--eval_set",
                        choices=("clean", "codec", "rir", "both", "dev"),
                        default="clean",
                        help="KDFC evaluation condition, or dev (default: clean)")
    main(parser.parse_args())
