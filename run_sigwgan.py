import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import traceback

print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

import statsmodels.api as sm
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split

from lib.augmentations import parse_augmentations
from lib.networks import get_generator
from lib.test_metrics import get_standard_test_metrics
from lib.datasets import train_test_split as sig_train_test_split
from lib.trainers.sig_wgan import SigWGANTrainer
from lib.utils import set_seed, save_obj


USE_WANDB = False
WANDB_PROJECT = "sigwgan-tfm"

# try:
#     import wandb
# except ImportError:
#     wandb = None
#     USE_WANDB = False

import wandb


DATA_FILE = Path("../D1.dat")
# DATA_FILE = Path("../DatosPlanta/MCC.csv")
RESULTS_FILE = Path("sigwgan_search_results.csv")
BEST_DIR = Path("best_sigwgan_samples_D1")


def make_windows(values, seq_len):
    return np.asarray([
        values[i:i + seq_len]
        for i in range(len(values) - seq_len + 1)
    ])


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def prepare_xy_data(path, seq_len):
    df = pd.read_csv(path, sep=r"\s+")
    # df = pd.read_csv(path)

    df = df[["x", "y"]].dropna().copy()

    # MAX_POINTS = 3000
    # df = df.iloc[:MAX_POINTS].copy()

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["x", "y"]].values)

    windows = make_windows(scaled, seq_len)
    real_windows_original = make_windows(df[["x", "y"]].values.astype(float), seq_len)

    return df, windows.astype(np.float32), real_windows_original, scaler


def inverse_windows(windows, scaler):
    arr = np.asarray(windows)
    flat = arr.reshape(-1, arr.shape[-1])
    inv = scaler.inverse_transform(flat)
    return inv.reshape(arr.shape)


def generated_to_dataframes(generated_data, columns=("x", "y")):
    return [
        pd.DataFrame(generated_data[i], columns=columns)
        for i in range(generated_data.shape[0])
    ]


def evaluar_ccf_y_colapso(real_df, synthetic_samples, max_lag=5):
    synth_array = np.array([df[["x", "y"]].values for df in synthetic_samples])

    std_synthetic = np.std(synth_array, axis=0).mean(axis=0)
    std_real = real_df[["x", "y"]].std().values

    is_collapsed = (
        std_synthetic[0] < std_real[0] * 0.1
        or std_synthetic[1] < std_real[1] * 0.1
    )

    if is_collapsed:
        return {
            "score": 999.0,
            "score_ccf": 999.0,
            "score_acf": 999.0,
            "score_pacf": 999.0,
            "is_collapsed": True,

            "ccf_real": None,
            "ccf_synth": None,

            "acf_real_x": None,
            "acf_real_y": None,
            "acf_synth_x": None,
            "acf_synth_y": None,

            "pacf_real_x": None,
            "pacf_real_y": None,
            "pacf_synth_x": None,
            "pacf_synth_y": None,

            "std_synth_x": float(std_synthetic[0]),
            "std_synth_y": float(std_synthetic[1]),
            "std_real_x": float(std_real[0]),
            "std_real_y": float(std_real[1]),
        }

    # Dependencia inter-variable: CCF entre y y x.
    ccf_real = sm.tsa.stattools.ccf(
        real_df["y"],
        real_df["x"],
        adjusted=False
    )[:max_lag + 1]

    # Dependencias intra-variable: ACF.
    acf_real_x = sm.tsa.stattools.acf(
        real_df["x"],
        nlags=max_lag,
        fft=False
    )

    acf_real_y = sm.tsa.stattools.acf(
        real_df["y"],
        nlags=max_lag,
        fft=False
    )

    # Dependencias directas intra-variable: PACF.
    pacf_real_x = sm.tsa.stattools.pacf(
        real_df["x"],
        nlags=max_lag,
        method="yw"
    )

    pacf_real_y = sm.tsa.stattools.pacf(
        real_df["y"],
        nlags=max_lag,
        method="yw"
    )

    synth_ccfs = []
    synth_acfs_x = []
    synth_acfs_y = []
    synth_pacfs_x = []
    synth_pacfs_y = []

    for seq_df in synthetic_samples:
        if seq_df["x"].std() > 1e-5 and seq_df["y"].std() > 1e-5:
            try:
                ccf_synth = sm.tsa.stattools.ccf(
                    seq_df["y"],
                    seq_df["x"],
                    adjusted=False
                )[:max_lag + 1]

                acf_synth_x = sm.tsa.stattools.acf(
                    seq_df["x"],
                    nlags=max_lag,
                    fft=False
                )

                acf_synth_y = sm.tsa.stattools.acf(
                    seq_df["y"],
                    nlags=max_lag,
                    fft=False
                )

                pacf_synth_x = sm.tsa.stattools.pacf(
                    seq_df["x"],
                    nlags=max_lag,
                    method="yw"
                )

                pacf_synth_y = sm.tsa.stattools.pacf(
                    seq_df["y"],
                    nlags=max_lag,
                    method="yw"
                )

                valid_lengths = (
                    len(ccf_synth) == max_lag + 1
                    and len(acf_synth_x) == max_lag + 1
                    and len(acf_synth_y) == max_lag + 1
                    and len(pacf_synth_x) == max_lag + 1
                    and len(pacf_synth_y) == max_lag + 1
                )

                valid_values = (
                    np.all(np.isfinite(ccf_synth))
                    and np.all(np.isfinite(acf_synth_x))
                    and np.all(np.isfinite(acf_synth_y))
                    and np.all(np.isfinite(pacf_synth_x))
                    and np.all(np.isfinite(pacf_synth_y))
                )

                if valid_lengths and valid_values:
                    synth_ccfs.append(ccf_synth)
                    synth_acfs_x.append(acf_synth_x)
                    synth_acfs_y.append(acf_synth_y)
                    synth_pacfs_x.append(pacf_synth_x)
                    synth_pacfs_y.append(pacf_synth_y)

            except Exception:
                continue

    if len(synth_ccfs) == 0:
        return {
            "score": 999.0,
            "score_ccf": 999.0,
            "score_acf": 999.0,
            "score_pacf": 999.0,
            "is_collapsed": True,

            "ccf_real": None,
            "ccf_synth": None,

            "acf_real_x": None,
            "acf_real_y": None,
            "acf_synth_x": None,
            "acf_synth_y": None,

            "pacf_real_x": None,
            "pacf_real_y": None,
            "pacf_synth_x": None,
            "pacf_synth_y": None,

            "std_synth_x": float(std_synthetic[0]),
            "std_synth_y": float(std_synthetic[1]),
            "std_real_x": float(std_real[0]),
            "std_real_y": float(std_real[1]),
        }

    ccf_synth_avg = np.mean(synth_ccfs, axis=0)

    acf_synth_x_avg = np.mean(synth_acfs_x, axis=0)
    acf_synth_y_avg = np.mean(synth_acfs_y, axis=0)

    pacf_synth_x_avg = np.mean(synth_pacfs_x, axis=0)
    pacf_synth_y_avg = np.mean(synth_pacfs_y, axis=0)

    # CCF: incluye lag 0, porque representa la correlación contemporánea y-x.
    score_ccf = np.sum(np.abs(ccf_real - ccf_synth_avg))

    sign_penalty = 0.0
    if np.sign(ccf_real[0]) != np.sign(ccf_synth_avg[0]):
        sign_penalty = 5.0
        score_ccf += sign_penalty

    # ACF/PACF: se excluye lag 0 porque siempre vale 1 y no aporta información.
    score_acf_x = np.sum(np.abs(acf_real_x[1:] - acf_synth_x_avg[1:]))
    score_acf_y = np.sum(np.abs(acf_real_y[1:] - acf_synth_y_avg[1:]))
    score_acf = score_acf_x + score_acf_y

    score_pacf_x = np.sum(np.abs(pacf_real_x[1:] - pacf_synth_x_avg[1:]))
    score_pacf_y = np.sum(np.abs(pacf_real_y[1:] - pacf_synth_y_avg[1:]))
    score_pacf = score_pacf_x + score_pacf_y

    score = score_ccf + score_acf + score_pacf

    return {
        "score": float(score),

        "score_ccf": float(score_ccf),
        "score_acf": float(score_acf),
        "score_pacf": float(score_pacf),

        "score_acf_x": float(score_acf_x),
        "score_acf_y": float(score_acf_y),
        "score_pacf_x": float(score_pacf_x),
        "score_pacf_y": float(score_pacf_y),

        "is_collapsed": False,
        "sign_penalty": float(sign_penalty),

        "ccf_real": ccf_real,
        "ccf_synth": ccf_synth_avg,

        "acf_real_x": acf_real_x,
        "acf_real_y": acf_real_y,
        "acf_synth_x": acf_synth_x_avg,
        "acf_synth_y": acf_synth_y_avg,

        "pacf_real_x": pacf_real_x,
        "pacf_real_y": pacf_real_y,
        "pacf_synth_x": pacf_synth_x_avg,
        "pacf_synth_y": pacf_synth_y_avg,

        "std_synth_x": float(std_synthetic[0]),
        "std_synth_y": float(std_synthetic[1]),
        "std_real_x": float(std_real[0]),
        "std_real_y": float(std_real[1]),
    }


def build_generator_config(base_config_path, output_dim, overrides):
    config = load_json(base_config_path)

    if config.get("augmentations") is not None:
        config["augmentations"] = parse_augmentations(config["augmentations"])

    config.update(overrides)
    config["output_dim"] = output_dim

    return config


def build_gan_config(base_config_path, overrides):
    config = load_json(base_config_path)

    if config.get("augmentations") is not None:
        config["augmentations"] = parse_augmentations(config["augmentations"])

    config.update(overrides)

    return config


def train_one_sigwgan(
    x_real_np,
    seq_len,
    generator_config,
    gan_config,
    experiment_dir,
    device,
    seed,
):
    set_seed(seed)

    experiment_dir.mkdir(parents=True, exist_ok=True)

    x_real = torch.tensor(x_real_np, dtype=torch.float32, device=device)
    x_real_train, x_real_test = sig_train_test_split(x_real, train_test_ratio=0.8)

    test_metrics_train = get_standard_test_metrics(x_real_train)
    test_metrics_test = get_standard_test_metrics(x_real_test)

    G = get_generator(**generator_config).to(device)

    trainer = SigWGANTrainer(
        G=G,
        x_real_rolled=x_real,
        test_metrics_train=test_metrics_train,
        test_metrics_test=test_metrics_test,
        **gan_config,
    )

    trainer.fit(device=device)

    save_obj(x_real_np, str(experiment_dir / "x_real.pkl"))
    save_obj(x_real_train.detach().cpu().numpy(), str(experiment_dir / "x_real_train.pkl"))
    save_obj(x_real_test.detach().cpu().numpy(), str(experiment_dir / "x_real_test.pkl"))
    save_obj(trainer.losses_history, str(experiment_dir / "losses_history.pkl"))
    save_obj(generator_config, str(experiment_dir / "generator_config.pkl"))
    save_obj(gan_config, str(experiment_dir / "gan_config.pkl"))

    torch.save(G.state_dict(), str(experiment_dir / "generator_state_dict.pt"))

    with torch.no_grad():
        x_fake = G(x_real_np.shape[0], seq_len, device)
        x_fake = x_fake.detach().cpu().numpy()

    return x_fake, trainer.losses_history


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, dict):
        return {key: to_jsonable(val) for key, val in value.items()}

    if isinstance(value, list):
        return [to_jsonable(item) for item in value]

    return value


def save_best_outputs(best_dir, config, metrics, generated_original):
    best_dir.mkdir(exist_ok=True)

    np.save(best_dir / "best_generated_data.npy", generated_original)

    flat = generated_original.reshape(-1, generated_original.shape[-1])
    pd.DataFrame(flat, columns=["x_synthetic", "y_synthetic"]).to_csv(
        best_dir / "best_synthetic_flat.csv",
        index=False,
    )

    for i, seq in enumerate(generated_original[:10]):
        pd.DataFrame(seq, columns=["x", "y"]).to_csv(
            best_dir / f"synthetic_sequence_{i:03d}.csv",
            index=False,
        )

    summary = {
        "best_config": config,
        "best_metrics": metrics,
    }

    summary = to_jsonable(summary)

    with open(best_dir / "best_sigwgan_config.json", "w") as f:
        json.dump(summary, f, indent=2)


def force_cpu_config(config):
    '''
    Función generada con ChatGPT para asegurar que los modelos se entrenen en CPU.
    '''
    for key, value in list(config.items()):
        if isinstance(value, dict):
            force_cpu_config(value)
        elif isinstance(value, str) and "cuda" in value.lower():
            config[key] = "cpu"
    return config


def automized_sigwgan_search():
    device = torch.device("cpu")

    seq_len = 24
    max_lag = 5
    seed = 42

    real_df, real_scaled, real_original, scaler = prepare_xy_data(DATA_FILE, seq_len)

    print(f"Device: {device}")
    print(f"Shape real para SigWGAN: {real_scaled.shape}")
    print("=" * 60)

    base_gan_config = Path("configs/STOCKS/SigWGAN.json")
    base_generator_config = Path("configs/STOCKS/generator/LSTM.json")

    # param_grid = {
    #     "hidden_dim": [16, 32, 64],
    #     "n_layers": [1, 2],
    #     "lr": [1e-3, 5e-4],
    #     "n_gradient_steps": [1000, 3000],
    # }

    # Para pruebas rápidas:
    param_grid = {
        "hidden_dim": [64],
        "n_layers": [2],
        "lr": [1e-3],
        "n_gradient_steps": [1000],
    }

    keys, values = zip(*param_grid.items())
    experiment_configs = [dict(zip(keys, v)) for v in itertools.product(*values)]

    all_results = []
    best_score = float("inf")
    best_config = None
    best_metrics = None

    for i, config in enumerate(experiment_configs):
        print(f"\n[{i + 1}/{len(experiment_configs)}] Probando: {config}")

        run = None
        if USE_WANDB and wandb is not None:
            run = wandb.init(
                project=WANDB_PROJECT,
                name=f"sigwgan_{i + 1:03d}",
                config={
                    **config,
                    "seq_len": seq_len,
                    "max_lag": max_lag,
                    "seed": seed,
                },
                reinit=True,
            )

        try:
            generator_overrides = {
                "hidden_dim": config["hidden_dim"],
                "n_layers": config["n_layers"],
                "init_fixed": True,
            }

            gan_overrides = {
                "lr": config["lr"],
                "n_gradient_steps": config["n_gradient_steps"],
            }

            generator_config = force_cpu_config(build_generator_config(
                base_generator_config,
                output_dim=2,
                overrides=generator_overrides,
            ))

            gan_config = force_cpu_config(build_gan_config(
                base_gan_config,
                overrides=gan_overrides,
            ))

            experiment_dir = Path("sigwgan_runs") / f"run_{i + 1:03d}"

            generated_scaled, losses_history = train_one_sigwgan(
                x_real_np=real_scaled,
                seq_len=seq_len,
                generator_config=generator_config,
                gan_config=gan_config,
                experiment_dir=experiment_dir,
                device=device,
                seed=seed,
            )

            generated_original = inverse_windows(generated_scaled, scaler)
            synthetic_samples = generated_to_dataframes(generated_original)

            ccf_metrics = evaluar_ccf_y_colapso(
                real_df=real_df,
                synthetic_samples=synthetic_samples,
                max_lag=max_lag,
            )

            final_score = ccf_metrics["score"]

            result_row = {
                "run_id": i + 1,
                **config,
                "seq_len": seq_len,
                "max_lag": max_lag,

                "score_total": float(final_score),
                "score_temporal": ccf_metrics["score"],
                "score_ccf": ccf_metrics["score_ccf"],
                "score_acf": ccf_metrics["score_acf"],
                "score_pacf": ccf_metrics["score_pacf"],

                "score_acf_x": ccf_metrics.get("score_acf_x", 999.0),
                "score_acf_y": ccf_metrics.get("score_acf_y", 999.0),
                "score_pacf_x": ccf_metrics.get("score_pacf_x", 999.0),
                "score_pacf_y": ccf_metrics.get("score_pacf_y", 999.0),

                "is_collapsed": ccf_metrics["is_collapsed"],
                "sign_penalty": ccf_metrics.get("sign_penalty", 0.0),

                "std_synth_x": ccf_metrics["std_synth_x"],
                "std_synth_y": ccf_metrics["std_synth_y"],
                "std_real_x": ccf_metrics["std_real_x"],
                "std_real_y": ccf_metrics["std_real_y"],

                "experiment_dir": str(experiment_dir),
            }

            if ccf_metrics["ccf_real"] is not None:
                for lag in range(max_lag + 1):
                    result_row[f"ccf_real_lag_{lag}"] = ccf_metrics["ccf_real"][lag]
                    result_row[f"ccf_synth_lag_{lag}"] = ccf_metrics["ccf_synth"][lag]
                    result_row[f"ccf_abs_error_lag_{lag}"] = abs(
                        ccf_metrics["ccf_real"][lag]
                        - ccf_metrics["ccf_synth"][lag]
                    )

                    result_row[f"acf_real_x_lag_{lag}"] = ccf_metrics["acf_real_x"][lag]
                    result_row[f"acf_synth_x_lag_{lag}"] = ccf_metrics["acf_synth_x"][lag]
                    result_row[f"acf_abs_error_x_lag_{lag}"] = abs(
                        ccf_metrics["acf_real_x"][lag]
                        - ccf_metrics["acf_synth_x"][lag]
                    )

                    result_row[f"acf_real_y_lag_{lag}"] = ccf_metrics["acf_real_y"][lag]
                    result_row[f"acf_synth_y_lag_{lag}"] = ccf_metrics["acf_synth_y"][lag]
                    result_row[f"acf_abs_error_y_lag_{lag}"] = abs(
                        ccf_metrics["acf_real_y"][lag]
                        - ccf_metrics["acf_synth_y"][lag]
                    )

                    result_row[f"pacf_real_x_lag_{lag}"] = ccf_metrics["pacf_real_x"][lag]
                    result_row[f"pacf_synth_x_lag_{lag}"] = ccf_metrics["pacf_synth_x"][lag]
                    result_row[f"pacf_abs_error_x_lag_{lag}"] = abs(
                        ccf_metrics["pacf_real_x"][lag]
                        - ccf_metrics["pacf_synth_x"][lag]
                    )

                    result_row[f"pacf_real_y_lag_{lag}"] = ccf_metrics["pacf_real_y"][lag]
                    result_row[f"pacf_synth_y_lag_{lag}"] = ccf_metrics["pacf_synth_y"][lag]
                    result_row[f"pacf_abs_error_y_lag_{lag}"] = abs(
                        ccf_metrics["pacf_real_y"][lag]
                        - ccf_metrics["pacf_synth_y"][lag]
                    )

            all_results.append(result_row)
            pd.DataFrame(all_results).to_csv(RESULTS_FILE, index=False)

            if USE_WANDB and wandb is not None:
                wandb.log(result_row)

            if ccf_metrics["is_collapsed"]:
                print(" -> Colapso de modo. Descartado.")
            else:
                print(f" -> Score total: {final_score:.4f}")
                print(f"    Error CCF: {ccf_metrics['score_ccf']:.4f}")
                print(f"    CCF Real:      {np.round(ccf_metrics['ccf_real'], 3)}")
                print(f"    CCF Sintética: {np.round(ccf_metrics['ccf_synth'], 3)}")

            if final_score < best_score:
                best_score = final_score
                best_config = config
                best_metrics = {
                    **ccf_metrics,
                    "score_total": float(final_score)
                }

                save_best_outputs(
                    best_dir=BEST_DIR,
                    config=best_config,
                    metrics=best_metrics,
                    generated_original=generated_original,
                )

                print(" -> Nueva mejor configuración guardada.")

                if USE_WANDB and wandb is not None:
                    artifact = wandb.Artifact(
                        name="best_sigwgan_samples",
                        type="synthetic-data",
                    )
                    artifact.add_dir(str(BEST_DIR))
                    run.log_artifact(artifact)

        except Exception as e:
            print(f" -> ERROR: {e}")
            traceback.print_exc()

            error_row = {
                "run_id": i + 1,
                **config,
                "score_total": 999.0,
                "score_ccf": 999.0,
                "is_collapsed": True,
                "error": str(e),
            }

            all_results.append(error_row)
            pd.DataFrame(all_results).to_csv(RESULTS_FILE, index=False)

            if USE_WANDB and wandb is not None:
                wandb.log(error_row)

        finally:
            if run is not None:
                run.finish()

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(RESULTS_FILE, index=False)

    ranked = results_df.sort_values("score_total", ascending=True)

    print("\n" + "=" * 60)
    print("BÚSQUEDA FINALIZADA")
    print("=" * 60)

    if best_config is None:
        print("No se encontró ningún modelo válido.")
        return

    print("MEJOR MODELO SIG-WASSERSTEIN GAN:")
    print(json.dumps(best_config, indent=2))
    print(f"Mejor score total: {best_score:.4f}")
    print(f"Métricas guardadas en: {RESULTS_FILE}")
    print(f"Mejores muestras guardadas en: {BEST_DIR}")

    print("\nTOP 5 MODELOS:")
    cols = [
        "run_id",
        "score_total",
        "score_ccf",
        "is_collapsed",
        "hidden_dim",
        "n_layers",
        "lr",
        "n_gradient_steps",
        "batch_size",
    ]

    cols = [col for col in cols if col in ranked.columns]

    print(ranked[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    automized_sigwgan_search()