import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import itertools
from pathlib import Path
import random

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split

import tensorflow as tf

from rnn_gan import RNNGAN, run_epoch, sample, FLAGS


USE_WANDB = False
WANDB_PROJECT = "crnngan-tfm"


import wandb


DATA_FILE = Path("../DatosPlanta/MCC.csv")
# DATA_FILE = Path("../D1.dat")
RESULTS_FILE = Path("crnngan_search_results.csv")
BEST_DIR = Path("best_crnngan_samples_planta")


class XYDataLoader:
    def __init__(self, windows, train_ratio=0.8, valid_ratio=0.1):
        n = len(windows)
        n_train = int(n * train_ratio)
        n_valid = int(n * valid_ratio)

        self.data = {
            "train": windows[:n_train],
            "validation": windows[n_train:n_train + n_valid],
            "test": windows[n_train + n_valid:],
        }

        self.ptr = {
            "train": 0,
            "validation": 0,
            "test": 0,
        }

    def rewind(self, part="train"):
        self.ptr[part] = 0

    def get_num_song_features(self):
        return 2

    def get_num_meta_features(self):
        return 1

    def get_batch(self, batchsize, songlength, part="train"):
        data = self.data[part]
        start = self.ptr[part]
        end = start + batchsize

        if end > len(data):
            return [None, None]

        batch_song = data[start:end, :songlength, :]
        batch_meta = np.zeros((batchsize, 1), dtype=np.float32)

        self.ptr[part] = end

        return [batch_meta, batch_song]
    
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.set_random_seed(seed)


def make_windows(values, seq_len):
    return np.asarray([
        values[i:i + seq_len]
        for i in range(len(values) - seq_len + 1)
    ])


def prepare_xy_data(path, seq_len):
    # df = pd.read_csv(path, sep=r"\s+")
    df = pd.read_csv(path)
    
    df = df[["x", "y"]].dropna().copy()

    MAX_POINTS = 3000
    df = df.iloc[:MAX_POINTS].copy()

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["x", "y"]].values)

    windows_scaled = make_windows(scaled, seq_len).astype(np.float32)
    windows_original = make_windows(df[["x", "y"]].values.astype(float), seq_len)

    return df, windows_scaled, windows_original, scaler


def inverse_windows(windows, scaler):
    arr = np.asarray(windows)
    flat = arr.reshape(-1, arr.shape[-1])
    inv = scaler.inverse_transform(flat)
    return inv.reshape(arr.shape)


def generated_to_dataframes(generated_data):
    return [
        pd.DataFrame(generated_data[i], columns=["x", "y"])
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

    ccf_real = sm.tsa.stattools.ccf(
        real_df["y"],
        real_df["x"],
        adjusted=False
    )[:max_lag + 1]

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

    score_ccf = np.sum(np.abs(ccf_real - ccf_synth_avg))

    sign_penalty = 0.0
    if np.sign(ccf_real[0]) != np.sign(ccf_synth_avg[0]):
        sign_penalty = 5.0
        score_ccf += sign_penalty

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



def set_crnngan_flags(config, seq_len):
    FLAGS.songlength = seq_len
    FLAGS.batch_size = config["batch_size"]

    FLAGS.hidden_size_g = config["hidden_size_g"]
    FLAGS.hidden_size_d = config["hidden_size_d"]
    FLAGS.num_layers_g = config["num_layers_g"]
    FLAGS.num_layers_d = config["num_layers_d"]

    FLAGS.learning_rate = config["learning_rate"]
    FLAGS.keep_prob = config["keep_prob"]
    FLAGS.max_epoch = config["max_epoch"]
    FLAGS.pretraining_epochs = config["pretraining_epochs"]

    FLAGS.disable_feed_previous = config["disable_feed_previous"]
    FLAGS.feature_matching = config["feature_matching"]
    FLAGS.unidirectional_d = config["unidirectional_d"]
    FLAGS.adam = config["adam"]

    FLAGS.select_validation_percentage = None
    FLAGS.select_test_percentage = None
    FLAGS.float16 = False
    FLAGS.generate_meta = False
    FLAGS.minibatch_d = False
    FLAGS.end_classification = False
    FLAGS.disable_l2_regularizer = False


def train_one_crnngan(windows_scaled, seq_len, config, run_dir, wandb_run=None):
    set_global_seed(42)
    tf.reset_default_graph()

    set_crnngan_flags(config, seq_len)

    loader = XYDataLoader(windows_scaled)

    run_dir.mkdir(parents=True, exist_ok=True)

    history = []

    with tf.Graph().as_default():
        with tf.Session(config=tf.ConfigProto(device_count={"GPU": 0})) as session:
            with tf.variable_scope("model", reuse=None):
                model = RNNGAN(
                    is_training=True,
                    num_song_features=2,
                    num_meta_features=1,
                )

            saver = tf.train.Saver(tf.all_variables())
            session.run(tf.initialize_all_variables())

            for epoch in range(config["max_epoch"]):
                if epoch < config["pretraining_epochs"]:
                    train_g_loss, train_d_loss = run_epoch(
                        session,
                        model,
                        loader,
                        "train",
                        model.opt_pretraining,
                        tf.no_op(),
                        pretraining=True,
                        verbose=False,
                        pretraining_d=False,
                    )
                else:
                    train_g_loss, train_d_loss = run_epoch(
                        session,
                        model,
                        loader,
                        "train",
                        model.opt_d,
                        model.opt_g,
                        pretraining=False,
                        verbose=False,
                    )

                valid_g_loss, valid_d_loss = run_epoch(
                    session,
                    model,
                    loader,
                    "validation",
                    tf.no_op(),
                    tf.no_op(),
                )

                row = {
                    "epoch": epoch,
                    "train_g_loss": None if train_g_loss is None else float(train_g_loss),
                    "train_d_loss": None if train_d_loss is None else float(train_d_loss),
                    "valid_g_loss": None if valid_g_loss is None else float(valid_g_loss),
                    "valid_d_loss": None if valid_d_loss is None else float(valid_d_loss),
                }

                history.append(row)

                if wandb_run is not None:
                    wandb.log(row)

                print(
                    f"Epoch {epoch:03d} | "
                    f"G: {row['train_g_loss']} | "
                    f"D: {row['train_d_loss']} | "
                    f"VG: {row['valid_g_loss']} | "
                    f"VD: {row['valid_d_loss']}"
                )

            generated_list = sample(session, model, batch=True)
            generated_scaled = np.asarray(generated_list, dtype=np.float32)

            saver.save(session, str(run_dir / "model.ckpt"))

    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

    return generated_scaled, history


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

    for i, seq in enumerate(generated_original[:1000]):
        pd.DataFrame(seq, columns=["x", "y"]).to_csv(
            best_dir / f"synthetic_sequence_{i:03d}.csv",
            index=False,
        )

    summary = {
        "best_config": config,
        "best_metrics": metrics,
    }

    summary = to_jsonable(summary)

    with open(best_dir / "best_crnngan_config.json", "w") as f:
        json.dump(summary, f, indent=2)


def automized_crnngan_search():
    seq_len = 24
    max_lag = 5

    real_df, real_scaled, real_original, scaler = prepare_xy_data(DATA_FILE, seq_len)

    # param_grid = {
    #     "hidden_size_g": [32, 64],
    #     "hidden_size_d": [32, 64],
    #     "num_layers_g": [1, 2],
    #     "num_layers_d": [1],
    #     "learning_rate": [1e-3, 5e-4],
    #     "keep_prob": [0.8],
    #     "batch_size": [16, 32],
    #     "max_epoch": [30],
    #     "pretraining_epochs": [5],
    #     "disable_feed_previous": [False],
    #     "feature_matching": [True],
    #     "unidirectional_d": [False],
    #     "adam": [True],
    # }

    param_grid = {
        "hidden_size_g": [64],
        "hidden_size_d": [64],
        "num_layers_g": [1],
        "num_layers_d": [1],
        "learning_rate": [1e-3],
        "keep_prob": [0.8],
        "batch_size": [32],
        "max_epoch": [30],
        "pretraining_epochs": [5],
        "disable_feed_previous": [False],
        "feature_matching": [True],
        "unidirectional_d": [False],
        "adam": [True],
    }

    keys, values = zip(*param_grid.items())
    experiment_configs = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"Shape real para C-RNN-GAN: {real_scaled.shape}")
    print(f"Se van a probar {len(experiment_configs)} configuraciones.")
    print("=" * 60)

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
                name=f"crnngan_{i + 1:03d}",
                config={
                    **config,
                    "seq_len": seq_len,
                    "max_lag": max_lag,
                    "dataset": str(DATA_FILE),
                },
                reinit=True,
            )

        try:
            run_dir = Path("crnngan_runs") / f"run_{i + 1:03d}"

            generated_scaled, history = train_one_crnngan(
                windows_scaled=real_scaled,
                seq_len=seq_len,
                config=config,
                run_dir=run_dir,
                wandb_run=run,
            )

            generated_original = inverse_windows(generated_scaled, scaler)
            synthetic_samples = generated_to_dataframes(generated_original)

            ccf_metrics = evaluar_ccf_y_colapso(
                real_df=real_df,
                synthetic_samples=synthetic_samples,
                max_lag=max_lag,
            )


            final_score = ccf_metrics["score"]

            last_history = history[-1] if history else {}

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

                "final_train_g_loss": last_history.get("train_g_loss"),
                "final_train_d_loss": last_history.get("train_d_loss"),
                "final_valid_g_loss": last_history.get("valid_g_loss"),
                "final_valid_d_loss": last_history.get("valid_d_loss"),

                "run_dir": str(run_dir),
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

            if run is not None:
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
                    "score_total": float(final_score),
                }

                save_best_outputs(
                    best_dir=BEST_DIR,
                    config=best_config,
                    metrics=best_metrics,
                    generated_original=generated_original,
                )

                print(" -> Nueva mejor configuración guardada.")

                if run is not None:
                    artifact = wandb.Artifact(
                        name="best_crnngan_samples",
                        type="synthetic-data",
                    )
                    artifact.add_dir(str(BEST_DIR))
                    run.log_artifact(artifact)

        except Exception as e:
            import traceback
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

            if run is not None:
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

    print("MEJOR MODELO C-RNN-GAN:")
    print(json.dumps(best_config, indent=2))
    print(f"Mejor score total: {best_score:.4f}")
    print(f"Métricas guardadas en: {RESULTS_FILE}")
    print(f"Mejores muestras guardadas en: {BEST_DIR}")

    cols = [
        "run_id",
        "score_total",
        "score_ccf",
        "discriminative_score",
        "predictive_rmse",
        "is_collapsed",
        "hidden_size_g",
        "hidden_size_d",
        "num_layers_g",
        "num_layers_d",
        "learning_rate",
        "batch_size",
        "max_epoch",
        "pretraining_epochs",
    ]

    cols = [col for col in cols if col in ranked.columns]

    print("\nTOP 5 MODELOS:")
    print(ranked[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    automized_crnngan_search()