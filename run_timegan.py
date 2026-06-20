import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import random
import tensorflow as tf

from timegan import timegan


USE_WANDB = False
WANDB_PROJECT = "timegan-tfm"

try:
    import wandb
except ImportError:
    wandb = None
    USE_WANDB = False



DATA_DIR = Path("..")
# CONTINUOUS_FILE = DATA_DIR / "D1.dat"
CONTINUOUS_FILE = DATA_DIR / "DatosPlanta" / "MCC.csv"

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.set_random_seed(seed)


def make_windows(values, seq_len):
    return np.asarray([
        values[i:i + seq_len]
        for i in range(len(values) - seq_len + 1)
    ])


def generated_to_dataframes(generated_data, columns=("x", "y")):
    generated_data = np.asarray(generated_data)
    return [
        pd.DataFrame(generated_data[i], columns=columns)
        for i in range(generated_data.shape[0])
    ]


def evaluar_resultados(real_data, synthetic_samples, max_lag=5):
    synth_array = np.array([df[["x", "y"]].values for df in synthetic_samples])

    std_synthetic = np.std(synth_array, axis=0).mean(axis=0)
    std_real = real_data[["x", "y"]].std().values

    is_collapsed = (
        std_synthetic[0] < std_real[0] * 0.1
        or std_synthetic[1] < std_real[1] * 0.1
    )

    if is_collapsed:
        return {
            "score": 999.0,
            "is_collapsed": True,
            "error_ccf": 999.0,
            "error_acf": 999.0,
            "error_pacf": 999.0,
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
            "std_synth_x": std_synthetic[0],
            "std_synth_y": std_synthetic[1],
            "std_real_x": std_real[0],
            "std_real_y": std_real[1],
        }

    # -----------------------------
    # CCF real: dependencia y-x
    # -----------------------------
    ccf_real = sm.tsa.stattools.ccf(
        real_data["y"],
        real_data["x"],
        adjusted=False
    )[:max_lag + 1]

    # -----------------------------
    # ACF real: dependencia interna
    # -----------------------------
    acf_real_x = sm.tsa.stattools.acf(
        real_data["x"],
        nlags=max_lag,
        fft=False
    )

    acf_real_y = sm.tsa.stattools.acf(
        real_data["y"],
        nlags=max_lag,
        fft=False
    )

    # -----------------------------
    # PACF real
    # -----------------------------
    pacf_real_x = sm.tsa.stattools.pacf(
        real_data["x"],
        nlags=max_lag,
        method="yw"
    )

    pacf_real_y = sm.tsa.stattools.pacf(
        real_data["y"],
        nlags=max_lag,
        method="yw"
    )

    synth_ccfs = []
    synth_acfs_x = []
    synth_acfs_y = []
    synth_pacfs_x = []
    synth_pacfs_y = []

    for seq_df in synthetic_samples:
        valid_x = seq_df["x"].std() > 1e-5
        valid_y = seq_df["y"].std() > 1e-5

        if valid_x and valid_y:
            try:
                s_ccf = sm.tsa.stattools.ccf(
                    seq_df["y"],
                    seq_df["x"],
                    adjusted=False
                )[:max_lag + 1]

                s_acf_x = sm.tsa.stattools.acf(
                    seq_df["x"],
                    nlags=max_lag,
                    fft=False
                )

                s_acf_y = sm.tsa.stattools.acf(
                    seq_df["y"],
                    nlags=max_lag,
                    fft=False
                )

                s_pacf_x = sm.tsa.stattools.pacf(
                    seq_df["x"],
                    nlags=max_lag,
                    method="yw"
                )

                s_pacf_y = sm.tsa.stattools.pacf(
                    seq_df["y"],
                    nlags=max_lag,
                    method="yw"
                )

                valid_lengths = (
                    len(s_ccf) == max_lag + 1
                    and len(s_acf_x) == max_lag + 1
                    and len(s_acf_y) == max_lag + 1
                    and len(s_pacf_x) == max_lag + 1
                    and len(s_pacf_y) == max_lag + 1
                )

                valid_values = (
                    np.all(np.isfinite(s_ccf))
                    and np.all(np.isfinite(s_acf_x))
                    and np.all(np.isfinite(s_acf_y))
                    and np.all(np.isfinite(s_pacf_x))
                    and np.all(np.isfinite(s_pacf_y))
                )

                if valid_lengths and valid_values:
                    synth_ccfs.append(s_ccf)
                    synth_acfs_x.append(s_acf_x)
                    synth_acfs_y.append(s_acf_y)
                    synth_pacfs_x.append(s_pacf_x)
                    synth_pacfs_y.append(s_pacf_y)

            except Exception:
                continue

    if len(synth_ccfs) == 0:
        return {
            "score": 999.0,
            "is_collapsed": True,
            "error_ccf": 999.0,
            "error_acf": 999.0,
            "error_pacf": 999.0,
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
            "std_synth_x": std_synthetic[0],
            "std_synth_y": std_synthetic[1],
            "std_real_x": std_real[0],
            "std_real_y": std_real[1],
        }

    ccf_synth_avg = np.mean(synth_ccfs, axis=0)

    acf_synth_x_avg = np.mean(synth_acfs_x, axis=0)
    acf_synth_y_avg = np.mean(synth_acfs_y, axis=0)

    pacf_synth_x_avg = np.mean(synth_pacfs_x, axis=0)
    pacf_synth_y_avg = np.mean(synth_pacfs_y, axis=0)

    # CCF: incluye lag 0 porque la correlación contemporánea x-y es relevante.
    error_ccf = np.sum(np.abs(ccf_real - ccf_synth_avg))

    # ACF/PACF: se ignora lag 0 porque siempre vale 1 y no aporta información.
    error_acf_x = np.sum(np.abs(acf_real_x[1:] - acf_synth_x_avg[1:]))
    error_acf_y = np.sum(np.abs(acf_real_y[1:] - acf_synth_y_avg[1:]))
    error_acf = error_acf_x + error_acf_y

    error_pacf_x = np.sum(np.abs(pacf_real_x[1:] - pacf_synth_x_avg[1:]))
    error_pacf_y = np.sum(np.abs(pacf_real_y[1:] - pacf_synth_y_avg[1:]))
    error_pacf = error_pacf_x + error_pacf_y

    sign_penalty = 0.0
    if np.sign(ccf_real[0]) != np.sign(ccf_synth_avg[0]):
        sign_penalty = 5.0
        error_ccf += sign_penalty

    score = error_ccf + error_acf + error_pacf

    return {
        "score": float(score),
        "is_collapsed": False,

        "error_ccf": float(error_ccf),
        "error_acf": float(error_acf),
        "error_pacf": float(error_pacf),

        "error_acf_x": float(error_acf_x),
        "error_acf_y": float(error_acf_y),
        "error_pacf_x": float(error_pacf_x),
        "error_pacf_y": float(error_pacf_y),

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


def save_best_outputs(out_dir, config, metrics, generated_data, synthetic_samples):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    generated_data = np.asarray(generated_data)

    np.save(out_dir / "best_generated_data.npy", generated_data)

    flat = generated_data.reshape(-1, generated_data.shape[-1])
    pd.DataFrame(
        flat,
        columns=["x_synthetic", "y_synthetic"]
    ).to_csv(
        out_dir / "best_synthetic_flat.csv",
        index=False,
    )

    for j, seq_df in enumerate(synthetic_samples[:10]):
        seq_df.to_csv(
            out_dir / f"synthetic_sequence_{j:03d}.csv",
            index=False
        )

    summary = {
        "best_config": config,
        "best_metrics": metrics,
        "generated_shape": list(generated_data.shape),
    }

    summary = to_jsonable(summary)

    with open(out_dir / "best_timegan_config.json", "w") as f:
        json.dump(summary, f, indent=2)


def automized_timegan_search():
    set_global_seed(42)

    # df = pd.read_csv(CONTINUOUS_FILE, sep=r"\s+")
    df = pd.read_csv(CONTINUOUS_FILE)

    num_cols = ["x", "y"]
    data = df[num_cols].dropna().copy()

    MAX_POINTS = 3000
    data = data.iloc[:MAX_POINTS].copy()

    seq_len = 24
    max_lag = 5

    ori_data = make_windows(data.values.astype(float), seq_len)

    # param_grid = {
    #     "module": ["gru"],
    #     "hidden_dim": [32, 64],
    #     "num_layer": [2, 3],
    #     "iterations": [3000, 5000],
    #     "batch_size": [32, 64],
    # }

    param_grid = {
        "module": ["gru"],
        "hidden_dim": [32],
        "num_layer": [3],
        "iterations": [5000],
        "batch_size": [64],
    }

    keys, values = zip(*param_grid.items())
    experiment_configs = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"Shape real para TimeGAN: {ori_data.shape}")
    print(f"Se van a probar {len(experiment_configs)} configuraciones.")
    print("=" * 60)

    all_results = []
    best_score = float("inf")
    best_config = None
    best_metrics = None

    results_path = Path("timegan_search_results.csv")
    out_dir = Path("best_timegan_samples_planta")

    for i, config in enumerate(experiment_configs):
        print(f"\n[{i + 1}/{len(experiment_configs)}] Probando: {config}")

        run = None
        if USE_WANDB and wandb is not None:
            run = wandb.init(
                project=WANDB_PROJECT,
                name=f"timegan_{i+1:03d}",
                config={
                    **config,
                    "seq_len": seq_len,
                    "max_lag": max_lag,
                    "dataset": str(CONTINUOUS_FILE),
                },
                reinit=True,
            )

        try:
            parameters = {
                "module": config["module"],
                "hidden_dim": config["hidden_dim"],
                "num_layer": config["num_layer"],
                "iterations": config["iterations"],
                "batch_size": config["batch_size"],
            }

            generated_data = np.asarray(timegan(ori_data, parameters))
            synthetic_samples = generated_to_dataframes(generated_data, columns=num_cols)

            metrics = evaluar_resultados(
                real_data=data,
                synthetic_samples=synthetic_samples,
                max_lag=max_lag,
            )

            result_row = {
                "run_id": i + 1,
                **config,
                "seq_len": seq_len,
                "max_lag": max_lag,

                "score": metrics["score"],
                "error_ccf": metrics["error_ccf"],
                "error_acf": metrics["error_acf"],
                "error_pacf": metrics["error_pacf"],

                "error_acf_x": metrics.get("error_acf_x", 999.0),
                "error_acf_y": metrics.get("error_acf_y", 999.0),
                "error_pacf_x": metrics.get("error_pacf_x", 999.0),
                "error_pacf_y": metrics.get("error_pacf_y", 999.0),

                "is_collapsed": metrics["is_collapsed"],
                "sign_penalty": metrics.get("sign_penalty", 0.0),

                "std_synth_x": metrics["std_synth_x"],
                "std_synth_y": metrics["std_synth_y"],
                "std_real_x": metrics["std_real_x"],
                "std_real_y": metrics["std_real_y"],
            }

            if metrics["ccf_real"] is not None:
                for lag in range(max_lag + 1):
                    result_row[f"ccf_real_lag_{lag}"] = metrics["ccf_real"][lag]
                    result_row[f"ccf_synth_lag_{lag}"] = metrics["ccf_synth"][lag]
                    result_row[f"ccf_abs_error_lag_{lag}"] = abs(
                        metrics["ccf_real"][lag] - metrics["ccf_synth"][lag]
                    )

                    result_row[f"acf_real_x_lag_{lag}"] = metrics["acf_real_x"][lag]
                    result_row[f"acf_synth_x_lag_{lag}"] = metrics["acf_synth_x"][lag]
                    result_row[f"acf_abs_error_x_lag_{lag}"] = abs(
                        metrics["acf_real_x"][lag] - metrics["acf_synth_x"][lag]
                    )

                    result_row[f"acf_real_y_lag_{lag}"] = metrics["acf_real_y"][lag]
                    result_row[f"acf_synth_y_lag_{lag}"] = metrics["acf_synth_y"][lag]
                    result_row[f"acf_abs_error_y_lag_{lag}"] = abs(
                        metrics["acf_real_y"][lag] - metrics["acf_synth_y"][lag]
                    )

                    result_row[f"pacf_real_x_lag_{lag}"] = metrics["pacf_real_x"][lag]
                    result_row[f"pacf_synth_x_lag_{lag}"] = metrics["pacf_synth_x"][lag]
                    result_row[f"pacf_abs_error_x_lag_{lag}"] = abs(
                        metrics["pacf_real_x"][lag] - metrics["pacf_synth_x"][lag]
                    )

                    result_row[f"pacf_real_y_lag_{lag}"] = metrics["pacf_real_y"][lag]
                    result_row[f"pacf_synth_y_lag_{lag}"] = metrics["pacf_synth_y"][lag]
                    result_row[f"pacf_abs_error_y_lag_{lag}"] = abs(
                        metrics["pacf_real_y"][lag] - metrics["pacf_synth_y"][lag]
                    )

            all_results.append(result_row)

            pd.DataFrame(all_results).to_csv(results_path, index=False)

            if USE_WANDB and wandb is not None:
                wandb.log(result_row)

            if metrics["is_collapsed"]:
                print(" -> Colapso de modo. Descartado.")
            else:
                print(f" -> SCORE total: {metrics['score']:.4f}")
                print(f"    Error CCF:  {metrics['error_ccf']:.4f}")
                print(f"    Error ACF:  {metrics['error_acf']:.4f}")
                print(f"    Error PACF: {metrics['error_pacf']:.4f}")
                print(f"    CCF Real:      {np.round(metrics['ccf_real'], 3)}")
                print(f"    CCF Sintética: {np.round(metrics['ccf_synth'], 3)}")
                print(f"    ACF x Real:      {np.round(metrics['acf_real_x'], 3)}")
                print(f"    ACF x Sintética: {np.round(metrics['acf_synth_x'], 3)}")
                print(f"    ACF y Real:      {np.round(metrics['acf_real_y'], 3)}")
                print(f"    ACF y Sintética: {np.round(metrics['acf_synth_y'], 3)}")

            if metrics["score"] < best_score:
                best_score = metrics["score"]
                best_config = config
                best_metrics = metrics

                save_best_outputs(
                    out_dir=out_dir,
                    config=best_config,
                    metrics=best_metrics,
                    generated_data=generated_data,
                    synthetic_samples=synthetic_samples,
                )

                print(" -> Nueva mejor configuración guardada.")

                if USE_WANDB and wandb is not None:
                    artifact = wandb.Artifact(
                        name="best_timegan_samples_D1",
                        type="synthetic-data"
                    )
                    artifact.add_dir(str(out_dir))
                    run.log_artifact(artifact)

        except Exception as e:
            print(f" -> ERROR en el entrenamiento: {str(e)}")

            error_row = {
                "run_id": i + 1,
                **config,
                "seq_len": seq_len,
                "max_lag": max_lag,
                "score": 999.0,
                "error": str(e),
                "is_collapsed": True,
            }

            all_results.append(error_row)
            pd.DataFrame(all_results).to_csv(results_path, index=False)

            if USE_WANDB and wandb is not None:
                wandb.log(error_row)

        finally:
            if run is not None:
                run.finish()

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(results_path, index=False)

    ranked = results_df.sort_values("score", ascending=True)

    print("\n" + "=" * 60)
    print("BÚSQUEDA FINALIZADA")
    print("=" * 60)

    if best_config is None:
        print("No se encontró ningún modelo válido.")
        return

    print("MEJOR MODELO:")
    print(json.dumps(best_config, indent=2))
    print(f"Mejor Error CCF: {best_score:.4f}")
    print(f"Métricas guardadas en: {results_path}")
    print(f"Mejores muestras guardadas en: {out_dir}")

    print("\nTOP 5 MODELOS:")
    print(
        ranked[
            [
                "run_id",
                "score",
                "is_collapsed",
                "hidden_dim",
                "num_layer",
                "iterations",
                "batch_size",
            ]
        ].head(5).to_string(index=False)
    )


if __name__ == "__main__":
    automized_timegan_search()